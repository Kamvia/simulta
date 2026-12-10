// File: simulta/crates/simulta-iter/src/sources/chunks.rs
use std::slice;

use crate::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use crate::producer::{Producer, ProducerCallback};
use crate::sources::SliceIter;

/// Parallel operations on shared slices.
pub trait ParallelSlice<T: Sync> {
    fn as_parallel_slice(&self) -> &[T];

    /// Parallel iterator over non-overlapping chunks of `chunk_size` elements.
    ///
    /// # Panics
    /// If `chunk_size` is zero.
    fn par_chunks(&self, chunk_size: usize) -> Chunks<'_, T> {
        assert!(chunk_size != 0, "chunk_size must not be zero");
        Chunks { slice: self.as_parallel_slice(), size: chunk_size }
    }

    /// Chunks sized for vectorized kernels: about four per worker, each a multiple of
    /// `lanes` elements (for example 8 `f32` per 256-bit register) except the last, so inner
    /// loops need no scalar remainder except once at the end.
    ///
    /// # Panics
    /// If `lanes` is zero.
    fn par_simd_chunks(&self, lanes: usize) -> Chunks<'_, T> {
        let slice = self.as_parallel_slice();
        self.par_chunks(simd_chunk_size(slice.len(), lanes))
    }

    /// [`par_simd_chunks`](Self::par_simd_chunks) with the lane count of this CPU's widest
    /// vector registers for `T` (see [`simd_lanes`]).
    fn par_simd_chunks_auto(&self) -> Chunks<'_, T> {
        self.par_simd_chunks(simd_lanes::<T>())
    }

    fn par_iter_slice(&self) -> SliceIter<'_, T> {
        self.as_parallel_slice().into_par_iter()
    }

    /// Low-overhead static split: `op` runs once per worker-sized chunk, without
    /// allocating jobs. Best for short loops where scheduling cost dominates.
    fn par_batch<F>(&self, op: F)
    where
        F: Fn(&[T]) + Sync,
    {
        let slice = self.as_parallel_slice();
        simulta_core::batch(slice.len(), |range| op(&slice[range]));
    }

    /// Maps each batch chunk and reduces in chunk order (`chunks` = 0 for one per worker).
    /// With a fixed `chunks` the result is reproducible for floating-point reductions.
    fn par_batch_map_reduce<R, M, Red>(&self, chunks: usize, map: M, reduce: Red) -> Option<R>
    where
        R: Send,
        M: Fn(&[T]) -> R + Sync,
        Red: Fn(R, R) -> R,
    {
        let slice = self.as_parallel_slice();
        simulta_core::batch_reduce(slice.len(), chunks, |range| map(&slice[range]), reduce)
    }
}

impl<T: Sync> ParallelSlice<T> for [T] {
    fn as_parallel_slice(&self) -> &[T] {
        self
    }
}

/// Parallel iterator over shared chunks.
#[derive(Debug)]
#[must_use = "parallel iterators are lazy"]
pub struct Chunks<'a, T> {
    slice: &'a [T],
    size: usize,
}

impl<'a, T: Sync> ParallelIterator for Chunks<'a, T> {
    type Item = &'a [T];

    fn with_producer<CB: ProducerCallback<&'a [T]>>(self, callback: CB) -> CB::Output {
        callback.callback(ChunksProducer { slice: self.slice, size: self.size })
    }
}

impl<T: Sync> IndexedParallelIterator for Chunks<'_, T> {
    fn len(&self) -> usize {
        self.slice.len().div_ceil(self.size)
    }
}

struct ChunksProducer<'a, T> {
    slice: &'a [T],
    size: usize,
}

impl<'a, T: Sync> Producer for ChunksProducer<'a, T> {
    type Item = &'a [T];
    type IntoIter = slice::Chunks<'a, T>;

    fn len(&self) -> usize {
        self.slice.len().div_ceil(self.size)
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        let at = index.saturating_mul(self.size).min(self.slice.len());
        let (l, r) = self.slice.split_at(at);
        (ChunksProducer { slice: l, size: self.size }, ChunksProducer { slice: r, size: self.size })
    }
    fn into_iter(self) -> Self::IntoIter {
        self.slice.chunks(self.size)
    }
}

/// Parallel iterator over mutable chunks.
#[derive(Debug)]
#[must_use = "parallel iterators are lazy"]
pub struct ChunksMut<'a, T> {
    pub(crate) slice: &'a mut [T],
    pub(crate) size: usize,
}

impl<'a, T: Send> ParallelIterator for ChunksMut<'a, T> {
    type Item = &'a mut [T];

    fn with_producer<CB: ProducerCallback<&'a mut [T]>>(self, callback: CB) -> CB::Output {
        callback.callback(ChunksMutProducer { slice: self.slice, size: self.size })
    }
}

impl<T: Send> IndexedParallelIterator for ChunksMut<'_, T> {
    fn len(&self) -> usize {
        self.slice.len().div_ceil(self.size)
    }
}

struct ChunksMutProducer<'a, T> {
    slice: &'a mut [T],
    size: usize,
}

impl<'a, T: Send> Producer for ChunksMutProducer<'a, T> {
    type Item = &'a mut [T];
    type IntoIter = slice::ChunksMut<'a, T>;

    fn len(&self) -> usize {
        self.slice.len().div_ceil(self.size)
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        let at = index.saturating_mul(self.size).min(self.slice.len());
        let (l, r) = self.slice.split_at_mut(at);
        (ChunksMutProducer { slice: l, size: self.size }, ChunksMutProducer { slice: r, size: self.size })
    }
    fn into_iter(self) -> Self::IntoIter {
        self.slice.chunks_mut(self.size)
    }
}

/// Chunk size near `len / (4 * workers)`, rounded up to a multiple of `lanes`.
///
/// # Panics
/// If `lanes` is zero.
/// Width in bytes of the widest vector registers this CPU supports, detected at runtime once:
/// 64 with AVX-512F, 32 with AVX, 16 with SSE2 or NEON, 16 elsewhere.
pub fn simd_width_bytes() -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static WIDTH: AtomicUsize = AtomicUsize::new(0);
    let cached = WIDTH.load(Ordering::Relaxed);
    if cached != 0 {
        return cached;
    }
    let width = detect_simd_width();
    WIDTH.store(width, Ordering::Relaxed);
    width
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn detect_simd_width() -> usize {
    if std::arch::is_x86_feature_detected!("avx512f") {
        64
    } else if std::arch::is_x86_feature_detected!("avx") {
        32
    } else {
        16
    }
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn detect_simd_width() -> usize {
    // NEON on aarch64 and the 128-bit SIMD extensions of other targets.
    16
}

/// Elements of `T` per vector register on this CPU (at least 1). For example 8 `f32` with
/// AVX, 16 with AVX-512, 4 with NEON.
pub fn simd_lanes<T>() -> usize {
    match std::mem::size_of::<T>() {
        0 => 1,
        size => (simd_width_bytes() / size).max(1),
    }
}

pub(crate) fn simd_chunk_size(len: usize, lanes: usize) -> usize {
    assert!(lanes != 0, "lanes must not be zero");
    let target = len.div_ceil(simulta_core::current_num_threads().max(1) * 4).max(1);
    target.div_ceil(lanes).saturating_mul(lanes).max(lanes)
}
