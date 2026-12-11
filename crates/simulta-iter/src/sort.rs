// File: simulta/crates/simulta-iter/src/sort.rs
use std::cmp::{self, Ordering};
use std::mem::{self, MaybeUninit};
use std::ptr;

use crate::iter::{IntoParallelIterator, ParallelIterator};
use crate::sources::{ChunksMut, SliceIterMut};

struct SendPtr<T>(*mut T);

// SAFETY: only used to hand out disjoint chunks of a slice of `T: Send`.
unsafe impl<T: Send> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    #[inline]
    fn get(&self) -> *mut T {
        self.0
    }
}

/// Parallel operations on mutable slices.
pub trait ParallelSliceMut<T: Send> {
    fn as_parallel_slice_mut(&mut self) -> &mut [T];

    /// # Panics
    /// If `chunk_size` is zero.
    fn par_chunks_mut(&mut self, chunk_size: usize) -> ChunksMut<'_, T> {
        assert!(chunk_size != 0, "chunk_size must not be zero");
        ChunksMut { slice: self.as_parallel_slice_mut(), size: chunk_size }
    }

    /// Mutable counterpart of
    /// [`ParallelSlice::par_simd_chunks`](crate::ParallelSlice::par_simd_chunks).
    ///
    /// # Panics
    /// If `lanes` is zero.
    fn par_simd_chunks_mut(&mut self, lanes: usize) -> ChunksMut<'_, T> {
        let size = crate::sources::simd_chunk_size(self.as_parallel_slice_mut().len(), lanes);
        self.par_chunks_mut(size)
    }

    /// [`par_simd_chunks_mut`](Self::par_simd_chunks_mut) with the lane count of this CPU's
    /// widest vector registers for `T` (see [`crate::simd_lanes`]).
    fn par_simd_chunks_mut_auto(&mut self) -> ChunksMut<'_, T> {
        self.par_simd_chunks_mut(crate::simd_lanes::<T>())
    }

    fn par_iter_slice_mut(&mut self) -> SliceIterMut<'_, T> {
        self.as_parallel_slice_mut().into_par_iter()
    }

    /// Low-overhead static split over disjoint mutable chunks; `op` also receives the
    /// chunk's starting offset.
    fn par_batch_mut<F>(&mut self, op: F)
    where
        F: Fn(&mut [T], usize) + Sync,
    {
        let slice = self.as_parallel_slice_mut();
        let len = slice.len();
        let base = SendPtr(slice.as_mut_ptr());
        simulta_core::batch(len, |range| {
            // SAFETY: batch ranges are disjoint and within `0..len`, so each chunk is a unique
            // borrow of part of `slice`, which outlives the call.
            let chunk = unsafe { std::slice::from_raw_parts_mut(base.get().add(range.start), range.len()) };
            op(chunk, range.start);
        });
    }

    /// Like [`par_batch_mut`](Self::par_batch_mut), replaying the chunk-to-worker mapping
    /// recorded in `affinity` so repeated passes over the same slice reuse warm caches.
    fn par_batch_affine_mut<F>(&mut self, affinity: &mut simulta_core::Affinity, op: F)
    where
        F: Fn(&mut [T], usize) + Sync,
    {
        let slice = self.as_parallel_slice_mut();
        let len = slice.len();
        let base = SendPtr(slice.as_mut_ptr());
        simulta_core::batch_affine(affinity, len, |_, range| {
            // SAFETY: batch ranges are disjoint and within `0..len`.
            let chunk = unsafe { std::slice::from_raw_parts_mut(base.get().add(range.start), range.len()) };
            op(chunk, range.start);
        });
    }

    fn par_sort_unstable(&mut self)
    where
        T: Ord,
    {
        par_quicksort(self.as_parallel_slice_mut(), |a, b| a < b);
    }

    fn par_sort_unstable_by<F>(&mut self, compare: F)
    where
        F: Fn(&T, &T) -> Ordering + Sync,
    {
        par_quicksort(self.as_parallel_slice_mut(), |a, b| compare(a, b).is_lt());
    }

    fn par_sort_unstable_by_key<K, F>(&mut self, key: F)
    where
        K: Ord,
        F: Fn(&T) -> K + Sync,
    {
        par_quicksort(self.as_parallel_slice_mut(), |a, b| key(a) < key(b));
    }

    /// Stable parallel sort: equal elements keep their relative order. Allocates a scratch
    /// buffer of `len` elements.
    fn par_sort(&mut self)
    where
        T: Ord,
    {
        crate::stable::par_mergesort(self.as_parallel_slice_mut(), &|a: &T, b: &T| a.lt(b));
    }

    /// Stable parallel sort by comparator.
    fn par_sort_by<F>(&mut self, compare: F)
    where
        F: Fn(&T, &T) -> Ordering + Sync,
    {
        crate::stable::par_mergesort(self.as_parallel_slice_mut(), &|a: &T, b: &T| compare(a, b) == Ordering::Less);
    }

    /// Stable parallel sort by key. `key` runs on every comparison; prefer
    /// [`par_sort_by_cached_key`](Self::par_sort_by_cached_key) for expensive keys.
    fn par_sort_by_key<K, F>(&mut self, key: F)
    where
        K: Ord,
        F: Fn(&T) -> K + Sync,
    {
        crate::stable::par_mergesort(self.as_parallel_slice_mut(), &|a: &T, b: &T| key(a).lt(&key(b)));
    }

    /// Stable parallel sort by key, computing each key once in parallel.
    fn par_sort_by_cached_key<K, F>(&mut self, key: F)
    where
        K: Ord + Send,
        F: Fn(&T) -> K + Sync,
    {
        crate::stable::par_sort_by_cached_key(self.as_parallel_slice_mut(), key);
    }

    /// Applies `op` to every element in parallel.
    fn par_for_each_mut<F>(&mut self, op: F)
    where
        F: Fn(&mut T) + Sync + Send,
    {
        self.as_parallel_slice_mut().into_par_iter().for_each(op);
    }
}

impl<T: Send> ParallelSliceMut<T> for [T] {
    fn as_parallel_slice_mut(&mut self) -> &mut [T] {
        self
    }
}

// ---------------------------------------------------------------------------
// Pattern-defeating quicksort (PDQ sort), adapted from core::slice::sort
// via rayon, with simulta_core::join for parallelism.
// ---------------------------------------------------------------------------

/// Writes a value held outside the slice back into the slot left empty for it, on every exit
/// path including a panic in the comparator.
struct InsertionHole<T> {
    src: *const T,
    dest: *mut T,
}

impl<T> Drop for InsertionHole<T> {
    fn drop(&mut self) {
        // SAFETY: `src` points to a value read out of the slice (kept alive and undropped in a
        // `ManuallyDrop` by the creator of the guard) and `dest` to the slot it left, a different
        // location of the same slice. Copying it back makes the slice a permutation of its
        // original elements again, so each element is owned exactly once.
        unsafe {
            ptr::copy_nonoverlapping(self.src, self.dest, 1);
        }
    }
}

/// Shifts the last element of `v` left until `v` is sorted, given `v[..len - 1]` is sorted.
///
/// # Safety
/// `v.len() >= 2`.
unsafe fn insert_tail<T, F>(v: &mut [T], is_less: &F)
where
    F: Fn(&T, &T) -> bool,
{
    debug_assert!(v.len() >= 2);
    let arr_ptr = v.as_mut_ptr();
    let i = v.len() - 1;
    // SAFETY: `v.len() >= 2` (caller contract), so `i >= 1` and every offset used, `0..=i`, is
    // in bounds. The last element is moved out into `tmp` and `hole` always points at the one
    // empty slot; its drop writes `tmp` back there on every exit, including a panic in `is_less`.
    unsafe {
        let i_ptr = arr_ptr.add(i);
        if is_less(&*i_ptr, &*i_ptr.sub(1)) {
            let tmp = mem::ManuallyDrop::new(ptr::read(i_ptr));
            let mut hole = InsertionHole { src: &*tmp, dest: i_ptr.sub(1) };
            ptr::copy_nonoverlapping(hole.dest, i_ptr, 1);
            for j in (0..(i - 1)).rev() {
                let j_ptr = arr_ptr.add(j);
                if !is_less(&*tmp, &*j_ptr) {
                    break;
                }
                ptr::copy_nonoverlapping(j_ptr, hole.dest, 1);
                hole.dest = j_ptr;
            }
        }
    }
}

/// Shifts the first element of `v` right until `v` is sorted, given `v[1..]` is sorted.
///
/// # Safety
/// `v.len() >= 2`.
unsafe fn insert_head<T, F>(v: &mut [T], is_less: &F)
where
    F: Fn(&T, &T) -> bool,
{
    debug_assert!(v.len() >= 2);
    // SAFETY: `v.len() >= 2` (caller contract), so indices 0 and 1 are in bounds, and the loop
    // only touches `i` and `i - 1` for `i < v.len()`. The first element is moved out into `tmp`
    // and `hole` always points at the one empty slot; its drop writes `tmp` back there on every
    // exit, including a panic in `is_less`.
    unsafe {
        if is_less(v.get_unchecked(1), v.get_unchecked(0)) {
            let arr_ptr = v.as_mut_ptr();
            let tmp = mem::ManuallyDrop::new(ptr::read(arr_ptr));
            let mut hole = InsertionHole { src: &*tmp, dest: arr_ptr.add(1) };
            ptr::copy_nonoverlapping(arr_ptr.add(1), arr_ptr.add(0), 1);
            for i in 2..v.len() {
                if !is_less(v.get_unchecked(i), &*tmp) {
                    break;
                }
                ptr::copy_nonoverlapping(arr_ptr.add(i), arr_ptr.add(i - 1), 1);
                hole.dest = arr_ptr.add(i);
            }
        }
    }
}

#[inline(never)]
fn insertion_sort_shift_left<T, F>(v: &mut [T], offset: usize, is_less: &F)
where
    F: Fn(&T, &T) -> bool,
{
    let len = v.len();
    assert!(offset != 0 && offset <= len);
    for i in offset..len {
        // SAFETY: `offset >= 1`, so `i >= 1` and `v[..=i]` has at least 2 elements.
        unsafe {
            insert_tail(&mut v[..=i], is_less);
        }
    }
}

#[inline(never)]
fn insertion_sort_shift_right<T, F>(v: &mut [T], offset: usize, is_less: &F)
where
    F: Fn(&T, &T) -> bool,
{
    let len = v.len();
    // `offset < len` (not `<=`): with `offset == len` the first iteration would hand
    // `insert_head` the 1-element slice `v[len - 1..]`.
    assert!(offset != 0 && offset < len);
    for i in (0..offset).rev() {
        // SAFETY: `i < offset < len`, so `v[i..len]` has at least 2 elements.
        unsafe {
            insert_head(&mut v[i..len], is_less);
        }
    }
}

#[cold]
fn partial_insertion_sort<T, F>(v: &mut [T], is_less: &F) -> bool
where
    F: Fn(&T, &T) -> bool,
{
    const MAX_STEPS: usize = 5;
    const SHORTEST_SHIFTING: usize = 50;

    let len = v.len();
    let mut i = 1;

    for _ in 0..MAX_STEPS {
        // SAFETY: `i` starts at 1 and only grows, and `i < len` is checked before each read,
        // so `i` and `i - 1` are in bounds.
        unsafe {
            while i < len && !is_less(v.get_unchecked(i), v.get_unchecked(i - 1)) {
                i += 1;
            }
        }
        if i == len {
            return true;
        }
        if len < SHORTEST_SHIFTING {
            return false;
        }
        v.swap(i - 1, i);
        if i >= 2 {
            insertion_sort_shift_left(&mut v[..i], i - 1, is_less);
            insertion_sort_shift_right(&mut v[..i], 1, is_less);
        }
    }
    false
}

#[cold]
fn heapsort<T, F>(v: &mut [T], is_less: F)
where
    F: Fn(&T, &T) -> bool,
{
    let sift_down = |v: &mut [T], mut node| {
        loop {
            let mut child = 2 * node + 1;
            if child >= v.len() {
                break;
            }
            if child + 1 < v.len() {
                child += is_less(&v[child], &v[child + 1]) as usize;
            }
            if !is_less(&v[node], &v[child]) {
                break;
            }
            v.swap(node, child);
            node = child;
        }
    };
    for i in (0..v.len() / 2).rev() {
        sift_down(v, i);
    }
    for i in (1..v.len()).rev() {
        v.swap(0, i);
        sift_down(&mut v[..i], 0);
    }
}

fn partition_in_blocks<T, F>(v: &mut [T], pivot: &T, is_less: &F) -> usize
where
    F: Fn(&T, &T) -> bool,
{
    const BLOCK: usize = 128;

    let mut l = v.as_mut_ptr();
    let mut block_l = BLOCK;
    let mut start_l = ptr::null_mut();
    let mut end_l = ptr::null_mut();
    let mut offsets_l = [MaybeUninit::<u8>::uninit(); BLOCK];

    // SAFETY: one past the end of `v`, in the same allocation.
    let mut r = unsafe { l.add(v.len()) };
    let mut block_r = BLOCK;
    let mut start_r = ptr::null_mut();
    let mut end_r = ptr::null_mut();
    let mut offsets_r = [MaybeUninit::<u8>::uninit(); BLOCK];

    fn width<T>(l: *mut T, r: *mut T) -> usize {
        assert!(size_of::<T>() > 0);
        (r as usize - l as usize) / size_of::<T>()
    }

    loop {
        let is_done = width(l, r) <= 2 * BLOCK;

        if is_done {
            let mut rem = width(l, r);
            if start_l < end_l || start_r < end_r {
                rem -= BLOCK;
            }
            if start_l < end_l {
                block_r = rem;
            } else if start_r < end_r {
                block_l = rem;
            } else {
                block_l = rem / 2;
                block_r = rem - block_l;
            }
            debug_assert!(block_l <= BLOCK && block_r <= BLOCK);
            debug_assert!(width(l, r) == block_l + block_r);
        }

        if start_l == end_l {
            start_l = offsets_l.as_mut_ptr() as *mut u8;
            end_l = start_l;
            let mut elem = l;
            for i in 0..block_l {
                // SAFETY: `block_l <= width(l, r)`, so `elem` stays inside the unprocessed
                // window `l..r` of `v`. `end_l` advances at most once per iteration and
                // `block_l <= BLOCK`, so it stays inside `offsets_l`.
                unsafe {
                    *end_l = i as u8;
                    end_l = end_l.add(!is_less(&*elem, pivot) as usize);
                    elem = elem.add(1);
                }
            }
        }

        if start_r == end_r {
            start_r = offsets_r.as_mut_ptr() as *mut u8;
            end_r = start_r;
            let mut elem = r;
            for i in 0..block_r {
                // SAFETY: `block_r <= width(l, r)`, so `elem`, decremented before use, stays
                // inside `l..r`. `end_r` advances at most once per iteration and
                // `block_r <= BLOCK`, so it stays inside `offsets_r`.
                unsafe {
                    elem = elem.sub(1);
                    *end_r = i as u8;
                    end_r = end_r.add(is_less(&*elem, pivot) as usize);
                }
            }
        }

        let count = cmp::min(width(start_l, end_l), width(start_r, end_r));

        if count > 0 {
            macro_rules! left {
                () => {
                    l.add(usize::from(*start_l))
                };
            }
            macro_rules! right {
                () => {
                    r.sub(usize::from(*start_r) + 1)
                };
            }

            // SAFETY: `count` is at most the number of offsets recorded on either side, so every
            // `start_l`/`start_r` dereferenced is below `end_l`/`end_r`. Each recorded offset
            // names an element of the left block (`l..l + block_l`) or the right block
            // (`r - block_r..r`), and the blocks do not overlap. The cyclic swap moves each
            // element exactly once: `tmp` holds the first left element until it is written to
            // the last right slot and is then forgotten, so nothing is dropped twice. `is_less`
            // is not called here, so the cycle cannot be interrupted by a panic.
            unsafe {
                let tmp = ptr::read(left!());
                ptr::copy_nonoverlapping(right!(), left!(), 1);

                for _ in 1..count {
                    start_l = start_l.add(1);
                    ptr::copy_nonoverlapping(left!(), right!(), 1);
                    start_r = start_r.add(1);
                    ptr::copy_nonoverlapping(right!(), left!(), 1);
                }

                ptr::copy_nonoverlapping(&tmp, right!(), 1);
                mem::forget(tmp);
                start_l = start_l.add(1);
                start_r = start_r.add(1);
            }
        }

        if start_l == end_l {
            // SAFETY: the left block is fully processed and lies inside `l..r`.
            l = unsafe { l.add(block_l) };
        }

        if start_r == end_r {
            // SAFETY: the right block is fully processed and lies inside `l..r`.
            r = unsafe { r.sub(block_r) };
        }

        if is_done {
            break;
        }
    }

    if start_l < end_l {
        debug_assert_eq!(width(l, r), block_l);
        while start_l < end_l {
            // SAFETY: `end_l` is decremented before use and stays `>= start_l`, so it reads a
            // recorded offset `o < block_l`. The window `l..r` is the left block; offsets are
            // visited from the highest down while `r` shrinks by one per step, so `l + o` and
            // `r - 1` both stay inside `l..r` (`ptr::swap` allows them to be equal).
            unsafe {
                end_l = end_l.sub(1);
                ptr::swap(l.add(usize::from(*end_l)), r.sub(1));
                r = r.sub(1);
            }
        }
        width(v.as_mut_ptr(), r)
    } else if start_r < end_r {
        debug_assert_eq!(width(l, r), block_r);
        while start_r < end_r {
            // SAFETY: mirror of the loop above: `end_r` reads a recorded offset `o < block_r`,
            // offsets are visited from the highest down while `l` grows by one per step, so `l`
            // and `r - o - 1` both stay inside `l..r`.
            unsafe {
                end_r = end_r.sub(1);
                ptr::swap(l, r.sub(usize::from(*end_r) + 1));
                l = l.add(1);
            }
        }
        width(v.as_mut_ptr(), l)
    } else {
        width(v.as_mut_ptr(), l)
    }
}

fn partition<T, F>(v: &mut [T], pivot: usize, is_less: &F) -> (usize, bool)
where
    F: Fn(&T, &T) -> bool,
{
    let (mid, was_partitioned) = {
        v.swap(0, pivot);
        let (pivot, v) = v.split_at_mut(1);
        let pivot = &mut pivot[0];

        // SAFETY: `pivot` is a valid element. The copy is never dropped (`ManuallyDrop`), and
        // `_pivot_guard` writes it back into `pivot`'s slot when it goes out of scope, panic
        // included; until then the slot is not accessed.
        let tmp = mem::ManuallyDrop::new(unsafe { ptr::read(pivot) });
        let _pivot_guard = InsertionHole { src: &*tmp, dest: pivot };
        let pivot = &*tmp;

        let mut l = 0;
        let mut r = v.len();

        // SAFETY: `l < r <= v.len()` is checked before each read, so `l` and `r - 1` are in
        // bounds.
        unsafe {
            while l < r && is_less(v.get_unchecked(l), pivot) {
                l += 1;
            }
            while l < r && !is_less(v.get_unchecked(r - 1), pivot) {
                r -= 1;
            }
        }

        (l + partition_in_blocks(&mut v[l..r], pivot, is_less), l >= r)
    };

    v.swap(0, mid);
    (mid, was_partitioned)
}

fn partition_equal<T, F>(v: &mut [T], pivot: usize, is_less: &F) -> usize
where
    F: Fn(&T, &T) -> bool,
{
    v.swap(0, pivot);
    let (pivot, v) = v.split_at_mut(1);
    let pivot = &mut pivot[0];

    // SAFETY: as in `partition`: the copy is never dropped, and `_pivot_guard` writes it back
    // into `pivot`'s slot when it goes out of scope.
    let tmp = mem::ManuallyDrop::new(unsafe { ptr::read(pivot) });
    let _pivot_guard = InsertionHole { src: &*tmp, dest: pivot };
    let pivot = &*tmp;

    let len = v.len();
    if len == 0 {
        return 0;
    }

    let mut l = 0;
    let mut r = len;
    loop {
        // SAFETY: `l` is read only when `l < r <= len`. `r` is decremented only when `r > l`
        // held, so it never underflows, and it is read only when `l < r` after the decrement,
        // so `r < len`. The swap happens with `l < r`, both in bounds.
        unsafe {
            while l < r && !is_less(pivot, v.get_unchecked(l)) {
                l += 1;
            }
            loop {
                r -= 1;
                if l >= r || !is_less(pivot, v.get_unchecked(r)) {
                    break;
                }
            }
            if l >= r {
                break;
            }
            let ptr = v.as_mut_ptr();
            ptr::swap(ptr.add(l), ptr.add(r));
            l += 1;
        }
    }

    l + 1
}

#[cold]
fn break_patterns<T>(v: &mut [T]) {
    let len = v.len();
    if len >= 8 {
        let mut seed = len;
        let mut gen_usize = || {
            if usize::BITS <= 32 {
                let mut r = seed as u32;
                r ^= r << 13;
                r ^= r >> 17;
                r ^= r << 5;
                seed = r as usize;
                seed
            } else {
                let mut r = seed as u64;
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                seed = r as usize;
                seed
            }
        };

        let modulus = len.next_power_of_two();
        let pos = len / 4 * 2;

        for i in 0..3 {
            let mut other = gen_usize() & (modulus - 1);
            if other >= len {
                other -= len;
            }
            v.swap(pos - 1 + i, other);
        }
    }
}

fn choose_pivot<T, F>(v: &mut [T], is_less: &F) -> (usize, bool)
where
    F: Fn(&T, &T) -> bool,
{
    const SHORTEST_MEDIAN_OF_MEDIANS: usize = 50;
    const MAX_SWAPS: usize = 4 * 3;

    let len = v.len();

    #[allow(clippy::identity_op)]
    let mut a = len / 4 * 1;
    let mut b = len / 4 * 2;
    let mut c = len / 4 * 3;

    let mut swaps = 0;

    if len >= 8 {
        let mut sort2 = |a: &mut usize, b: &mut usize| {
            // SAFETY: `a` and `b` are `len / 4 * k` for `k` in 1..=3, or one of those +/- 1 when
            // `len >= 50`; with `len >= 8` all of them are in `0..len`.
            if unsafe { is_less(v.get_unchecked(*b), v.get_unchecked(*a)) } {
                std::mem::swap(a, b);
                swaps += 1;
            }
        };

        let mut sort3 = |a: &mut usize, b: &mut usize, c: &mut usize| {
            sort2(a, b);
            sort2(b, c);
            sort2(a, b);
        };

        if len >= SHORTEST_MEDIAN_OF_MEDIANS {
            let mut sort_adjacent = |a: &mut usize| {
                let tmp = *a;
                sort3(&mut (tmp - 1), a, &mut (tmp + 1));
            };

            sort_adjacent(&mut a);
            sort_adjacent(&mut b);
            sort_adjacent(&mut c);
        }

        sort3(&mut a, &mut b, &mut c);
    }

    if swaps < MAX_SWAPS {
        (b, swaps == 0)
    } else {
        v.reverse();
        (len - 1 - b, true)
    }
}

fn pdq_recurse<'a, T, F>(mut v: &'a mut [T], is_less: &F, mut pred: Option<&'a mut T>, mut limit: u32)
where
    T: Send,
    F: Fn(&T, &T) -> bool + Sync,
{
    const MAX_INSERTION: usize = 20;
    const MAX_SEQUENTIAL: usize = 2000;

    let mut was_balanced = true;
    let mut was_partitioned = true;

    loop {
        let len = v.len();

        if len <= MAX_INSERTION {
            if len >= 2 {
                insertion_sort_shift_left(v, 1, is_less);
            }
            return;
        }

        if limit == 0 {
            heapsort(v, is_less);
            return;
        }

        if !was_balanced {
            break_patterns(v);
            limit -= 1;
        }

        let (pivot, likely_sorted) = choose_pivot(v, is_less);

        if was_balanced && was_partitioned && likely_sorted && partial_insertion_sort(v, is_less) {
            return;
        }

        if let Some(&mut ref p) = pred
            && !is_less(p, &v[pivot])
        {
            let mid = partition_equal(v, pivot, is_less);
            v = &mut v[mid..];
            continue;
        }

        let (mid, was_p) = partition(v, pivot, is_less);
        was_balanced = cmp::min(mid, len - mid) >= len / 8;
        was_partitioned = was_p;

        let (left, right) = v.split_at_mut(mid);
        let (pivot, right) = right.split_at_mut(1);
        let pivot = &mut pivot[0];

        if Ord::max(left.len(), right.len()) <= MAX_SEQUENTIAL {
            if left.len() < right.len() {
                pdq_recurse(left, is_less, pred, limit);
                v = right;
                pred = Some(pivot);
            } else {
                pdq_recurse(right, is_less, Some(pivot), limit);
                v = left;
            }
        } else {
            simulta_core::join(
                || pdq_recurse(left, is_less, pred, limit),
                || pdq_recurse(right, is_less, Some(pivot), limit),
            );
            break;
        }
    }
}

fn par_quicksort<T, F>(v: &mut [T], is_less: F)
where
    T: Send,
    F: Fn(&T, &T) -> bool + Sync,
{
    if size_of::<T>() == 0 {
        return;
    }
    let limit = usize::BITS - v.len().leading_zeros();
    pdq_recurse(v, &is_less, None, limit);
}
