// File: simulta/crates/simulta-core/src/batch.rs
//! Zero-allocation batch execution (Polyester `@batch` style).
//!
//! The caller splits `0..len` into chunks, publishes one stack-allocated descriptor into
//! the mailboxes of idle workers and starts claiming chunks itself. Workers that pick up the
//! descriptor claim chunks from the same atomic cursor, so busy workers simply never join
//! and the caller finishes their share. No job objects, boxes or queue operations are
//! involved, which makes this the lowest-latency path for short loops.

use std::mem;
use std::ops::Range;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::sync::atomic::{AtomicPtr, AtomicUsize as RefCount, Ordering as SyncOrdering};
use std::sync::{Mutex, PoisonError};

use crossbeam_utils::Backoff;

use crate::registry::{self, Registry, WorkerThread};
use crate::unwind::{self, Payload};

type ChunkFn = dyn Fn(usize, Range<usize>) + Sync;

pub(crate) struct BatchShared {
    func: *const ChunkFn,
    len: usize,
    chunk: usize,
    chunks: usize,
    next: AtomicUsize,
    refs: RefCount,
    affinity: *const Affinity,
    pub(crate) tag: u64,
    panicked: AtomicBool,
    panic: Mutex<Option<Payload>>,
}

pub(crate) type Mailbox = AtomicPtr<BatchShared>;

pub(crate) fn empty_mailbox() -> Mailbox {
    AtomicPtr::new(ptr::null_mut())
}

// Mailbox protocol. The poster counts a reference before publishing a descriptor; whoever
// removes it from the mailbox (a worker taking it, or the poster retracting it) owns that
// reference and releases it. The poster frees the descriptor only after the count is zero.
// Model-checked with loom in `loom_tests` below.

/// Publishes `item` into an empty mailbox. Returns false (and drops the reference) if the
/// mailbox was occupied.
pub(crate) fn post<T>(mailbox: &AtomicPtr<T>, refs: &RefCount, item: *mut T) -> bool {
    refs.fetch_add(1, SyncOrdering::Relaxed);
    if mailbox.compare_exchange(ptr::null_mut(), item, SyncOrdering::SeqCst, SyncOrdering::Relaxed).is_ok() {
        true
    } else {
        refs.fetch_sub(1, SyncOrdering::Relaxed);
        false
    }
}

/// Removes `item` from the mailbox if it is still there, releasing its reference.
pub(crate) fn retract<T>(mailbox: &AtomicPtr<T>, refs: &RefCount, item: *mut T) {
    if mailbox.load(SyncOrdering::Relaxed) == item
        && mailbox.compare_exchange(item, ptr::null_mut(), SyncOrdering::SeqCst, SyncOrdering::Relaxed).is_ok()
    {
        refs.fetch_sub(1, SyncOrdering::Relaxed);
    }
}

/// Takes whatever is in the mailbox; a non-null result carries one reference.
pub(crate) fn take<T>(mailbox: &AtomicPtr<T>) -> *mut T {
    if mailbox.load(SyncOrdering::Relaxed).is_null() {
        return ptr::null_mut();
    }
    mailbox.swap(ptr::null_mut(), SyncOrdering::SeqCst)
}

/// Releases a reference obtained from [`take`]. The item must not be touched afterwards.
pub(crate) fn release_ref(refs: &RefCount) {
    refs.fetch_sub(1, SyncOrdering::Release);
}

/// True once every reference was released; pairs with the release in [`release_ref`].
pub(crate) fn all_released(refs: &RefCount) -> bool {
    refs.load(SyncOrdering::Acquire) == 0
}

const UNOWNED: usize = usize::MAX;
/// Participant id of a thread outside the pool.
const EXTERNAL: usize = usize::MAX - 1;

/// Remembers which worker ran each chunk of a batch so the next batch over the same data
/// hands every worker the chunks it touched last time (oneTBB `affinity_partitioner`).
/// Repeated passes over the same arrays then hit warm caches instead of migrating data.
///
/// Workers first claim their own previous chunks, then help with any unclaimed ones, so
/// load stays balanced when the mapping cannot be replayed exactly.
pub struct Affinity {
    owner: Box<[AtomicUsize]>,
    claimed: Box<[AtomicBool]>,
    hits: AtomicUsize,
    used: AtomicUsize,
}

impl std::fmt::Debug for Affinity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Affinity")
            .field("chunks", &self.owner.len())
            .field("last_hit_ratio", &self.last_hit_ratio())
            .finish()
    }
}

impl Affinity {
    /// Partitioner for batches split into `chunks` chunks (at least 1). A few chunks per
    /// worker (e.g. 4x the thread count) keeps balance while preserving locality.
    pub fn new(chunks: usize) -> Self {
        let chunks = chunks.max(1);
        Affinity {
            owner: (0..chunks).map(|_| AtomicUsize::new(UNOWNED)).collect(),
            claimed: (0..chunks).map(|_| AtomicBool::new(false)).collect(),
            hits: AtomicUsize::new(0),
            used: AtomicUsize::new(0),
        }
    }

    pub fn chunks(&self) -> usize {
        self.owner.len()
    }

    /// Fraction of chunks in the last batch that ran on the same participant as before.
    pub fn last_hit_ratio(&self) -> f64 {
        let used = self.used.load(Ordering::Relaxed);
        if used == 0 { 0.0 } else { self.hits.load(Ordering::Relaxed) as f64 / used as f64 }
    }

    fn reset(&mut self, chunks: usize) {
        for flag in self.claimed.iter_mut().take(chunks) {
            *flag.get_mut() = false;
        }
        *self.hits.get_mut() = 0;
        *self.used.get_mut() = chunks;
    }
}

impl BatchShared {
    fn run_chunk(&self, func: &ChunkFn, index: usize) {
        let start = index * self.chunk;
        let end = (start + self.chunk).min(self.len);
        if let Err(payload) = unwind::halt_unwinding(|| func(index, start..end)) {
            self.panicked.store(true, Ordering::Relaxed);
            let mut slot = self.panic.lock().unwrap_or_else(PoisonError::into_inner);
            if slot.is_none() {
                *slot = Some(payload);
            }
        }
    }

    fn run_chunks(&self, me: usize) {
        // SAFETY: `func` points into the caller's frame, which outlives every participant
        // because the caller waits for `refs` to reach zero before returning.
        let func = unsafe { &*self.func };
        if !self.affinity.is_null() {
            // SAFETY: the affinity is exclusively borrowed by the caller for the whole batch.
            let affinity = unsafe { &*self.affinity };
            self.run_affine(func, affinity, me);
            return;
        }
        while !self.panicked.load(Ordering::Relaxed) {
            let index = self.next.fetch_add(1, Ordering::Relaxed);
            if index >= self.chunks {
                break;
            }
            self.run_chunk(func, index);
        }
    }

    fn run_affine(&self, func: &ChunkFn, affinity: &Affinity, me: usize) {
        for index in 0..self.chunks {
            if self.panicked.load(Ordering::Relaxed) {
                return;
            }
            if affinity.owner[index].load(Ordering::Relaxed) == me
                && !affinity.claimed[index].swap(true, Ordering::AcqRel)
            {
                affinity.hits.fetch_add(1, Ordering::Relaxed);
                self.run_chunk(func, index);
            }
        }
        let start = me.wrapping_mul(0x9E37_79B9) % self.chunks;
        for k in 0..self.chunks {
            if self.panicked.load(Ordering::Relaxed) {
                return;
            }
            let index = (start + k) % self.chunks;
            if !affinity.claimed[index].swap(true, Ordering::AcqRel) {
                affinity.owner[index].store(me, Ordering::Relaxed);
                self.run_chunk(func, index);
            }
        }
    }
}

/// Worker side: runs chunks of a posted batch and releases the reference.
///
/// # Safety
/// `shared` must come from a mailbox swap, which transfers one reference to the caller.
pub(crate) unsafe fn participate(shared: *const BatchShared, me: usize) {
    // SAFETY: the poster keeps the descriptor alive while `refs` is non-zero.
    let shared = unsafe { &*shared };
    shared.run_chunks(me);
    release_ref(&shared.refs);
}

/// Drops one reference without participating (e.g. the batch's arena is full).
///
/// # Safety
/// Same contract as [`participate`].
pub(crate) unsafe fn release(shared: *const BatchShared) {
    // SAFETY: the poster keeps the descriptor alive while `refs` is non-zero.
    release_ref(unsafe { &(*shared).refs });
}

fn worker_order(registry: &Registry, start_node: usize) -> impl Iterator<Item = usize> + '_ {
    std::iter::once(start_node)
        .chain(registry.steal_order[start_node].iter().copied())
        .flat_map(move |node| registry.nodes[node].workers.iter().copied())
        .filter(move |&index| !registry.is_reserve(index))
}

fn run<F>(
    registry: &Registry,
    worker: Option<&WorkerThread>,
    len: usize,
    chunks: usize,
    affinity: Option<&mut Affinity>,
    func: &F,
) where
    F: Fn(usize, Range<usize>) + Sync,
{
    let chunks = if chunks == 0 { registry.num_threads() } else { chunks }.clamp(1, len);
    let chunk = len.div_ceil(chunks);
    let chunks = len.div_ceil(chunk);
    let affinity: *const Affinity = match affinity {
        Some(a) => {
            a.reset(chunks);
            a
        }
        None => ptr::null(),
    };
    if chunks == 1 && affinity.is_null() {
        func(0, 0..len);
        return;
    }

    let local: &(dyn Fn(usize, Range<usize>) + Sync + '_) = func;
    // SAFETY: lifetime erasure only; the reference never escapes this call (see `refs`).
    let erased: &'static ChunkFn =
        unsafe { mem::transmute::<&(dyn Fn(usize, Range<usize>) + Sync + '_), &'static ChunkFn>(local) };
    let shared = BatchShared {
        func: erased,
        len,
        chunk,
        chunks,
        next: AtomicUsize::new(0),
        refs: RefCount::new(0),
        affinity,
        tag: worker.map_or(0, WorkerThread::isolation),
        panicked: AtomicBool::new(false),
        panic: Mutex::new(None),
    };
    let ptr = (&shared as *const BatchShared).cast_mut();
    let me = worker.map(|w| w.index);

    let mut posted = 0;
    for index in worker_order(registry, worker.map_or(0, |w| w.node)) {
        if posted + 1 >= chunks {
            break;
        }
        if Some(index) == me {
            continue;
        }
        if post(&registry.threads[index].mailbox, &shared.refs, ptr) {
            posted += 1;
            registry.sleep.wake_specific(index);
        }
    }

    shared.run_chunks(me.unwrap_or(EXTERNAL));

    for info in &registry.threads {
        retract(&info.mailbox, &shared.refs, ptr);
    }
    let backoff = Backoff::new();
    while !all_released(&shared.refs) {
        backoff.snooze();
    }

    let payload = shared.panic.lock().unwrap_or_else(PoisonError::into_inner).take();
    if let Some(payload) = payload {
        unwind::resume_unwinding(payload);
    }
}

/// Runs `func(chunk_index, range)` over `0..len` split into `chunks` equal chunks
/// (`0` = one per worker). Allocation-free; the calling thread participates.
pub fn batch_chunks<F>(len: usize, chunks: usize, func: F)
where
    F: Fn(usize, Range<usize>) + Sync,
{
    if len == 0 {
        return;
    }
    let current = WorkerThread::current();
    if current.is_null() {
        run(registry::global(), None, len, chunks, None, &func);
    } else {
        // SAFETY: non-null pointer refers to the live WorkerThread of this OS thread.
        let worker = unsafe { &*current };
        run(&worker.registry, Some(worker), len, chunks, None, &func);
    }
}

/// Like [`batch_chunks`] with `affinity.chunks()` chunks, replaying the chunk-to-worker
/// mapping of the previous batch that used the same `affinity`.
pub fn batch_affine<F>(affinity: &mut Affinity, len: usize, func: F)
where
    F: Fn(usize, Range<usize>) + Sync,
{
    if len == 0 {
        return;
    }
    let chunks = affinity.chunks();
    let current = WorkerThread::current();
    if current.is_null() {
        run(registry::global(), None, len, chunks, Some(affinity), &func);
    } else {
        // SAFETY: non-null pointer refers to the live WorkerThread of this OS thread.
        let worker = unsafe { &*current };
        run(&worker.registry, Some(worker), len, chunks, Some(affinity), &func);
    }
}

/// Runs `func(range)` over `0..len` split into one chunk per worker. Allocation-free.
pub fn batch<F>(len: usize, func: F)
where
    F: Fn(Range<usize>) + Sync,
{
    batch_chunks(len, 0, |_, range| func(range));
}

/// Maps each chunk to a value and reduces the values in chunk order.
///
/// For a fixed `chunks` value the reduction tree is fixed, so floating-point results are
/// reproducible. Allocates one slot vector of `chunks` entries.
pub fn batch_reduce<T, M, R>(len: usize, chunks: usize, map: M, reduce: R) -> Option<T>
where
    T: Send,
    M: Fn(Range<usize>) -> T + Sync,
    R: Fn(T, T) -> T,
{
    if len == 0 {
        return None;
    }
    let chunks = if chunks == 0 { crate::current_num_threads() } else { chunks }.clamp(1, len);
    let chunks = len.div_ceil(len.div_ceil(chunks));
    let slots: Vec<Mutex<Option<T>>> = (0..chunks).map(|_| Mutex::new(None)).collect();
    batch_chunks(len, chunks, |index, range| {
        let value = map(range);
        *slots[index].lock().unwrap_or_else(PoisonError::into_inner) = Some(value);
    });
    slots.into_iter().filter_map(|slot| slot.into_inner().unwrap_or_else(PoisonError::into_inner)).reduce(reduce)
}

/// Exhaustive interleaving checks of the mailbox protocol. The descriptor is modelled as a
/// loom `UnsafeCell`: the poster "frees" it by writing once all references are released, and
/// loom reports a data race if a worker could still be reading it.
/// Run with `RUSTFLAGS="--cfg loom" cargo test -p simulta-core --release --lib loom`.
#[cfg(all(test, loom))]
mod loom_tests {
    use loom::cell::UnsafeCell;
    use loom::sync::Arc;
    use loom::sync::atomic::{AtomicPtr, AtomicUsize};

    use super::{all_released, post, release_ref, retract, take};

    struct Shared {
        mailboxes: [AtomicPtr<UnsafeCell<u64>>; 2],
        refs: AtomicUsize,
    }

    fn worker(shared: &Shared, slot: usize) {
        let item = take(&shared.mailboxes[slot]);
        if !item.is_null() {
            // SAFETY: a taken item carries a reference, so the poster keeps it alive.
            unsafe { (*item).with(|value| assert_eq!(*value, 7)) };
            release_ref(&shared.refs);
        }
    }

    #[test]
    fn descriptor_outlives_every_participant() {
        loom::model(|| {
            let shared = Arc::new(Shared {
                mailboxes: [AtomicPtr::new(std::ptr::null_mut()), AtomicPtr::new(std::ptr::null_mut())],
                refs: AtomicUsize::new(0),
            });
            let descriptor = Box::into_raw(Box::new(UnsafeCell::new(7u64)));

            let posted: Vec<usize> =
                (0..2).filter(|&slot| post(&shared.mailboxes[slot], &shared.refs, descriptor)).collect();
            let workers: Vec<_> = posted
                .iter()
                .map(|&slot| {
                    let shared = Arc::clone(&shared);
                    loom::thread::spawn(move || worker(&shared, slot))
                })
                .collect();

            for mailbox in &shared.mailboxes {
                retract(mailbox, &shared.refs, descriptor);
            }
            while !all_released(&shared.refs) {
                loom::thread::yield_now();
            }
            // "Free": a write that races with any read not ordered before it.
            // SAFETY: all references were released.
            unsafe { (*descriptor).with_mut(|value| *value = 0) };
            for w in workers {
                w.join().unwrap();
            }
            // SAFETY: allocated above and no longer referenced.
            drop(unsafe { Box::from_raw(descriptor) });
        });
    }

    #[test]
    fn occupied_mailbox_rejects_second_post() {
        loom::model(|| {
            let mailbox = AtomicPtr::new(std::ptr::null_mut());
            let refs = AtomicUsize::new(0);
            let a = Box::into_raw(Box::new(UnsafeCell::new(1u64)));
            let b = Box::into_raw(Box::new(UnsafeCell::new(2u64)));
            assert!(post(&mailbox, &refs, a));
            assert!(!post(&mailbox, &refs, b));
            retract(&mailbox, &refs, a);
            assert!(all_released(&refs));
            // SAFETY: both allocations are unreferenced.
            unsafe {
                drop(Box::from_raw(a));
                drop(Box::from_raw(b));
            }
        });
    }
}
