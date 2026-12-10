// File: simulta/crates/simulta-core/src/worker_local.rs
//! Per-worker state: one value per worker thread of a pool, created on first use.

use std::cell::UnsafeCell;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crossbeam_utils::CachePadded;

use crate::pool::ThreadPool;
use crate::registry::{Registry, WorkerThread};

/// Why [`WorkerLocal::try_with`] could not hand out a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerLocalError {
    /// The calling thread is not a worker of the pool the value belongs to.
    NotAWorker,
    /// The worker is already inside `with` for this value (a nested job on the same worker).
    Reentrant,
}

impl fmt::Display for WorkerLocalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WorkerLocalError::NotAWorker => f.write_str("not a worker of this pool"),
            WorkerLocalError::Reentrant => f.write_str("worker-local value already borrowed on this worker"),
        }
    }
}

impl std::error::Error for WorkerLocalError {}

struct Slot<T> {
    borrowed: AtomicBool,
    value: UnsafeCell<Option<T>>,
}

/// One `T` per worker of a pool, created lazily by `init` the first time a worker asks.
///
/// Typical uses: a sandbox instance per worker (WASM), reusable decode or hash buffers,
/// per-worker partial aggregates merged at the end with [`into_values`](Self::into_values).
/// Values are only touched by their own worker while the `WorkerLocal` is shared, so `T` need
/// not be `Sync`; it must be `Send` because the values are dropped (or collected) by whichever
/// thread drops the `WorkerLocal`.
pub struct WorkerLocal<T, F = fn() -> T> {
    registry: Arc<Registry>,
    slots: Box<[CachePadded<Slot<T>>]>,
    init: F,
}

// SAFETY: slot `i` is only accessed by worker `i` (checked in `try_with`), guarded by its
// `borrowed` flag against re-entrance; values move between threads only on drop or
// `into_values`, which require `T: Send`.
unsafe impl<T: Send, F: Sync> Sync for WorkerLocal<T, F> {}
// SAFETY: as above.
unsafe impl<T: Send, F: Send> Send for WorkerLocal<T, F> {}

impl<T, F> fmt::Debug for WorkerLocal<T, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkerLocal").field("workers", &self.slots.len()).finish_non_exhaustive()
    }
}

impl<T, F: Fn() -> T> WorkerLocal<T, F> {
    /// Per-worker values for `pool`, created by `init` on first use on each worker.
    pub fn new(pool: &ThreadPool, init: F) -> Self {
        Self::for_registry(Arc::clone(pool.registry()), init)
    }

    pub(crate) fn for_registry(registry: Arc<Registry>, init: F) -> Self {
        let slots = (0..registry.total_threads())
            .map(|_| CachePadded::new(Slot { borrowed: AtomicBool::new(false), value: UnsafeCell::new(None) }))
            .collect();
        WorkerLocal { registry, slots, init }
    }

    /// Runs `f` with this worker's value.
    ///
    /// # Errors
    /// [`WorkerLocalError::NotAWorker`] off the pool, [`WorkerLocalError::Reentrant`] if this
    /// worker is already inside `with` for the same value.
    pub fn try_with<R>(&self, f: impl FnOnce(&mut T) -> R) -> Result<R, WorkerLocalError> {
        let current = WorkerThread::current();
        // SAFETY: a non-null pointer refers to the live WorkerThread of this OS thread.
        let worker = unsafe { current.as_ref() }
            .filter(|w| Arc::ptr_eq(&w.registry, &self.registry))
            .ok_or(WorkerLocalError::NotAWorker)?;
        let slot = &self.slots[worker.index];
        if slot.borrowed.swap(true, Ordering::Acquire) {
            return Err(WorkerLocalError::Reentrant);
        }
        struct Release<'a>(&'a AtomicBool);
        impl Drop for Release<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _release = Release(&slot.borrowed);
        // SAFETY: only worker `index` reaches this slot, and the flag above excludes a nested
        // borrow on the same worker, so this is the only reference to the value.
        let value = unsafe { &mut *slot.value.get() };
        Ok(f(value.get_or_insert_with(&self.init)))
    }

    /// Like [`try_with`](Self::try_with).
    ///
    /// # Panics
    /// Off the pool or on re-entrance.
    pub fn with<R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        match self.try_with(f) {
            Ok(r) => r,
            Err(e) => panic!("WorkerLocal::with: {e}"),
        }
    }

    /// Workers that have created their value so far.
    pub fn initialized(&mut self) -> usize {
        self.slots.iter_mut().filter_map(|s| s.value.get_mut().as_ref()).count()
    }

    /// The values created so far, in worker order; for merging per-worker results.
    pub fn into_values(self) -> Vec<T> {
        let mut out = Vec::new();
        for slot in self.slots.into_vec() {
            if let Some(value) = CachePadded::into_inner(slot).value.into_inner() {
                out.push(value);
            }
        }
        out
    }
}
