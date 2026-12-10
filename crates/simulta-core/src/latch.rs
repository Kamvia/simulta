// File: simulta/crates/simulta-core/src/latch.rs
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use std::cell::Cell;
use std::hint;
use std::time::Instant;

thread_local! {
    /// Exponential moving average of this thread's recent external waits.
    static RECENT_WAIT_NS: Cell<u64> = const { Cell::new(0) };
}

use crate::registry::{Registry, WorkerThread};

pub(crate) trait Latch {
    /// # Safety
    /// `this` may be freed by the waiting thread as soon as the latch is observed set,
    /// so implementations must not touch `*this` after publishing the set state.
    unsafe fn set(this: *const Self);
}

pub(crate) trait Probe {
    fn probe(&self) -> bool;
}

/// Latch waited on by a worker thread that keeps executing other jobs meanwhile.
pub(crate) struct SpinLatch {
    state: AtomicBool,
    owner: usize,
    registry: *const Registry,
}

impl SpinLatch {
    pub(crate) fn new(owner: &WorkerThread) -> Self {
        SpinLatch {
            state: AtomicBool::new(false),
            owner: owner.index,
            registry: std::sync::Arc::as_ptr(&owner.registry),
        }
    }
}

impl Probe for SpinLatch {
    #[inline]
    fn probe(&self) -> bool {
        self.state.load(Ordering::SeqCst)
    }
}

impl Latch for SpinLatch {
    unsafe fn set(this: *const Self) {
        // SAFETY: `this` is valid until the store below; fields are copied first.
        let (owner, registry) = unsafe { ((*this).owner, (*this).registry) };
        // SAFETY: see above.
        unsafe { (*this).state.store(true, Ordering::SeqCst) };
        // SAFETY: the setter is a worker of the same registry and holds an Arc to it,
        // so the registry outlives this call even if the latch owner has returned.
        unsafe { (*registry).sleep.wake_specific(owner) };
    }
}

/// Latch for threads outside the pool. One instance lives in a thread-local per caller
/// thread and is reset after each wait: the setter still holds a reference to the latch
/// after publishing completion, so it must not live on the waiter's stack, which the
/// waiter may pop as soon as it observes completion.
///
/// When the caller's recent waits were shorter than the pool's external spin budget, it
/// spins (no yielding) before blocking on the condition variable, which avoids a
/// futex sleep/wake round trip for short jobs. It still acquires the mutex before returning,
/// so the setter (which publishes under the mutex) has released it before the latch can be
/// freed.
pub(crate) struct LockLatch {
    done: Mutex<Option<Instant>>,
    flag: AtomicBool,
    cv: Condvar,
}

impl LockLatch {
    pub(crate) const fn new() -> Self {
        LockLatch { done: Mutex::new(None), flag: AtomicBool::new(false), cv: Condvar::new() }
    }

    /// Waits for the latch and resets it for reuse; spins up to `spin_ns` first when this thread's recent waits were
    /// shorter than that budget.
    pub(crate) fn wait(&self, spin_ns: u64) {
        let started = Instant::now();
        let recent = RECENT_WAIT_NS.with(Cell::get);
        if spin_ns > 0 && recent < spin_ns {
            while !self.flag.load(Ordering::Acquire) {
                for _ in 0..32 {
                    hint::spin_loop();
                }
                if started.elapsed().as_nanos() >= u128::from(spin_ns) {
                    break;
                }
            }
        }
        let mut guard = self.done.lock().unwrap_or_else(PoisonError::into_inner);
        let completed_at = loop {
            if let Some(at) = *guard {
                break at;
            }
            guard = self.cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
        };
        *guard = None;
        self.flag.store(false, Ordering::Relaxed);
        drop(guard);
        // Track how long the work took (not how long we slept), so a blocked wait's wake-up
        // latency does not stop future short waits from spinning.
        let job_ns = u64::try_from(completed_at.saturating_duration_since(started).as_nanos()).unwrap_or(u64::MAX);
        RECENT_WAIT_NS.with(|r| r.set((r.get().saturating_mul(3) / 4).saturating_add(job_ns / 4)));
    }

    fn set(&self) {
        let mut guard = self.done.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = Some(Instant::now());
        self.flag.store(true, Ordering::Release);
        self.cv.notify_all();
    }
}

pub(crate) struct LockLatchRef<'a>(pub(crate) &'a LockLatch);

impl Latch for LockLatchRef<'_> {
    unsafe fn set(this: *const Self) {
        // SAFETY: the referenced LockLatch lives on the waiting thread's stack, which cannot
        // return before acquiring the mutex released at the end of `set`.
        let latch = unsafe { (*this).0 };
        latch.set();
    }
}

pub(crate) struct FnProbe<F>(pub(crate) F);

impl<F: Fn() -> bool> Probe for FnProbe<F> {
    #[inline]
    fn probe(&self) -> bool {
        (self.0)()
    }
}

/// Latch set by a worker of another registry and waited on by a worker that keeps running
/// its own pool's jobs meanwhile. The setter takes its own reference to the waiter's
/// registry before publishing, so the wake-up afterwards cannot touch a registry that was
/// freed once the waiter returned.
pub(crate) struct CrossLatch {
    state: AtomicBool,
    owner: usize,
    registry: Arc<Registry>,
}

impl CrossLatch {
    pub(crate) fn new(owner: &WorkerThread) -> Self {
        CrossLatch { state: AtomicBool::new(false), owner: owner.index, registry: Arc::clone(&owner.registry) }
    }
}

impl Probe for CrossLatch {
    #[inline]
    fn probe(&self) -> bool {
        self.state.load(Ordering::SeqCst)
    }
}

impl Latch for CrossLatch {
    unsafe fn set(this: *const Self) {
        // SAFETY: `this` is valid until the store below; everything needed afterwards is
        // copied or cloned first.
        let (owner, registry) = unsafe { ((*this).owner, Arc::clone(&(*this).registry)) };
        // SAFETY: see above.
        unsafe { (*this).state.store(true, Ordering::SeqCst) };
        registry.sleep.wake_specific(owner);
    }
}

/// One-shot signal for a thread outside the pool. Shared through an `Arc`, so the setter
/// keeps it alive even after the waiter has returned.
#[derive(Default)]
pub(crate) struct Signal {
    done: Mutex<bool>,
    cv: Condvar,
}

impl Signal {
    pub(crate) fn set(&self) {
        *self.done.lock().unwrap_or_else(PoisonError::into_inner) = true;
        self.cv.notify_all();
    }

    pub(crate) fn wait(&self) {
        let mut done = self.done.lock().unwrap_or_else(PoisonError::into_inner);
        while !*done {
            done = self.cv.wait(done).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Who waits on a [`CountLatch`].
pub(crate) enum Waiter {
    /// A worker of the registry whose workers count the latch down. They hold that registry,
    /// so a raw pointer is enough and no reference count is touched per count-down.
    Local { index: usize, registry: *const Registry },
    /// A worker of a different registry: counted down by foreign workers, so each
    /// count-down takes its own reference first.
    Cross { index: usize, registry: Arc<Registry> },
    /// A thread outside every pool.
    External(Arc<Signal>),
}

// SAFETY: the raw pointer in `Waiter::Local` refers to a registry kept alive by every thread
// that can use it (see the variant's documentation); the other variants are Send + Sync.
unsafe impl Send for Waiter {}
// SAFETY: see above.
unsafe impl Sync for Waiter {}

impl Waiter {
    /// The waiter for the calling thread when work runs on `registry`.
    pub(crate) fn for_current(registry: &Arc<Registry>) -> Waiter {
        let current = WorkerThread::current();
        if current.is_null() {
            return Waiter::External(Arc::new(Signal::default()));
        }
        // SAFETY: a non-null pointer refers to the live WorkerThread of this OS thread.
        let worker = unsafe { &*current };
        if Arc::ptr_eq(&worker.registry, registry) {
            Waiter::Local { index: worker.index, registry: Arc::as_ptr(registry) }
        } else {
            Waiter::Cross { index: worker.index, registry: Arc::clone(&worker.registry) }
        }
    }
}

/// Counter that completes when it reaches zero, waited on by a worker (which keeps running
/// jobs meanwhile) or by an outside thread (which blocks).
pub(crate) struct CountLatch {
    remaining: AtomicUsize,
    waiter: Waiter,
}

impl CountLatch {
    pub(crate) fn new(count: usize, waiter: Waiter) -> Self {
        CountLatch { remaining: AtomicUsize::new(count), waiter }
    }

    #[inline]
    pub(crate) fn increment(&self) {
        self.remaining.fetch_add(1, Ordering::SeqCst);
    }

    #[inline]
    pub(crate) fn count(&self) -> usize {
        self.remaining.load(Ordering::SeqCst)
    }

    /// # Safety
    /// `this` must be valid on entry. It may be freed as soon as the count reaches zero, so
    /// nothing of `*this` is touched after the decrement.
    pub(crate) unsafe fn count_down(this: *const Self) {
        // SAFETY: valid on entry; every field needed after the decrement is copied or cloned.
        unsafe {
            match &(*this).waiter {
                Waiter::Local { index, registry } => {
                    let (index, registry) = (*index, *registry);
                    if (*this).remaining.fetch_sub(1, Ordering::SeqCst) == 1 {
                        // The caller is a worker of `registry` and holds it.
                        (*registry).sleep.wake_specific(index);
                    }
                }
                Waiter::Cross { index, registry } => {
                    let (index, registry) = (*index, Arc::clone(registry));
                    if (*this).remaining.fetch_sub(1, Ordering::SeqCst) == 1 {
                        registry.sleep.wake_specific(index);
                    }
                }
                Waiter::External(signal) => {
                    let signal = Arc::clone(signal);
                    if (*this).remaining.fetch_sub(1, Ordering::SeqCst) == 1 {
                        signal.set();
                    }
                }
            }
        }
    }

    /// Waits for zero. A worker waiter must pass itself; it runs other jobs meanwhile.
    pub(crate) fn wait(&self, worker: Option<&WorkerThread>) {
        match (&self.waiter, worker) {
            (Waiter::External(signal), _) => {
                if self.count() != 0 {
                    signal.wait();
                }
            }
            (_, Some(worker)) => worker.wait_until(&FnProbe(|| self.count() == 0)),
            (_, None) => unreachable!("a worker waiter must wait on its own thread"),
        }
    }
}
