// File: simulta/crates/simulta-core/src/sleep.rs
use std::sync::PoisonError;
use std::time::Duration;

use crate::sync::atomic::{self, AtomicBool, AtomicU64, AtomicUsize, Ordering};
use crate::sync::{Condvar, Mutex};

use crossbeam_utils::CachePadded;

struct Slot {
    is_sleeping: AtomicBool,
    waiting: Mutex<bool>,
    cv: Condvar,
}

/// Per-worker parking with a global work-event counter.
///
/// Lost wake-ups are prevented with a Dekker-style handshake: a sleeper publishes
/// `sleeping` (SeqCst) and then re-checks the queues, while a notifier publishes the job,
/// issues a SeqCst fence and then reads `sleeping`. The hot path (nobody asleep) therefore
/// touches no shared cache line. A bounded park timeout is an additional safety net.
///
/// At most `max_spinning` idle workers spin at a time (Go `nmspinning`); the rest go straight
/// to yield/park. Notifiers skip wake-ups entirely while a spinner exists, because that
/// spinner will find the new job.
pub(crate) struct Sleep {
    events: CachePadded<AtomicU64>,
    sleeping: CachePadded<AtomicUsize>,
    spinning: CachePadded<AtomicUsize>,
    max_spinning: usize,
    /// Only regular workers are woken for new work; reserves are woken explicitly.
    wakeable: usize,
    slots: Box<[CachePadded<Slot>]>,
}

impl Sleep {
    pub(crate) fn new(workers: usize, wakeable: usize, max_spinning: usize) -> Self {
        let slots = (0..workers)
            .map(|_| {
                CachePadded::new(Slot {
                    is_sleeping: AtomicBool::new(false),
                    waiting: Mutex::new(false),
                    cv: Condvar::new(),
                })
            })
            .collect();
        Sleep {
            events: CachePadded::new(AtomicU64::new(0)),
            sleeping: CachePadded::new(AtomicUsize::new(0)),
            spinning: CachePadded::new(AtomicUsize::new(0)),
            max_spinning: max_spinning.max(1),
            wakeable: wakeable.min(workers),
            slots,
        }
    }

    pub(crate) fn try_start_spinning(&self) -> bool {
        let mut current = self.spinning.load(Ordering::Relaxed);
        while current < self.max_spinning {
            match self.spinning.compare_exchange_weak(current, current + 1, Ordering::SeqCst, Ordering::Relaxed) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
        false
    }

    /// Returns true if the caller was the last spinner.
    pub(crate) fn stop_spinning(&self) -> bool {
        self.spinning.fetch_sub(1, Ordering::SeqCst) == 1
    }

    #[inline]
    pub(crate) fn has_sleepers(&self) -> bool {
        self.sleeping.load(Ordering::SeqCst) > 0
    }

    pub(crate) fn wake_any(&self, preferred: &[usize]) {
        self.events.fetch_add(1, Ordering::SeqCst);
        self.wake_one(preferred);
    }

    #[inline]
    pub(crate) fn snapshot(&self) -> u64 {
        self.events.load(Ordering::SeqCst)
    }

    /// Parks worker `index` unless new work was published since `snapshot` or
    /// `still_idle` reports otherwise. Returns after a wake-up or `timeout`.
    pub(crate) fn sleep(&self, index: usize, snapshot: u64, timeout: Duration, still_idle: impl Fn() -> bool) {
        let slot = &self.slots[index];
        let mut guard = slot.waiting.lock().unwrap_or_else(PoisonError::into_inner);
        slot.is_sleeping.store(true, Ordering::SeqCst);
        self.sleeping.fetch_add(1, Ordering::SeqCst);
        atomic::fence(Ordering::SeqCst);

        if self.events.load(Ordering::SeqCst) == snapshot && still_idle() {
            *guard = true;
            // Under loom the timeout is dropped, so a lost wake-up shows up as a deadlock.
            #[cfg(not(loom))]
            let (mut guard, _) =
                slot.cv.wait_timeout_while(guard, timeout, |waiting| *waiting).unwrap_or_else(PoisonError::into_inner);
            #[cfg(loom)]
            let mut guard = {
                let _ = timeout;
                let mut guard = guard;
                while *guard {
                    guard = slot.cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
                }
                guard
            };
            *guard = false;
        } else {
            *guard = false;
        }

        slot.is_sleeping.store(false, Ordering::SeqCst);
        self.sleeping.fetch_sub(1, Ordering::SeqCst);
    }

    /// Announces a job pushed to the pusher's own deque.
    ///
    /// No fence: if the StoreLoad race makes a sleeper miss this job, the pusher still
    /// executes it itself, so only parallelism (never progress) can be lost, and the park
    /// timeout bounds even that.
    #[inline]
    pub(crate) fn notify_local_push(&self, preferred: &[usize]) {
        if self.spinning.load(Ordering::SeqCst) > 0 || self.sleeping.load(Ordering::SeqCst) == 0 {
            return;
        }
        self.events.fetch_add(1, Ordering::SeqCst);
        self.wake_one(preferred);
    }

    /// Announces a job injected into a shared lane (possibly by a non-worker thread) and wakes
    /// one sleeping worker, preferring `preferred`. Fully fenced: injected jobs have no owner
    /// that would otherwise run them.
    #[inline]
    pub(crate) fn notify_new_work(&self, preferred: &[usize]) {
        atomic::fence(Ordering::SeqCst);
        if self.spinning.load(Ordering::SeqCst) > 0 || self.sleeping.load(Ordering::SeqCst) == 0 {
            return;
        }
        self.events.fetch_add(1, Ordering::SeqCst);
        self.wake_one(preferred);
    }

    #[cold]
    fn wake_one(&self, preferred: &[usize]) {
        for &index in preferred {
            if index < self.wakeable && self.try_wake(index) {
                return;
            }
        }
        for index in 0..self.wakeable {
            if self.try_wake(index) {
                return;
            }
        }
    }

    fn try_wake(&self, index: usize) -> bool {
        let slot = &self.slots[index];
        if !slot.is_sleeping.load(Ordering::SeqCst) {
            return false;
        }
        let mut guard = slot.waiting.lock().unwrap_or_else(PoisonError::into_inner);
        if *guard {
            *guard = false;
            slot.cv.notify_one();
            true
        } else {
            false
        }
    }

    /// Wakes worker `index` if it is parked. The caller has just published the condition the
    /// worker waits for; the fence orders that publication before the `is_sleeping` check, so
    /// either we see the worker parking or the worker sees the condition (Dekker pairing with
    /// the fence in `sleep`).
    #[inline]
    pub(crate) fn wake_specific(&self, index: usize) {
        atomic::fence(Ordering::SeqCst);
        if self.slots[index].is_sleeping.load(Ordering::SeqCst) {
            self.try_wake(index);
        }
    }

    pub(crate) fn wake_all(&self) {
        self.events.fetch_add(1, Ordering::SeqCst);
        for index in 0..self.slots.len() {
            self.try_wake(index);
        }
    }
}

/// Exhaustive interleaving checks of the wake-up protocol: a lost wake-up shows up as a
/// deadlock because the park timeout is disabled under loom.
/// Run with `RUSTFLAGS="--cfg loom" cargo test -p simulta-core --release --lib loom`.
#[cfg(all(test, loom))]
mod loom_tests {
    use std::time::Duration;

    use loom::sync::Arc;
    use loom::sync::atomic::{AtomicBool, Ordering};

    use super::Sleep;

    /// The idle loop of a worker: snapshot, look for work, park while still idle.
    fn idle_until(sleep: &Sleep, done: impl Fn() -> bool) {
        loop {
            let snapshot = sleep.snapshot();
            if done() {
                return;
            }
            sleep.sleep(0, snapshot, Duration::ZERO, || !done());
            if done() {
                return;
            }
        }
    }

    #[test]
    fn injected_work_wakes_a_parked_worker() {
        loom::model(|| {
            let sleep = Arc::new(Sleep::new(1, 1, 1));
            let work = Arc::new(AtomicBool::new(false));
            let notifier = {
                let (sleep, work) = (Arc::clone(&sleep), Arc::clone(&work));
                loom::thread::spawn(move || {
                    // Queue push (release), then the fenced notification used for injection.
                    work.store(true, Ordering::Release);
                    sleep.notify_new_work(&[0]);
                })
            };
            idle_until(&sleep, || work.load(Ordering::Acquire));
            notifier.join().unwrap();
        });
    }

    #[test]
    fn latch_set_wakes_its_owner() {
        loom::model(|| {
            let sleep = Arc::new(Sleep::new(1, 1, 1));
            let latch = Arc::new(AtomicBool::new(false));
            let setter = {
                let (sleep, latch) = (Arc::clone(&sleep), Arc::clone(&latch));
                loom::thread::spawn(move || {
                    latch.store(true, Ordering::SeqCst);
                    sleep.wake_specific(0);
                })
            };
            idle_until(&sleep, || latch.load(Ordering::SeqCst));
            setter.join().unwrap();
        });
    }

    #[test]
    fn spinner_hand_off_does_not_lose_work() {
        loom::model(|| {
            let sleep = Arc::new(Sleep::new(1, 1, 1));
            let work = Arc::new(AtomicBool::new(false));
            let notifier = {
                let (sleep, work) = (Arc::clone(&sleep), Arc::clone(&work));
                loom::thread::spawn(move || {
                    work.store(true, Ordering::Release);
                    sleep.notify_new_work(&[0]);
                })
            };
            // A spinning worker skips wake-ups; it must still see work published while it
            // was spinning, or be woken once it parks.
            if sleep.try_start_spinning() {
                let seen = work.load(Ordering::Acquire);
                sleep.stop_spinning();
                if !seen {
                    idle_until(&sleep, || work.load(Ordering::Acquire));
                }
            } else {
                idle_until(&sleep, || work.load(Ordering::Acquire));
            }
            notifier.join().unwrap();
        });
    }
}
