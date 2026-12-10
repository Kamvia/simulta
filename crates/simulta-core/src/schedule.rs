// File: simulta/crates/simulta-core/src/schedule.rs
//! Run-state machine for futures driven as pool jobs.
//!
//! A future executed on the pool is polled by one job at a time. Wakers call
//! [`ScheduleState::wake`]; only the call that moves the state out of idle must submit a job,
//! so a burst of wake-ups costs one job. A wake-up that arrives while a poll is running is
//! remembered and makes the runner submit one more job after the poll returns `Pending`, so
//! no wake-up is lost and the same future is never polled by two jobs at once. Model-checked
//! with loom in `loom_tests` below.

use crate::sync::atomic::{AtomicU8, Ordering};

const IDLE: u8 = 0;
const SCHEDULED: u8 = 1;
const RUNNING: u8 = 2;
const NOTIFIED: u8 = 3;
const DONE: u8 = 4;

/// See the module documentation.
#[derive(Debug)]
pub struct ScheduleState(AtomicU8);

impl Default for ScheduleState {
    fn default() -> Self {
        Self::new()
    }
}

impl ScheduleState {
    #[cfg(not(loom))]
    pub const fn new() -> Self {
        ScheduleState(AtomicU8::new(IDLE))
    }

    #[cfg(loom)]
    pub fn new() -> Self {
        ScheduleState(AtomicU8::new(IDLE))
    }

    /// Records a wake-up. Returns true if the caller must submit a job that polls the future.
    pub fn wake(&self) -> bool {
        let mut state = self.0.load(Ordering::Acquire);
        loop {
            let next = match state {
                IDLE => SCHEDULED,
                RUNNING => NOTIFIED,
                // Already scheduled, notified or finished: confirm with a read-modify-write.
                // A plain load may return a stale value (for example SCHEDULED after the
                // runner already went back to IDLE), and acting on it would lose the wake-up.
                other => other,
            };
            match self.0.compare_exchange_weak(state, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return state == IDLE,
                Err(actual) => state = actual,
            }
        }
    }

    /// Called by the job before polling.
    ///
    /// A read-modify-write, not a store: it must read the waker's last update of the state so
    /// that everything the waker did before waking (publishing the event the future waits for)
    /// is visible to the poll. A plain store lets the poll miss the event while the waker has
    /// already seen "scheduled" and returned, losing the wake-up (found by the loom model).
    pub fn begin_run(&self) {
        self.0.swap(RUNNING, Ordering::AcqRel);
    }

    /// Called after a poll returned `Pending`. Returns true if the future was woken during the
    /// poll; the caller must then submit another job.
    pub fn end_pending(&self) -> bool {
        if self.0.compare_exchange(RUNNING, IDLE, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            return false;
        }
        self.0.swap(SCHEDULED, Ordering::AcqRel);
        true
    }

    /// Called after the future completed; later wake-ups are ignored.
    pub fn complete(&self) {
        self.0.swap(DONE, Ordering::AcqRel);
    }

    pub fn is_complete(&self) -> bool {
        self.0.load(Ordering::Acquire) == DONE
    }
}

#[cfg(all(test, loom))]
mod loom_tests {
    use loom::sync::Arc;
    use loom::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use super::ScheduleState;

    struct Model {
        state: ScheduleState,
        /// The event the future waits for.
        ready: AtomicBool,
        running: AtomicUsize,
        completed: AtomicUsize,
    }

    /// One job: polls until the future is pending without a wake-up, or complete.
    fn run(model: &Model) {
        loop {
            model.state.begin_run();
            assert_eq!(model.running.fetch_add(1, Ordering::SeqCst), 0, "two concurrent polls");
            let ready = model.ready.load(Ordering::SeqCst);
            model.running.fetch_sub(1, Ordering::SeqCst);
            if ready {
                model.completed.fetch_add(1, Ordering::SeqCst);
                model.state.complete();
                return;
            }
            if !model.state.end_pending() {
                return;
            }
        }
    }

    #[test]
    fn wake_ups_are_never_lost() {
        loom::model(|| {
            let model = Arc::new(Model {
                state: ScheduleState::new(),
                ready: AtomicBool::new(false),
                running: AtomicUsize::new(0),
                completed: AtomicUsize::new(0),
            });
            assert!(model.state.wake(), "first wake submits the first job");
            let runner = {
                let model = Arc::clone(&model);
                loom::thread::spawn(move || run(&model))
            };
            let waker = {
                let model = Arc::clone(&model);
                loom::thread::spawn(move || {
                    model.ready.store(true, Ordering::SeqCst);
                    if model.state.wake() {
                        run(&model); // the submitted job, run inline
                    }
                })
            };
            runner.join().unwrap();
            waker.join().unwrap();
            // Some poll ran after the event was published.
            assert_eq!(model.completed.load(Ordering::SeqCst), 1, "the wake-up after the event was lost");
        });
    }

    #[test]
    fn bursts_of_wake_ups_submit_one_job() {
        loom::model(|| {
            let state = Arc::new(ScheduleState::new());
            let submitted = Arc::new(AtomicUsize::new(0));
            let handles: Vec<_> = (0..2)
                .map(|_| {
                    let (state, submitted) = (Arc::clone(&state), Arc::clone(&submitted));
                    loom::thread::spawn(move || {
                        if state.wake() {
                            submitted.fetch_add(1, Ordering::SeqCst);
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
            assert_eq!(submitted.load(Ordering::SeqCst), 1);
        });
    }
}
