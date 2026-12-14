// File: simulta/crates/simulta-core/src/join.rs
use crate::job::StackJob;
use crate::latch::{Probe, SpinLatch};
use crate::registry;
use crate::unwind;

/// Context passed to the closures of [`join_context`].
#[derive(Debug, Clone, Copy)]
pub struct FnContext {
    migrated: bool,
}

impl FnContext {
    /// True when the closure runs on a different thread than the one that called `join`.
    #[inline]
    pub fn migrated(&self) -> bool {
        self.migrated
    }
}

/// Runs both closures, potentially in parallel, and returns both results.
pub fn join<A, B, RA, RB>(oper_a: A, oper_b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    join_context(|_| oper_a(), |_| oper_b())
}

/// Like [`join`], but each closure receives an [`FnContext`] describing where it runs.
pub fn join_context<A, B, RA, RB>(oper_a: A, oper_b: B) -> (RA, RB)
where
    A: FnOnce(FnContext) -> RA + Send,
    B: FnOnce(FnContext) -> RB + Send,
    RA: Send,
    RB: Send,
{
    registry::in_worker(|worker, injected| {
        let job_b = StackJob::new(|migrated| oper_b(FnContext { migrated }), SpinLatch::new(worker));
        // SAFETY: job_b lives on this frame until its latch is set or it is run inline.
        let job_b_ref = unsafe { job_b.as_job_ref() }.with_tag(worker.isolation());
        let job_b_id = job_b_ref.id();
        worker.push(job_b_ref);

        let result_a = match unwind::halt_unwinding(|| oper_a(FnContext { migrated: injected })) {
            Ok(value) => value,
            Err(payload) => {
                // `job_b` either runs elsewhere (wait for it) or was refused by a worker outside
                // the arena and is still queued: take it back unrun, nothing else refers to it.
                let _ = worker.wait_reclaiming(&job_b.latch, job_b_id);
                unwind::resume_unwinding(payload);
            }
        };

        while !job_b.latch.probe() {
            match worker.take_local_job() {
                Some(job) if job.id() == job_b_id => {
                    let result_b = job_b.run_inline(injected);
                    return (result_a, result_b);
                }
                Some(job) => worker.execute(job),
                None => {
                    if worker.wait_reclaiming(&job_b.latch, job_b_id).is_some() {
                        // Refused by a worker outside the arena and never run: run it here.
                        let result_b = job_b.run_inline(injected);
                        return (result_a, result_b);
                    }
                    break;
                }
            }
        }
        (result_a, job_b.into_result())
    })
}
