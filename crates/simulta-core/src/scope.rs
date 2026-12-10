// File: simulta/crates/simulta-core/src/scope.rs
use std::fmt;
use std::marker::PhantomData;
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError};

use crossbeam_deque::{Injector, Steal};

use crate::cancel::CancelToken;
use crate::job::{HeapJob, JobRef};
use crate::latch::{CountLatch, Waiter};
use crate::registry::{self, BroadcastContext, Priority, Registry, WorkerThread};
use crate::unwind::{self, Payload};

/// Structured concurrency scope. All jobs spawned into it finish before [`scope`] returns.
///
/// By default the first panic in any job cancels the scope's token, so jobs that have not
/// started yet are skipped, and the panic is re-raised on the caller once all running jobs
/// finish. [`ScopeBuilder::run_all_on_panic`] keeps running every job instead (rayon's
/// behaviour).
pub struct Scope<'scope> {
    registry: Arc<Registry>,
    owner_node: usize,
    /// Body plus spawned jobs still running.
    latch: CountLatch,
    panic: Mutex<Option<Payload>>,
    cancel: CancelToken,
    cancel_on_panic: bool,
    marker: PhantomData<ScopeMarker<'scope>>,
}

/// Makes `Scope` invariant over `'scope`, matching rayon's soundness argument.
type ScopeMarker<'scope> = Box<dyn FnOnce(&Scope<'scope>) + Send + Sync + 'scope>;

/// A scope whose jobs spawned from the same worker start in spawn order (oldest first).
pub struct ScopeFifo<'scope> {
    base: Scope<'scope>,
    /// One queue per worker of the pool; spawns from that worker go to its queue.
    fifos: Vec<Injector<JobRef>>,
}

struct ScopePtr<T>(*const T);

// SAFETY: the pointee is only shared with jobs that finish before the scope returns.
unsafe impl<T: Sync> Send for ScopePtr<T> {}
// SAFETY: as above; the pointer is only read.
unsafe impl<T: Sync> Sync for ScopePtr<T> {}

impl<T> ScopePtr<T> {
    #[inline]
    fn get(&self) -> *const T {
        self.0
    }
}

/// Options for a scope: cancellation, panic behaviour and the pool it runs on.
#[derive(Clone)]
pub struct ScopeBuilder {
    cancel: Option<CancelToken>,
    cancel_on_panic: bool,
    registry: Option<Arc<Registry>>,
}

impl Default for ScopeBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for ScopeBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScopeBuilder")
            .field("cancel_on_panic", &self.cancel_on_panic)
            .field("explicit_pool", &self.registry.is_some())
            .finish_non_exhaustive()
    }
}

impl ScopeBuilder {
    /// Current pool (or the global pool), a fresh token, jobs skipped after a panic.
    pub fn new() -> Self {
        ScopeBuilder { cancel: None, cancel_on_panic: true, registry: None }
    }

    pub(crate) fn on_registry(registry: Arc<Registry>) -> Self {
        ScopeBuilder { registry: Some(registry), ..Self::new() }
    }

    /// Uses `token` as the scope's cancellation token.
    #[must_use]
    pub fn cancel_token(mut self, token: CancelToken) -> Self {
        self.cancel = Some(token);
        self
    }

    /// Runs every spawned job even after one panicked; the first panic is still re-raised
    /// once all of them finished.
    #[must_use]
    pub fn run_all_on_panic(mut self) -> Self {
        self.cancel_on_panic = false;
        self
    }

    fn registry(&self) -> Arc<Registry> {
        self.registry.clone().unwrap_or_else(registry::current_or_global)
    }

    fn token(&mut self) -> CancelToken {
        self.cancel.take().unwrap_or_default()
    }

    /// Runs `op` on a worker of the pool, then waits for every job spawned into the scope.
    pub fn scope<'scope, OP, R>(mut self, op: OP) -> R
    where
        OP: FnOnce(&Scope<'scope>) -> R + Send,
        R: Send,
    {
        #[cfg(feature = "tracing")]
        let _span = tracing::trace_span!("simulta.scope").entered();
        let (token, cancel_on_panic) = (self.token(), self.cancel_on_panic);
        self.registry().in_worker(Priority::Normal, |worker, _| {
            let scope = Scope::new(Arc::clone(&worker.registry), token, cancel_on_panic);
            scope.complete(|| op(&scope))
        })
    }

    /// Like [`scope`](Self::scope) with a [`ScopeFifo`].
    pub fn scope_fifo<'scope, OP, R>(mut self, op: OP) -> R
    where
        OP: FnOnce(&ScopeFifo<'scope>) -> R + Send,
        R: Send,
    {
        let (token, cancel_on_panic) = (self.token(), self.cancel_on_panic);
        self.registry().in_worker(Priority::Normal, |worker, _| {
            let scope = ScopeFifo::new(Arc::clone(&worker.registry), token, cancel_on_panic);
            scope.base.complete(|| op(&scope))
        })
    }

    /// Runs `op` on the calling thread, which need not belong to the pool; spawned jobs run
    /// on the pool. The calling thread waits for them (running jobs meanwhile if it is a
    /// worker of some pool).
    pub fn in_place_scope<'scope, OP, R>(mut self, op: OP) -> R
    where
        OP: FnOnce(&Scope<'scope>) -> R,
    {
        let scope = Scope::new(self.registry(), self.token(), self.cancel_on_panic);
        scope.complete(|| op(&scope))
    }

    /// Like [`in_place_scope`](Self::in_place_scope) with a [`ScopeFifo`].
    pub fn in_place_scope_fifo<'scope, OP, R>(mut self, op: OP) -> R
    where
        OP: FnOnce(&ScopeFifo<'scope>) -> R,
    {
        let scope = ScopeFifo::new(self.registry(), self.token(), self.cancel_on_panic);
        scope.base.complete(|| op(&scope))
    }
}

/// Creates a scope on the current pool (or the global pool) and runs `op` inside it.
pub fn scope<'scope, OP, R>(op: OP) -> R
where
    OP: FnOnce(&Scope<'scope>) -> R + Send,
    R: Send,
{
    ScopeBuilder::new().scope(op)
}

/// Like [`scope`], with an externally controlled cancellation token.
pub fn scope_with_cancel<'scope, OP, R>(token: CancelToken, op: OP) -> R
where
    OP: FnOnce(&Scope<'scope>) -> R + Send,
    R: Send,
{
    ScopeBuilder::new().cancel_token(token).scope(op)
}

/// A scope whose spawns from the same worker start in spawn order.
pub fn scope_fifo<'scope, OP, R>(op: OP) -> R
where
    OP: FnOnce(&ScopeFifo<'scope>) -> R + Send,
    R: Send,
{
    ScopeBuilder::new().scope_fifo(op)
}

/// A scope whose body runs on the calling thread; see [`ScopeBuilder::in_place_scope`].
pub fn in_place_scope<'scope, OP, R>(op: OP) -> R
where
    OP: FnOnce(&Scope<'scope>) -> R,
{
    ScopeBuilder::new().in_place_scope(op)
}

/// FIFO variant of [`in_place_scope`].
pub fn in_place_scope_fifo<'scope, OP, R>(op: OP) -> R
where
    OP: FnOnce(&ScopeFifo<'scope>) -> R,
{
    ScopeBuilder::new().in_place_scope_fifo(op)
}

impl<'scope> Scope<'scope> {
    fn new(registry: Arc<Registry>, cancel: CancelToken, cancel_on_panic: bool) -> Self {
        let waiter = Waiter::for_current(&registry);
        let owner_node = WorkerThread::current_node_in(&registry).unwrap_or(0);
        Scope {
            registry,
            owner_node,
            latch: CountLatch::new(1, waiter),
            panic: Mutex::new(None),
            cancel,
            cancel_on_panic,
            marker: PhantomData,
        }
    }

    /// Runs the body on the calling thread, then waits for every spawned job.
    fn complete<F, R>(&self, func: F) -> R
    where
        F: FnOnce() -> R,
    {
        let result = match unwind::halt_unwinding(func) {
            Ok(value) => Some(value),
            Err(payload) => {
                self.record_panic(payload);
                None
            }
        };
        self.job_done();
        let current = WorkerThread::current();
        // SAFETY: a non-null pointer refers to the live WorkerThread of this OS thread, which
        // is the waiter the latch was created for.
        self.latch.wait(unsafe { current.as_ref() });

        let stored = self.panic.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(payload) = stored {
            unwind::resume_unwinding(payload);
        }
        result.expect("scope body result missing without a recorded panic")
    }

    /// Spawns a job into the scope. It is pushed to the local deque when called from a
    /// worker of the same pool, so it inherits the current lane.
    pub fn spawn<BODY>(&self, body: BODY)
    where
        BODY: FnOnce(&Scope<'scope>) + Send + 'scope,
    {
        let job = self.make_job(body);
        self.push_or_inject(job);
    }

    /// Runs `body` once on every worker of the scope's pool, as scope jobs.
    pub fn spawn_broadcast<BODY>(&self, body: BODY)
    where
        BODY: Fn(&Scope<'scope>, BroadcastContext<'_>) + Send + Sync + 'scope,
    {
        let num_threads = self.registry.num_threads();
        let body = Arc::new(body);
        for index in 0..num_threads {
            let body = Arc::clone(&body);
            let job = self.make_job(move |scope| body(scope, BroadcastContext::new(index, num_threads)));
            self.registry.push_targeted(index, job);
        }
    }

    /// Spawns a job into an explicit priority lane on the scope owner's NUMA node.
    pub fn spawn_with<BODY>(&self, priority: Priority, body: BODY)
    where
        BODY: FnOnce(&Scope<'scope>) + Send + 'scope,
    {
        let job = self.make_job(body);
        self.registry.inject(job, priority, Some(self.owner_node));
    }

    /// Spawns a job into a priority lane on a specific NUMA node index of the pool.
    pub fn spawn_on_node<BODY>(&self, node: usize, priority: Priority, body: BODY)
    where
        BODY: FnOnce(&Scope<'scope>) + Send + 'scope,
    {
        let job = self.make_job(body);
        self.registry.inject(job, priority, Some(node));
    }

    /// Cancels the scope: jobs that have not started are skipped.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    pub fn cancel_token(&self) -> &CancelToken {
        &self.cancel
    }

    /// The calling worker of this pool, if any.
    fn local_worker(&self) -> Option<&WorkerThread> {
        let current = WorkerThread::current();
        // SAFETY: a non-null pointer refers to the live WorkerThread of this OS thread.
        unsafe { current.as_ref() }.filter(|worker| ptr::eq(Arc::as_ptr(&worker.registry), Arc::as_ptr(&self.registry)))
    }

    fn push_or_inject(&self, job: JobRef) {
        match self.local_worker() {
            Some(worker) => worker.push_spawned(job),
            None => self.registry.inject(job, Priority::Normal, Some(self.owner_node)),
        }
    }

    fn make_job<BODY>(&self, body: BODY) -> JobRef
    where
        BODY: FnOnce(&Scope<'scope>) + Send + 'scope,
    {
        self.latch.increment();
        let tag = {
            let current = WorkerThread::current();
            // SAFETY: a non-null pointer refers to the live WorkerThread of this OS thread.
            if current.is_null() { 0 } else { unsafe { (*current).isolation() } }
        };
        let this = ScopePtr(self as *const Self);
        HeapJob::new(move || {
            // SAFETY: the scope waits for this job (its latch was incremented) before
            // returning, so the pointer stays valid until the job counts down.
            unsafe { Self::execute_body(this.get(), body) };
        })
        .into_job_ref()
        .with_tag(tag)
    }

    /// Runs a spawned job's body and counts it down.
    ///
    /// Takes a raw pointer rather than `&self`: a reference argument stays protected until
    /// the function returns, but the final count-down lets the owner free the scope while
    /// this frame is still live.
    ///
    /// # Safety
    /// `this` points to a live scope whose latch counts this job.
    unsafe fn execute_body<BODY>(this: *const Self, body: BODY)
    where
        BODY: FnOnce(&Scope<'scope>),
    {
        {
            // SAFETY: live on entry; this borrow ends before the count-down below.
            let scope = unsafe { &*this };
            if !scope.cancel.is_cancelled()
                && let Err(payload) = unwind::halt_unwinding(|| body(scope))
            {
                scope.record_panic(payload);
            }
        }
        // SAFETY: still live; `count_down` touches nothing of the scope after the last
        // decrement, which may let the owner free it.
        unsafe { CountLatch::count_down(&raw const (*this).latch) };
    }

    fn record_panic(&self, payload: Payload) {
        let mut slot = self.panic.lock().unwrap_or_else(PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(payload);
        }
        drop(slot);
        if self.cancel_on_panic {
            self.cancel.cancel();
        }
    }

    fn job_done(&self) {
        // SAFETY: the latch is valid on entry; `count_down` touches nothing of the scope
        // after the last decrement, which may let the owner free it.
        unsafe { CountLatch::count_down(&self.latch) };
    }
}

impl<'scope> ScopeFifo<'scope> {
    fn new(registry: Arc<Registry>, cancel: CancelToken, cancel_on_panic: bool) -> Self {
        let fifos = (0..registry.total_threads()).map(|_| Injector::new()).collect();
        ScopeFifo { base: Scope::new(registry, cancel, cancel_on_panic), fifos }
    }

    /// Spawns a job; jobs spawned by the same worker start oldest first. Spawns from
    /// outside the pool are injected, which also starts them in order.
    pub fn spawn_fifo<BODY>(&self, body: BODY)
    where
        BODY: FnOnce(&ScopeFifo<'scope>) + Send + 'scope,
    {
        let this = ScopePtr(self as *const Self);
        let job = self.base.make_job(move |_| {
            // SAFETY: the scope waits for this job before returning.
            body(unsafe { &*this.get() });
        });
        match self.base.local_worker() {
            Some(worker) => {
                let index = worker.index;
                self.fifos[index].push(job);
                let this = ScopePtr(self as *const Self);
                // Placeholder on the deque: whoever picks it up runs the oldest queued job.
                // Each placeholder pops exactly one job, and the scope cannot finish while
                // that job is still queued, so the pointer is valid when it is read.
                let pop = HeapJob::new(move || {
                    // SAFETY: see above.
                    let fifo = unsafe { &(&(*this.get()).fifos)[index] };
                    loop {
                        match fifo.steal() {
                            // SAFETY: each queued job is a live heap job, taken once.
                            Steal::Success(job) => return unsafe { job.execute() },
                            Steal::Retry => continue,
                            Steal::Empty => return,
                        }
                    }
                })
                .into_job_ref()
                .with_tag(worker.isolation());
                worker.push_spawned(pop);
            }
            None => self.base.registry.inject(job, Priority::Normal, Some(self.base.owner_node)),
        }
    }

    /// Runs `body` once on every worker of the scope's pool, as scope jobs.
    pub fn spawn_broadcast<BODY>(&self, body: BODY)
    where
        BODY: Fn(&ScopeFifo<'scope>, BroadcastContext<'_>) + Send + Sync + 'scope,
    {
        let this = ScopePtr(self as *const Self);
        self.base.spawn_broadcast(move |_, ctx| {
            // SAFETY: the scope waits for every broadcast job before returning.
            body(unsafe { &*this.get() }, ctx);
        });
    }

    pub fn cancel(&self) {
        self.base.cancel();
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.base.is_cancelled()
    }

    pub fn cancel_token(&self) -> &CancelToken {
        self.base.cancel_token()
    }
}

impl fmt::Debug for Scope<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scope")
            .field("pending", &self.latch.count())
            .field("cancelled", &self.cancel.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for ScopeFifo<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScopeFifo")
            .field("pending", &self.base.latch.count())
            .field("cancelled", &self.base.cancel.is_cancelled())
            .finish_non_exhaustive()
    }
}
