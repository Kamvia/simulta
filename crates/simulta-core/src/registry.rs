// File: simulta/crates/simulta-core/src/registry.rs
use std::cell::Cell;
use std::fmt;
use std::hint;
use std::io;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_deque::{Injector, Steal, Stealer, Worker};
use crossbeam_utils::CachePadded;

use crate::arena;
use crate::batch::{self, Mailbox};
use crate::job::{HeapJob, JobRef, StackJob};
use crate::latch::{CountLatch, CrossLatch, FnProbe, LockLatch, LockLatchRef, Probe, Waiter};
use crate::metrics::{LatencyHistogram, WorkerCounters};
use crate::sleep::Sleep;
use crate::topology;
use crate::unwind::{self, Payload};

/// Scheduling lane for injected work.
///
/// Work forked with `join` or spawned inside a scope inherits the lane of the job that
/// forked it (it is pushed to the local deque). Work injected from outside, spawned with
/// an explicit priority, or installed with `install_with` goes to the matching lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
#[cfg_attr(feature = "config", derive(serde::Deserialize))]
#[cfg_attr(feature = "config", serde(rename_all = "snake_case"))]
pub enum Priority {
    High,
    #[default]
    Normal,
    Low,
}

impl Priority {
    #[inline]
    pub(crate) const fn index(self) -> usize {
        self as usize
    }
}

pub(crate) struct Injected {
    job: JobRef,
    enqueued_ns: u64,
}

pub(crate) struct ThreadInfo {
    pub(crate) stealer: Stealer<JobRef>,
    pub(crate) node: usize,
    pub(crate) cpu: Option<usize>,
    /// Runs on an efficiency core: prefers normal work over the high lane.
    pub(crate) efficient: bool,
    pub(crate) counters: CachePadded<WorkerCounters>,
    pub(crate) mailbox: CachePadded<Mailbox>,
    /// Jobs that must run on this worker (broadcasts).
    pub(crate) targeted: Injector<JobRef>,
    /// Jobs this worker spawned with `spawn_fifo`, run oldest first.
    pub(crate) fifo: Injector<JobRef>,
    /// Steals from the worker's deque of detached jobs (see `LocalDeques`).
    pub(crate) spawned_stealer: Stealer<JobRef>,
}

pub(crate) struct NodeQueues {
    pub(crate) os_id: usize,
    pub(crate) workers: Vec<usize>,
    /// CPUs of this node the pool may use; unpinned workers are bound to this set.
    pub(crate) cpus: Vec<usize>,
    lanes: [Injector<Injected>; 3],
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct RuntimeSettings {
    pub(crate) spin_rounds: u32,
    pub(crate) yield_rounds: u32,
    pub(crate) park: bool,
    pub(crate) park_timeout: Duration,
    pub(crate) timing: bool,
    pub(crate) starvation_interval: u32,
    pub(crate) pin_threads: bool,
    pub(crate) max_spinning: usize,
    pub(crate) external_spin_ns: u64,
}

pub(crate) type PanicHandler = dyn Fn(Payload) + Send + Sync;
pub(crate) type WorkerHook = Arc<dyn Fn(usize) + Send + Sync>;

pub(crate) struct Placement {
    pub(crate) node: usize,
    pub(crate) cpu: Option<usize>,
    pub(crate) efficient: bool,
}

pub(crate) struct RegistryParams {
    pub(crate) placements: Vec<Placement>,
    pub(crate) node_os_ids: Vec<usize>,
    /// Allowed CPUs per pool-local node, parallel to `node_os_ids`.
    pub(crate) node_cpus: Vec<Vec<usize>>,
    pub(crate) steal_order: Vec<Vec<usize>>,
    pub(crate) settings: RuntimeSettings,
    pub(crate) panic_handler: Option<Box<PanicHandler>>,
    pub(crate) thread_name: Box<dyn FnMut(usize) -> String>,
    pub(crate) stack_size: Option<usize>,
    pub(crate) reserves: usize,
    pub(crate) on_start: Option<WorkerHook>,
    pub(crate) on_stop: Option<WorkerHook>,
    pub(crate) arena_policy: Option<Arc<dyn crate::arena::ArenaPolicy>>,
    /// FIFO local deques (oldest local job first) instead of LIFO.
    pub(crate) breadth_first: bool,
    /// The building thread becomes worker 0 instead of spawning a thread for it.
    pub(crate) use_current_thread: bool,
}

/// Why a registry could not start.
#[derive(Debug)]
pub(crate) enum StartError {
    Io(io::Error),
    CurrentThreadAlreadyInPool,
}

/// A worker's two deques.
///
/// `forks` holds only `join` entries, which their owner expects to pop back and run inline;
/// `spawned` holds detached jobs (spawns, scope jobs, graph nodes, FIFO placeholders), which no
/// owner waits to pop back. Thieves take exactly one job, the oldest, from `forks`: in
/// fork-join code it is the largest remaining piece, which balances load (and lets
/// `find_any` over a huge range reach the half holding the match), and moving several fork
/// entries would make their owner wait and steal in turn, nesting stack segments until the
/// stack overflows. From a long `spawned` deque they take up to half in one operation, which
/// shares out bursts of tiny jobs cheaply. Keeping the two apart makes that safe without any
/// bookkeeping on the `join` path.
pub(crate) struct LocalDeques {
    forks: Worker<JobRef>,
    spawned: Worker<JobRef>,
}

impl LocalDeques {
    fn new(breadth_first: bool) -> Self {
        let make = || if breadth_first { Worker::new_fifo() } else { Worker::new_lifo() };
        LocalDeques { forks: make(), spawned: make() }
    }
}

/// Starts a worker thread: receives a [`ThreadBuilder`] and must arrange for
/// [`ThreadBuilder::run`] to be called on a new thread.
pub(crate) type Spawner<'a> = &'a mut dyn FnMut(ThreadBuilder) -> io::Result<()>;

/// Everything needed to run one worker on a thread of the caller's choosing (see
/// [`crate::ThreadPoolBuilder::build_with_spawner`]).
pub struct ThreadBuilder {
    registry: Arc<Registry>,
    index: usize,
    deques: LocalDeques,
    name: String,
    stack_size: Option<usize>,
}

impl ThreadBuilder {
    /// Index of the worker within its pool.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Thread name configured for this worker.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Stack size configured for this worker's thread, if any.
    pub fn stack_size(&self) -> Option<usize> {
        self.stack_size
    }

    /// Runs the worker on the current thread until its pool terminates.
    pub fn run(self) {
        main_loop(self.registry, self.index, self.deques);
    }
}

impl fmt::Debug for ThreadBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadBuilder")
            .field("index", &self.index)
            .field("name", &self.name)
            .field("stack_size", &self.stack_size)
            .finish_non_exhaustive()
    }
}

/// Lazily started compensation worker (ForkJoinPool spare thread).
struct Reserve {
    deque: Mutex<Option<LocalDeques>>,
    started: AtomicBool,
}

pub(crate) struct Registry {
    pub(crate) threads: Vec<ThreadInfo>,
    pub(crate) nodes: Vec<NodeQueues>,
    pub(crate) steal_order: Vec<Vec<usize>>,
    pub(crate) sleep: Sleep,
    pub(crate) settings: RuntimeSettings,
    pub(crate) inject_latency: LatencyHistogram,
    pub(crate) spawn_panics: AtomicU64,
    pub(crate) epoch: Instant,
    terminate: AtomicBool,
    external_rr: AtomicUsize,
    panic_handler: Option<Box<PanicHandler>>,
    /// Regular workers; reserve workers occupy indices `base_threads..`.
    base_threads: usize,
    reserves: Vec<Reserve>,
    /// Workers currently inside `blocking`.
    blocked: CachePadded<AtomicUsize>,
    stack_size: Option<usize>,
    on_start: Option<WorkerHook>,
    on_stop: Option<WorkerHook>,
    pub(crate) shares: crate::arena::ShareTable,
    /// Admission control for arenas; `None` means only each arena's own limit applies.
    pub(crate) arena_policy: Option<Arc<dyn crate::arena::ArenaPolicy>>,
    /// Worker threads (regular and reserve) whose main loop has not returned yet.
    live: Mutex<usize>,
    stopped: Condvar,
}

impl Registry {
    pub(crate) fn start(params: RegistryParams, spawner: Option<Spawner<'_>>) -> Result<Arc<Registry>, StartError> {
        let RegistryParams {
            placements,
            node_os_ids,
            node_cpus,
            steal_order,
            settings,
            panic_handler,
            mut thread_name,
            stack_size,
            reserves,
            on_start,
            on_stop,
            arena_policy,
            breadth_first,
            use_current_thread,
        } = params;
        if use_current_thread && !WorkerThread::current().is_null() {
            return Err(StartError::CurrentThreadAlreadyInPool);
        }

        let base_threads = placements.len();
        let mut placements = placements;
        for r in 0..reserves {
            let shadow = &placements[r % base_threads];
            placements.push(Placement { node: shadow.node, cpu: None, efficient: shadow.efficient });
        }

        let mut deques: Vec<LocalDeques> = placements.iter().map(|_| LocalDeques::new(breadth_first)).collect();
        let threads = deques
            .iter()
            .zip(&placements)
            .map(|(deques, placement)| ThreadInfo {
                stealer: deques.forks.stealer(),
                spawned_stealer: deques.spawned.stealer(),
                node: placement.node,
                cpu: placement.cpu,
                efficient: placement.efficient,
                counters: CachePadded::new(WorkerCounters::default()),
                mailbox: CachePadded::new(batch::empty_mailbox()),
                targeted: Injector::new(),
                fifo: Injector::new(),
            })
            .collect();

        let mut nodes: Vec<NodeQueues> = node_os_ids
            .iter()
            .enumerate()
            .map(|(i, &os_id)| NodeQueues {
                os_id,
                workers: Vec::new(),
                cpus: node_cpus.get(i).cloned().unwrap_or_default(),
                lanes: [Injector::new(), Injector::new(), Injector::new()],
            })
            .collect();
        for (index, placement) in placements.iter().enumerate() {
            nodes[placement.node].workers.push(index);
        }

        let reserve_slots: Vec<Reserve> = deques
            .drain(base_threads..)
            .map(|deque| Reserve { deque: Mutex::new(Some(deque)), started: AtomicBool::new(false) })
            .collect();

        let max_spinning =
            if settings.park { settings.max_spinning.clamp(1, base_threads.max(1)) } else { placements.len() };
        let registry = Arc::new(Registry {
            threads,
            nodes,
            steal_order,
            sleep: Sleep::new(placements.len(), base_threads, max_spinning),
            settings,
            inject_latency: LatencyHistogram::default(),
            spawn_panics: AtomicU64::new(0),
            epoch: Instant::now(),
            terminate: AtomicBool::new(false),
            external_rr: AtomicUsize::new(0),
            panic_handler,
            base_threads,
            reserves: reserve_slots,
            blocked: CachePadded::new(AtomicUsize::new(0)),
            stack_size,
            on_start,
            on_stop,
            shares: crate::arena::ShareTable::default(),
            arena_policy,
            live: Mutex::new(0),
            stopped: Condvar::new(),
        });

        let mut default_spawner = |builder: ThreadBuilder| -> io::Result<()> {
            let mut thread = thread::Builder::new().name(builder.name.clone());
            if let Some(size) = builder.stack_size {
                thread = thread.stack_size(size);
            }
            thread.spawn(move || builder.run()).map(drop)
        };
        let spawner: Spawner<'_> = match spawner {
            Some(spawner) => spawner,
            None => &mut default_spawner,
        };
        // Terminates the workers started so far if this function returns early or a user
        // callback (thread name, spawner) panics; disarmed on success.
        struct Terminator<'a>(&'a Registry);
        impl Drop for Terminator<'_> {
            fn drop(&mut self) {
                self.0.terminate();
            }
        }
        let terminator = Terminator(&registry);
        for (index, deque) in deques.into_iter().enumerate() {
            if index == 0 && use_current_thread {
                // The calling thread becomes worker 0 without running the main loop: it takes
                // part whenever it waits inside the pool. Its worker state is leaked on
                // purpose, as the thread stays registered with this pool for its lifetime.
                let worker = Box::leak(Box::new(WorkerThread::new(Arc::clone(&registry), index, deque)));
                CURRENT.with(|current| current.set(worker));
                continue;
            }
            let name = thread_name(index);
            let builder = ThreadBuilder { registry: Arc::clone(&registry), index, deques: deque, name, stack_size };
            *registry.live.lock().unwrap_or_else(PoisonError::into_inner) += 1;
            if let Err(err) = spawner(builder) {
                registry.note_stopped();
                return Err(StartError::Io(err));
            }
        }
        std::mem::forget(terminator);
        Ok(registry)
    }

    fn note_stopped(&self) {
        let mut live = self.live.lock().unwrap_or_else(PoisonError::into_inner);
        *live = live.saturating_sub(1);
        if *live == 0 {
            self.stopped.notify_all();
        }
    }

    /// Blocks until every worker thread of this registry has left its main loop. Only
    /// meaningful after `terminate`.
    pub(crate) fn wait_until_stopped(&self) {
        let mut live = self.live.lock().unwrap_or_else(PoisonError::into_inner);
        while *live > 0 {
            live = self.stopped.wait(live).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Number of regular workers (what parallel splitting sizes itself to).
    #[inline]
    pub(crate) fn num_threads(&self) -> usize {
        self.base_threads
    }

    /// Regular plus reserve workers: the range of worker indices.
    #[inline]
    pub(crate) fn total_threads(&self) -> usize {
        self.threads.len()
    }

    #[inline]
    pub(crate) fn is_reserve(&self, index: usize) -> bool {
        index >= self.base_threads
    }

    /// Reserve `r` runs while more than `r` workers are blocked.
    #[inline]
    fn reserve_active(&self, r: usize) -> bool {
        r < self.blocked.load(Ordering::SeqCst)
    }

    fn begin_blocking(self: &Arc<Self>) {
        let r = self.blocked.fetch_add(1, Ordering::SeqCst);
        if r >= self.reserves.len() {
            return;
        }
        let index = self.base_threads + r;
        let slot = &self.reserves[r];
        if !slot.started.swap(true, Ordering::AcqRel) {
            let deque = slot.deque.lock().unwrap_or_else(PoisonError::into_inner).take();
            if let Some(deque) = deque {
                let registry = Arc::clone(self);
                let mut builder = thread::Builder::new().name(format!("simulta-reserve-{r}"));
                if let Some(size) = self.stack_size {
                    builder = builder.stack_size(size);
                }
                *self.live.lock().unwrap_or_else(PoisonError::into_inner) += 1;
                if builder.spawn(move || main_loop(registry, index, deque)).is_err() {
                    self.note_stopped();
                    slot.started.store(false, Ordering::Release);
                }
            }
            return;
        }
        self.sleep.wake_specific(index);
    }

    fn end_blocking(&self) {
        self.blocked.fetch_sub(1, Ordering::SeqCst);
    }

    pub(crate) fn terminate(&self) {
        self.terminate.store(true, Ordering::SeqCst);
        self.sleep.wake_all();
    }

    #[inline]
    pub(crate) fn terminating(&self) -> bool {
        self.terminate.load(Ordering::SeqCst)
    }

    #[inline]
    pub(crate) fn now_ns(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    fn has_visible_work(&self) -> bool {
        self.nodes.iter().any(|node| node.lanes.iter().any(|lane| !lane.is_empty()))
            || self.threads.iter().any(|t| !t.stealer.is_empty() || !t.spawned_stealer.is_empty())
    }

    /// Pushes a job into a priority lane of a NUMA node and wakes a worker of that node.
    pub(crate) fn inject(&self, job: JobRef, priority: Priority, node: Option<usize>) {
        let node = match node {
            Some(node) => node % self.nodes.len(),
            None => match WorkerThread::current_node_in(self) {
                Some(node) => node,
                None => self.external_rr.fetch_add(1, Ordering::Relaxed) % self.nodes.len(),
            },
        };
        let enqueued_ns = if self.settings.timing { self.now_ns().max(1) } else { 0 };
        self.nodes[node].lanes[priority.index()].push(Injected { job, enqueued_ns });
        self.sleep.notify_new_work(&self.nodes[node].workers);
    }

    /// Runs `op` on a worker of this registry and returns its result.
    pub(crate) fn in_worker<OP, R>(&self, priority: Priority, op: OP) -> R
    where
        OP: FnOnce(&WorkerThread, bool) -> R + Send,
        R: Send,
    {
        let current = WorkerThread::current();
        // SAFETY: a non-null pointer refers to the live WorkerThread of this OS thread.
        unsafe {
            if !current.is_null() {
                if ptr::eq(Arc::as_ptr(&(*current).registry), self) {
                    return op(&*current, false);
                }
                return self.in_worker_cross(&*current, priority, op);
            }
        }
        self.in_worker_cold(priority, op)
    }

    /// Runs `op` on this registry from a worker of another one. The calling worker keeps
    /// running its own pool's jobs while it waits instead of blocking its thread.
    #[cold]
    fn in_worker_cross<OP, R>(&self, current: &WorkerThread, priority: Priority, op: OP) -> R
    where
        OP: FnOnce(&WorkerThread, bool) -> R + Send,
        R: Send,
    {
        let job = StackJob::new(
            |injected| {
                let worker = WorkerThread::current();
                assert!(!worker.is_null(), "injected job executed outside a worker");
                // SAFETY: checked non-null; this closure runs on a worker thread.
                op(unsafe { &*worker }, injected)
            },
            CrossLatch::new(current),
        );
        // SAFETY: `job` stays on this stack frame until its latch is set.
        self.inject(unsafe { job.as_job_ref() }, priority, None);
        current.wait_until(&job.latch);
        job.into_result()
    }

    /// Queues `job` to run on worker `index` specifically and wakes that worker.
    pub(crate) fn push_targeted(&self, index: usize, job: JobRef) {
        self.threads[index].targeted.push(job);
        self.sleep.wake_specific(index);
    }

    /// Runs `op` once on every regular worker and returns the results in worker order. A
    /// panic in any call is re-raised here after all calls have finished.
    pub(crate) fn broadcast<OP, R>(self: &Arc<Self>, op: OP) -> Vec<R>
    where
        OP: Fn(BroadcastContext<'_>) -> R + Sync,
        R: Send,
    {
        let num_threads = self.num_threads();
        let latch = CountLatch::new(num_threads, Waiter::for_current(self));
        let jobs: Vec<BroadcastJob<'_, OP, R>> = (0..num_threads)
            .map(|index| BroadcastJob {
                op: &op,
                index,
                num_threads,
                result: std::cell::UnsafeCell::new(None),
                latch: &latch,
            })
            .collect();
        for job in &jobs {
            // SAFETY: `jobs` is neither moved nor dropped until the latch reaches zero,
            // which happens only after every job has run.
            self.push_targeted(job.index, unsafe { JobRef::new(job) });
        }
        let current = WorkerThread::current();
        // SAFETY: a non-null pointer refers to the live WorkerThread of this OS thread.
        latch.wait(unsafe { current.as_ref() });

        let mut results = Vec::with_capacity(num_threads);
        let mut panic = None;
        for job in jobs {
            match job.result.into_inner() {
                Some(Ok(value)) => results.push(value),
                Some(Err(payload)) => {
                    panic.get_or_insert(payload);
                }
                None => unreachable!("broadcast job finished without a result"),
            }
        }
        if let Some(payload) = panic {
            unwind::resume_unwinding(payload);
        }
        results
    }

    /// Runs `op` once on every regular worker without waiting. Panics go to the pool's
    /// panic handler.
    pub(crate) fn spawn_broadcast<OP>(self: &Arc<Self>, op: OP)
    where
        OP: Fn(BroadcastContext<'_>) + Send + Sync + 'static,
    {
        let num_threads = self.num_threads();
        let op = Arc::new(op);
        for index in 0..num_threads {
            let (op, registry) = (Arc::clone(&op), Arc::clone(self));
            let job = HeapJob::new(move || {
                if let Err(payload) = unwind::halt_unwinding(|| op(BroadcastContext::new(index, num_threads))) {
                    registry.handle_panic(payload);
                }
            })
            .into_job_ref();
            self.push_targeted(index, job);
        }
    }

    /// Spawns `func` so that jobs spawned this way by the same thread start in spawn order.
    pub(crate) fn spawn_fifo<F>(self: &Arc<Self>, func: F)
    where
        F: FnOnce() + Send + 'static,
    {
        let registry = Arc::clone(self);
        let job = HeapJob::new(move || {
            if let Err(payload) = unwind::halt_unwinding(func) {
                registry.handle_panic(payload);
            }
        })
        .into_job_ref();
        let current = WorkerThread::current();
        // SAFETY: a non-null pointer refers to the live WorkerThread of this OS thread.
        match unsafe { current.as_ref() } {
            Some(worker) if ptr::eq(Arc::as_ptr(&worker.registry), Arc::as_ptr(self)) => {
                // The job goes to this worker's FIFO; a placeholder on the (LIFO) deque runs
                // whichever FIFO job is oldest when it is picked up, by any worker.
                let index = worker.index;
                self.threads[index].fifo.push(job);
                let registry = Arc::clone(self);
                let pop = HeapJob::new(move || registry.run_oldest_fifo(index)).into_job_ref();
                worker.push_spawned(pop.with_tag(worker.isolation()));
            }
            // Injected jobs already start in FIFO order.
            _ => self.inject(job, Priority::Normal, None),
        }
    }

    fn run_oldest_fifo(&self, index: usize) {
        loop {
            match self.threads[index].fifo.steal() {
                // SAFETY: every FIFO entry is a live heap job, taken exactly once.
                Steal::Success(job) => return unsafe { job.execute() },
                Steal::Retry => continue,
                Steal::Empty => return,
            }
        }
    }

    #[cold]
    fn in_worker_cold<OP, R>(&self, priority: Priority, op: OP) -> R
    where
        OP: FnOnce(&WorkerThread, bool) -> R + Send,
        R: Send,
    {
        self.in_worker_cold_tagged(priority, 0, op)
    }

    /// Injects `op` as a job carrying region `tag` and blocks until it completed.
    pub(crate) fn in_worker_cold_tagged<OP, R>(&self, priority: Priority, tag: u64, op: OP) -> R
    where
        OP: FnOnce(&WorkerThread, bool) -> R + Send,
        R: Send,
    {
        thread_local! {
            static LATCH: LockLatch = const { LockLatch::new() };
        }
        LATCH.with(|latch| self.inject_and_wait(latch, priority, tag, op))
    }

    fn inject_and_wait<OP, R>(&self, latch: &LockLatch, priority: Priority, tag: u64, op: OP) -> R
    where
        OP: FnOnce(&WorkerThread, bool) -> R + Send,
        R: Send,
    {
        let job = StackJob::new(
            |injected| {
                let worker = WorkerThread::current();
                assert!(!worker.is_null(), "injected job executed outside a worker");
                // SAFETY: checked non-null; this closure runs on a worker thread.
                op(unsafe { &*worker }, injected)
            },
            LockLatchRef(latch),
        );
        // SAFETY: `job` stays on this stack frame until `latch.wait()` returns.
        self.inject(unsafe { job.as_job_ref() }.with_tag(tag), priority, None);
        latch.wait(self.settings.external_spin_ns);
        job.into_result()
    }

    pub(crate) fn spawn<F>(self: &Arc<Self>, priority: Priority, node: Option<usize>, func: F)
    where
        F: FnOnce() + Send + 'static,
    {
        let registry = Arc::clone(self);
        let job = HeapJob::new(move || {
            if let Err(payload) = unwind::halt_unwinding(func) {
                registry.handle_panic(payload);
            }
        })
        .into_job_ref();

        if priority == Priority::Normal && node.is_none() {
            let current = WorkerThread::current();
            // SAFETY: a non-null pointer refers to the live WorkerThread of this OS thread.
            unsafe {
                if !current.is_null() && ptr::eq(Arc::as_ptr(&(*current).registry), Arc::as_ptr(self)) {
                    (*current).push_spawned(job);
                    return;
                }
            }
        }
        self.inject(job, priority, node);
    }

    pub(crate) fn handle_panic(&self, payload: Payload) {
        self.spawn_panics.fetch_add(1, Ordering::Relaxed);
        match &self.panic_handler {
            Some(handler) => {
                let _ = unwind::halt_unwinding(|| handler(payload));
            }
            None => {
                eprintln!("simulta: spawned job panicked: {}", unwind::panic_message(payload.as_ref()));
            }
        }
    }
}

static GLOBAL: OnceLock<Arc<Registry>> = OnceLock::new();

/// Victim deque length from which a thief may take a batch (see `steal_from`).
const BATCH_STEAL_THRESHOLD: usize = 32;
/// Most jobs moved by one batch steal.
const MAX_BATCH_STEAL: usize = 32;

pub(crate) fn set_global(registry: Arc<Registry>) -> Result<(), Arc<Registry>> {
    GLOBAL.set(registry)
}

pub(crate) fn global() -> &'static Arc<Registry> {
    GLOBAL.get_or_init(|| {
        crate::pool::ThreadPoolBuilder::new()
            .build_registry()
            .unwrap_or_else(|err| panic!("simulta: failed to build the global thread pool: {err}"))
    })
}

/// Registry of the current worker, or the global registry.
pub(crate) fn current_or_global() -> Arc<Registry> {
    let current = WorkerThread::current();
    if current.is_null() {
        Arc::clone(global())
    } else {
        // SAFETY: non-null pointer refers to the live WorkerThread of this OS thread.
        unsafe { Arc::clone(&(*current).registry) }
    }
}

/// Runs `op` on a worker: inline when already on one, otherwise injected into the global pool.
pub(crate) fn in_worker<OP, R>(op: OP) -> R
where
    OP: FnOnce(&WorkerThread, bool) -> R + Send,
    R: Send,
{
    let current = WorkerThread::current();
    if current.is_null() {
        global().in_worker_cold(Priority::Normal, op)
    } else {
        // SAFETY: non-null pointer refers to the live WorkerThread of this OS thread.
        op(unsafe { &*current }, false)
    }
}

/// Stride in `1..n` coprime to `n`, so `start + k * stride (mod n)` visits every index once.
fn coprime_stride(n: usize, seed: u64) -> usize {
    if n <= 2 {
        return 1;
    }
    fn gcd(mut a: usize, mut b: usize) -> usize {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    }
    let mut stride = (seed % (n as u64 - 1)) as usize + 1;
    while gcd(stride, n) != 1 {
        stride = stride % (n - 1) + 1;
    }
    stride
}

thread_local! {
    static CURRENT: Cell<*const WorkerThread> = const { Cell::new(ptr::null()) };
}

#[derive(Default)]
struct IdleState {
    rounds: u32,
    snapshot: u64,
    spinning: bool,
}

/// Where a broadcast job runs, passed to the broadcast closure.
pub struct BroadcastContext<'a> {
    index: usize,
    num_threads: usize,
    _marker: std::marker::PhantomData<&'a mut dyn Fn()>,
}

impl BroadcastContext<'_> {
    pub(crate) fn new(index: usize, num_threads: usize) -> Self {
        BroadcastContext { index, num_threads, _marker: std::marker::PhantomData }
    }

    /// Index of the worker running this call, in `0..num_threads()`.
    #[inline]
    pub fn index(&self) -> usize {
        self.index
    }

    /// Number of workers the broadcast runs on.
    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }
}

impl fmt::Debug for BroadcastContext<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BroadcastContext").field("index", &self.index).field("num_threads", &self.num_threads).finish()
    }
}

/// One worker's share of a [`Registry::broadcast`], living on the caller's stack.
struct BroadcastJob<'a, OP, R> {
    op: &'a OP,
    index: usize,
    num_threads: usize,
    result: std::cell::UnsafeCell<Option<thread::Result<R>>>,
    latch: &'a CountLatch,
}

impl<OP, R> crate::job::Job for BroadcastJob<'_, OP, R>
where
    OP: Fn(BroadcastContext<'_>) -> R + Sync,
{
    unsafe fn execute(this: *const ()) {
        // SAFETY: created from a live BroadcastJob in `Registry::broadcast`.
        let this = unsafe { &*this.cast::<Self>() };
        let result = unwind::halt_unwinding(|| (this.op)(BroadcastContext::new(this.index, this.num_threads)));
        let latch: *const CountLatch = this.latch;
        // SAFETY: only this job writes its result, before counting down; afterwards the
        // caller may free the job, so nothing touches it again.
        unsafe {
            *this.result.get() = Some(result);
            CountLatch::count_down(latch);
        }
    }
}

/// Outcome of [`crate::yield_now`] and [`crate::yield_local`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Yield {
    /// A pending job was executed.
    Executed,
    /// No job was available.
    Idle,
}

pub(crate) struct WorkerThread {
    deque: Worker<JobRef>,
    pub(crate) index: usize,
    pub(crate) node: usize,
    pub(crate) registry: Arc<Registry>,
    rng: Cell<u64>,
    tick: Cell<u32>,
    isolation: Cell<u64>,
    /// Detached jobs this worker pushed: spawns, scope jobs, graph nodes (see `LocalDeques`).
    spawned: Worker<JobRef>,
}

/// Isolation tags are even; odd tags encode an arena pointer (see `arena`).
static NEXT_ISOLATION: AtomicU64 = AtomicU64::new(2);

impl WorkerThread {
    /// Isolation tag of the region the current code runs in (0 = not isolated).
    #[inline]
    pub(crate) fn isolation(&self) -> u64 {
        self.isolation.get()
    }

    /// Runs `func` inside a fresh isolation region.
    pub(crate) fn isolated<F: FnOnce() -> R, R>(&self, func: F) -> R {
        let current = self.isolation.get();
        // SAFETY: an arena outlives every worker running inside one of its regions.
        let tag = match unsafe { arena::from_tag(current) } {
            // Stay inside the arena so the region keeps its concurrency limit and meter.
            Some(arena) => arena.sub_region(current),
            None => NEXT_ISOLATION.fetch_add(2, Ordering::Relaxed),
        };
        self.in_region(tag, func)
    }

    /// Runs `func` with the region tag set to `tag`, restoring the previous one afterwards.
    pub(crate) fn in_region<F: FnOnce() -> R, R>(&self, tag: u64, func: F) -> R {
        let previous = self.isolation.replace(tag);
        let result = unwind::halt_unwinding(func);
        self.isolation.set(previous);
        match result {
            Ok(value) => value,
            Err(payload) => unwind::resume_unwinding(payload),
        }
    }

    fn new(registry: Arc<Registry>, index: usize, deques: LocalDeques) -> Self {
        WorkerThread {
            deque: deques.forks,
            spawned: deques.spawned,
            index,
            node: registry.threads[index].node,
            registry,
            rng: Cell::new(0x9E37_79B9_7F4A_7C15 ^ ((index as u64 + 1) << 17)),
            tick: Cell::new(0),
            isolation: Cell::new(0),
        }
    }

    #[inline]
    fn has_mail(&self) -> bool {
        let info = &self.registry.threads[self.index];
        !info.mailbox.load(Ordering::SeqCst).is_null() || !info.targeted.is_empty()
    }

    /// Takes the next job queued for this worker specifically.
    #[inline]
    fn pop_targeted(&self) -> Option<JobRef> {
        let queue = &self.registry.threads[self.index].targeted;
        // Almost always empty: two loads instead of a steal attempt on the hot search path.
        if queue.is_empty() {
            return None;
        }
        loop {
            match queue.steal() {
                Steal::Success(job) => return Some(job),
                Steal::Retry => continue,
                Steal::Empty => return None,
            }
        }
    }

    /// Takes a targeted job of isolation region `tag`, rotating others to the back.
    fn pop_targeted_tagged(&self, tag: u64) -> Option<JobRef> {
        let queue = &self.registry.threads[self.index].targeted;
        for _ in 0..queue.len() {
            match queue.steal() {
                Steal::Success(job) if job.tag() == tag => return Some(job),
                Steal::Success(job) => queue.push(job),
                Steal::Retry => continue,
                Steal::Empty => break,
            }
        }
        None
    }

    /// Whether this worker's own deque holds jobs.
    pub(crate) fn has_pending_tasks(&self) -> bool {
        !self.deque.is_empty() || !self.spawned.is_empty()
    }

    /// Runs one job from anywhere this worker may take work.
    pub(crate) fn yield_now(&self) -> Yield {
        if self.try_batch() {
            return Yield::Executed;
        }
        match self.find_work() {
            Some(job) => {
                self.execute(job);
                Yield::Executed
            }
            None => Yield::Idle,
        }
    }

    /// Runs one job from this worker's own queues only.
    pub(crate) fn yield_local(&self) -> Yield {
        let tag = self.isolation.get();
        let job = match self.deque.pop().or_else(|| self.spawned.pop()) {
            Some(job) if tag == 0 || job.tag() == tag => Some(job),
            Some(job) => {
                self.reinject(job);
                None
            }
            None if tag == 0 => self.pop_targeted(),
            None => self.pop_targeted_tagged(tag),
        };
        match job {
            Some(job) => {
                self.execute(job);
                Yield::Executed
            }
            None => Yield::Idle,
        }
    }

    /// Joins a batch posted to this worker's mailbox, if any. Skipped inside isolation
    /// regions: a batch from elsewhere is unrelated work.
    #[inline]
    fn try_batch(&self) -> bool {
        if self.isolation.get() != 0 {
            return false;
        }
        let shared = batch::take(&self.registry.threads[self.index].mailbox);
        if shared.is_null() {
            return false;
        }
        // SAFETY: a non-null mailbox entry is a live descriptor plus one reference for us.
        let tag = unsafe { (*shared).tag };
        // SAFETY: the batch caller (inside the arena) is alive while we hold a reference.
        let arena = unsafe { arena::ArenaRef::retain(tag) };
        let mut permit = None;
        if let Some(arena) = &arena {
            match arena.try_enter(self.index) {
                Some(p) => permit = Some(p),
                None => {
                    arena.note_rejection();
                    // SAFETY: as above; the caller runs the chunks we skip.
                    unsafe { batch::release(shared) };
                    return false;
                }
            }
        }
        self.counters().batches.fetch_add(1, Ordering::Relaxed);
        let previous = self.isolation.replace(tag);
        // SAFETY: as above.
        unsafe { batch::participate(shared, self.index) };
        self.isolation.set(previous);
        if let (Some(arena), Some(permit)) = (&arena, permit) {
            arena.leave(permit);
        }
        true
    }

    /// Hands a job that does not belong to the current isolation region back to the pool.
    #[cold]
    fn reinject(&self, job: JobRef) {
        self.counters().reinjected.fetch_add(1, Ordering::Relaxed);
        self.registry.nodes[self.node].lanes[Priority::Normal.index()].push(Injected { job, enqueued_ns: 0 });
        self.registry.sleep.notify_new_work(&self.registry.nodes[self.node].workers);
    }

    /// Work search restricted to jobs of isolation region `tag`. Foreign jobs found in the
    /// local deque or stolen from peers are re-injected so other workers can run them;
    /// foreign jobs in shared lanes are rotated back to the end of their lane.
    fn find_work_isolated(&self, tag: u64) -> Option<JobRef> {
        self.find_work_in_region(tag, true)
    }

    /// Work search inside region `tag`. With `overflow` false the arena's overflow queue is
    /// skipped: a worker waiting on one job must not run refused jobs that belong to frames
    /// further up its own stack, because each would nest another wait.
    fn find_work_in_region(&self, tag: u64, overflow: bool) -> Option<JobRef> {
        // Own deque first: popping the newest local job keeps nesting depth logarithmic, as in
        // plain work stealing. Refused jobs in the overflow queue come next.
        while let Some(job) = self.deque.pop().or_else(|| self.spawned.pop()) {
            if job.tag() == tag {
                self.counters().local_pops.fetch_add(1, Ordering::Relaxed);
                return Some(job);
            }
            self.reinject(job);
        }
        if let Some(job) = self.pop_targeted_tagged(tag) {
            return Some(job);
        }
        if overflow
            // SAFETY: an arena outlives every worker running inside it.
            && let Some(arena) = unsafe { arena::from_tag(tag) }
            && let Some(job) = arena.take_overflow_for(tag)
        {
            return Some(job);
        }

        let registry = &self.registry;
        let nodes = std::iter::once(self.node).chain(registry.steal_order[self.node].iter().copied());
        for node in nodes {
            for &victim in &registry.nodes[node].workers {
                if victim == self.index {
                    continue;
                }
                let info = &registry.threads[victim];
                for stealer in [&info.stealer, &info.spawned_stealer] {
                    for _ in 0..4 {
                        match stealer.steal() {
                            Steal::Success(job) if job.tag() == tag => {
                                let counter = if node == self.node {
                                    &self.counters().steals_local
                                } else {
                                    &self.counters().steals_remote
                                };
                                counter.fetch_add(1, Ordering::Relaxed);
                                return Some(job);
                            }
                            Steal::Success(job) => self.reinject(job),
                            Steal::Retry => continue,
                            Steal::Empty => break,
                        }
                    }
                }
            }
        }

        for priority in [Priority::High, Priority::Normal, Priority::Low] {
            for node in std::iter::once(self.node).chain(registry.steal_order[self.node].iter().copied()) {
                let lane = &registry.nodes[node].lanes[priority.index()];
                for _ in 0..lane.len().min(64) {
                    match lane.steal() {
                        Steal::Success(injected) if injected.job.tag() == tag => {
                            self.counters().injected[priority.index()].fetch_add(1, Ordering::Relaxed);
                            return Some(injected.job);
                        }
                        Steal::Success(injected) => lane.push(injected),
                        Steal::Retry => continue,
                        Steal::Empty => break,
                    }
                }
            }
        }
        None
    }
    #[inline]
    pub(crate) fn current() -> *const WorkerThread {
        CURRENT.with(Cell::get)
    }

    pub(crate) fn current_node_in(registry: &Registry) -> Option<usize> {
        let current = Self::current();
        if current.is_null() {
            return None;
        }
        // SAFETY: non-null pointer refers to the live WorkerThread of this OS thread.
        unsafe { ptr::eq(Arc::as_ptr(&(*current).registry), registry).then_some((*current).node) }
    }

    #[inline]
    fn counters(&self) -> &WorkerCounters {
        &self.registry.threads[self.index].counters
    }

    /// Pushes a `join` entry, which this worker expects to pop back (see `LocalDeques`).
    #[inline]
    pub(crate) fn push(&self, job: JobRef) {
        self.deque.push(job);
        self.registry.sleep.notify_local_push(&self.registry.nodes[self.node].workers);
    }

    /// Pushes a detached job: a spawn, scope job, graph node or FIFO placeholder.
    #[inline]
    pub(crate) fn push_spawned(&self, job: JobRef) {
        self.spawned.push(job);
        self.registry.sleep.notify_local_push(&self.registry.nodes[self.node].workers);
    }

    #[inline]
    pub(crate) fn take_local_job(&self) -> Option<JobRef> {
        self.deque.pop()
    }

    fn next_rand(&self) -> u64 {
        let mut x = self.rng.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng.set(x);
        x
    }

    /// Search order: local deque, high lane, same-node peers, normal lane, remote peers
    /// (closest node first), low lane. Every `starvation_interval` searches the low lane
    /// is checked first so background work cannot starve indefinitely.
    pub(crate) fn find_work(&self) -> Option<JobRef> {
        let tag = self.isolation.get();
        if tag != 0 {
            return self.find_work_isolated(tag);
        }
        if let Some(job) = self.deque.pop().or_else(|| self.spawned.pop()) {
            self.counters().local_pops.fetch_add(1, Ordering::Relaxed);
            return Some(job);
        }
        if let Some(job) = self.pop_targeted() {
            return Some(job);
        }

        let tick = self.tick.get().wrapping_add(1);
        self.tick.set(tick);
        let interval = self.registry.settings.starvation_interval.max(1);
        if tick.is_multiple_of(interval)
            && let Some(job) = self.pop_lane(Priority::Low)
        {
            return Some(job);
        }

        // Efficiency cores take the high lane last, leaving latency-sensitive work to
        // performance cores unless those are saturated.
        let efficient = self.registry.threads[self.index].efficient;
        if efficient && let Some(job) = self.pop_lane(Priority::Normal) {
            return Some(job);
        }
        self.pop_lane(Priority::High)
            .or_else(|| {
                let peers = &self.registry.nodes[self.node].workers;
                self.steal_from(peers).inspect(|_| {
                    self.counters().steals_local.fetch_add(1, Ordering::Relaxed);
                })
            })
            .or_else(|| self.pop_lane(Priority::Normal))
            .or_else(|| {
                for &node in &self.registry.steal_order[self.node] {
                    let peers = &self.registry.nodes[node].workers;
                    if let Some(job) = self.steal_from(peers) {
                        self.counters().steals_remote.fetch_add(1, Ordering::Relaxed);
                        return Some(job);
                    }
                }
                None
            })
            .or_else(|| self.pop_lane(Priority::Low))
    }

    fn pop_lane(&self, priority: Priority) -> Option<JobRef> {
        if let Some(job) = self.steal_injector(self.node, priority) {
            return Some(job);
        }
        for &node in &self.registry.steal_order[self.node] {
            if let Some(job) = self.steal_injector(node, priority) {
                return Some(job);
            }
        }
        None
    }

    fn steal_injector(&self, node: usize, priority: Priority) -> Option<JobRef> {
        let lane = &self.registry.nodes[node].lanes[priority.index()];
        loop {
            match lane.steal() {
                Steal::Success(injected) => {
                    self.counters().injected[priority.index()].fetch_add(1, Ordering::Relaxed);
                    if injected.enqueued_ns != 0 {
                        let waited = self.registry.now_ns().saturating_sub(injected.enqueued_ns);
                        self.registry.inject_latency.record(waited);
                    }
                    return Some(injected.job);
                }
                Steal::Empty => return None,
                Steal::Retry => hint::spin_loop(),
            }
        }
    }

    /// Steals from `victims`, visiting them in a randomized coprime-stride order (Go runtime).
    /// Long deques are stolen from in batches of up to half their length.
    fn steal_from(&self, victims: &[usize]) -> Option<JobRef> {
        let count = victims.len();
        if count == 0 {
            return None;
        }
        let r = self.next_rand();
        let start = (r % count as u64) as usize;
        let stride = coprime_stride(count, r >> 32);
        loop {
            let mut retry = false;
            let mut position = start;
            for _ in 0..count {
                let victim = victims[position];
                position = (position + stride) % count;
                if victim == self.index {
                    continue;
                }
                let info = &self.registry.threads[victim];
                // Fork entries first, exactly one, the oldest; then detached jobs, in a batch
                // when the victim has a burst of them (see `LocalDeques`).
                match info.stealer.steal() {
                    Steal::Success(job) => return Some(job),
                    Steal::Retry => retry = true,
                    Steal::Empty => {}
                }
                let spawned = &info.spawned_stealer;
                let stolen = if spawned.len() >= BATCH_STEAL_THRESHOLD {
                    let limit = (spawned.len() / 2).clamp(1, MAX_BATCH_STEAL);
                    spawned.steal_batch_with_limit_and_pop(&self.spawned, limit)
                } else {
                    spawned.steal()
                };
                match stolen {
                    Steal::Success(job) => return Some(job),
                    Steal::Retry => retry = true,
                    Steal::Empty => {}
                }
            }
            if !retry {
                return None;
            }
        }
    }

    #[inline]
    pub(crate) fn execute(&self, job: JobRef) {
        let tag = job.tag();
        let previous = self.isolation.get();
        // Entering an arena from outside requires one of its concurrency permits.
        // Regions of the arena this worker is already inside need no new permit.
        let arena = if tag != previous && !arena::same_arena(tag, previous) {
            // SAFETY: arena tags are only attached to jobs forked inside `Arena::install`; the
            // arena is alive until this job completes, and `retain` keeps it alive afterwards.
            unsafe { arena::ArenaRef::retain(tag) }
        } else {
            None
        };
        let mut permit = None;
        if let Some(arena) = &arena {
            match arena.try_enter(self.index) {
                Some(p) => permit = Some(p),
                None => {
                    arena.reject(job);
                    return;
                }
            }
        }
        let counters = self.counters();
        counters.jobs.fetch_add(1, Ordering::Relaxed);
        self.isolation.set(tag);
        if self.registry.settings.timing {
            let started = Instant::now();
            // SAFETY: every JobRef handed out by the queues is executed exactly once.
            unsafe { job.execute() };
            let elapsed = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            counters.busy_ns.fetch_add(elapsed, Ordering::Relaxed);
        } else {
            // SAFETY: as above.
            unsafe { job.execute() };
        }
        self.isolation.set(previous);
        if let (Some(arena), Some(permit)) = (&arena, permit) {
            arena.leave(permit);
        }
    }

    /// Waits for `latch` like [`wait_until`](Self::wait_until), but inside an arena first takes
    /// back job `id` when a worker that could not enter the arena refused it into the overflow
    /// queue. Returns that job, unrun, for the caller to run inline.
    ///
    /// Without this, a member waiting on a refused job would run the oldest overflow jobs
    /// instead, each nested in the wait frame of the previous one; with a busy outside worker
    /// stealing and being refused in a loop, that nesting grows until the stack overflows.
    pub(crate) fn wait_reclaiming<L: Probe + ?Sized>(&self, latch: &L, id: *const ()) -> Option<JobRef> {
        let tag = self.isolation.get();
        // SAFETY: an arena outlives every worker running inside one of its regions.
        let Some(arena) = (tag != 0).then(|| unsafe { arena::from_tag(tag) }).flatten() else {
            self.wait_until(latch);
            return None;
        };
        let mut idle = IdleState::default();
        while !latch.probe() {
            if let Some(job) = arena.reclaim(tag, id) {
                self.end_idle(&mut idle, true);
                return Some(job);
            }
            if let Some(job) = self.find_work_in_region(tag, false) {
                self.end_idle(&mut idle, true);
                self.execute(job);
            } else {
                self.idle_step(&mut idle, &|| latch.probe() || arena.has_overflow_for(tag));
            }
        }
        self.end_idle(&mut idle, false);
        None
    }

    /// Executes other work until `latch` is set.
    pub(crate) fn wait_until<L: Probe + ?Sized>(&self, latch: &L) {
        let mut idle = IdleState::default();
        while !latch.probe() {
            if self.try_batch() {
                self.end_idle(&mut idle, true);
                continue;
            }
            if let Some(job) = self.find_work() {
                self.end_idle(&mut idle, true);
                self.execute(job);
            } else {
                self.idle_step(&mut idle, &|| latch.probe());
            }
        }
        self.end_idle(&mut idle, false);
    }

    /// Leaves the idle state. When the last spinner finds work and more is visible, another
    /// sleeper is woken so there is always someone looking (Go `wakep`).
    #[inline]
    fn end_idle(&self, idle: &mut IdleState, found_work: bool) {
        idle.rounds = 0;
        if idle.spinning {
            idle.spinning = false;
            let sleep = &self.registry.sleep;
            if sleep.stop_spinning() && found_work && sleep.has_sleepers() && self.registry.has_visible_work() {
                sleep.wake_any(&self.registry.nodes[self.node].workers);
            }
        }
    }

    fn idle_step(&self, idle: &mut IdleState, done: &dyn Fn() -> bool) {
        let registry = &self.registry;
        let settings = &registry.settings;
        if idle.rounds == 0 {
            idle.snapshot = registry.sleep.snapshot();
            // Isolated waiters cannot take arbitrary work, so they never count as spinners:
            // notifiers skip wake-ups while a spinner exists.
            idle.spinning = self.isolation.get() == 0 && registry.sleep.try_start_spinning();
            if !idle.spinning {
                idle.rounds = settings.spin_rounds;
            }
        }
        idle.rounds = idle.rounds.saturating_add(1);

        if idle.spinning && idle.rounds <= settings.spin_rounds {
            for _ in 0..(1u32 << idle.rounds.min(6)) {
                hint::spin_loop();
            }
            return;
        }
        if idle.spinning {
            idle.spinning = false;
            registry.sleep.stop_spinning();
        }
        if !settings.park || idle.rounds <= settings.spin_rounds + settings.yield_rounds {
            thread::yield_now();
        } else {
            self.counters().parks.fetch_add(1, Ordering::Relaxed);
            // An isolated waiter cannot run most visible work, so it parks on its latch instead
            // of spinning on foreign jobs; latch setters and local pushes wake it.
            let tag = self.isolation.get();
            // SAFETY: an arena outlives every worker running inside it.
            let arena = unsafe { arena::from_tag(tag) };
            registry.sleep.sleep(self.index, idle.snapshot, settings.park_timeout, || {
                !done()
                    && !registry.terminating()
                    && if tag != 0 {
                        !arena.is_some_and(|a| a.has_overflow_for(tag))
                    } else {
                        !self.has_mail() && !registry.has_visible_work()
                    }
            });
            idle.rounds = 0;
        }
    }
}

fn main_loop(registry: Arc<Registry>, index: usize, deque: LocalDeques) {
    let info = &registry.threads[index];
    if registry.settings.pin_threads
        && let Some(cpu) = info.cpu
    {
        let pinned = topology::pin_current_thread(cpu);
        info.counters.pinned.store(pinned, Ordering::Relaxed);
    } else if registry.nodes.len() > 1 {
        // Without node binding the OS moves workers across sockets freely: a "node 1" worker
        // then runs on node 0, its memory lands on the wrong node, and preferring same-node
        // victims only delays load balancing. Binding to the node's CPU set (not one CPU)
        // keeps the OS free to balance within the node.
        let _ = topology::bind_current_thread_to_cpus(&registry.nodes[info.node].cpus);
    }

    let worker = WorkerThread::new(Arc::clone(&registry), index, deque);
    CURRENT.with(|current| current.set(&worker));
    if let Some(hook) = &registry.on_start
        && let Err(payload) = unwind::halt_unwinding(|| hook(index))
    {
        registry.handle_panic(payload);
    }

    let reserve = registry.is_reserve(index).then(|| index - registry.base_threads);
    let mut idle = IdleState::default();
    loop {
        if let Some(r) = reserve
            && !registry.reserve_active(r)
        {
            worker.end_idle(&mut idle, false);
            if registry.terminating() {
                break;
            }
            let snapshot = registry.sleep.snapshot();
            registry.sleep.sleep(index, snapshot, Duration::from_secs(1), || {
                !registry.reserve_active(r) && !registry.terminating()
            });
            continue;
        }
        if worker.try_batch() {
            worker.end_idle(&mut idle, true);
            continue;
        }
        if let Some(job) = worker.find_work() {
            worker.end_idle(&mut idle, true);
            worker.execute(job);
            continue;
        }
        if registry.terminating() {
            // The flag is stored after every push that happened before the pool was
            // dropped, so having seen it, one more search finds any job pushed between the
            // search above and the flag check. Without it such a job would be leaked: never
            // run and never dropped.
            if worker.try_batch() {
                continue;
            }
            if let Some(job) = worker.find_work() {
                worker.execute(job);
                continue;
            }
            break;
        }
        worker.idle_step(&mut idle, &|| registry.terminating());
    }
    worker.end_idle(&mut idle, false);

    if let Some(hook) = &registry.on_stop
        && let Err(payload) = unwind::halt_unwinding(|| hook(index))
    {
        registry.handle_panic(payload);
    }
    CURRENT.with(|current| current.set(ptr::null()));
    drop(worker);
    registry.note_stopped();
}

/// Runs `func` in an isolation region (oneTBB `this_task_arena::isolate`).
///
/// While a thread waits inside the region (in `join`, `scope` or a parallel iterator), it only
/// executes work forked from that region. Without isolation a waiting thread may pick up an
/// unrelated outer job, which can re-enter a lock it already holds, read thread-local state
/// meant for a different task, or nest stack frames without bound.
///
/// Runs on the current pool, or the global pool when called outside one.
pub fn isolate<F, R>(func: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    in_worker(|worker, _| worker.isolated(func))
}

/// Marks a blocking section inside a pool job (ForkJoinPool `managedBlock`).
///
/// While `func` blocks (a lock, a channel receive, synchronous I/O), a reserve worker is
/// activated so the pool keeps its full parallelism. Reserves start lazily on first use and
/// park again when the blocking section ends. Outside a worker this just calls `func`.
pub fn blocking<F, R>(func: F) -> R
where
    F: FnOnce() -> R,
{
    let current = WorkerThread::current();
    if current.is_null() {
        return func();
    }
    // SAFETY: non-null pointer refers to the live WorkerThread of this OS thread.
    let worker = unsafe { &*current };
    if worker.registry.reserves.is_empty() {
        return func();
    }
    worker.counters().blocking.fetch_add(1, Ordering::Relaxed);
    worker.registry.begin_blocking();
    let result = unwind::halt_unwinding(func);
    worker.registry.end_blocking();
    match result {
        Ok(value) => value,
        Err(payload) => unwind::resume_unwinding(payload),
    }
}

/// Handle to a worker thread that can be used to wake it from another thread.
#[derive(Clone)]
pub struct WorkerHandle {
    registry: Arc<Registry>,
    index: usize,
}

impl WorkerHandle {
    pub fn index(&self) -> usize {
        self.index
    }

    /// Wakes the worker if it is parked; cheap when it is not.
    pub fn wake(&self) {
        self.registry.sleep.wake_specific(self.index);
    }
}

impl fmt::Debug for WorkerHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkerHandle").field("index", &self.index).finish()
    }
}

/// Handle to the worker executing the current thread, if any.
pub fn current_worker() -> Option<WorkerHandle> {
    let current = WorkerThread::current();
    if current.is_null() {
        return None;
    }
    // SAFETY: non-null pointer refers to the live WorkerThread of this OS thread.
    let worker = unsafe { &*current };
    Some(WorkerHandle { registry: Arc::clone(&worker.registry), index: worker.index })
}

/// Executes pool work on the current worker until `done` returns true.
///
/// Returns `false` without doing anything when called outside a worker thread. Whoever
/// makes `done` true must call [`WorkerHandle::wake`] on the waiting worker so a parked
/// worker re-evaluates the condition promptly.
pub fn help_until<F: Fn() -> bool>(done: F) -> bool {
    let current = WorkerThread::current();
    if current.is_null() {
        return false;
    }
    // SAFETY: non-null pointer refers to the live WorkerThread of this OS thread.
    unsafe { (*current).wait_until(&FnProbe(done)) };
    true
}

#[cfg(test)]
mod tests {
    use super::coprime_stride;

    #[test]
    fn coprime_stride_visits_every_victim_once() {
        for n in 1..64usize {
            for seed in [0u64, 1, 7, 12345, u64::MAX >> 1] {
                let stride = coprime_stride(n, seed);
                let mut seen = vec![false; n];
                let mut p = (seed as usize) % n;
                for _ in 0..n {
                    assert!(!seen[p], "n {n} stride {stride}");
                    seen[p] = true;
                    p = (p + stride) % n;
                }
            }
        }
    }
}
