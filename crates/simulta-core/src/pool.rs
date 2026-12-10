// File: simulta/crates/simulta-core/src/pool.rs
use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;
use std::io;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use crate::arena::{Arena, ArenaBuilder};
use crate::join;
use crate::metrics::{PoolMetrics, WorkerMetrics};
use crate::registry::{
    self, BroadcastContext, PanicHandler, Placement, Priority, Registry, RegistryParams, RuntimeSettings, Spawner,
    StartError, ThreadBuilder, WorkerHook, WorkerThread, Yield,
};
use crate::scope::{Scope, ScopeBuilder, ScopeFifo};
use crate::topology::{CoreKind, Cpu, Topology};
use crate::unwind::Payload;

const MAX_THREADS: usize = 4096;
const ENV_THREADS: [&str; 2] = ["SIMULTA_NUM_THREADS", "RAYON_NUM_THREADS"];

/// Which NUMA nodes the pool spans.
///
/// TODO: NUMA placement does not yet deliver consistent performance gains.
/// Thread placement alone is insufficient because: (1) data slices are allocated on
/// whichever node runs first, not necessarily the node whose threads will process them,
/// and (2) work stealing moves tasks across nodes, breaking any locality the placement
/// established. Benchmarked on a 2-socket Xeon X5690 (2 NUMA nodes, 24 threads):
/// NumaPolicy::Auto showed no reliable improvement over Disabled.
///
/// To make this work, simulta would need NUMA-aware allocation (e.g. per-node arenas
/// that pin data to the same node as the threads processing it). Until then, the
/// detection and placement code is correct and functional but the performance benefit
/// is not proven. Defaults to Disabled.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum NumaPolicy {
    /// Use every node that has allowed CPUs, with node-local queues and distance-ordered stealing.
    Auto,
    /// Treat the machine as a single node.
    #[default]
    Disabled,
    /// Restrict the pool to the given operating system node ids.
    Nodes(Vec<usize>),
}

/// How workers are laid out over CPUs when there are fewer workers than CPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "config", derive(serde::Deserialize))]
#[cfg_attr(feature = "config", serde(rename_all = "snake_case"))]
pub enum PlacementStrategy {
    /// Fill one node before using the next (best cache and memory locality).
    #[default]
    Compact,
    /// Round-robin across nodes (best aggregate memory bandwidth).
    Spread,
}

/// Which core classes of a hybrid processor the pool may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "config", derive(serde::Deserialize))]
#[cfg_attr(feature = "config", serde(rename_all = "snake_case"))]
pub enum CoreFilter {
    /// All cores; performance cores are filled first.
    #[default]
    All,
    /// Performance cores only (cores of unknown class count as performance cores).
    Performance,
    /// Efficiency cores only, e.g. for background pools.
    Efficiency,
}

impl CoreFilter {
    fn accepts(self, kind: CoreKind) -> bool {
        match self {
            CoreFilter::All => true,
            CoreFilter::Performance => !kind.is_efficiency(),
            CoreFilter::Efficiency => kind.is_efficiency(),
        }
    }
}

/// Idle policy: spin, then yield, then park.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdleConfig {
    /// Rounds of exponential busy-spinning (up to 64 spin hints per round).
    pub spin_rounds: u32,
    /// Rounds of `thread::yield_now` after spinning.
    pub yield_rounds: u32,
    /// Whether idle workers park. When false, workers never sleep (busy-poll mode).
    pub park: bool,
    /// Upper bound on a single park; a safety net against missed wake-ups.
    pub park_timeout: Duration,
}

impl IdleConfig {
    pub const fn balanced() -> Self {
        IdleConfig { spin_rounds: 32, yield_rounds: 64, park: true, park_timeout: Duration::from_millis(100) }
    }

    /// Never parks; burns CPU to minimise wake-up latency. Pair with pinning and isolated cores.
    pub const fn low_latency() -> Self {
        IdleConfig { spin_rounds: 1024, yield_rounds: 0, park: false, park_timeout: Duration::from_millis(1) }
    }

    pub const fn power_saving() -> Self {
        IdleConfig { spin_rounds: 4, yield_rounds: 2, park: true, park_timeout: Duration::from_millis(500) }
    }
}

impl Default for IdleConfig {
    fn default() -> Self {
        Self::balanced()
    }
}

/// Errors raised while building a pool.
#[derive(Debug)]
pub enum BuildError {
    GlobalPoolAlreadyInitialized,
    /// `use_current_thread` was requested on a thread that already belongs to a pool.
    CurrentThreadAlreadyInPool,
    NoMatchingNumaNodes(Vec<usize>),
    InvalidConfig(String),
    Io(io::Error),
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BuildError::GlobalPoolAlreadyInitialized => f.write_str("the global thread pool is already initialized"),
            BuildError::CurrentThreadAlreadyInPool => {
                f.write_str("the current thread is already part of a pool and cannot become a worker of another")
            }
            BuildError::NoMatchingNumaNodes(ids) => {
                write!(f, "none of the requested NUMA nodes {ids:?} has allowed CPUs")
            }
            BuildError::InvalidConfig(msg) => write!(f, "invalid pool configuration: {msg}"),
            BuildError::Io(err) => write!(f, "failed to spawn worker thread: {err}"),
        }
    }
}

impl Error for BuildError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            BuildError::Io(err) => Some(err),
            _ => None,
        }
    }
}

/// Builder for [`ThreadPool`] and the global pool.
pub struct ThreadPoolBuilder {
    num_threads: Option<usize>,
    numa: NumaPolicy,
    placement: PlacementStrategy,
    pin_threads: bool,
    physical_cores_only: bool,
    thread_name: Option<Box<dyn FnMut(usize) -> String>>,
    stack_size: Option<usize>,
    idle: IdleConfig,
    timing: bool,
    starvation_interval: u32,
    max_spinning: usize,
    cores: CoreFilter,
    reserves: Option<usize>,
    external_spin: Duration,
    panic_handler: Option<Box<PanicHandler>>,
    topology: Option<Topology>,
    on_start: Option<WorkerHook>,
    on_stop: Option<WorkerHook>,
    arena_policy: Option<Arc<dyn crate::arena::ArenaPolicy>>,
    breadth_first: bool,
    use_current_thread: bool,
}

impl Default for ThreadPoolBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for ThreadPoolBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadPoolBuilder")
            .field("num_threads", &self.num_threads)
            .field("numa", &self.numa)
            .field("placement", &self.placement)
            .field("pin_threads", &self.pin_threads)
            .field("physical_cores_only", &self.physical_cores_only)
            .field("stack_size", &self.stack_size)
            .field("idle", &self.idle)
            .field("timing", &self.timing)
            .field("starvation_interval", &self.starvation_interval)
            .field("max_spinning", &self.max_spinning)
            .field("cores", &self.cores)
            .field("reserves", &self.reserves)
            .finish_non_exhaustive()
    }
}

impl ThreadPoolBuilder {
    pub fn new() -> Self {
        ThreadPoolBuilder {
            num_threads: None,
            numa: numa_from_env(),
            placement: PlacementStrategy::Compact,
            pin_threads: false,
            physical_cores_only: false,
            thread_name: None,
            stack_size: None,
            idle: IdleConfig::balanced(),
            timing: false,
            starvation_interval: 64,
            max_spinning: 0,
            cores: CoreFilter::All,
            reserves: None,
            external_spin: Duration::from_micros(50),
            panic_handler: None,
            topology: None,
            on_start: None,
            on_stop: None,
            arena_policy: None,
            breadth_first: false,
            use_current_thread: false,
        }
    }

    /// Local deques hand out their oldest job first instead of the newest. Rarely faster;
    /// mainly for workloads ported from rayon's `breadth_first`.
    #[must_use]
    pub fn breadth_first(mut self, enabled: bool) -> Self {
        self.breadth_first = enabled;
        self
    }

    /// The building thread becomes worker 0 instead of a new thread. It takes part in the
    /// pool's work only while it waits inside the pool (`install`, `join`, `scope`, ...),
    /// and stays registered with the pool for the rest of its life.
    #[must_use]
    pub fn use_current_thread(mut self, enabled: bool) -> Self {
        self.use_current_thread = enabled;
        self
    }

    /// Builds the pool, starting each worker thread through `spawner` instead of
    /// `std::thread::spawn`. `spawner` receives a [`ThreadBuilder`] and must call
    /// [`ThreadBuilder::run`] on a new thread.
    ///
    /// # Errors
    /// As [`build`](Self::build), plus any error returned by `spawner`.
    pub fn build_with_spawner<S>(self, mut spawner: S) -> Result<ThreadPool, BuildError>
    where
        S: FnMut(ThreadBuilder) -> io::Result<()>,
    {
        Ok(ThreadPool { registry: self.build_registry_with(Some(&mut spawner))? })
    }

    /// Builds the global pool with a custom thread spawner.
    ///
    /// # Errors
    /// As [`build_global`](Self::build_global), plus any error returned by `spawner`.
    pub fn build_global_with_spawner<S>(self, mut spawner: S) -> Result<(), BuildError>
    where
        S: FnMut(ThreadBuilder) -> io::Result<()>,
    {
        let registry = self.build_registry_with(Some(&mut spawner))?;
        registry::set_global(registry).map_err(|unused| {
            unused.terminate();
            BuildError::GlobalPoolAlreadyInitialized
        })
    }

    /// Runs `with_pool` with a pool whose workers are scoped threads, each started through
    /// `wrapper` (which must call [`ThreadBuilder::run`]). Workers may therefore borrow from
    /// the caller's stack, for example thread-local state set up by `wrapper`. Returns once
    /// `with_pool` has returned and every worker has exited.
    ///
    /// # Errors
    /// As [`build`](Self::build), or a thread spawn failure.
    pub fn build_scoped<W, F, R>(self, wrapper: W, with_pool: F) -> Result<R, BuildError>
    where
        W: Fn(ThreadBuilder) + Sync,
        F: FnOnce(&ThreadPool) -> R,
    {
        std::thread::scope(|scope| {
            let wrapper = &wrapper;
            let pool = self.build_with_spawner(|builder: ThreadBuilder| {
                let mut thread = std::thread::Builder::new().name(builder.name().to_owned());
                if let Some(size) = builder.stack_size() {
                    thread = thread.stack_size(size);
                }
                thread.spawn_scoped(scope, move || wrapper(builder)).map(drop)
            })?;
            let result = crate::unwind::halt_unwinding(|| with_pool(&pool));
            let registry = Arc::clone(&pool.registry);
            drop(pool);
            registry.wait_until_stopped();
            match result {
                Ok(value) => Ok(value),
                Err(payload) => crate::unwind::resume_unwinding(payload),
            }
        })
    }

    /// Number of workers. Zero means automatic (environment, then allowed CPU count).
    pub fn num_threads(mut self, n: usize) -> Self {
        self.num_threads = (n > 0).then_some(n);
        self
    }

    pub fn numa(mut self, policy: NumaPolicy) -> Self {
        self.numa = policy;
        self
    }

    pub fn placement(mut self, strategy: PlacementStrategy) -> Self {
        self.placement = strategy;
        self
    }

    /// Pins each worker to its assigned CPU.
    pub fn pin_threads(mut self, pin: bool) -> Self {
        self.pin_threads = pin;
        self
    }

    /// Uses one logical CPU per physical core (ignores SMT siblings) when sizing and placing.
    pub fn physical_cores_only(mut self, enabled: bool) -> Self {
        self.physical_cores_only = enabled;
        self
    }

    pub fn thread_name<F>(mut self, name: F) -> Self
    where
        F: FnMut(usize) -> String + 'static,
    {
        self.thread_name = Some(Box::new(name));
        self
    }

    pub fn stack_size(mut self, bytes: usize) -> Self {
        self.stack_size = Some(bytes);
        self
    }

    pub fn idle(mut self, idle: IdleConfig) -> Self {
        self.idle = idle;
        self
    }

    /// Records per-job busy time and lane wait latency (adds two clock reads per job).
    pub fn timing(mut self, enabled: bool) -> Self {
        self.timing = enabled;
        self
    }

    /// Every `n` work searches a worker checks the low lane first.
    pub fn starvation_interval(mut self, n: u32) -> Self {
        self.starvation_interval = n.max(1);
        self
    }

    /// Maximum compensation workers started by [`crate::blocking`] (default: one per worker,
    /// at most 256). They start lazily, so unused reserves cost no threads. 0 disables.
    pub fn reserve_threads(mut self, n: usize) -> Self {
        self.reserves = Some(n.min(MAX_THREADS));
        self
    }

    /// How long a thread outside the pool spins waiting for a result before sleeping
    /// (default 50 us; 0 disables). Spinning only happens when that thread's recent calls
    /// finished within the budget. Raise it (e.g. to 50 us) when callers have spare cores
    /// and call into the pool with many short operations; keep it low on small machines,
    /// where a spinning caller competes with the workers for CPU time.
    pub fn external_spin(mut self, budget: Duration) -> Self {
        self.external_spin = budget.min(Duration::from_millis(10));
        self
    }

    /// Restricts the pool to a core class on hybrid processors.
    pub fn cores(mut self, filter: CoreFilter) -> Self {
        self.cores = filter;
        self
    }

    /// Maximum idle workers spinning at once (0 = half the workers, at least one).
    /// Ignored when parking is disabled: then every idle worker spins.
    pub fn max_spinning(mut self, n: usize) -> Self {
        self.max_spinning = n;
        self
    }

    pub fn panic_handler<H>(mut self, handler: H) -> Self
    where
        H: Fn(Payload) + Send + Sync + 'static,
    {
        self.panic_handler = Some(Box::new(handler));
        self
    }

    /// Called on each worker thread (with its index) when it starts, before it runs any job;
    /// reserve workers call it when first activated. For per-worker setup such as thread-local
    /// buffers or one sandbox instance per worker. Panics go to the panic handler.
    pub fn on_worker_start<H>(mut self, hook: H) -> Self
    where
        H: Fn(usize) + Send + Sync + 'static,
    {
        self.on_start = Some(Arc::new(hook));
        self
    }

    /// Called on each worker thread (with its index) after it stops running jobs, when the
    /// pool shuts down. Panics go to the panic handler.
    pub fn on_worker_stop<H>(mut self, hook: H) -> Self
    where
        H: Fn(usize) + Send + Sync + 'static,
    {
        self.on_stop = Some(Arc::new(hook));
        self
    }

    /// Admission control for the pool's arenas beyond each arena's own limit; see
    /// [`crate::ArenaPolicy`].
    pub fn arena_policy(mut self, policy: Arc<dyn crate::arena::ArenaPolicy>) -> Self {
        self.arena_policy = Some(policy);
        self
    }

    /// Overrides topology detection (for tests or simulated NUMA layouts).
    pub fn topology(mut self, topology: Topology) -> Self {
        self.topology = Some(topology);
        self
    }

    pub fn build(self) -> Result<ThreadPool, BuildError> {
        Ok(ThreadPool { registry: self.build_registry()? })
    }

    /// Initializes the global pool. Fails if it was already initialized (explicitly or lazily).
    pub fn build_global(self) -> Result<(), BuildError> {
        let registry = self.build_registry()?;
        registry::set_global(registry).map_err(|unused| {
            unused.terminate();
            BuildError::GlobalPoolAlreadyInitialized
        })
    }

    pub(crate) fn build_registry(self) -> Result<Arc<Registry>, BuildError> {
        self.build_registry_with(None)
    }

    fn build_registry_with(self, spawner: Option<Spawner<'_>>) -> Result<Arc<Registry>, BuildError> {
        let topology = self.topology.clone().unwrap_or_else(Topology::detect);
        let mut groups = self.cpu_groups(&topology)?;
        groups.retain(|(_, cpus)| !cpus.is_empty());
        if groups.is_empty() && self.cores != CoreFilter::All {
            return Err(BuildError::InvalidConfig(format!("no allowed CPUs match core filter {:?}", self.cores)));
        }
        let efficient: BTreeSet<usize> = topology
            .nodes()
            .iter()
            .flat_map(|n| n.cpus.iter())
            .filter(|c| c.kind.is_efficiency())
            .map(|c| c.id)
            .collect();

        let sequence: Vec<(usize, Option<usize>)> =
            if groups.is_empty() { vec![(0, None)] } else { order_cpus(&groups, self.placement) };
        let available = sequence.len();

        let num_threads = self.num_threads.or_else(threads_from_env).unwrap_or(available).max(1);
        if num_threads > MAX_THREADS {
            return Err(BuildError::InvalidConfig(format!(
                "num_threads {num_threads} exceeds the limit of {MAX_THREADS}"
            )));
        }

        let raw: Vec<(usize, Option<usize>)> = (0..num_threads).map(|i| sequence[i % available]).collect();
        let used: Vec<usize> = raw.iter().map(|(g, _)| *g).collect::<BTreeSet<_>>().into_iter().collect();
        let node_os_ids: Vec<usize> = used.iter().map(|&g| groups.get(g).map_or(0, |(os_id, _)| *os_id)).collect();
        let node_cpus: Vec<Vec<usize>> =
            used.iter().map(|&g| groups.get(g).map(|(_, cpus)| cpus.clone()).unwrap_or_default()).collect();
        let placements: Vec<Placement> = raw
            .iter()
            .map(|(g, cpu)| Placement {
                node: used.iter().position(|u| u == g).unwrap_or(0),
                cpu: *cpu,
                efficient: cpu.is_some_and(|c| efficient.contains(&c)),
            })
            .collect();

        let steal_order: Vec<Vec<usize>> = (0..node_os_ids.len())
            .map(|a| {
                let mut others: Vec<usize> = (0..node_os_ids.len()).filter(|&b| b != a).collect();
                others.sort_by_key(|&b| (topology.distance(node_os_ids[a], node_os_ids[b]), b));
                others
            })
            .collect();

        let settings = RuntimeSettings {
            spin_rounds: self.idle.spin_rounds,
            yield_rounds: self.idle.yield_rounds,
            park: self.idle.park,
            park_timeout: self.idle.park_timeout.max(Duration::from_micros(50)),
            timing: self.timing,
            starvation_interval: self.starvation_interval.max(1),
            pin_threads: self.pin_threads,
            external_spin_ns: u64::try_from(self.external_spin.as_nanos()).unwrap_or(u64::MAX),
            max_spinning: if self.max_spinning == 0 { (num_threads / 2).max(1) } else { self.max_spinning },
        };

        let thread_name = self.thread_name.unwrap_or_else(|| Box::new(|i| format!("simulta-worker-{i}")));

        Registry::start(
            RegistryParams {
                placements,
                node_os_ids,
                node_cpus,
                steal_order,
                settings,
                panic_handler: self.panic_handler,
                thread_name,
                stack_size: self.stack_size,
                reserves: self.reserves.unwrap_or(num_threads.min(256)),
                on_start: self.on_start,
                on_stop: self.on_stop,
                arena_policy: self.arena_policy,
                breadth_first: self.breadth_first,
                use_current_thread: self.use_current_thread,
            },
            spawner,
        )
        .map_err(|err| match err {
            StartError::Io(err) => BuildError::Io(err),
            StartError::CurrentThreadAlreadyInPool => BuildError::CurrentThreadAlreadyInPool,
        })
    }

    fn cpu_groups(&self, topology: &Topology) -> Result<Vec<(usize, Vec<usize>)>, BuildError> {
        let filter = |cpus: &[Cpu]| -> Vec<usize> {
            let mut seen = BTreeSet::new();
            let mut kept: Vec<&Cpu> = cpus
                .iter()
                .filter(|c| self.cores.accepts(c.kind))
                .filter(|c| {
                    !self.physical_cores_only
                        || match (c.package_id, c.core_id) {
                            (Some(p), Some(core)) => seen.insert((p, core)),
                            _ => true,
                        }
                })
                .collect();
            // Performance cores first, so pools smaller than the machine land on them.
            kept.sort_by_key(|c| (c.kind.is_efficiency(), c.id));
            kept.into_iter().map(|c| c.id).collect()
        };

        Ok(match &self.numa {
            NumaPolicy::Disabled => {
                let mut all: Vec<Cpu> = topology.nodes().iter().flat_map(|n| n.cpus.iter().copied()).collect();
                all.sort_by_key(|c| c.id);
                vec![(0, filter(&all))]
            }
            NumaPolicy::Auto => topology.nodes().iter().map(|n| (n.id, filter(&n.cpus))).collect(),
            NumaPolicy::Nodes(ids) => {
                let groups: Vec<(usize, Vec<usize>)> = topology
                    .nodes()
                    .iter()
                    .filter(|n| ids.contains(&n.id))
                    .map(|n| (n.id, filter(&n.cpus)))
                    .filter(|(_, cpus)| !cpus.is_empty())
                    .collect();
                if groups.is_empty() {
                    return Err(BuildError::NoMatchingNumaNodes(ids.clone()));
                }
                groups
            }
        })
    }
}

fn order_cpus(groups: &[(usize, Vec<usize>)], strategy: PlacementStrategy) -> Vec<(usize, Option<usize>)> {
    match strategy {
        PlacementStrategy::Compact => {
            groups.iter().enumerate().flat_map(|(g, (_, cpus))| cpus.iter().map(move |&c| (g, Some(c)))).collect()
        }
        PlacementStrategy::Spread => {
            let longest = groups.iter().map(|(_, c)| c.len()).max().unwrap_or(0);
            (0..longest)
                .flat_map(|i| {
                    groups.iter().enumerate().filter_map(move |(g, (_, cpus))| cpus.get(i).map(|&c| (g, Some(c))))
                })
                .collect()
        }
    }
}

/// `SIMULTA_NUMA=auto` (or `on` / `1`) enables NUMA-aware placement; the default is
/// [`NumaPolicy::Disabled`]. An explicit [`ThreadPoolBuilder::numa`] call still wins.
fn numa_from_env() -> NumaPolicy {
    match std::env::var("SIMULTA_NUMA") {
        Ok(v) if matches!(v.trim().to_ascii_lowercase().as_str(), "auto" | "on" | "1") => NumaPolicy::Auto,
        _ => NumaPolicy::Disabled,
    }
}

fn threads_from_env() -> Option<usize> {
    ENV_THREADS.iter().find_map(|key| {
        std::env::var(key).ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0 && n <= MAX_THREADS)
    })
}

/// Where a worker runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerPlacement {
    pub index: usize,
    /// Pool-local node index.
    pub node: usize,
    /// Operating system NUMA node id.
    pub numa_node_id: usize,
    pub cpu: Option<usize>,
    pub pinned: bool,
    /// Runs on an efficiency core of a hybrid processor.
    pub efficiency_core: bool,
    /// Compensation worker (see [`crate::blocking`]).
    pub reserve: bool,
}

/// A work-stealing thread pool. Dropping it lets workers exit once queued work is drained.
pub struct ThreadPool {
    registry: Arc<Registry>,
}

impl fmt::Debug for ThreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadPool")
            .field("num_threads", &self.registry.num_threads())
            .field("nodes", &self.registry.nodes.len())
            .finish()
    }
}

impl ThreadPool {
    pub fn new() -> Result<ThreadPool, BuildError> {
        ThreadPoolBuilder::new().build()
    }

    /// Runs `op` inside the pool; `join`, `scope` and parallel iterators called from `op`
    /// use this pool.
    pub fn install<OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce() -> R + Send,
        R: Send,
    {
        self.install_with(Priority::Normal, op)
    }

    /// Like [`install`](Self::install), entering through a specific priority lane.
    pub fn install_with<OP, R>(&self, priority: Priority, op: OP) -> R
    where
        OP: FnOnce() -> R + Send,
        R: Send,
    {
        #[cfg(feature = "tracing")]
        let _span = tracing::trace_span!("simulta.install", ?priority).entered();
        self.registry.in_worker(priority, |_, _| op())
    }

    pub fn join<A, B, RA, RB>(&self, oper_a: A, oper_b: B) -> (RA, RB)
    where
        A: FnOnce() -> RA + Send,
        B: FnOnce() -> RB + Send,
        RA: Send,
        RB: Send,
    {
        self.install(|| join::join(oper_a, oper_b))
    }

    pub fn scope<'scope, OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce(&Scope<'scope>) -> R + Send,
        R: Send,
    {
        self.scope_builder().scope(op)
    }

    /// A [`ScopeBuilder`] for scopes on this pool.
    pub fn scope_builder(&self) -> ScopeBuilder {
        ScopeBuilder::on_registry(Arc::clone(&self.registry))
    }

    /// A scope on this pool whose spawns from the same worker start in spawn order.
    pub fn scope_fifo<'scope, OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce(&ScopeFifo<'scope>) -> R + Send,
        R: Send,
    {
        self.scope_builder().scope_fifo(op)
    }

    /// A scope whose body runs on the calling thread and whose spawns run on this pool.
    pub fn in_place_scope<'scope, OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce(&Scope<'scope>) -> R,
    {
        self.scope_builder().in_place_scope(op)
    }

    /// FIFO variant of [`in_place_scope`](Self::in_place_scope).
    pub fn in_place_scope_fifo<'scope, OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce(&ScopeFifo<'scope>) -> R,
    {
        self.scope_builder().in_place_scope_fifo(op)
    }

    /// Spawns `func`; jobs spawned this way by the same thread start in spawn order.
    pub fn spawn_fifo<F>(&self, func: F)
    where
        F: FnOnce() + Send + 'static,
    {
        self.registry.spawn_fifo(func);
    }

    /// Runs `op` once on every worker and returns the results in worker order. A panic in
    /// any call is re-raised after all of them finished.
    pub fn broadcast<OP, R>(&self, op: OP) -> Vec<R>
    where
        OP: Fn(BroadcastContext<'_>) -> R + Sync,
        R: Send,
    {
        self.registry.broadcast(op)
    }

    /// Runs `op` once on every worker without waiting; panics go to the panic handler.
    pub fn spawn_broadcast<OP>(&self, op: OP)
    where
        OP: Fn(BroadcastContext<'_>) + Send + Sync + 'static,
    {
        self.registry.spawn_broadcast(op);
    }

    /// Whether the calling worker of this pool has jobs in its own deque; `None` outside
    /// this pool.
    pub fn current_thread_has_pending_tasks(&self) -> Option<bool> {
        self.local_worker().map(WorkerThread::has_pending_tasks)
    }

    /// Runs one pending job if the caller is a worker of this pool; `None` otherwise.
    pub fn yield_now(&self) -> Option<Yield> {
        self.local_worker().map(WorkerThread::yield_now)
    }

    /// Runs one job from the calling worker's own queues; `None` outside this pool.
    pub fn yield_local(&self) -> Option<Yield> {
        self.local_worker().map(WorkerThread::yield_local)
    }

    /// Terminates the pool and blocks until every worker thread has exited (queued work is
    /// finished first).
    ///
    /// # Panics
    /// If called from a worker of this pool, which would wait for itself.
    pub fn shutdown_and_wait(self) {
        assert!(self.local_worker().is_none(), "shutdown_and_wait called from a worker of the same pool");
        let registry = Arc::clone(&self.registry);
        drop(self);
        registry.wait_until_stopped();
    }

    fn local_worker(&self) -> Option<&WorkerThread> {
        let current = WorkerThread::current();
        // SAFETY: a non-null pointer refers to the live WorkerThread of this OS thread.
        unsafe { current.as_ref() }.filter(|worker| Arc::ptr_eq(&worker.registry, &self.registry))
    }

    pub fn spawn<F>(&self, func: F)
    where
        F: FnOnce() + Send + 'static,
    {
        self.registry.spawn(Priority::Normal, None, func);
    }

    /// Creates an arena on this pool executed by at most `max_concurrency` workers at once.
    pub fn arena(&self, max_concurrency: usize) -> Arena {
        Arena::new(Arc::clone(&self.registry), max_concurrency, Priority::Normal)
    }

    /// Arena with metering options (CPU time, label) and priority.
    pub fn arena_builder(&self, max_concurrency: usize) -> ArenaBuilder {
        ArenaBuilder::new(Arc::clone(&self.registry), max_concurrency)
    }

    /// Like [`arena`](Self::arena); work entering from outside the pool uses `priority`.
    pub fn arena_with_priority(&self, max_concurrency: usize, priority: Priority) -> Arena {
        Arena::new(Arc::clone(&self.registry), max_concurrency, priority)
    }

    pub fn spawn_with<F>(&self, priority: Priority, func: F)
    where
        F: FnOnce() + Send + 'static,
    {
        self.registry.spawn(priority, None, func);
    }

    /// Spawns onto the lanes of a pool-local node index (taken modulo the node count).
    pub fn spawn_on_node<F>(&self, node: usize, priority: Priority, func: F)
    where
        F: FnOnce() + Send + 'static,
    {
        self.registry.spawn(priority, Some(node), func);
    }

    pub fn current_num_threads(&self) -> usize {
        self.registry.num_threads()
    }

    /// Index of the current worker if the caller runs on this pool.
    pub(crate) fn registry(&self) -> &Arc<Registry> {
        &self.registry
    }

    /// Snapshots of every live arena of this pool, for metrics export and billing. Nested
    /// arenas follow their parent and carry its id in `parent`.
    pub fn arena_snapshots(&self) -> Vec<crate::ArenaSnapshot> {
        self.registry.shares.snapshots()
    }

    /// Prometheus text for the pool's workers followed by every live arena and its operators.
    /// The arena policy installed with [`ThreadPoolBuilder::arena_policy`], if any.
    pub fn arena_policy(&self) -> Option<&Arc<dyn crate::arena::ArenaPolicy>> {
        self.registry.arena_policy.as_ref()
    }

    pub fn to_prometheus(&self, prefix: &str) -> String {
        let mut out = self.metrics().to_prometheus(prefix);
        out.push_str(&crate::metrics::arenas_to_prometheus(prefix, &self.arena_snapshots()));
        out
    }

    /// Per-worker values for this pool; see [`WorkerLocal`](crate::WorkerLocal).
    pub fn worker_local<T, F: Fn() -> T>(&self, init: F) -> crate::WorkerLocal<T, F> {
        crate::WorkerLocal::new(self, init)
    }

    pub fn current_thread_index(&self) -> Option<usize> {
        let current = WorkerThread::current();
        if current.is_null() {
            return None;
        }
        // SAFETY: non-null pointer refers to the live WorkerThread of this OS thread.
        unsafe { Arc::ptr_eq(&(*current).registry, &self.registry).then_some((*current).index) }
    }

    pub fn num_nodes(&self) -> usize {
        self.registry.nodes.len()
    }

    /// Placement of the regular workers (reserves appear in [`ThreadPool::metrics`]).
    pub fn placements(&self) -> Vec<WorkerPlacement> {
        self.registry
            .threads
            .iter()
            .take(self.registry.num_threads())
            .enumerate()
            .map(|(index, t)| WorkerPlacement {
                index,
                node: t.node,
                numa_node_id: self.registry.nodes[t.node].os_id,
                cpu: t.cpu,
                pinned: t.counters.pinned.load(Ordering::Relaxed),
                efficiency_core: t.efficient,
                reserve: self.registry.is_reserve(index),
            })
            .collect()
    }

    pub fn metrics(&self) -> PoolMetrics {
        collect_metrics(&self.registry)
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.registry.terminate();
    }
}

fn collect_metrics(registry: &Registry) -> PoolMetrics {
    let workers = registry
        .threads
        .iter()
        .enumerate()
        .map(|(index, t)| {
            let c = &t.counters;
            WorkerMetrics {
                index,
                node: t.node,
                numa_node_id: registry.nodes[t.node].os_id,
                cpu: t.cpu,
                pinned: c.pinned.load(Ordering::Relaxed),
                jobs: c.jobs.load(Ordering::Relaxed),
                local_pops: c.local_pops.load(Ordering::Relaxed),
                steals_local: c.steals_local.load(Ordering::Relaxed),
                steals_remote: c.steals_remote.load(Ordering::Relaxed),
                injected_high: c.injected[Priority::High.index()].load(Ordering::Relaxed),
                injected_normal: c.injected[Priority::Normal.index()].load(Ordering::Relaxed),
                injected_low: c.injected[Priority::Low.index()].load(Ordering::Relaxed),
                parks: c.parks.load(Ordering::Relaxed),
                reinjected: c.reinjected.load(Ordering::Relaxed),
                batches: c.batches.load(Ordering::Relaxed),
                blocking: c.blocking.load(Ordering::Relaxed),
                reserve: registry.is_reserve(index),
                busy_ns: c.busy_ns.load(Ordering::Relaxed),
            }
        })
        .collect();
    PoolMetrics {
        workers,
        injection_latency: registry.inject_latency.snapshot(),
        spawn_panics: registry.spawn_panics.load(Ordering::Relaxed),
        uptime: registry.epoch.elapsed(),
        timing_enabled: registry.settings.timing,
    }
}

/// Metrics of the global pool.
pub fn global_metrics() -> PoolMetrics {
    collect_metrics(registry::global())
}

/// Number of workers in the current pool (or the global pool outside any pool).
pub fn current_num_threads() -> usize {
    let current = WorkerThread::current();
    if current.is_null() {
        registry::global().num_threads()
    } else {
        // SAFETY: non-null pointer refers to the live WorkerThread of this OS thread.
        unsafe { (*current).registry.num_threads() }
    }
}

/// Upper bound on the number of workers a pool can have.
pub fn max_num_threads() -> usize {
    MAX_THREADS
}

fn current_worker_thread() -> Option<&'static WorkerThread> {
    let current = WorkerThread::current();
    // SAFETY: a non-null pointer refers to the WorkerThread of this OS thread, which lives as
    // long as the thread is a worker; callers use it only for the duration of the call.
    unsafe { current.as_ref() }
}

/// Whether the calling worker has jobs in its own deque; `None` outside every pool.
pub fn current_thread_has_pending_tasks() -> Option<bool> {
    current_worker_thread().map(WorkerThread::has_pending_tasks)
}

/// Runs one pending job of the current pool if the caller is a worker; `None` otherwise.
/// Useful to keep a worker productive while it polls for something.
pub fn yield_now() -> Option<Yield> {
    current_worker_thread().map(WorkerThread::yield_now)
}

/// Runs one job from the calling worker's own queues; `None` outside every pool.
pub fn yield_local() -> Option<Yield> {
    current_worker_thread().map(WorkerThread::yield_local)
}

/// Runs `op` once on every worker of the current pool (or the global pool) and returns the
/// results in worker order.
pub fn broadcast<OP, R>(op: OP) -> Vec<R>
where
    OP: Fn(BroadcastContext<'_>) -> R + Sync,
    R: Send,
{
    registry::current_or_global().broadcast(op)
}

/// Runs `op` once on every worker of the current pool (or the global pool) without waiting.
pub fn spawn_broadcast<OP>(op: OP)
where
    OP: Fn(BroadcastContext<'_>) + Send + Sync + 'static,
{
    registry::current_or_global().spawn_broadcast(op);
}

/// Spawns `func` on the current pool (or the global pool); jobs spawned this way by the
/// same thread start in spawn order.
pub fn spawn_fifo<F>(func: F)
where
    F: FnOnce() + Send + 'static,
{
    registry::current_or_global().spawn_fifo(func);
}

/// Index of the current worker within its pool.
pub fn current_thread_index() -> Option<usize> {
    let current = WorkerThread::current();
    // SAFETY: non-null pointer refers to the live WorkerThread of this OS thread.
    (!current.is_null()).then(|| unsafe { (*current).index })
}

/// Pool-local NUMA node index of the current worker.
pub fn current_node() -> Option<usize> {
    let current = WorkerThread::current();
    // SAFETY: non-null pointer refers to the live WorkerThread of this OS thread.
    (!current.is_null()).then(|| unsafe { (*current).node })
}

#[cfg(feature = "config")]
impl ThreadPoolBuilder {
    /// Applies a validated [`crate::PoolConfig`].
    pub fn from_config(config: &crate::PoolConfig) -> Result<Self, BuildError> {
        config.apply(Self::new())
    }

    pub(crate) fn set_thread_prefix(self, prefix: String) -> Self {
        self.thread_name(move |i| format!("{prefix}-{i}"))
    }
}
