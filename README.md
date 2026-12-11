# simulta

**Production-grade data parallelism for Rust.** simulta is a work-stealing runtime that runs
all of rayon unchanged (a drop-in replacement validated by rayon's own test suites), plus the
parts rayon leaves out: hybrid-CPU-aware placement,
priority lanes, task isolation, zero-allocation fast paths, reproducible floating-point
reductions, task graphs, concurrency-limited arenas, blocking compensation, an async bridge,
streaming pipelines, and built-in metrics.

```text
version 0.1.0   rust 1.88+   edition 2024   MIT OR Apache-2.0
```

---

## Contents

- [Why simulta](#why-simulta)
- [Installation](#installation)
- [Migrating from rayon](#migrating-from-rayon)
  - [Drop-in: full rayon on the simulta scheduler](#drop-in-full-rayon-on-the-simulta-scheduler)
  - [Native: the simulta API](#native-the-simulta-api)
- [Guide](#guide)
  - [Pools, topology and placement](#pools-topology-and-placement)
  - [Scopes, broadcasts and FIFO spawns](#scopes-broadcasts-and-fifo-spawns)
  - [Priority lanes](#priority-lanes)
  - [Task isolation](#task-isolation)
  - [Small loops: the batch fast path](#small-loops-the-batch-fast-path)
  - [Reproducible floating-point reductions](#reproducible-floating-point-reductions)
  - [Cache affinity across passes](#cache-affinity-across-passes)
  - [Task graphs](#task-graphs)
  - [Arenas](#arenas)
  - [Memory budgets, spill files and arena policies](#memory-budgets-spill-files-and-arena-policies)
  - [Per-worker state](#per-worker-state)
  - [Blocking inside jobs](#blocking-inside-jobs)
  - [Async interoperability](#async-interoperability)
  - [Streaming pipelines](#streaming-pipelines)
  - [Cancellation](#cancellation)
  - [Metrics](#metrics)
  - [Configuration files](#configuration-files)
  - [Arrow kernels](#arrow-kernels)
- [How it works](#how-it-works)
- [Benchmarks](#benchmarks)
- [Workspace layout](#workspace-layout)
- [Quality and safety](#quality-and-safety)
- [Limitations](#limitations)
- [Development](#development)

---

## Why simulta

rayon is excellent at one thing: fork-join data parallelism on a uniform machine. simulta
keeps that programming model and adds what production systems need around it.

| Capability | rayon 1.12 | simulta |
|---|---|---|
| Full rayon API, including the plumbing third-party crates implement | yes | yes, drop-in via `[patch]` (`compat/`) |
| `par_iter`, `join`, `scope`, `ThreadPool` in the native API | yes | yes (source compatible for the common subset) |
| Branchless filter collection, timed leaf sizing | no | native API |
| NUMA-aware queues and distance-ordered stealing | no | experimental (see Limitations) |
| Hybrid CPUs (performance / efficiency cores) | no | yes |
| Thread pinning, physical-cores-only placement | no | yes |
| Priority lanes with starvation protection | no | high / normal / low |
| Task isolation (no unrelated work while waiting) | no | `isolate` |
| Zero-allocation fast path for small loops | no | `batch`, `par_batch*` |
| Bit-reproducible float reductions | no | `with_deterministic` |
| Cache-affinity replay across passes | no | `Affinity`, `batch_affine` |
| Reusable task graphs with branches and loops | no | `graph::Graph` |
| Concurrency-limited arenas on a shared pool | no | `ThreadPool::arena` |
| CPU-time accounting per arena | no | `ArenaBuilder::cpu_time`, `Arena::usage` |
| Memory budget per arena | no | `ArenaBuilder::memory_limit`, `MemoryBudget` |
| Pluggable admission policy for arenas | no | `ArenaPolicy`, `ArenaBuilder::extension` |
| Per-worker state and start/stop hooks | no | `WorkerLocal`, `on_worker_start` |
| Event time, watermarks, keyed state, checkpoints | no | `pipeline::event` |
| Spill files with nested disk quotas | no | `SpillManager` |
| Compensation for blocking calls | no | `blocking` |
| Async bridge (any executor) | no | `task::spawn_compute`, `spawn_blocking` |
| Bounded, backpressured pipelines | no | `pipeline::Pipeline` |
| Request-wide cancellation (user, deadline, memory limit) | no | `CancelToken`, `ArenaBuilder::timeout` |
| Per-operator profiles and per-arena Prometheus export | no | `Profile`, `ThreadPool::to_prometheus` |
| Metrics with Prometheus export | no | `ThreadPool::metrics` |
| Declarative configuration (TOML) | no | `PoolConfig` |
| Morsel-driven Arrow kernels (filter, hash aggregate, hash join, sort) | no | `simulta::arrow` |

## Installation

```toml
[dependencies]
simulta = { git = "https://github.com/Kamvia/simulta" }
```

Cargo features of the `simulta` crate:

| Feature | Default | Enables |
|---|---|---|
| `async` | yes | `simulta::task` (async bridge) |
| `pipeline` | yes | `simulta::pipeline` |
| `config` | yes | `PoolConfig` (TOML) |
| `tracing` | no | spans for `install` and `scope` via the `tracing` crate |
| `arrow` | no | `simulta::arrow` (Arrow 60 kernels) |

## Migrating from rayon

### Drop-in: full rayon on the simulta scheduler

`compat/` makes any project, including its dependencies, run on simulta without code
changes. `compat/rayon` is upstream rayon 1.12.0, unmodified (every iterator, adapter,
slice, string and collection method, and the `plumbing` traits that libraries implement), and
`compat/rayon-core` implements rayon-core 1.13.0's complete public API on simulta-core. Add to
the project's `Cargo.toml`:

```toml
[patch.crates-io]
rayon = { path = "<simulta>/compat/rayon" }
rayon-core = { path = "<simulta>/compat/rayon-core" }
```

Compatibility is checked, not assumed: rayon's own test suite (578 tests), rayon-core's
integration tests, and its internal unit tests rewritten against the public API (110 tests)
all pass on the simulta core, and libraries that implement rayon's plumbing (for example
ndarray's parallel iterators) build and run unchanged. rayon-core behaviour is kept where it
differs from simulta's defaults: a panic in a spawned job without a panic handler aborts, a
panic in a scope still runs every other spawned job, and threads are unnamed unless
`thread_name` is set. See [Benchmarks](#benchmarks) for upstream versus simulta-backed rayon.

The rayon-core features this needed are native in simulta-core as well: `broadcast` and
`spawn_broadcast`, `spawn_fifo`, `scope_fifo`, `in_place_scope`/`in_place_scope_fifo`,
`Scope::spawn_broadcast`, `yield_now`/`yield_local`, `current_thread_has_pending_tasks`,
`max_num_threads`, custom thread spawning (`build_with_spawner`, `build_scoped`, with
`ThreadBuilder`), `use_current_thread`, `breadth_first`, `shutdown_and_wait`, and
`ScopeBuilder::run_all_on_panic` for rayon's scope panic semantics.

### Native: the simulta API

For the common API surface, moving to simulta's own API is one line:

```rust
// use rayon::prelude::*;
use simulta::prelude::*;

let v: Vec<u64> = (0..1_000_000).collect();
let sum: u64 = v.par_iter().map(|x| x * 2).sum();
let evens: Vec<u64> = v.par_iter().copied().filter(|x| x % 2 == 0).collect();
assert_eq!(sum, 999_999_000_000);
assert_eq!(evens.len(), 500_000);

let (a, b) = simulta::join(|| 1 + 1, || 2 + 2);
assert_eq!((a, b), (2, 4));
```

Supported iterator surface: `par_iter`, `par_iter_mut`, `into_par_iter` (slices, `Vec`,
arrays, integer ranges), `par_chunks`, `par_chunks_mut`, `par_sort*` (stable), `par_sort_unstable*`, `map`,
`filter`, `filter_map`, `flat_map_iter`, `inspect`, `cloned`, `copied`, `fold`,
`enumerate`, `zip`, `with_min_len`, `with_max_len`, `for_each`, `count`, `sum`, `product`,
`reduce`, `reduce_with`, `min`/`max` (and `_by`, `_by_key`), `any`, `all`, `find_any`,
`find_first`, `try_for_each`, `try_fold`, `try_reduce`, `try_reduce_with`, `try_collect`,
and `collect` into `Result`, `Option`, `Vec`, `HashMap`, `HashSet`, `BTreeMap`, `BTreeSet` and
`String`. `SIMULTA_NUM_THREADS` and `RAYON_NUM_THREADS` are both honored; `SIMULTA_NUMA=off`
makes single-node placement the default.

Also: `par_bridge` (parallelize any `Iterator + Send`, unordered); `ParallelExtend` and
`collect` for `Vec`, `VecDeque`, `LinkedList`, `BinaryHeap`, maps, sets and `String` (also
from `&T`, `&str` and `&char`), and `collect` into `Box<[T]>`; `par_simd_chunks(lanes)` and
`par_simd_chunks_mut(lanes)`, which size chunks as multiples of the vector width so numeric
kernels keep a single scalar tail, with `_auto` variants that use the CPU's widest registers
(`simd_lanes::<T>()`: AVX-512, AVX, SSE2 or NEON, detected at run time); and
`with_leaf_time(target)`, which times the first leaves and splits the remaining work so each
sequential leaf takes about `target`. A `LeafTimer` passed to `with_leaf_timer` keeps the
learned cost across calls. Explicit `with_min_len`/`with_max_len` bounds still win.

## Guide

### Pools, topology and placement

Without configuration, simulta builds a global pool with one worker per allowed CPU.
Explicit pools are built with `ThreadPoolBuilder`.

**NUMA placement (experimental):** `NumaPolicy::Auto` creates one queue set per NUMA node
with distance-ordered stealing and binds workers to their node's CPUs. The detection and
placement code is functional but **does not yet deliver consistent performance gains** —
thread placement alone is insufficient because data is allocated on whichever node runs
first and work stealing moves tasks across nodes. This needs NUMA-aware allocation
(per-node arenas) to actually help. See `NumaPolicy` docs for details.

```rust
use simulta::{CoreFilter, IdleConfig, NumaPolicy, PlacementStrategy, ThreadPoolBuilder};

let pool = ThreadPoolBuilder::new()
    .num_threads(4)
    .numa(NumaPolicy::Auto)                 // or Disabled, or Nodes(vec![0])
    .placement(PlacementStrategy::Compact)  // fill one node first; Spread for bandwidth
    .physical_cores_only(true)              // ignore SMT siblings
    .cores(CoreFilter::All)                 // Performance / Efficiency on hybrid CPUs
    .pin_threads(true)
    .idle(IdleConfig::balanced())           // low_latency() never parks
    .build()
    .expect("pool");

let total: u64 = pool.install(|| {
    use simulta::prelude::*;
    (0..10_000u64).into_par_iter().sum()
});
assert_eq!(total, 49_995_000);
for worker in pool.placements() {
    let _ = (worker.index, worker.numa_node_id, worker.cpu, worker.pinned, worker.efficiency_core);
}
```

Topology detection reads Linux sysfs (NUMA nodes, distances, core and package ids,
`cpu_capacity`, Intel hybrid core lists) and respects the process affinity mask. On other
platforms it falls back to a single node. `Topology::simulated(..)` and
`Topology::simulated_hybrid(..)` let you test placement logic on any machine.

### Scopes, broadcasts and FIFO spawns

Besides `join`, `scope` and `spawn`, the scheduler offers everything rayon-core does, natively:

```rust
use std::sync::Mutex;
use simulta::{ScopeBuilder, ThreadPoolBuilder};

let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();

// Run a closure once on every worker, results in worker order.
let indices = pool.broadcast(|ctx| ctx.index());
assert_eq!(indices, vec![0, 1]);

// Spawns from the same worker start oldest first.
let order = Mutex::new(Vec::new());
pool.scope_fifo(|s| {
    for i in 0..4 {
        let order = &order;
        s.spawn_fifo(move |_| order.lock().unwrap().push(i));
    }
});
assert_eq!(order.into_inner().unwrap().len(), 4);

// The body runs on the calling thread; spawned jobs run on the pool.
let total = pool.in_place_scope(|s| {
    s.spawn(|_| {});
    40 + 2
});
assert_eq!(total, 42);

// By default a panic cancels the jobs of its scope that have not started; this keeps
// running all of them (rayon's behaviour) and re-raises the panic at the end.
ScopeBuilder::new().run_all_on_panic().scope(|s| s.spawn(|_| {}));
```

Also available: `spawn_fifo`, `spawn_broadcast`, `Scope::spawn_broadcast`, `yield_now` and
`yield_local` (run one pending job while polling), `current_thread_has_pending_tasks`,
`ThreadPoolBuilder::build_with_spawner` and `build_scoped` (start workers on threads you
create, for example scoped threads borrowing local state), `use_current_thread` (the
building thread becomes worker 0), `breadth_first`, and `ThreadPool::shutdown_and_wait`.

### Priority lanes

Work submitted from outside the pool, spawned with an explicit priority, or installed with
`install_with` enters one of three lanes. Workers prefer the high lane, and every
`starvation_interval` searches (default 64) they serve the low lane first, so background
work always progresses. On hybrid CPUs, efficiency cores take the high lane last.

```rust
use simulta::{Priority, ThreadPoolBuilder};

let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
let (tx, rx) = std::sync::mpsc::channel();
let tx2 = tx.clone();
pool.spawn_with(Priority::Low, move || tx.send("compaction").unwrap());
pool.spawn_with(Priority::High, move || tx2.send("order routing").unwrap());
let mut done: Vec<_> = rx.iter().take(2).collect();
done.sort();
assert_eq!(done, ["compaction", "order routing"]);

let urgent = pool.install_with(Priority::High, || 42);
assert_eq!(urgent, 42);
```

### Task isolation

When a thread waits in `join` or `scope`, a work-stealing scheduler normally runs *any*
available job meanwhile. If that job belongs to an unrelated outer task, it can re-enter a
lock the thread already holds, read thread-local state meant for another task, or nest stack
frames without bound. `isolate` (oneTBB's `this_task_arena::isolate`) restricts a waiting
thread to work forked from the same region:

```rust
use std::sync::Mutex;
use simulta::prelude::*;

let cache = Mutex::new(Vec::new());
(0..8u64).into_par_iter().for_each(|i| {
    let mut guard = cache.lock().unwrap();
    // Without isolation, a thread waiting inside this parallel loop could pick up another
    // outer iteration and deadlock on `cache`.
    let partial: u64 = simulta::isolate(|| (0..1000u64).into_par_iter().map(|x| x * i).sum());
    guard.push(partial);
});
assert_eq!(cache.lock().unwrap().len(), 8);
```

In the test suite, an outer-task re-entrancy probe fires 212 times in 20 runs without
isolation and 0 times with it.

### Small loops: the batch fast path

For short loops, scheduling overhead dominates. The batch path splits the range into
equal chunks, publishes one stack-allocated descriptor into the mailboxes of idle workers,
and lets the calling thread start immediately. Chunks are claimed from an atomic cursor, so
busy workers simply never join and the caller finishes their share. Nothing is allocated.

```rust
use simulta::prelude::*;

let v: Vec<u64> = (0..10_000).collect();
let total = v.par_batch_map_reduce(0, |chunk| chunk.iter().sum::<u64>(), |a, b| a + b);
assert_eq!(total, Some(49_995_000));

let mut w = vec![0usize; 1_000];
w.par_batch_mut(|chunk, offset| {
    for (i, x) in chunk.iter_mut().enumerate() {
        *x = offset + i;
    }
});
assert!(w.iter().enumerate().all(|(i, &x)| i == x));

simulta::batch(100, |range| {
    for i in range {
        std::hint::black_box(i);
    }
});
```

On the reference machine a 1,000-element sum takes 0.64 µs through `par_batch_map_reduce`,
versus 2.04 µs through simulta's own `par_iter` and 19.9 µs with rayon's `par_iter`. Rayon has
no fixed-chunk batch API, so the like-for-like comparison is `par_iter` against `par_iter`.

### Reproducible floating-point reductions

Adaptive splitting makes the shape of the reduction tree depend on which thread stole what,
so a parallel float `sum` can differ in the last bits from run to run (10 distinct results
in 80 runs in our tests). `with_deterministic(basesize)` splits purely by length, so the tree,
and therefore the rounding, is identical on every run and for every pool size:

```rust
use simulta::prelude::*;

let prices: Vec<f64> = (0..100_000).map(|i| (i as f64).sin() * 1e3).collect();
let a: f64 = prices.par_iter().copied().with_deterministic(4096).sum();
let b: f64 = prices.par_iter().copied().with_deterministic(4096).sum();
assert_eq!(a.to_bits(), b.to_bits());
```

`par_batch_map_reduce` with a fixed chunk count is reproducible as well. On the reference
machine the deterministic sum is as fast as the adaptive one (see [Benchmarks](#benchmarks)).

### Cache affinity across passes

Iterative kernels (stencils, simulation steps, per-tick recomputation) touch the same data
every pass. `Affinity` remembers which worker processed each chunk and hands it the same
chunk next time (oneTBB's `affinity_partitioner`); workers then help with leftover chunks so
load stays balanced.

```rust
use simulta::prelude::*;
use simulta::Affinity;

let mut grid = vec![1.0f64; 1 << 16];
let mut affinity = Affinity::new(simulta::current_num_threads() * 4);
for _ in 0..10 {
    grid.par_batch_affine_mut(&mut affinity, |chunk, _offset| {
        for x in chunk {
            *x = *x * 0.5 + 1.0;
        }
    });
}
assert!((0.0..=1.0).contains(&affinity.last_hit_ratio()));
```

The benefit appears when each chunk fits in a core's private cache on a machine with many
cores; on the 2-vCPU reference VM the bookkeeping cost is visible and the cache gain is not.

### Task graphs

Describe a dependency graph once and run it any number of times (Taskflow style). Running a
compiled graph schedules preallocated nodes straight onto the work-stealing deques: in steady
state, reruns perform no heap allocation (verified by a counting-allocator test).

```rust
use std::sync::atomic::{AtomicUsize, Ordering};
use simulta::graph::Graph;

let iterations = AtomicUsize::new(0);
let mut g = Graph::new("solver");
let load = g.task("load", || {});
let step = g.task("step", || {
    iterations.fetch_add(1, Ordering::Relaxed);
});
// Condition tasks return the index of the branch to take: 0 loops, 1 exits.
let converged = g.condition("converged?", || usize::from(iterations.load(Ordering::Relaxed) % 5 == 0));
let report = g.task("report", || {});
g.precede(load, step).precede(step, converged);
g.precede(converged, step).precede(converged, report);

let exec = g.compile().expect("valid graph");
exec.run_n(3);
assert_eq!(iterations.load(Ordering::Relaxed), 15);
println!("{}", Graph::new("empty").to_dot()); // Graphviz export
```

Also available: `subflow` tasks that build and join a nested graph at run time, running one
executable from inside another (composition), `run_until`, and compile-time detection of
strong-dependency cycles. Tasks may borrow local data.

### Arenas

An arena is a region of a pool that at most `n` workers execute at once. Several arenas share
one set of threads, so subsystems get separate concurrency budgets without creating extra
pools that oversubscribe the machine. Work inside an arena is isolated.

```rust
use simulta::prelude::*;
use simulta::ThreadPoolBuilder;

let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
let analytics = pool.arena(1);  // never uses more than one worker
let ingest = pool.arena(3);

let a = analytics.install(|| (0..1_000u64).into_par_iter().sum::<u64>());
let b = ingest.install(|| (0..1_000u64).into_par_iter().map(|x| x * 2).sum::<u64>());
assert_eq!((a, b), (499_500, 999_000));
assert_eq!(analytics.max_concurrency(), 1);
```

Every arena meters the time workers spend inside it. With `cpu_time(true)` it also reads the
per-thread CPU clock on entry and exit, so one arena per query yields the CPU seconds it
used. Nested arenas pause the outer meter, so nothing is counted twice; `isolate`
inside an arena stays inside it, under its limit and meter.

```rust
use simulta::ThreadPoolBuilder;

let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
let query = pool.arena_builder(4).cpu_time(true).label("report/query-42").unwrap().build();

let before = query.usage();
let total = query.install(|| (0..1_000_000u64).map(|x| x % 7).sum::<u64>());
let used = query.usage().since(&before);
assert_eq!(total, 2_999_997);
assert!(used.entries >= 1);
// used.cpu_time and used.busy_time are the CPU and wall time "report/query-42" consumed.
```

### Memory budgets, spill files and arena policies

Each arena has a `MemoryBudget`. Operators reserve memory against it before allocating; past
the limit a reservation is refused and the operator spills or fails, while other arenas are
untouched. `current_memory_budget()` returns the budget of the arena the calling worker is
in; the Arrow kernels use it automatically. `MemoryBudget::child_of` nests budgets, and
`ArenaBuilder::memory_budget` gives an arena one.

```rust
use simulta::ThreadPoolBuilder;

let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
let large = pool.arena_builder(4).memory_limit(256 << 20).build();
let small = pool.arena_builder(4).memory_limit(64 << 20).build();

let ok = large.install(|| {
    let budget = simulta::current_memory_budget().unwrap();
    let table = budget.try_reserve(100 << 20);   // a 100 MB hash table fits
    table.is_ok()
});
let refused = small.install(|| simulta::current_memory_budget().unwrap().try_reserve(100 << 20).is_err());
assert!(ok && refused);
assert_eq!(small.usage().memory_refused, 1);
```

Operators that spill to disk get temporary files from a `SpillManager`: a private directory
(owner-only on Unix) with an optional disk quota, uniquely named files that are deleted when
dropped, and counters of spilled bytes. Attach one to an arena with `ArenaBuilder::spill` and
reach it from operators with `current_spill_manager()`. `SpillManager::child` nests quotas:
a child's bytes count against its parent's quota.

Admission beyond each arena's own limit is pluggable. An `ArenaPolicy` installed with
`ThreadPoolBuilder::arena_policy` is asked before a worker enters an arena and told when it
leaves; arenas carry policy data through `ArenaBuilder::extension`. Without a policy the hook
costs one branch.

```rust
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use simulta::{ArenaHandle, ArenaPolicy, ThreadPoolBuilder};

/// Counts admissions; refuses nothing.
#[derive(Default)]
struct Audit(AtomicUsize);

impl ArenaPolicy for Audit {
    fn try_admit(&self, _arena: &ArenaHandle<'_>) -> Option<u64> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Some(0)
    }
    fn released(&self, _arena: &ArenaHandle<'_>, _ticket: u64) {}
}

let audit = Arc::new(Audit::default());
let pool = ThreadPoolBuilder::new().num_threads(2).arena_policy(audit.clone()).build().unwrap();
let arena = pool.arena(2);
arena.install(|| simulta::join(|| 1, || 2));
assert!(audit.0.load(Ordering::Relaxed) >= 1);
```

### Per-worker state

`WorkerLocal` holds one value per worker, created on first use and only touched by that
worker: a sandbox instance per worker, reusable decode buffers, per-worker partial results
merged at the end. `on_worker_start` and `on_worker_stop` run once per worker thread.

```rust
use simulta::{ThreadPoolBuilder, scope};

let pool = ThreadPoolBuilder::new().num_threads(4).on_worker_start(|i| { let _ = i; }).build().unwrap();
let buffers = pool.worker_local(|| Vec::<u64>::with_capacity(1024));
pool.install(|| {
    scope(|s| {
        for i in 0..1_000u64 {
            let buffers = &buffers;
            s.spawn(move |_| buffers.with(|buf| buf.push(i)));
        }
    })
});
let total: usize = buffers.into_values().iter().map(Vec::len).sum();
assert_eq!(total, 1_000);
```

### Blocking inside jobs

A job that blocks (a lock, a channel, synchronous I/O) normally removes a worker from the
pool. Wrapping the blocking call in `blocking` activates a reserve worker for its duration
(Java ForkJoinPool's managed blocking). Reserves start lazily and park when unused; their
number is set with `reserve_threads(n)` (default: one per worker, 0 disables).

```rust
use std::sync::Barrier;
use simulta::ThreadPoolBuilder;

// Four jobs meet at a barrier on a two-worker pool. Without compensation this deadlocks.
let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
let barrier = Barrier::new(4);
pool.scope(|s| {
    for _ in 0..4 {
        s.spawn(|_| {
            simulta::blocking(|| barrier.wait());
        });
    }
});
```

### Async interoperability

`simulta::task` connects async code to the compute pool without tying either side to a
specific executor:

- `spawn_compute(f)` runs CPU-bound work on the pool and returns a future (tokio, smol,
  async-std, custom). Panics become `JoinError`s; dropping the handle before the job starts
  cancels it.
- `spawn_blocking(f)` runs blocking I/O on an elastic thread pool, away from compute workers.
- `block_on(fut)` waits for a future; on a pool worker it keeps executing pool jobs instead
  of blocking the thread, so awaiting work queued on the same pool cannot deadlock.

```rust
use simulta::task::{spawn_blocking, spawn_compute};

// In async code: `let checksum = spawn_compute(|| ...).await?;`
let checksum = spawn_compute(|| (0..1_000_000u64).fold(0u64, |a, x| a ^ x)).wait().unwrap();
let read = spawn_blocking(|| std::env::var("HOME").is_ok()).wait().unwrap();
assert_eq!(checksum, 0);
let _ = read;
```

### Streaming pipelines

`simulta::pipeline` runs each stage on dedicated threads connected by bounded channels, so a
slow stage applies backpressure upstream instead of growing memory. Stages can be stateful,
replicated (optionally order-preserving) and pinned to CPUs; every stage reports throughput,
busy time and time blocked on downstream.

```rust
use std::sync::{Arc, Mutex};
use simulta::pipeline::Pipeline;

let out = Arc::new(Mutex::new(Vec::new()));
let sink = Arc::clone(&out);
let report = Pipeline::new("ticks")
    .capacity(256)
    .source("read", 0u64..10_000)
    .par_map_ordered("parse", 2, |x| x * 3)      // replicated, order preserved
    .filter("valid", |x| x % 2 == 0)
    .downsample("every-10th", 10)
    .stateful("vwap", 0u64, |acc, x, out| { *acc += x; out.emit(*acc); }, |acc, out| { out.emit(acc); })
    .batch("batch", 64)
    .sink("store", move |batch| sink.lock().unwrap().extend(batch))
    .run()
    .expect("start")
    .join()
    .expect("pipeline");

assert!(!out.lock().unwrap().is_empty());
let slowest = report.bottleneck().map(|s| s.name.clone());
let prometheus = report.to_prometheus("ticks");
let _ = (slowest, prometheus);
```

A stage panic stops the whole pipeline and is returned from `join` with the stage name.

Event-time stages (`simulta_pipeline::event`) add watermarks, keyed state with event-time
timers, tumbling windows and aligned checkpoints. `event_time` stamps items and emits
watermarks trailing the newest timestamp by the allowed lateness; keyed stages drop and count
events behind the watermark. With a `CheckpointStore` (in memory or a directory, written
atomically), barriers flow through the stages every N items: keyed stages snapshot their state
and timers, `complete_checkpoints` commits the checkpoint with its source offset, and after a
restart keyed state is restored and `resumable_source` continues from that offset, so state is
exactly what an uninterrupted run would have.

```rust
use std::sync::Arc;
use simulta::pipeline::{KeyedProcess, MemoryCheckpointStore, Pipeline};

#[derive(Clone)]
struct Trade { ts: i64, symbol: u8, qty: i64 }
let trades: Vec<Trade> = (0..10_000).map(|i| Trade { ts: i * 10, symbol: (i % 4) as u8, qty: 1 }).collect();

// Per-second volume per symbol.
let (windows, stats) = Pipeline::new("volume")
    .source("trades", trades.clone())
    .event_time("ts", |t: &Trade| t.ts, 50, 0)
    .tumbling_window("vol_1s", 1_000, |t: &Trade| t.symbol, || 0i64, |v, t| *v += t.qty);
let (ready, results) = windows.complete_checkpoints("out").0.output();
let handle = ready.run().unwrap();
assert_eq!(results.iter().map(|(_, w)| w.value).sum::<i64>(), 10_000);
handle.join().unwrap();
assert_eq!(stats.late_events(), 0);

// Running totals that survive restarts.
let store = Arc::new(MemoryCheckpointStore::new());
let totals = KeyedProcess::new(|t: &Trade| t.symbol, |_| 0i64, |_, sum: &mut i64, ts, t: Trade, ctx| {
    *sum += t.qty;
    ctx.emit(ts, *sum);
})
.checkpointed((
    |sym: &u8, sum: &i64| [&[*sym][..], &sum.to_le_bytes()[..]].concat(),
    |b: &[u8]| (b.len() == 9).then(|| (b[0], i64::from_le_bytes(b[1..].try_into().unwrap()))),
));
let (keyed, _) = Pipeline::new("totals")
    .checkpoint_store(store)
    .resumable_source("trades", move |offset| trades.into_iter().skip(offset as usize))
    .event_time("ts", |t: &Trade| t.ts, 50, 1_000)   // barrier every 1,000 trades
    .keyed_process("totals", totals);
keyed.complete_checkpoints("commit").0.sink("publish", |_| {}).run().unwrap().join().unwrap();
```

Event-time sections are linear: keep replicated stages before `event_time` or after
`complete_checkpoints`.

### Cancellation

`CancelToken` is observed between items of a parallel iterator, before scoped jobs start, and
between pipeline items. The first panic in a scope cancels its remaining jobs.

```rust
use simulta::prelude::*;
use simulta::CancelToken;

let token = CancelToken::new();
let t = token.clone();
(0..10_000_000u64).into_par_iter().with_cancel(token).for_each(|i| {
    if i == 1_000 {
        t.cancel();
    }
});

let skipped = CancelToken::new();
skipped.cancel();
simulta::scope_with_cancel(skipped, |s| s.spawn(|_| unreachable!()));
```

One token per request reaches all of its work. Tokens carry a reason (`Requested`,
`Timeout`, `MemoryLimit`, `Failed`), an optional deadline fired by a timer thread, child
tokens, and a `cancelled()` future for async code. An arena owns its request's token:
`current_cancel_token()` returns it inside the arena (spawned jobs still run and check it
themselves, since they may own cleanup), Arrow kernels stop at the next morsel, pipelines built
with `cancel_token` stop at the next item, and your own code checks it at its own points.

```rust
use std::time::Duration;
use simulta::{CancelReason, ThreadPoolBuilder};

let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
let query = pool
    .arena_builder(2)
    .timeout(Duration::from_secs(30))      // user-facing deadline
    .memory_limit(1 << 20)
    .cancel_on_memory_limit(true)          // budget exhausted: stop the whole query
    .build();
let refused = query.install(|| simulta::current_memory_budget().unwrap().try_reserve(2 << 20).is_err());
assert!(refused);
assert_eq!(query.cancel_token().reason(), Some(CancelReason::MemoryLimit));
```

### Metrics

Every pool keeps per-worker counters (jobs, local pops, local and remote steals, lane pops,
parks, batches, blocking sections, re-injected jobs) and, with `timing(true)`, busy time and a
lane wait-latency histogram.

```rust
use simulta::ThreadPoolBuilder;

let pool = ThreadPoolBuilder::new().num_threads(2).timing(true).build().unwrap();
pool.install(|| simulta::join(|| 1, || 2));
let m = pool.metrics();
println!("jobs={} steals={} p99 lane wait={} ns", m.total_jobs(), m.total_steals(), m.injection_latency.quantile_ns(0.99));
let text = m.to_prometheus("myservice_compute"); // Prometheus text exposition format
assert!(text.contains("myservice_compute_worker_jobs_total"));
```

Arenas add their own numbers. Each arena keeps a profile of named operators
(calls, busy time, CPU time when the arena measures it, rows, batches); the Arrow kernels
record into the profile of the arena they run in, and your own code can too.
`ThreadPool::to_prometheus` exports the pool's workers plus every live arena and its
operators, labelled `arena="<label>",id="<n>"` (and `operator="<name>"`), so keep arenas
long-lived when exporting.

```rust
use simulta::{ThreadPoolBuilder, current_profile};

let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
let query = pool.arena_builder(2).cpu_time(true).label("report/q-42").unwrap().build();
query.install(|| {
    let timer = current_profile().unwrap().start("decode");
    // ... decode 4096 rows ...
    timer.finish(4096, 1);
});
assert_eq!(query.profile().snapshot()[0].rows, 4096);
let text = pool.to_prometheus("warehouse");
assert!(text.contains("warehouse_operator_rows_total{arena=\"report/q-42\""));
assert!(text.contains("warehouse_arena_cpu_seconds_total"));
```

Arena counters vanish from the export when the arena is dropped; read `Arena::usage()` (or
`snapshot()`) when a request finishes to keep its totals.

### Configuration files

```rust
use simulta::{PoolConfig, ThreadPoolBuilder};

let config = PoolConfig::from_toml_str(r#"
    num_threads = 2
    numa = "auto"
    placement = "compact"
    pin_threads = false
    physical_cores_only = true
    cores = "all"
    thread_name_prefix = "compute"
    idle_profile = "balanced"
    timing = true
    max_spinning = 1
    reserve_threads = 2
    external_spin_us = 50
"#).expect("valid config");
let pool = ThreadPoolBuilder::from_config(&config).unwrap().build().unwrap();
assert_eq!(pool.current_num_threads(), 2);
```

Unknown keys are rejected, values are range-checked, thread name prefixes are restricted
to `[A-Za-z0-9_-]`, and files larger than 64 KiB are refused.

### Arrow kernels

`simulta::arrow` cuts record batches into morsels (zero-copy slices, 32,768 rows by default)
and workers steal one morsel at a time. Streaming kernels keep input order; pipeline breakers
partition their state by key hash so the merge phase is parallel too. Errors stop all workers.

```rust
use std::sync::Arc;
use arrow_array::{ArrayRef, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use simulta_arrow::{Aggregate, HashAggregate, JoinTable, MorselConfig, SortKey, par_sort};

let schema = Arc::new(Schema::new(vec![
    Field::new("customer", DataType::Int64, false),
    Field::new("amount", DataType::Int64, false),
]));
let orders = RecordBatch::try_new(schema, vec![
    Arc::new(Int64Array::from(vec![1, 2, 1, 3, 2])) as ArrayRef,
    Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50])),
]).unwrap();

// SELECT customer, count(*), sum(amount) FROM orders GROUP BY customer
let totals = HashAggregate::new(vec![0], vec![Aggregate::count_all("n"), Aggregate::sum(1, "total")])
    .execute(&[orders.clone()])
    .unwrap();
assert_eq!(totals.iter().map(|b| b.num_rows()).sum::<usize>(), 3);

// orders JOIN orders USING (customer)
let table = JoinTable::build(&[orders.clone()], &[0], MorselConfig::default()).unwrap();
let joined = table.par_probe_inner(&[orders.clone()], &[0], MorselConfig::default()).unwrap();
assert_eq!(joined.iter().map(|b| b.num_rows()).sum::<usize>(), 9);

// ORDER BY amount DESC
let sorted = par_sort(&[orders], &[SortKey::desc(1)], MorselConfig::default()).unwrap();
assert_eq!(sorted[0].column(1).as_ref(), &Int64Array::from(vec![50, 40, 30, 20, 10]) as &dyn arrow_array::Array);
```

Morsel sizes are multiples of 64 rows, so slices stay aligned for vectorized kernels.
`MorselConfig::adaptive(target)` makes `par_map`/`par_filter` learn the cost per row while
running and size each morsel to take about `target`: cheap kernels get large morsels, costly
ones small morsels.

Aggregates are `COUNT(*)`, `COUNT`, `SUM`, `MIN` and `MAX` with SQL null semantics; integer
`SUM` overflow is an error. Run kernels inside an arena to cap their cores, meter their CPU
time and bound their working memory: hash tables, encoded keys and sort buffers are reserved
against the arena's budget, and a kernel that would exceed it returns `MemoryError`. A built
`JoinTable` keeps its reservation until it is dropped.

## How it works

```text
                        +------------------------------ pool ------------------------------+
 external threads ----> | NUMA node 0 (experimental)           NUMA node 1 (experimental)  |
 (inject, install)      |  lanes: [high][normal][low]           lanes: [high][normal][low]  |
                        |   w0  w1  w2  w3  (LIFO deques)         w4  w5  w6  w7            |
                        |    \___ steal same node first ___/        \___________/           |
                        |          then remote nodes ordered by NUMA distance               |
                        |  per worker: mailbox (batches), targeted queue (broadcasts),       |
                        |  FIFO queue (spawn_fifo)              reserves: started by blocking |
                        +--------------------------------------------------------------------+
```

- **Work search.** A worker checks its own deques (newest first), then its targeted queue
  (broadcast jobs meant for it alone), then the high lane, peers on its node, the normal
  lane, peers on remote nodes in distance order, then the low lane. Every 64 searches the low
  lane goes first. Victims are visited in a randomized stride order. Each worker has two
  deques: `join` entries, from which a thief takes exactly one job, the oldest (the largest
  remaining piece, and the owner expects to pop the rest back itself), and detached jobs
  (spawns, scope jobs, graph nodes), from which a thief takes up to 32 at once when 32 or
  more are queued.
- **FIFO spawns.** `spawn_fifo` puts the job in a per-worker FIFO queue and a placeholder on
  the deque; whoever runs a placeholder runs the oldest queued job, so jobs start in spawn
  order while still being stolen like any other.
- **Cross-pool waits.** A worker that calls into another pool keeps running its own pool's
  jobs while it waits instead of blocking its thread.
- **Shutdown.** Dropping a pool lets workers finish all queued work; a worker that sees the
  terminate flag searches once more before exiting, so a job pushed just before the drop is
  never lost.
- **Idle policy.** At most half the idle workers spin at once (Go runtime style); the rest
  yield and then park. A new job wakes a sleeper only when nobody is spinning, and the last
  spinner to find work wakes another when more work is visible.
- **Lost-wake-up safety.** Parking uses a fenced handshake between the parking worker and
  the notifier, plus a bounded park timeout as a safety net.
- **Callers outside the pool** spin up to 50 µs when their recent calls finished that fast,
  avoiding a futex round trip for short operations.
- **Isolation and arenas** are tags on jobs. A waiting worker inside a tagged region only
  accepts jobs with the same tag; arena tags also carry a concurrency permit. Isolation regions
  inside an arena keep the arena's slot in the tag and add a region id in the high bits.

## Benchmarks

Measured with criterion against rayon 1.12 on a 2-vCPU Intel Xeon VM (2.1 GHz, Linux,
rustc 1.97), pre-release build. Lower is better. Differences under about 10% are within this
machine's run-to-run noise. Full methodology, confidence intervals, analysis and open
items are in [BENCHMARKS.md](BENCHMARKS.md).

| Workload | simulta | rayon | Ratio |
|---|---:|---:|---:|
| sum 1k elements, `par_iter` | 2.04 µs | 19.88 µs | 9.7x faster |
| sum 10k elements, `par_iter` | 4.10 µs | 20.95 µs | 5.1x faster |
| map + sum 10k elements | 4.75 µs | 23.18 µs | 4.9x faster |
| 64-task fan-out (task graph) | 8.02 µs | 36.84 µs | 4.6x faster |
| filter + collect, 1M elements | 0.74 ms | 2.91 ms | 3.9x faster |
| 256 tiny tasks inside a pool (task graph vs rayon scope) | 38.8 µs | 115.9 µs | 3.0x faster |
| filter + collect, 10M elements | 13.5 ms | 34.2 ms | 2.5x faster |
| `par_sort` (stable), 2M `u64` | 44.1 ms | 93.7 ms | 2.1x faster |
| filter + collect, 10k elements | 20.0 µs | 38.1 µs | 1.9x faster |
| `par_sort_unstable`, 2M `u64` | 30.4 ms | 39.0 ms | 1.3x faster |
| fork-join `fib(25)` | 1.167 ms | 1.153 ms | equal |
| map + sum, 1M elements | 210.8 µs | 205.0 µs | equal (3% slower) |
| map + sum, 10M elements | 2.05 ms | 1.90 ms | 8% slower (noise; was 6% faster before) |
| `try_for_each`, 1M elements | 378 µs | 403 µs | equal (noise) |

`par_batch_map_reduce` has no rayon counterpart, so it is left out of this table; its
1k-element sum (0.64 µs) is covered above and in [BENCHMARKS.md](BENCHMARKS.md).

Arrow kernels on the same VM:

| Workload | 1 worker | 2 workers |
|---|---:|---:|
| filter 2M rows | 14.2 ms | 5.9 ms |
| hash aggregate 2M rows, 1k groups | 74.1 ms | 56.6 ms |
| hash join, build 200k, probe 2M | 190.3 ms | 125.9 ms |
| sort 2M rows, two keys | 446 ms | 284 ms |

The same program against upstream rayon and against rayon on simulta (the `compat/` drop-in,
so rayon's own iterator code in both; only the scheduler differs), 2 workers, median of three
alternating rounds:

| Workload | rayon (upstream) | rayon on simulta | Ratio |
|---|---:|---:|---:|
| sum 10k | 17.0 µs | 3.1 µs | 5.4x faster |
| `find_any` over 10M | 7.28 ms | 3.40 ms | 2.1x faster |
| broadcast | 6.0 µs | 3.1 µs | 1.9x faster |
| nested `flat_map` 1k x 1k | 255 µs | 233 µs | 1.10x faster |
| `par_sort_unstable` 1M | 18.8 ms | 17.4 ms | 1.08x faster |
| map + sum 1M and 10M; filter + collect 1M; indexed collect 1M; `par_sort` 1M; `join` fib(22); 256 tiny scope spawns | | | equal (within 5%) |
| `par_bridge` 100k; filter + collect 10k; `par_lines` | | | 6 to 12% slower |

Arenas (`cargo bench -p simulta --bench arenas`): CPU-time metering is within about 1% of
the time measured inside jobs of 100 µs and longer, and a memory reservation costs about
36 ns uncontended; see BENCHMARKS.md.

Reproduce with:

```sh
# everything, rayon first then simulta in each round; writes bench-results/<time>/report.md
scripts/bench.sh
scripts/bench-compat.sh
cargo bench -p simulta --bench versus_rayon
cargo bench -p simulta --bench features
cargo bench -p simulta-arrow --bench kernels
cargo bench -p simulta --bench arenas
```

## Workspace layout

| Crate | Purpose |
|---|---|
| `simulta` | Facade: re-exports, prelude, feature flags, benchmarks |
| `simulta-core` | Scheduler, topology, pools, `join`/`scope`/`spawn`, isolation, batch, affinity, graphs, arenas, blocking, metrics, configuration |
| `simulta-iter` | Parallel iterators, deterministic mode, parallel sort, slice helpers |
| `simulta-async` | `spawn_compute`, `spawn_blocking`, `block_on`, `PoolAsyncExt` |
| `simulta-pipeline` | Streaming pipelines with backpressure and per-stage metrics |
| `simulta-arrow` | Morsel-driven Arrow kernels: `par_map`, `par_filter`, `HashAggregate`, `JoinTable`, `par_sort` |
| `compat/rayon-core` | rayon-core 1.13.0's public API on simulta-core (drop-in via `[patch]`) |
| `compat/rayon` | Upstream rayon 1.12.0, unmodified, built on `compat/rayon-core` |

## Quality and safety

- 226 tests: unit and integration tests per crate, plus the 24 README examples, which run
  as doc tests. The full suite is run 15 to 40 times in a row after every scheduler change to
  catch ordering bugs; it is clean at every pushed commit.
- **Miri.** Dedicated test suites drive every `unsafe` path (stack and heap jobs, latches,
  scopes, batch descriptors, affinity, graphs, arenas, isolation, reserve workers, owned
  `Vec` draining including panics and early exits) under Miri with Tree Borrows, across
  multiple thread-scheduling seeds. Miri found two undefined-behaviour bugs, both fixed: a
  completion latch living on the caller's stack while the setter still referenced it, and an
  arena reference count that was released through a pointer with read-only provenance.
- **loom.** The concurrency protocols are model-checked over all thread interleavings: the
  parking/wake-up handshake for injected work, latch completion and spinning hand-off, the
  batch mailbox reference counting (a worker can never read a freed descriptor), and the arena
  overflow hand-off (a rejected job is never stranded), and the run-state machine that drives
  futures as pool jobs (a wake-up during a poll is never lost, a future is never polled by two
  jobs at once). loom led to an explicit fence in the
  targeted wake-up path, so correctness no longer depends on sequentially consistent loads
  and stores alone.
- **Fuzzing.** cargo-fuzz targets decode arbitrary bytes as Windows processor records, Linux cpulists and keyed-state
  checkpoint snapshots (malformed snapshots restore nothing, accepted ones round-trip), and
  check that checkpoint stage names cannot leave the checkpoint directory. Fuzzing bounded the
  memory of cpulist parsing and of snapshot preallocation.
- **Stress and soak.** 20,000 tokens with random deadlines must all be woken by the timer
  thread; children registered concurrently with a parent's cancellation must all be
  cancelled (this found that dropping an intermediate token cut its descendants off, now
  fixed); a soak mixes arenas, timeouts, cancellations, memory budgets and spills and checks
  that every arena settles with no leaked reservations or spill bytes
  (`SIMULTA_SOAK_SECS` sets its length).
- **rayon's test suites.** rayon's 578 tests and rayon-core's 110 run against the simulta
  scheduler through `compat/`. They found three scheduler bugs, all fixed: a steal-half
  optimization handed the thief the newest job of the stolen batch, so `find_any` over a huge
  range could miss the half holding the match, and moving the owner's fork-join entries away
  nested stacks until they overflowed (thieves now take exactly the victim's oldest `join`
  entry, and batch-steal only detached jobs); a worker could exit between its last search and the terminate check, leaking a job
  pushed just before the pool was dropped; and a panic in a `thread_name` callback left the
  already started workers running forever.
- Dedicated regression tests cover the scheduler's riskier paths: a barrier that deadlocks
  without blocking compensation, arenas dropped immediately after use (a use-after-free that
  was found and fixed), allocation counting for graph reruns, re-entrancy with and without
  isolation, and concurrency caps under contention.
- `unsafe` is confined to the scheduler internals (type-erased job references, stack-allocated
  jobs, lifetime-erased batch descriptors). Every `unsafe` block carries a `SAFETY` comment,
  `unsafe_op_in_unsafe_fn` is denied workspace-wide, and clippy runs with
  `undocumented_unsafe_blocks`.
- Panics never cross into the scheduler. They are caught per job and re-raised in the caller
  (`join`, `scope`, `install`, graphs, batches), returned as errors (`task`, `pipeline`), or
  passed to a configurable panic handler (`spawn`).
- External input is bounded: configuration size and ranges, metric name sanitization,
  Prometheus label escaping, checkpoint stage names.

## Limitations

- **NUMA placement is experimental and unproven.** `NumaPolicy::Auto` places threads on
  their NUMA node and orders stealing by distance, but benchmarks on a 2-socket Xeon X5690
  (2 NUMA nodes, 24 threads) show no consistent gain over `Disabled`. Root cause: thread
  placement alone cannot ensure data locality — slices are allocated on whichever node runs
  first, and work stealing moves tasks across nodes. Fixing this requires NUMA-aware
  allocation (per-node arenas). The code is kept for future contributors; see `NumaPolicy`
  docs for the full analysis.
- **Measured on small hardware only.** All numbers come from a 2-vCPU VM. Hybrid-core
  scheduling, the affinity partitioner and the spinning cap target large machines and have
  only been tested functionally (with simulated topologies), not benchmarked on them.
- **simulta's native iterator API covers rayon's common surface, not all of it.** Code that
  needs the rest (or third-party plumbing) uses the drop-in `compat/` crates, which cover all
  of rayon but run rayon's own iterator code: simulta-iter's extras (branchless filters,
  deterministic reductions, timed leaves, cancellation) are only in the native API.
- **Topology detection outside Linux is compile-checked only.** Windows (NUMA nodes, cores,
  packages and efficiency classes via `GetLogicalProcessorInformationEx`, record parser
  unit-tested) and macOS (performance and efficiency core counts via `sysctl`) builds pass
  `cargo clippy` for those targets but have not run on such machines yet. macOS does not
  say which logical CPU is which kind and does not support pinning, so there kinds only size
  pools filtered by core kind.
- **CPU-time metering depends on the OS thread clock.** Under WSL2 that clock reports about
  10% more CPU time than the wall time spent in the jobs, which a single thread cannot use,
  so arena CPU times read high there; busy time is unaffected.

## Development

```sh
cargo build --workspace
cargo test --workspace
cargo clippy --workspace --all-targets --all-features
cargo bench -p simulta --bench versus_rayon
cargo bench -p simulta --bench features

# Verification without CI: fmt, clippy (-D warnings), tests, the rayon-core compat suites
# and a check that compat/rayon is still byte-identical to the upstream release
scripts/verify.sh quick
# ...plus rayon's full test suite on the simulta core, repeated test runs, Miri, loom and
# fuzzing (nightly toolchain with miri, cargo-fuzz)
scripts/verify.sh full

# The drop-in crates (their own workspace)
(cd compat && cargo test -p rayon-core && cargo test -p rayon)
# Upstream rayon versus rayon on simulta, same program
scripts/bench-compat.sh

# Individually:
MIRIFLAGS="-Zmiri-disable-isolation -Zmiri-tree-borrows -Zmiri-ignore-leaks" \
    cargo +nightly miri test -p simulta-core --test miri
RUSTFLAGS="--cfg loom" cargo test -p simulta-core --release --lib loom
(cd fuzz && cargo +nightly fuzz run cpu_list -- -max_total_time=60)
```

Minimum supported Rust version: 1.88.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option. Portions of `simulta-core` and everything under
`compat/` derive from [rayon](https://github.com/rayon-rs/rayon), under the same terms.
