# simulta benchmarks

This document describes how simulta is benchmarked, lists the latest results with their
confidence intervals, and explains what each result does and does not show.

## Environment

| Item | Value |
|---|---|
| CPU | Intel Xeon @ 2.10 GHz, 2 vCPUs (virtual machine), 1 NUMA node |
| Memory | 7 GiB |
| OS | Linux 6.18 |
| Compiler | rustc 1.97.0, `--release` profile with thin LTO and `codegen-units = 1` |
| Baseline | rayon 1.12.0 |
| Harness | criterion 0.8 |
| Date | 2026-11-24, pre-release build |

A 2-vCPU VM is the least favorable setting for simulta's scheduling features: there is no NUMA
distance to exploit, no hybrid cores, little room for a spinning-thread cap to matter, and
any extra spinning thread competes directly with the workers. Treat differences under about
10% as noise; repeated runs on this machine move by that much.

## Methodology

- Two suites in `crates/simulta/benches/`:
  - `versus_rayon.rs`: identical workloads written against simulta and against rayon.
  - `features.rs`: the cost and benefit of features rayon does not have.
- Settings used for the numbers below: `--warm-up-time 1 --measurement-time 3` for
  `versus_rayon` and `features` and `--measurement-time 3` for the Arrow kernels, with
  criterion's default 100 samples (10 to 20 for the long-running
  groups). All suites ran back to back on an otherwise idle machine.
- Where a result looked like a regression, the same benchmark binaries built from earlier
  commits were run interleaved with the current one (three rounds each), so drift affects
  all of them equally; those comparisons are quoted in the text.
- Unless a benchmark creates a pool explicitly, both libraries use their global pool with
  default settings, and the benchmark thread is **outside** the pool. Every iteration
  therefore pays the cost of entering the pool and waiting for the result, as a typical
  application call would.
- Reported values are the mean time per iteration with criterion's 95% confidence interval.
- Inputs are generated with a fixed-seed xorshift generator, so both libraries process
  identical data.

To reproduce:

```sh
cargo bench -p simulta --bench versus_rayon
cargo bench -p simulta --bench features
# a single group:
cargo bench -p simulta --bench versus_rayon -- small_sum
```

## Results: simulta versus rayon

### Small loops (`small_sum`)

Sum of `x >> 3` over a `Vec<u64>`.

| Elements | simulta `par_batch_map_reduce` | simulta `par_iter` | rayon `par_iter` |
|---:|---:|---:|---:|
| 1,000 | 0.64 µs (0.63 to 0.65) | 2.04 µs (2.00 to 2.07) | 19.88 µs (19.11 to 20.61) |
| 10,000 | 1.82 µs (1.76 to 1.90) | 4.10 µs (3.94 to 4.29) | 20.95 µs (19.04 to 23.70) |
| 100,000 | 8.97 µs (8.79 to 9.18) | 18.00 µs (17.60 to 18.45) | 23.25 µs (22.19 to 24.36) |

**Interpretation.** For short operations the cost is dominated by entering the pool and
coming back, not by the arithmetic. Two mechanisms make the difference:

- The batch path allocates nothing and does not wait for workers. The caller publishes a
  descriptor and starts on the chunks itself; workers that are idle join, and busy ones
  simply never do. At 1,000 elements the caller often finishes alone, in well under a
  microsecond.
- For `par_iter`, a caller outside the pool spins for up to 50 µs instead of sleeping on a
  futex, but only when its recent calls finished within that budget. That removes a sleep
  and wake-up round trip (around 15 µs on this VM) from every short call. rayon always
  sleeps.

The advantage shrinks as the work grows (at 100,000 elements the computation itself
dominates), and it disappears for calls longer than the spin budget.

### Map and sum (`map_sum`)

| Elements | simulta | rayon |
|---:|---:|---:|
| 10,000 | 4.75 µs (4.64 to 4.92) | 23.18 µs (22.56 to 23.81) |
| 1,000,000 | 210.8 µs (207.8 to 213.9) | 205.0 µs (201.0 to 209.1) |
| 10,000,000 | 2.050 ms (1.990 to 2.116) | 1.900 ms (1.868 to 1.934) |

At 10,000 elements the entry and exit effect described above applies (4.9x faster). At 1
million and 10 million elements both libraries are memory-bound: simulta is 3% and 8% slower
in this run. Interleaved runs of the same simulta binary spread from 1.90 to 2.52 ms at 10M,
and earlier runs had simulta 6% faster there, so this is within the machine's noise.

### Filter and collect (`filter_collect`)

Keep elements divisible by 3 and collect them into a `Vec<u64>`.

| Elements | simulta | rayon |
|---:|---:|---:|
| 10,000 | 20.01 µs (19.58 to 20.47) | 38.11 µs (37.00 to 39.32) |
| 1,000,000 | 0.744 ms (0.721 to 0.768) | 2.913 ms (2.889 to 2.938) |
| 10,000,000 | 13.48 ms (13.16 to 13.81) | 34.19 ms (33.68 to 34.73) |

This used to be simulta's weakest result (39% slower at 10,000 elements). Profiling showed
the cost was not the scheduler but the sequential loop inside each leaf: a random 1-in-3
filter mispredicts the "keep this item" branch about a third of the time, and the leaf's
`Vec` grows from empty by doubling. Sequentially, `filter().collect()` of 10,000 `u64` took
25 µs while counting the same items took under 5 µs.

Filters now fill the leaf's `Vec` without a branch per item: each item is written to spare
capacity and the length advances by the predicate's result, in blocks of 256 items. The leaf
reserves the filter's upper bound up front, capped at 256 KiB. This applies to
`filter(..).collect()` and `filter(..).copied().collect()` when the item type has no drop
glue; other types keep the ordinary path. The sequential leaf dropped from 25 µs to under
6 µs, and simulta is now 1.9x faster than rayon at 10,000 elements, 3.9x at 1M and 2.5x at
10M.

### Parallel sort (`sort_unstable`)

`par_sort_unstable` on 2,000,000 random `u64` values.

| simulta | rayon |
|---:|---:|
| 30.43 ms (29.37 to 31.54) | 38.96 ms (37.35 to 40.82) |

simulta splits around the median with the standard library's `select_nth_unstable` (block
partitioning, guaranteed balanced halves), recurses in parallel only to about four leaves per
worker, and sorts the leaves with the standard library's pattern-defeating quicksort. Fewer,
larger and balanced leaves mean less parallel overhead than recursive partitioning all the
way down. The result: 22% less time.

### Stable parallel sort (`sort_stable`)

`par_sort` on 2,000,000 random `u64` values.

| simulta | rayon |
|---:|---:|
| 44.05 ms (42.51 to 45.61) | 93.74 ms (91.91 to 95.59) |

simulta sorts about four leaves per worker with the standard library's stable sort, then
merges pairwise in parallel through one scratch buffer, alternating between the slice and the
buffer so no level copies back. Each merge splits in parallel around a binary-searched pivot.
The result: 53% less time.

### Fallible iteration (`try_for_each_1m`)

`try_for_each` over 1,000,000 `u64` values that all succeed, so the full input is scanned.

| simulta | rayon |
|---:|---:|
| 378.4 µs (364.2 to 466.4) | 403.4 µs (311.9 to 445.2) |

Medians of five interleaved runs; the two are equal within this machine's noise. The earlier
35% gap came from every item reading the shared stop flag through the general cancellation
token. Leaves now poll a plain atomic flag on their first item and then every 32 items, so a
failure still stops all leaves within 32 items of being raised.

### Fork-join (`join_fib25`)

Recursive `join` computing Fibonacci(25): 121,392 joins with almost no work each.

| simulta | rayon |
|---:|---:|
| 1.167 ms (1.149 to 1.185) | 1.153 ms (1.137 to 1.170) |

This measures raw `join` overhead, and the two are equal (1% apart). A 4% gap reported
earlier did not reproduce: best-of-40 runs on one and on two workers put simulta between 2% faster and 1%
slower than rayon, so it was run-to-run noise. The global wake-up counter that originally
made this path 50% slower was removed by not fencing local pushes (see "Scheduler notes"
below).

### Fan-out (`fanout64`)

64 independent tasks of about 200 multiply-add steps each, then a join.

| simulta task graph | simulta `scope` | rayon `scope` |
|---:|---:|---:|
| 8.02 µs (7.6 to 8.7) | 8.84 µs (8.7 to 10.8) | 36.84 µs (34.7 to 42.1) |

The whole operation is short, so the entry and exit effect dominates again. The compiled
graph is slightly faster than `scope` because it allocates nothing per run.

## Results: simulta features

### Task graph reruns (`tiny_tasks_x256`)

256 near-empty tasks between a start and an end task, run **inside** the pool so that entry
cost is excluded.

| simulta graph rerun | simulta `scope` | rayon `scope` |
|---:|---:|---:|
| 38.82 µs (32.2 to 67.8) | 116.4 µs (73.7 to 123.1) | 115.9 µs (109.4 to 121.8) |

Per-task overhead: about 0.15 µs per task for a compiled graph against about 0.5 µs for a
scope spawn. Scope spawns allocate a boxed job per task, while graph nodes are preallocated
once at compile time and reruns allocate nothing (checked by a counting-allocator test). Use
graphs for task structures that repeat.

The 256 ready nodes start in one worker's deque. Each worker keeps two deques: one for `join`
entries, from which thieves take exactly one job (the oldest), and one for detached jobs
(spawns, scope jobs, graph nodes), from which a thief takes up to 32 at once when 32 or more
are queued. Medians of five interleaved runs, from five runs each: one-job stealing had put
the graph rerun at 54 to 77 µs, and the split deques bring it back to 39 to 45 µs.

### Isolation overhead (`isolation_fib20`)

| Plain `join` tree | Same tree inside `isolate` |
|---:|---:|
| 124.4 µs (122.3 to 126.5) | 129.8 µs (127.4 to 132.3) |

Isolation costs about 4% here (within noise in earlier runs) when there is no foreign work
to avoid. Its cost appears only when a
waiting thread has to skip unrelated jobs, and in that case skipping them is the point.

### Reproducible float sums (`float_sum_1m`)

Sum of 1,000,000 `f64` values.

| Variant | Time | Throughput |
|---|---:|---:|
| adaptive (default, not reproducible) | 425.0 µs (417.6 to 433.6) | 2.35 G elements/s |
| `with_deterministic(4096)` | 423.3 µs (419.2 to 427.6) | 2.36 G elements/s |
| `with_deterministic(65536)` | 412.8 µs (408.0 to 418.4) | 2.42 G elements/s |
| `par_batch_map_reduce`, 64 fixed chunks | 379.8 µs (377.3 to 382.6) | 2.63 G elements/s |

Reproducibility costs nothing measurable here. The tree shape is fixed by length instead of
by stealing, but it has the same number of leaves, so load balance is unchanged at this size.
The tests confirm bit-identical results across runs and across pools of 1, 2, 3 and 5
threads, while the adaptive sum produced 10 distinct results in 80 runs.

### Cache affinity (`affinity_10_passes_4m`)

Ten in-place passes over a 4 MiB `f64` array split into four chunks per worker.

| `par_batch_mut` | `par_batch_affine_mut` |
|---:|---:|
| 857.2 µs (799.9 to 921.7) | 745.8 µs (732.8 to 759.6) |

**No conclusion on this machine.** The affine variant is 13% faster in this run and was 12%
slower in the previous one; the plain variant's wide interval shows how noisy this group is
here. Affinity pays off when each worker's chunks
stay in that core's private cache between passes. With 2 vCPUs, 2 MiB of data per worker
exceeds the per-core cache, so nothing stays warm, and the replay bookkeeping (each worker
scans the ownership table) is pure overhead. The feature targets many-core machines with
working sets that fit per-core caches; it has not been measured on one yet.

### Arena overhead (`arena_fib18`)

| `pool.install` | `arena.install` (limit = all workers) | `arena.install` with `cpu_time(true)` |
|---:|---:|---:|
| 72.87 µs (71.80 to 74.20) | 73.20 µs (72.48 to 74.01) | 75.74 µs (74.30 to 77.71) |

An arena adds under 1% in this run (3% in earlier ones): a concurrency permit and two
monotonic clock reads (busy time) per entering worker, and isolated waiting. CPU-time
metering adds about 3.5% more: two reads of the
per-thread CPU clock per entry, about 240 ns each on this VM (a system call, not vDSO).

Accuracy: a 2-worker arena burning about 255 ms of CPU reports 99.96% of the process CPU time
measured with `getrusage` over the same interval (`tests/arena_metering.rs`).

### Pipelines (`pipeline_100k`)

100,000 items through source, a two-replica map and a sink, with channel capacity 1024.
Each run includes spawning and joining the stage threads.

| Stage | Time per 100k items | Throughput |
|---|---:|---:|
| `par_map` (unordered) | 28.50 ms (27.10 to 29.97) | 3.5 M items/s |
| `par_map_ordered` | 49.87 ms (48.56 to 51.26) | 2.0 M items/s |

The per-item work is trivial, so these numbers measure the channel cost: about 280 ns per
item end to end (three hops) on this VM. Preserving order adds a dispatcher, a sequence-number re-order
buffer and a permit channel, which doubles the per-item cost. Use pipelines for streams whose
stages do real work per item, or batch items with `.batch(n)`.

## Scheduler notes behind the numbers

Several results above come from changes that were measured, kept or rejected on this
machine:

- **No fence on local pushes.** Fencing every `join` push to keep the wake-up protocol strict
  made fork-join 50% slower. Local pushes now skip the fence: a missed wake-up there can only
  delay parallelism, because the pushing worker runs the job itself. Injected jobs, which
  have no owner, keep the full fence.
- **No steal-half.** Stealing half a victim's deque made fork-join slower, because owners
  expect to pop their fork-join entries back. Restricting it to deques of 32 or more jobs was
  not enough: nested parallel iterators build deep deques of fork-join entries, and rayon's
  test suite showed two failures. The thief ran the newest stolen job instead of the oldest,
  largest one, so `find_any` over a huge range could miss the half holding the match. Moving
  the owner's entries away also made owners wait and steal back, nesting stacks until they
  overflowed. `join` entries now live in their own deque, and thieves take exactly one, the
  victim's oldest.
- **Batch stealing for detached jobs only.** Spawns, scope jobs and graph nodes go to a
  second per-worker deque that no owner waits to pop back. A thief takes up to 32 jobs at once
  when 32 or more are queued, and single jobs otherwise. A shared counter of open `join`
  entries, tried first to guard batch stealing on one deque, cost 6 to 10% on `join_fib25`;
  the split deques cost nothing there (1.08 ms against 1.11 ms in interleaved runs).
- **External spin budget.** A fixed 5 µs spin helped tiny calls but not 10 to 50 µs ones;
  50 µs, gated on each calling thread's recent job durations, gave the results above.

## Results: arena measurements (`arenas`)

`cargo bench -p simulta --bench arenas`, 2 workers.

**CPU-time accounting.** Jobs spin for a fixed time and add up their own measured duration;
the arena's meters are compared with that sum.

| Work | Measured inside the jobs | Arena busy time | Arena CPU time |
|---|---:|---:|---:|
| 100,000 jobs of 10 µs | 1.078 s | 1.158 s (+7.4%) | 1.135 s (+5.3%) |
| 20,000 jobs of 100 µs | 2.033 s | 2.052 s (+1.0%) | 2.034 s (+0.1%) |
| 2,000 jobs of 1 ms | 2.009 s | 2.013 s (+0.2%) | 1.987 s (-1.1%) |

For jobs of 100 µs and longer both meters are within about 1%. For 10 µs jobs they also
count the scheduler's own per-job work (taking the job, the permit, the clock reads), about
0.5 to 0.8 µs per job, which is real CPU time spent on the arena's behalf.

**Memory budget.** Reserve and release of random sizes; contended means both workers at once.

| Limit | Reserve + release, 1 thread | Same, 2 threads contended | Peak | Refused | Used afterwards |
|---|---:|---:|---:|---:|---:|
| 1 MiB | 36.0 ns | 32.1 ns | 1,023 KiB | 31.7% | 0 |
| 64 MiB | 37.0 ns | 146.3 ns | 65,535 KiB | 21.4% | 0 |

The limit is never exceeded (the bench asserts it) and every reservation is returned. A
reservation is a single atomic update; under contention it costs more when most requests
succeed (64 MiB) than when the budget is nearly always full and requests fail fast (1 MiB).

## Results: Arrow kernels (`simulta-arrow`)

`cargo bench -p simulta-arrow --bench kernels`. Input: 2,000,000 rows (Int64 key with 1,000
distinct values, Int64 value, Float64 price) in 65,536-row batches, cut into 32,768-row
morsels. Each kernel runs on a 1-worker pool and on a pool with every worker (2 here).

| Kernel | 1 worker | 2 workers | Speedup |
|---|---:|---:|---:|
| filter (`value < 100`) | 14.18 ms (13.21 to 15.19) | 5.93 ms (5.11 to 6.90) | 2.4x |
| hash aggregate: count, sum, max by key | 74.10 ms (71.58 to 76.41) | 56.57 ms (55.48 to 57.85) | 1.3x |
| hash join: build 200k unique keys, probe 2M | 190.3 ms (181.2 to 200.4) | 125.9 ms (120.8 to 130.5) | 1.5x |
| sort on (key asc, price desc) | 446.2 ms (432.6 to 460.8) | 283.7 ms (273.0 to 295.0) | 1.6x |

The filter scales past 2x because the two-worker run also overlaps memory stalls. Aggregate
and join scale less than linearly (aggregate measured 1.9x in an earlier run, so its
two-worker time varies a lot here) because phase 2 (merging or building one table per hash
partition) has fewer, larger tasks than phase 1.

Sort keys are encoded in the Arrow row format, whose byte order is the sort order. Keys up to
32 bytes are copied inline next to their row reference, so the stable parallel merge sort
scans contiguous memory; a first version that compared rows through references into
per-morsel buffers took 1.56 s on one worker, 3.5 times longer, because nearly every
comparison missed the cache.

## Results: rayon on simulta (`compat/`)

`scripts/bench-compat.sh` builds one program, written only against rayon's API, twice:
against upstream rayon 1.12.0, and with `[patch]` pointing at `compat/` (upstream rayon's
iterator code on a rayon-core implemented with simulta-core). Only the scheduler differs. 2
workers; each value is the median of three alternating rounds, each itself a median.

| Workload | rayon (upstream) | rayon on simulta | Ratio |
|---|---:|---:|---:|
| sum 10k | 17.0 µs | 3.1 µs | 5.40x faster |
| map + sum 1M | 203.7 µs | 199.9 µs | equal |
| map + sum 10M | 2,023 µs | 2,111 µs | equal |
| filter + collect 10k | 34.4 µs | 37.8 µs | 1.10x slower |
| filter + collect 1M | 2,611 µs | 2,603 µs | equal |
| map + collect 1M (indexed) | 340.2 µs | 332.4 µs | equal |
| `par_sort_unstable` 1M | 18.81 ms | 17.36 ms | 1.08x faster |
| `par_sort` 1M | 43.77 ms | 41.69 ms | equal |
| `join` fib(22) | 286.4 µs | 292.3 µs | equal |
| scope, 256 tiny spawns | 120.8 µs | 125.9 µs | equal |
| nested `flat_map` 1k x 1k | 255.1 µs | 232.8 µs | 1.10x faster |
| `par_bridge` 100k | 9.04 ms | 9.53 ms | 1.06x slower |
| `par_lines` + count | 123.3 µs | 137.8 µs | 1.12x slower |
| `broadcast` | 6.0 µs | 3.1 µs | 1.92x faster |
| `find_any` over 10M (no match) | 7.28 ms | 3.40 ms | 2.14x faster |

Small inputs gain most, from simulta's shorter wake-up path, and `find_any` doubles in speed
from oldest-first stealing. Across this run and the previous one, `filter + collect 10k`,
`par_lines` and `par_bridge` came out 6 to 12% slower both times, so those small gaps look
real rather than noise; the others moved between runs. The native simulta API is faster than both
where its own iterator code differs (for example filter + collect, see above).

## NUMA placement status

NUMA-aware placement (`NumaPolicy::Auto`) was tested on a 2-socket Intel Xeon X5690
(2 NUMA nodes, 12 cores / 24 threads, 224 GB DDR3L, Proxmox VE). Results were
**inconsistent**: some runs showed marginal improvement with `Auto`, others showed marginal
regression. No configuration produced a reliable, repeatable gain over `NumaPolicy::Disabled`.

**Root cause:** In a work-stealing pool, thread placement alone cannot ensure data locality.
Two problems:

1. **Allocation placement:** Parallel slices are allocated by whichever thread runs first,
   not necessarily on the NUMA node whose workers will process them.
2. **Work stealing crosses nodes:** Stolen tasks execute on a different node from where their
   data was allocated, negating any placement benefit.

**What would fix it:** NUMA-aware allocation — per-node memory arenas that pin data to the
same node as the threads processing it. This is a significant undertaking and is left as
future work.

The detection and placement code is functional and correct. It is kept in the codebase for
future contributors. See the `NumaPolicy` doc comment in `pool.rs` for the full analysis.

## What has not been measured

- Hybrid CPUs: core filters and keeping the high-priority lane off efficiency cores.
- Machines with many cores: the spinning cap and the affinity partitioner are designed for
  them.

These features are covered by functional tests on simulated topologies, but their
performance claims remain unverified until they are run on such hardware.

## Open performance items

- rayon on simulta: `filter + collect` at 10k, `par_lines` and `par_bridge` 6 to 12% slower
  than upstream rayon in two runs.
