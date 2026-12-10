// File: simulta/crates/simulta/benches/features.rs
//! Costs and benefits of the features that have no rayon equivalent.

use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use simulta::prelude::*;
use simulta::{Affinity, ThreadPoolBuilder};

fn data_f64(n: usize) -> Vec<f64> {
    let mut x: u64 = 0x2545_F491_4F6C_DD1D;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x as f64 / u64::MAX as f64) - 0.5
        })
        .collect()
}

fn fib(n: u32) -> u64 {
    if n < 2 {
        return u64::from(n);
    }
    let (a, b) = simulta::join(|| fib(n - 1), || fib(n - 2));
    a + b
}

/// Cost of wrapping fork-join work in an isolation region.
fn bench_isolation(c: &mut Criterion) {
    let mut group = c.benchmark_group("isolation_fib20");
    let pool = ThreadPoolBuilder::new().build().expect("pool");
    group.bench_function("plain", |b| b.iter(|| pool.install(|| black_box(fib(20)))));
    group.bench_function("isolated", |b| b.iter(|| pool.install(|| simulta::isolate(|| black_box(fib(20))))));
    group.finish();
}

/// Cost of reproducible floating-point reductions versus the adaptive default.
fn bench_deterministic(c: &mut Criterion) {
    let mut group = c.benchmark_group("float_sum_1m");
    let v = data_f64(1_000_000);
    group.throughput(Throughput::Elements(v.len() as u64));
    group.bench_function("adaptive", |b| b.iter(|| black_box(v.par_iter().copied().sum::<f64>())));
    for basesize in [4_096usize, 65_536] {
        group.bench_with_input(BenchmarkId::new("deterministic", basesize), &basesize, |b, &bs| {
            b.iter(|| black_box(v.par_iter().copied().with_deterministic(bs).sum::<f64>()));
        });
    }
    group.bench_function("batch_reduce_fixed_chunks", |b| {
        b.iter(|| black_box(v.par_batch_map_reduce(64, |c| c.iter().sum::<f64>(), |a, b| a + b)));
    });
    group.finish();
}

/// Repeated passes over the same array, with and without replaying chunk ownership.
fn bench_affinity(c: &mut Criterion) {
    let mut group = c.benchmark_group("affinity_10_passes_4m");
    group.sample_size(20);
    let pool = ThreadPoolBuilder::new().build().expect("pool");
    let chunks = pool.current_num_threads() * 4;
    let mut v = vec![1.0f64; 4 * 1024 * 1024 / 8];
    group.bench_function("batch", |b| {
        b.iter(|| {
            pool.install(|| {
                for _ in 0..10 {
                    v.par_batch_mut(|chunk, _| chunk.iter_mut().for_each(|x| *x = *x * 1.000_001 + 0.5));
                }
            });
        });
    });
    let mut affinity = Affinity::new(chunks);
    group.bench_function("batch_affine", |b| {
        b.iter(|| {
            pool.install(|| {
                for _ in 0..10 {
                    v.par_batch_affine_mut(&mut affinity, |chunk, _| {
                        chunk.iter_mut().for_each(|x| *x = *x * 1.000_001 + 0.5);
                    });
                }
            });
        });
    });
    group.finish();
}

/// Rerunning a compiled graph of tiny tasks versus spawning the same tasks into a scope.
fn bench_graph_rerun(c: &mut Criterion) {
    let mut group = c.benchmark_group("tiny_tasks_x256");
    let counter = AtomicU64::new(0);
    let mut g = simulta::graph::Graph::new("tiny");
    let start = g.task("start", || {});
    let end = g.task("end", || {});
    for _ in 0..256 {
        let t = g.task("t", || {
            counter.fetch_add(1, Ordering::Relaxed);
        });
        g.precede(start, t).precede(t, end);
    }
    let exec = g.compile().expect("graph");
    let pool = ThreadPoolBuilder::new().build().expect("pool");
    group.throughput(Throughput::Elements(256));
    group.bench_function("graph_run", |b| b.iter(|| pool.install(|| exec.run())));
    group.bench_function("simulta_scope", |b| {
        b.iter(|| {
            pool.install(|| {
                simulta::scope(|s| {
                    for _ in 0..256 {
                        s.spawn(|_| {
                            counter.fetch_add(1, Ordering::Relaxed);
                        });
                    }
                });
            });
        });
    });
    let rpool = rayon::ThreadPoolBuilder::new().build().expect("rayon pool");
    group.bench_function("rayon_scope", |b| {
        b.iter(|| {
            rpool.install(|| {
                rayon::scope(|s| {
                    for _ in 0..256 {
                        s.spawn(|_| {
                            counter.fetch_add(1, Ordering::Relaxed);
                        });
                    }
                });
            });
        });
    });
    group.finish();
}

/// Overhead of running work through an arena versus installing it on the pool directly.
fn bench_arena(c: &mut Criterion) {
    let mut group = c.benchmark_group("arena_fib18");
    let pool = ThreadPoolBuilder::new().build().expect("pool");
    let arena = pool.arena(pool.current_num_threads());
    group.bench_function("pool_install", |b| b.iter(|| pool.install(|| black_box(fib(18)))));
    group.bench_function("arena_install", |b| b.iter(|| arena.install(|| black_box(fib(18)))));
    let metered = pool.arena_builder(pool.current_num_threads()).cpu_time(true).build();
    group.bench_function("arena_install_cpu_time", |b| b.iter(|| metered.install(|| black_box(fib(18)))));
    group.finish();
}

/// Throughput of a three-stage pipeline with a replicated middle stage.
fn bench_pipeline(c: &mut Criterion) {
    let mut group = c.benchmark_group("pipeline_100k");
    group.sample_size(10);
    group.throughput(Throughput::Elements(100_000));
    for ordered in [false, true] {
        let name = if ordered { "par_map_ordered" } else { "par_map" };
        group.bench_function(name, |b| {
            b.iter(|| {
                let total = Arc::new(AtomicU64::new(0));
                let sink = Arc::clone(&total);
                let builder = simulta::pipeline::Pipeline::new("bench").capacity(1024).source("src", 0u64..100_000);
                let work = |x: u64| x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(7);
                let ready = if ordered {
                    builder.par_map_ordered("work", 2, work).sink("sum", move |x| {
                        sink.fetch_add(x & 1, Ordering::Relaxed);
                    })
                } else {
                    builder.par_map("work", 2, work).sink("sum", move |x| {
                        sink.fetch_add(x & 1, Ordering::Relaxed);
                    })
                };
                ready.run().expect("run").join().expect("join");
                black_box(total.load(Ordering::Relaxed))
            });
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_isolation,
    bench_deterministic,
    bench_affinity,
    bench_graph_rerun,
    bench_arena,
    bench_pipeline
);
criterion_main!(benches);
