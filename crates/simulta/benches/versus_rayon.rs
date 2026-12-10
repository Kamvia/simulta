// File: simulta/crates/simulta/benches/versus_rayon.rs
use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

const SIZES: [usize; 3] = [10_000, 1_000_000, 10_000_000];

fn data(n: usize) -> Vec<u64> {
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        })
        .collect()
}

fn fib_simulta(n: u32) -> u64 {
    if n < 2 {
        return u64::from(n);
    }
    let (a, b) = simulta::join(|| fib_simulta(n - 1), || fib_simulta(n - 2));
    a + b
}

fn fib_rayon(n: u32) -> u64 {
    if n < 2 {
        return u64::from(n);
    }
    let (a, b) = rayon::join(|| fib_rayon(n - 1), || fib_rayon(n - 2));
    a + b
}

fn bench_map_sum(c: &mut Criterion) {
    let mut group = c.benchmark_group("map_sum");
    for n in SIZES {
        let v = data(n);
        group.bench_with_input(BenchmarkId::new("simulta", n), &v, |b, v| {
            use simulta::prelude::*;
            b.iter(|| black_box(v.par_iter().map(|x| x.wrapping_mul(31) >> 3).sum::<u64>()));
        });
        group.bench_with_input(BenchmarkId::new("rayon", n), &v, |b, v| {
            use rayon::prelude::*;
            b.iter(|| black_box(v.par_iter().map(|x| x.wrapping_mul(31) >> 3).sum::<u64>()));
        });
    }
    group.finish();
}

fn bench_collect(c: &mut Criterion) {
    let mut group = c.benchmark_group("filter_collect");
    for n in SIZES {
        let v = data(n);
        group.bench_with_input(BenchmarkId::new("simulta", n), &v, |b, v| {
            use simulta::prelude::*;
            b.iter(|| black_box(v.par_iter().filter(|x| *x % 3 == 0).copied().collect::<Vec<u64>>()));
        });
        group.bench_with_input(BenchmarkId::new("rayon", n), &v, |b, v| {
            use rayon::prelude::*;
            b.iter(|| black_box(v.par_iter().filter(|x| *x % 3 == 0).copied().collect::<Vec<u64>>()));
        });
    }
    group.finish();
}

fn bench_small_loops(c: &mut Criterion) {
    let mut group = c.benchmark_group("small_sum");
    for n in [1_000usize, 10_000, 100_000] {
        let v = data(n);
        group.bench_with_input(BenchmarkId::new("simulta_iter", n), &v, |b, v| {
            use simulta::prelude::*;
            b.iter(|| black_box(v.par_iter().map(|x| x >> 3).sum::<u64>()));
        });
        group.bench_with_input(BenchmarkId::new("simulta_batch", n), &v, |b, v| {
            use simulta::prelude::*;
            b.iter(|| black_box(v.par_batch_map_reduce(0, |c| c.iter().map(|x| x >> 3).sum::<u64>(), |a, b| a + b)));
        });
        group.bench_with_input(BenchmarkId::new("rayon", n), &v, |b, v| {
            use rayon::prelude::*;
            b.iter(|| black_box(v.par_iter().map(|x| x >> 3).sum::<u64>()));
        });
    }
    group.finish();
}

fn bench_graph(c: &mut Criterion) {
    use std::sync::atomic::{AtomicU64, Ordering};
    let mut group = c.benchmark_group("fanout64");
    let acc = AtomicU64::new(0);
    let work = |i: u64| {
        let mut x = i;
        for _ in 0..200 {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        }
        acc.fetch_add(x & 1, Ordering::Relaxed);
    };
    let mut g = simulta::graph::Graph::new("fan");
    let start = g.task("start", || {});
    let end = g.task("end", || {});
    for i in 0..64u64 {
        let t = g.task("w", move || work(i));
        g.precede(start, t).precede(t, end);
    }
    let exec = g.compile().expect("valid graph");
    group.bench_function("simulta_graph", |b| b.iter(|| exec.run()));
    group.bench_function("simulta_scope", |b| {
        b.iter(|| {
            simulta::scope(|s| {
                for i in 0..64u64 {
                    s.spawn(move |_| work(i));
                }
            })
        })
    });
    group.bench_function("rayon_scope", |b| {
        b.iter(|| {
            rayon::scope(|s| {
                for i in 0..64u64 {
                    s.spawn(move |_| work(i));
                }
            })
        })
    });
    group.finish();
}

fn bench_sort(c: &mut Criterion) {
    let mut group = c.benchmark_group("sort_unstable");
    group.sample_size(20);
    let v = data(2_000_000);
    group.bench_function("simulta", |b| {
        use simulta::prelude::*;
        b.iter_batched_ref(|| v.clone(), |w| w.par_sort_unstable(), criterion::BatchSize::LargeInput);
    });
    group.bench_function("rayon", |b| {
        use rayon::prelude::*;
        b.iter_batched_ref(|| v.clone(), |w| w.par_sort_unstable(), criterion::BatchSize::LargeInput);
    });
    group.finish();
}

fn bench_stable_sort(c: &mut Criterion) {
    let mut group = c.benchmark_group("sort_stable");
    group.sample_size(20);
    let v = data(2_000_000);
    group.bench_function("simulta", |b| {
        use simulta::prelude::*;
        b.iter_batched_ref(|| v.clone(), |w| w.par_sort(), criterion::BatchSize::LargeInput);
    });
    group.bench_function("rayon", |b| {
        use rayon::prelude::*;
        b.iter_batched_ref(|| v.clone(), |w| w.par_sort(), criterion::BatchSize::LargeInput);
    });
    group.finish();
}

fn bench_try_for_each(c: &mut Criterion) {
    let mut group = c.benchmark_group("try_for_each_1m");
    let v = data(1_000_000);
    let check = |x: &u64| if *x == u64::MAX { Err(*x) } else { Ok(()) };
    group.bench_function("simulta", |b| {
        use simulta::prelude::*;
        b.iter(|| black_box(v.par_iter().try_for_each(check)))
    });
    group.bench_function("rayon", |b| {
        use rayon::prelude::*;
        b.iter(|| black_box(v.par_iter().try_for_each(check)))
    });
    group.finish();
}

fn bench_join(c: &mut Criterion) {
    let mut group = c.benchmark_group("join_fib25");
    group.bench_function("simulta", |b| b.iter(|| black_box(fib_simulta(25))));
    group.bench_function("rayon", |b| b.iter(|| black_box(fib_rayon(25))));
    group.finish();
}

criterion_group!(
    benches,
    bench_graph,
    bench_small_loops,
    bench_map_sum,
    bench_collect,
    bench_sort,
    bench_stable_sort,
    bench_try_for_each,
    bench_join
);
criterion_main!(benches);
