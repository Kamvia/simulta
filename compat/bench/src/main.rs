// File: simulta/compat/bench/src/main.rs
//! Workloads written against rayon's API only. Prints `name<TAB>microseconds` (median of
//! repeated runs) for each.

use std::hint::black_box;
use std::time::Instant;

use rayon::prelude::*;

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

fn fib(n: u32) -> u64 {
    if n < 2 {
        return u64::from(n);
    }
    let (a, b) = rayon::join(|| fib(n - 1), || fib(n - 2));
    a + b
}

fn median_us(mut f: impl FnMut()) -> f64 {
    for _ in 0..3 {
        f();
    }
    // Enough repetitions for about 0.3 s, at least 5.
    let probe = Instant::now();
    f();
    let one = probe.elapsed().as_secs_f64().max(1e-7);
    let reps = ((0.3 / one) as usize).clamp(5, 20_000);
    let mut samples: Vec<f64> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn main() {
    let small = data(10_000);
    let large = data(1_000_000);
    let huge = data(10_000_000);
    let text: String =
        (0..200_000).map(|i| if i % 13 == 0 { '\n' } else { char::from(b'a' + (i % 26) as u8) }).collect();

    let cases: Vec<(&str, Box<dyn FnMut()>)> = vec![
        (
            "sum 10k",
            Box::new(|| {
                black_box(small.par_iter().sum::<u64>());
            }),
        ),
        (
            "map+sum 1M",
            Box::new(|| {
                black_box(large.par_iter().map(|x| x.wrapping_mul(31) >> 3).sum::<u64>());
            }),
        ),
        (
            "map+sum 10M",
            Box::new(|| {
                black_box(huge.par_iter().map(|x| x.wrapping_mul(31) >> 3).sum::<u64>());
            }),
        ),
        (
            "filter+collect 10k",
            Box::new(|| {
                black_box(small.par_iter().filter(|x| *x % 3 == 0).copied().collect::<Vec<u64>>());
            }),
        ),
        (
            "filter+collect 1M",
            Box::new(|| {
                black_box(large.par_iter().filter(|x| *x % 3 == 0).copied().collect::<Vec<u64>>());
            }),
        ),
        (
            "map+collect 1M (indexed)",
            Box::new(|| {
                black_box(large.par_iter().map(|x| x ^ 1).collect::<Vec<u64>>());
            }),
        ),
        (
            "sort_unstable 1M",
            Box::new(|| {
                let mut v = large.clone();
                v.par_sort_unstable();
                black_box(v);
            }),
        ),
        (
            "sort (stable) 1M",
            Box::new(|| {
                let mut v = large.clone();
                v.par_sort();
                black_box(v);
            }),
        ),
        (
            "join fib(22)",
            Box::new(|| {
                black_box(fib(black_box(22)));
            }),
        ),
        (
            "scope 256 tiny spawns",
            Box::new(|| {
                let counter = std::sync::atomic::AtomicUsize::new(0);
                rayon::scope(|s| {
                    for _ in 0..256 {
                        s.spawn(|_| {
                            counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        });
                    }
                });
                black_box(counter);
            }),
        ),
        (
            "flat_map nested 1k x 1k",
            Box::new(|| {
                black_box(
                    (0..1_000u64)
                        .into_par_iter()
                        .flat_map(|i| (0..1_000u64).into_par_iter().map(move |j| i ^ j))
                        .sum::<u64>(),
                );
            }),
        ),
        (
            "par_bridge 100k",
            Box::new(|| {
                black_box((0..100_000u64).par_bridge().map(|x| x * 2).sum::<u64>());
            }),
        ),
        (
            "par_lines count",
            Box::new(|| {
                black_box(text.par_lines().filter(|l| l.len() > 5).count());
            }),
        ),
        (
            "broadcast",
            Box::new(|| {
                black_box(rayon::broadcast(|ctx| ctx.index()));
            }),
        ),
        (
            "find_any 10M",
            Box::new(|| {
                black_box(huge.par_iter().find_any(|x| **x == u64::MAX));
            }),
        ),
    ];
    println!("threads\t{}", rayon::current_num_threads());
    for (name, mut case) in cases {
        println!("{name}\t{:.2}", median_us(&mut case));
    }
}
