// File: simulta/crates/simulta-iter/tests/bridge_extend.rs
//! `par_bridge`, `ParallelExtend` and SIMD-sized chunks.

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};

use simulta_core::{ThreadPoolBuilder, topology::Topology};
use simulta_iter::prelude::*;

fn pool() -> simulta_core::ThreadPool {
    ThreadPoolBuilder::new().num_threads(4).topology(Topology::simulated(1, 4)).build().expect("pool")
}

#[test]
fn par_bridge_processes_every_item_once() {
    let pool = pool();
    let seen = AtomicUsize::new(0);
    let mut out: Vec<u64> = pool.install(|| {
        (0..100_000u64)
            .filter(|x| x % 3 != 0)
            .par_bridge()
            .map(|x| {
                seen.fetch_add(1, Ordering::Relaxed);
                x * 2
            })
            .collect()
    });
    out.sort_unstable();
    let expected: Vec<u64> = (0..100_000u64).filter(|x| x % 3 != 0).map(|x| x * 2).collect();
    assert_eq!(out, expected);
    assert_eq!(seen.load(Ordering::Relaxed), expected.len());

    let lines = "a\nbb\nccc\n".repeat(1_000);
    let total: usize = pool.install(|| lines.lines().par_bridge().map(str::len).sum());
    assert_eq!(total, 6_000);
    let none: Vec<u8> = std::iter::empty::<u8>().par_bridge().collect();
    assert!(none.is_empty());
}

#[test]
fn par_bridge_stops_early_and_uses_several_workers() {
    let pool = pool();
    let threads = std::sync::Mutex::new(HashSet::new());
    let found = pool.install(|| {
        (0..u64::MAX).par_bridge().find_any(|&x| {
            threads.lock().unwrap().insert(std::thread::current().id());
            std::hint::black_box(x) == 50_000
        })
    });
    assert_eq!(found, Some(50_000));
    assert!(threads.lock().unwrap().len() > 1, "work spread over workers");
}

#[test]
fn par_extend_appends_in_order() {
    let mut v = vec![1u32, 2];
    v.par_extend((3u32..10_000).into_par_iter().filter(|x| x % 2 == 1));
    assert_eq!(v[..4], [1, 2, 3, 5]);
    assert_eq!(v.len(), 2 + 4_999);

    let mut map: BTreeMap<u32, u32> = BTreeMap::new();
    map.par_extend((0u32..100).into_par_iter().map(|x| (x, x * x)));
    assert_eq!(map[&9], 81);
    let mut s = String::from(">");
    s.par_extend(vec!["a".to_string(), "b".to_string()]);
    assert_eq!(s, ">ab");
}

#[test]
fn simd_chunks_are_lane_multiples() {
    let pool = pool();
    let data: Vec<f32> = (0..10_003).map(|x| x as f32).collect();
    let sizes: Vec<usize> = pool.install(|| data.par_simd_chunks(8).map(<[f32]>::len).collect());
    assert!(sizes[..sizes.len() - 1].iter().all(|n| n % 8 == 0), "{sizes:?}");
    assert_eq!(sizes.iter().sum::<usize>(), 10_003);
    let mut m = data.clone();
    pool.install(|| m.par_simd_chunks_mut(16).for_each(|c| c.iter_mut().for_each(|x| *x *= 2.0)));
    assert_eq!(m[10_002], 20_004.0);
}

#[test]
fn large_unindexed_collect_keeps_order_and_ownership() {
    use simulta_iter::prelude::*;
    // Above the parallel concatenation threshold, with a type that owns heap memory.
    let pool = simulta_core::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let (numbers, strings) = pool.install(|| {
        let numbers: Vec<u64> = (0..1_000_000u64).into_par_iter().filter(|x| x % 3 == 0).collect();
        let strings: Vec<String> =
            (0..100_000u32).into_par_iter().filter(|x| x % 2 == 0).map(|x| x.to_string()).collect();
        (numbers, strings)
    });
    assert!(numbers.iter().copied().eq((0..1_000_000u64).filter(|x| x % 3 == 0)));
    assert!(strings.iter().cloned().eq((0..100_000u32).filter(|x| x % 2 == 0).map(|x| x.to_string())));
}
