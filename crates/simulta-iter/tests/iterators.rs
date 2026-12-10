// File: simulta/crates/simulta-iter/tests/iterators.rs
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use simulta_core::{CancelToken, ThreadPoolBuilder};
use simulta_iter::prelude::*;

#[test]
fn map_sum_matches_sequential() {
    let v: Vec<u64> = (0..100_000).collect();
    let par: u64 = v.par_iter().map(|x| x * 2).sum();
    let seq: u64 = v.iter().map(|x| x * 2).sum();
    assert_eq!(par, seq);
}

#[test]
fn collect_preserves_order() {
    let out: Vec<u32> = (0u32..50_000).into_par_iter().map(|x| x + 1).collect();
    assert_eq!(out, (1u32..50_001).collect::<Vec<_>>());
    let filtered: Vec<u32> = (0u32..10_000).into_par_iter().filter(|x| x % 3 == 0).collect();
    assert_eq!(filtered, (0u32..10_000).filter(|x| x % 3 == 0).collect::<Vec<_>>());
}

#[test]
fn owned_vec_moves_and_drops_correctly() {
    let drops = Arc::new(AtomicUsize::new(0));
    struct D(Arc<AtomicUsize>, usize);
    impl Drop for D {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    let v: Vec<D> = (0..10_000).map(|i| D(Arc::clone(&drops), i)).collect();
    let total: usize = v.into_par_iter().map(|d| d.1).sum();
    assert_eq!(total, (0..10_000).sum());
    assert_eq!(drops.load(Ordering::Relaxed), 10_000);

    let v: Vec<D> = (0..1_000).map(|i| D(Arc::clone(&drops), i)).collect();
    let found = v.into_par_iter().find_any(|d| d.1 == 500).map(|d| d.1);
    assert_eq!(found, Some(500));
    assert_eq!(drops.load(Ordering::Relaxed), 11_000);
}

#[test]
fn par_iter_mut_and_chunks() {
    let mut v = vec![1u32; 10_000];
    v.par_iter_mut().for_each(|x| *x *= 3);
    assert!(v.iter().all(|&x| x == 3));
    v.par_chunks_mut(100).enumerate().for_each(|(i, chunk)| chunk.iter_mut().for_each(|x| *x = i as u32));
    assert_eq!(v[9_999], 99);
    let sums: Vec<u32> = v.par_chunks(1000).map(|c| c.iter().sum()).collect();
    assert_eq!(sums.len(), 10);
}

#[test]
fn reductions() {
    let v: Vec<i64> = (-500..500).collect();
    assert_eq!(v.par_iter().copied().min(), Some(-500));
    assert_eq!(v.par_iter().copied().max(), Some(499));
    assert_eq!(v.par_iter().max_by_key(|x| x.abs()).copied(), Some(-500));
    assert_eq!(v.par_iter().count(), 1000);
    assert_eq!(v.par_iter().copied().reduce(|| 0, |a, b| a + b), -500);
    assert_eq!(v.par_iter().copied().reduce_with(i64::max), Some(499));
    assert!(v.par_iter().any(|&x| x == 42));
    assert!(v.par_iter().all(|&x| x < 500));
    assert_eq!(v.par_iter().find_first(|&&x| x > 10).copied(), Some(11));
    let p: u64 = (1u64..11).into_par_iter().product();
    assert_eq!(p, 3_628_800);
    let folded: i64 = v.par_iter().fold(|| 0i64, |acc, &x| acc + x).sum();
    assert_eq!(folded, -500);
}

#[test]
fn zip_enumerate_flat_map() {
    let a: Vec<u32> = (0..1000).collect();
    let b: Vec<u32> = (0..1500).map(|x| x * 2).collect();
    let pairs: Vec<(u32, u32)> = a.par_iter().copied().zip(b.par_iter().copied()).collect();
    assert_eq!(pairs.len(), 1000);
    assert_eq!(pairs[999], (999, 1998));
    let idx: Vec<(usize, u32)> = a.par_iter().copied().enumerate().filter(|(i, _)| i % 100 == 0).collect();
    assert_eq!(idx.len(), 10);
    assert!(idx.iter().all(|(i, v)| *i as u32 == *v));
    let flat: Vec<u32> = (0u32..100).into_par_iter().flat_map_iter(|x| 0..x).collect();
    assert_eq!(flat.len(), (0..100).sum::<u32>() as usize);
}

#[test]
fn collections() {
    let m: HashMap<u32, u32> = (0u32..100).into_par_iter().map(|x| (x, x * x)).collect();
    assert_eq!(m[&9], 81);
    let s: HashSet<u32> = (0u32..100).into_par_iter().map(|x| x % 10).collect();
    assert_eq!(s.len(), 10);
    let b: BTreeMap<i32, i32> = (0i32..10).into_par_iter().map(|x| (x, -x)).collect();
    assert_eq!(b[&3], -3);
    let text: String = vec!["ab".to_string(), "cd".to_string()].into_par_iter().collect();
    assert_eq!(text, "abcd");
}

#[test]
fn ranges_of_all_widths() {
    assert_eq!((0u8..255).into_par_iter().map(u64::from).sum::<u64>(), (0u64..255).sum());
    assert_eq!((-1000i64..1000).into_par_iter().sum::<i64>(), -1000);
    assert_eq!((i32::MIN..i32::MIN + 10).into_par_iter().count(), 10);
    let (lo, hi) = (10u64, 5u64);
    assert_eq!((lo..hi).into_par_iter().count(), 0);
}

#[test]
fn sort_unstable_matches_std() {
    let mut x: u64 = 0x2545F4914F6CDD1D;
    let mut v: Vec<u64> = (0..200_000)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % 1000
        })
        .collect();
    let mut expected = v.clone();
    expected.sort_unstable();
    v.par_sort_unstable();
    assert_eq!(v, expected);

    let mut w: Vec<i32> = (0..50_000).rev().collect();
    w.par_sort_unstable_by(|a, b| b.cmp(a).reverse());
    assert!(w.windows(2).all(|p| p[0] <= p[1]));

    let mut same = vec![7u8; 100_000];
    same.par_sort_unstable();
    assert!(same.iter().all(|&b| b == 7));

    let mut keyed: Vec<(u32, u32)> = (0..20_000).map(|i| (i % 97, i)).collect();
    keyed.par_sort_unstable_by_key(|p| p.0);
    assert!(keyed.windows(2).all(|p| p[0].0 <= p[1].0));
}

#[test]
fn cancellation_stops_iteration() {
    let token = CancelToken::new();
    let seen = AtomicUsize::new(0);
    let t = token.clone();
    (0u64..10_000_000).into_par_iter().with_cancel(token).with_min_len(1024).for_each(|i| {
        if i == 0 {
            t.cancel();
        }
        seen.fetch_add(1, Ordering::Relaxed);
    });
    assert!(seen.load(Ordering::Relaxed) < 10_000_000);
}

#[test]
fn runs_inside_custom_pool() {
    let pool = ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    let total: u64 = pool.install(|| (0u64..1_000_000).into_par_iter().with_max_len(10_000).sum());
    assert_eq!(total, 499_999_500_000);
    assert!(pool.metrics().total_jobs() > 0);
}

#[test]
fn panics_propagate() {
    let r = std::panic::catch_unwind(|| {
        (0u32..10_000).into_par_iter().for_each(|x| {
            if x == 5_000 {
                panic!("item failed");
            }
        });
    });
    assert!(r.is_err());
}

#[test]
fn batch_slice_helpers() {
    let v: Vec<u64> = (0..100_000).collect();
    let total = v.par_batch_map_reduce(0, |c| c.iter().sum::<u64>(), |a, b| a + b);
    assert_eq!(total, Some(4_999_950_000));
    let count = AtomicUsize::new(0);
    v.par_batch(|c| {
        count.fetch_add(c.len(), Ordering::Relaxed);
    });
    assert_eq!(count.load(Ordering::Relaxed), 100_000);
    let mut w = vec![0usize; 10_001];
    w.par_batch_mut(|chunk, offset| {
        for (i, x) in chunk.iter_mut().enumerate() {
            *x = offset + i;
        }
    });
    assert!(w.iter().enumerate().all(|(i, &x)| i == x));
}

#[test]
fn deterministic_float_reductions() {
    let mut x: u64 = 0x1234_5678_9ABC_DEF1;
    let v: Vec<f64> = (0..300_000)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x as f64 / u64::MAX as f64 - 0.5) * 10f64.powi((x % 13) as i32 - 6)
        })
        .collect();

    let reference: f64 = v.par_iter().copied().with_deterministic(1024).sum();
    for threads in [1usize, 2, 3, 5] {
        let pool = ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        for _ in 0..10 {
            let s: f64 = pool.install(|| v.par_iter().copied().with_deterministic(1024).sum());
            assert_eq!(s.to_bits(), reference.to_bits(), "threads {threads}");
            let r =
                pool.install(|| v.par_iter().with_deterministic(1024).map(|x| x * 1.5).reduce(|| 0.0, |a, b| a + b));
            let r_ref = v.par_iter().with_deterministic(1024).map(|x| x * 1.5).reduce(|| 0.0, |a, b| a + b);
            assert_eq!(r.to_bits(), r_ref.to_bits());
        }
    }
    let batch_ref = v.par_batch_map_reduce(16, |c| c.iter().sum::<f64>(), |a, b| a + b).unwrap();
    for _ in 0..10 {
        let b = v.par_batch_map_reduce(16, |c| c.iter().sum::<f64>(), |a, b| a + b).unwrap();
        assert_eq!(b.to_bits(), batch_ref.to_bits());
    }
    let collected: Vec<f64> = v.par_iter().copied().with_deterministic(100).filter(|x| *x > 0.0).collect();
    assert_eq!(collected, v.iter().copied().filter(|x| *x > 0.0).collect::<Vec<_>>());
}

/// Shows how often the adaptive (default) tree changes a float sum; not asserted.
#[test]
#[ignore = "diagnostic"]
fn adaptive_float_sum_variability() {
    let v: Vec<f64> = (0..300_000u64)
        .map(|i| ((i * 2_654_435_761) % 1_000_003) as f64 * 1e-7 + 1e9 * ((i % 7) as f64 - 3.0))
        .collect();
    let mut distinct = std::collections::HashSet::new();
    for threads in [1usize, 2, 3, 4] {
        let pool = ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        for _ in 0..20 {
            let s: f64 = pool.install(|| v.par_iter().copied().sum());
            distinct.insert(s.to_bits());
        }
    }
    println!("distinct adaptive results: {}", distinct.len());
}

#[test]
fn filter_collect_matches_sequential_across_block_boundaries() {
    let pool = ThreadPoolBuilder::new().num_threads(3).build().expect("pool");
    for n in [0usize, 1, 255, 256, 257, 511, 512, 513, 10_000, 100_003] {
        let v: Vec<u64> = (0..n as u64).map(|x| x.wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect();
        let keep = |x: &u64| x.is_multiple_of(3);
        let seq: Vec<u64> = v.iter().copied().filter(keep).collect();
        let copied: Vec<u64> = pool.install(|| v.par_iter().filter(|x| keep(x)).copied().collect());
        assert_eq!(copied, seq, "filter+copied, n={n}");
        let owned: Vec<u64> = pool.install(|| v.clone().into_par_iter().filter(keep).collect());
        assert_eq!(owned, seq, "owned filter, n={n}");
        let refs: Vec<&u64> = pool.install(|| v.par_iter().filter(|x| keep(x)).collect());
        assert!(refs.iter().map(|r| **r).eq(seq.iter().copied()), "borrowed filter, n={n}");
        let min_len: Vec<u64> = pool.install(|| v.par_iter().with_min_len(1000).filter(|x| keep(x)).copied().collect());
        assert_eq!(min_len, seq, "min_len wrapper, n={n}");
        let deterministic: Vec<u64> =
            pool.install(|| v.par_iter().with_deterministic(64).filter(|x| keep(x)).copied().collect());
        assert_eq!(deterministic, seq, "deterministic, n={n}");
        let none: Vec<u64> = pool.install(|| v.par_iter().filter(|_| false).copied().collect());
        assert!(none.is_empty());
        let all: Vec<u64> = pool.install(|| v.par_iter().filter(|_| true).copied().collect());
        assert_eq!(all, v);
    }
}

#[test]
fn filter_collect_of_drop_types_drops_rejected_items_once() {
    struct Counted(u32, Arc<AtomicUsize>);
    impl Drop for Counted {
        fn drop(&mut self) {
            self.1.fetch_add(1, Ordering::Relaxed);
        }
    }
    let drops = Arc::new(AtomicUsize::new(0));
    let v: Vec<Counted> = (0..5_000).map(|i| Counted(i, Arc::clone(&drops))).collect();
    let kept: Vec<Counted> = v.into_par_iter().filter(|c| c.0 % 4 == 0).collect();
    assert_eq!(kept.len(), 1_250);
    assert!(kept.iter().map(|c| c.0).eq((0..5_000).step_by(4)));
    assert_eq!(drops.load(Ordering::Relaxed), 3_750, "rejected items dropped exactly once");
    drop(kept);
    assert_eq!(drops.load(Ordering::Relaxed), 5_000);
}

#[test]
fn filter_collect_propagates_predicate_panics() {
    let v: Vec<u64> = (0..20_000).collect();
    let result = std::panic::catch_unwind(|| {
        v.par_iter()
            .filter(|x| {
                assert!(**x != 12_345, "boom");
                *x % 2 == 0
            })
            .copied()
            .collect::<Vec<u64>>()
    });
    assert!(result.is_err());
}
