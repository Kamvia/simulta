// File: simulta/crates/simulta-iter/tests/fallible_sort.rs
//! Fallible combinators and stable parallel sorts.

use std::ops::ControlFlow;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use simulta_core::{ThreadPool, ThreadPoolBuilder, topology::Topology};
use simulta_iter::prelude::*;

fn pool(threads: usize) -> ThreadPool {
    ThreadPoolBuilder::new().num_threads(threads).topology(Topology::simulated(1, threads)).build().expect("pool")
}

/// Deterministic xorshift sequence.
fn noise(len: usize, seed: u64) -> Vec<u64> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        })
        .collect()
}

struct Tracked(Arc<AtomicUsize>, usize);

impl Drop for Tracked {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

mod fallible {
    use super::*;

    #[test]
    fn try_for_each_ok_visits_everything() {
        let seen = AtomicUsize::new(0);
        let out: Result<(), String> = pool(4).install(|| {
            (0..100_000u32).into_par_iter().try_for_each(|_| {
                seen.fetch_add(1, Ordering::Relaxed);
                Ok(())
            })
        });
        assert_eq!(out, Ok(()));
        assert_eq!(seen.load(Ordering::Relaxed), 100_000);
    }

    #[test]
    fn try_for_each_first_error_stops_all_workers() {
        const N: u64 = 20_000_000;
        let seen = AtomicUsize::new(0);
        let out: Result<(), u64> = pool(4).install(|| {
            (0..N).into_par_iter().try_for_each(|x| {
                seen.fetch_add(1, Ordering::Relaxed);
                if x % 1_000_003 == 77 { Err(x) } else { Ok(()) }
            })
        });
        let err = out.expect_err("must fail");
        assert_eq!(err % 1_000_003, 77);
        assert!((seen.load(Ordering::Relaxed) as u64) < N / 2, "workers did not stop early");
    }

    #[test]
    fn try_for_each_with_option_and_control_flow() {
        let some = (0..1_000u32).into_par_iter().try_for_each(|x| if x < 1_000 { Some(()) } else { None });
        assert_eq!(some, Some(()));
        let none = (0..1_000u32).into_par_iter().try_for_each(|x| if x == 500 { None } else { Some(()) });
        assert_eq!(none, None);
        let flow = (0..1_000u32)
            .into_par_iter()
            .try_for_each(|x| if x == 900 { ControlFlow::Break(x) } else { ControlFlow::Continue(()) });
        assert_eq!(flow, ControlFlow::Break(900));
    }

    #[test]
    fn try_reduce_detects_overflow() {
        let ok = (0..10_000u64).into_par_iter().map(Some).try_reduce(|| 0, |a, b| a.checked_add(b));
        assert_eq!(ok, Some((0..10_000u64).sum()));
        let overflow =
            (0..10_000u64).into_par_iter().map(|x| Some(u64::MAX / 4 + x)).try_reduce(|| 0, |a, b| a.checked_add(b));
        assert_eq!(overflow, None);
    }

    #[test]
    fn try_reduce_propagates_item_errors() {
        let out: Result<u64, String> = (0..50_000u64)
            .into_par_iter()
            .map(|x| if x == 31_337 { Err(format!("bad row {x}")) } else { Ok(x) })
            .try_reduce(|| 0, |a, b| Ok(a + b));
        assert_eq!(out, Err("bad row 31337".to_string()));
    }

    #[test]
    fn try_reduce_with_handles_empty_and_errors() {
        let empty: Option<Result<u32, ()>> = (0..0u32).into_par_iter().map(Ok).try_reduce_with(|a, b| Ok(a.max(b)));
        assert!(empty.is_none());
        let max: Option<Result<u32, ()>> = (0..9_999u32).into_par_iter().map(Ok).try_reduce_with(|a, b| Ok(a.max(b)));
        assert_eq!(max, Some(Ok(9_998)));
        let err = (0..9_999u32)
            .into_par_iter()
            .map(|x| if x == 7 { Err(x) } else { Ok(x) })
            .try_reduce_with(|a, b| Ok(a.max(b)));
        assert_eq!(err, Some(Err(7)));
    }

    #[test]
    fn try_fold_then_try_reduce() {
        let sum: Result<u64, &str> =
            (0..100_000u64).into_par_iter().try_fold(|| 0u64, |acc, x| Ok(acc + x)).try_reduce(|| 0, |a, b| Ok(a + b));
        assert_eq!(sum, Ok((0..100_000u64).sum()));

        let failed: Result<u64, &str> = (0..100_000u64)
            .into_par_iter()
            .try_fold(|| 0u64, |acc, x| if x == 99_999 { Err("decode") } else { Ok(acc + x) })
            .try_reduce(|| 0, |a, b| Ok(a + b));
        assert_eq!(failed, Err("decode"));
    }

    #[test]
    fn collect_into_result_preserves_order_or_fails() {
        let ok: Result<Vec<u32>, String> = (0..50_000u32).into_par_iter().map(Ok).collect();
        assert_eq!(ok.expect("ok"), (0..50_000u32).collect::<Vec<_>>());

        let err: Result<Vec<u32>, String> =
            (0..50_000u32).into_par_iter().map(|x| if x == 40_000 { Err("overflow".into()) } else { Ok(x) }).collect();
        assert_eq!(err, Err("overflow".to_string()));

        let some: Option<Vec<u32>> = (0..1_000u32).into_par_iter().map(Some).collect();
        assert_eq!(some.map(|v| v.len()), Some(1_000));
        let none: Option<Vec<u32>> =
            (0..1_000u32).into_par_iter().map(|x| if x == 3 { None } else { Some(x) }).collect();
        assert_eq!(none, None);
    }

    #[test]
    fn try_collect_matches_collect() {
        let out = (0..10_000u32).into_par_iter().map(|x| x.checked_mul(2).ok_or(x)).try_collect::<Vec<_>, _, _>();
        assert_eq!(out, Ok((0..10_000u32).map(|x| x * 2).collect::<Vec<_>>()));
        let out = (0..10_000u32).into_par_iter().map(|x| x.checked_sub(1).ok_or(x)).try_collect::<Vec<_>, _, _>();
        assert_eq!(out, Err(0));
    }

    #[test]
    fn owned_items_dropped_once_after_failure() {
        let drops = Arc::new(AtomicUsize::new(0));
        let v: Vec<Tracked> = (0..100_000).map(|i| Tracked(Arc::clone(&drops), i)).collect();
        let out: Result<(), usize> =
            pool(4).install(|| v.into_par_iter().try_for_each(|t| if t.1 == 12_345 { Err(t.1) } else { Ok(()) }));
        assert_eq!(out, Err(12_345));
        assert_eq!(drops.load(Ordering::Relaxed), 100_000);
    }
}

mod stable_sort {
    use super::*;

    /// Few distinct keys so stability is observable; payload records original position.
    fn records(len: usize, seed: u64) -> Vec<(u8, usize)> {
        noise(len, seed).into_iter().enumerate().map(|(i, x)| ((x % 17) as u8, i)).collect()
    }

    #[test]
    fn par_sort_by_key_is_stable_across_sizes() {
        let pool = pool(4);
        for &len in &[0, 1, 2, 100, 4_096, 4_097, 10_000, 100_003, 1_000_000] {
            let mut par = records(len, len as u64 + 7);
            let mut seq = par.clone();
            pool.install(|| par.par_sort_by_key(|r| r.0));
            seq.sort_by_key(|r| r.0);
            assert_eq!(par, seq, "len {len}");
        }
    }

    #[test]
    fn par_sort_by_and_cached_key_are_stable() {
        let pool = pool(3);
        let base = records(300_000, 11);
        let mut expected = base.clone();
        expected.sort_by_key(|r| std::cmp::Reverse(r.0));

        let mut by = base.clone();
        pool.install(|| by.par_sort_by(|a, b| b.0.cmp(&a.0)));
        assert_eq!(by, expected);

        let mut cached = base.clone();
        pool.install(|| cached.par_sort_by_cached_key(|r| std::cmp::Reverse(r.0)));
        assert_eq!(cached, expected);
    }

    #[test]
    fn par_sort_matches_std_for_heap_types() {
        let mut par: Vec<String> = noise(200_000, 3).into_iter().map(|x| format!("{:x}", x % 50_000)).collect();
        let mut seq = par.clone();
        pool(4).install(|| par.par_sort());
        seq.sort();
        assert_eq!(par, seq);
    }

    #[test]
    fn presorted_reversed_and_constant_inputs() {
        let pool = pool(4);
        let mut asc: Vec<u32> = (0..500_000).collect();
        let mut desc: Vec<u32> = (0..500_000).rev().collect();
        let mut flat = vec![(7u8, 0usize); 500_000];
        for (i, item) in flat.iter_mut().enumerate() {
            item.1 = i;
        }
        let flat_expected = flat.clone();
        pool.install(|| {
            asc.par_sort();
            desc.par_sort();
            flat.par_sort_by_key(|r| r.0);
        });
        assert!(asc.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(desc, (0..500_000).collect::<Vec<_>>());
        assert_eq!(flat, flat_expected);
    }

    #[test]
    fn zero_sized_elements() {
        let mut v = [(); 100_000];
        v.par_sort();
        assert_eq!(v.len(), 100_000);
    }

    #[test]
    fn panicking_comparator_leaves_a_permutation() {
        let pool = pool(4);
        for &limit in &[10usize, 5_000, 100_000, 1_000_000] {
            let drops = Arc::new(AtomicUsize::new(0));
            let len = 200_000;
            let mut v: Vec<Tracked> =
                noise(len, limit as u64).into_iter().enumerate().map(|(i, _)| Tracked(Arc::clone(&drops), i)).collect();
            // Shuffle ids by sorting on noise keys first.
            let keys = noise(len, 99);
            v.sort_by_key(|t| keys[t.1]);
            let calls = AtomicUsize::new(0);
            let result = catch_unwind(AssertUnwindSafe(|| {
                pool.install(|| {
                    v.par_sort_by(|a, b| {
                        assert!(calls.fetch_add(1, Ordering::Relaxed) < limit, "comparator failure");
                        a.1.cmp(&b.1)
                    })
                })
            }));
            assert!(result.is_err(), "limit {limit} should panic");
            assert_eq!(drops.load(Ordering::Relaxed), 0, "no element dropped during unwind");
            let mut ids: Vec<usize> = v.iter().map(|t| t.1).collect();
            ids.sort_unstable();
            assert!(ids.iter().enumerate().all(|(i, &id)| i == id), "limit {limit}: not a permutation");
            drop(v);
            assert_eq!(drops.load(Ordering::Relaxed), len);
        }
    }
}
