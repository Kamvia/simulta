// File: simulta/crates/simulta-iter/tests/miri.rs
//! Small workloads for the `unsafe` code in the iterator crate (owned Vec drain, mutable
//! batch chunks). Sized for Miri: `cargo +nightly miri test -p simulta-iter --test miri`.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use simulta_core::{ThreadPoolBuilder, topology::Topology};
use simulta_iter::prelude::*;

fn pool() -> simulta_core::ThreadPool {
    ThreadPoolBuilder::new().num_threads(2).topology(Topology::simulated(1, 2)).build().expect("pool")
}

struct Tracked(Arc<AtomicUsize>, usize);

impl Drop for Tracked {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn vec_drain_moves_and_drops_each_element_once() {
    let pool = pool();
    let drops = Arc::new(AtomicUsize::new(0));
    let v: Vec<Tracked> = (0..16).map(|i| Tracked(Arc::clone(&drops), i)).collect();
    let sum: usize = pool.install(|| v.into_par_iter().map(|t| t.1).sum());
    assert_eq!(sum, 120);
    assert_eq!(drops.load(Ordering::Relaxed), 16);

    // Early exit leaves elements behind; they must still be dropped exactly once.
    let v: Vec<Tracked> = (0..16).map(|i| Tracked(Arc::clone(&drops), i)).collect();
    let found = pool.install(|| v.into_par_iter().find_any(|t| t.1 == 3).map(|t| t.1));
    assert_eq!(found, Some(3));
    assert_eq!(drops.load(Ordering::Relaxed), 32);

    // Zip truncation drops the unmatched tail of the longer side.
    let a: Vec<Tracked> = (0..10).map(|i| Tracked(Arc::clone(&drops), i)).collect();
    let b: Vec<u8> = vec![0; 4];
    let n = pool.install(|| a.into_par_iter().zip(b.into_par_iter()).count());
    assert_eq!(n, 4);
    assert_eq!(drops.load(Ordering::Relaxed), 42);
}

#[test]
fn vec_drain_survives_panics() {
    let pool = pool();
    let drops = Arc::new(AtomicUsize::new(0));
    let v: Vec<Tracked> = (0..8).map(|i| Tracked(Arc::clone(&drops), i)).collect();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.install(|| {
            v.into_par_iter().for_each(|t| {
                if t.1 == 5 {
                    panic!("item failed");
                }
            })
        })
    }));
    assert!(r.is_err());
    assert_eq!(drops.load(Ordering::Relaxed), 8);
}

#[test]
fn mutable_batches_and_chunks() {
    let pool = pool();
    let mut v = [0usize; 13];
    pool.install(|| {
        v.par_batch_mut(|chunk, offset| {
            for (i, x) in chunk.iter_mut().enumerate() {
                *x = offset + i;
            }
        });
    });
    assert!(v.iter().enumerate().all(|(i, &x)| i == x));
    let mut affinity = simulta_core::Affinity::new(3);
    pool.install(|| v.par_batch_affine_mut(&mut affinity, |chunk, _| chunk.iter_mut().for_each(|x| *x += 1)));
    assert_eq!(v[12], 13);
    pool.install(|| v.par_chunks_mut(4).for_each(|c| c.reverse()));
    assert_eq!(v[0], 4);
}

#[test]
fn collect_and_sort() {
    let pool = pool();
    let out: Vec<String> = pool.install(|| (0..20u32).into_par_iter().map(|i| i.to_string()).collect());
    assert_eq!(out[19], "19");
    let mut w: Vec<u32> = (0..40).rev().collect();
    pool.install(|| w.par_sort_unstable());
    assert!(w.windows(2).all(|p| p[0] <= p[1]));
}

#[test]
fn stable_sort_moves_each_element_once() {
    let pool = pool();
    let drops = Arc::new(AtomicUsize::new(0));
    // Few distinct keys; ids record the original order to check stability.
    let mut v: Vec<(u8, Tracked)> = (0..96).map(|i| (((i * 7) % 5) as u8, Tracked(Arc::clone(&drops), i))).collect();
    pool.install(|| v.par_sort_by_key(|r| r.0));
    assert!(v.windows(2).all(|w| w[0].0 < w[1].0 || (w[0].0 == w[1].0 && w[0].1.1 < w[1].1.1)));
    assert_eq!(drops.load(Ordering::Relaxed), 0);
    drop(v);
    assert_eq!(drops.load(Ordering::Relaxed), 96);
}

#[test]
fn stable_sort_panic_leaves_a_permutation() {
    let pool = pool();
    let drops = Arc::new(AtomicUsize::new(0));
    let mut v: Vec<Tracked> = (0..80).map(|i| Tracked(Arc::clone(&drops), (i * 37) % 80)).collect();
    let calls = AtomicUsize::new(0);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.install(|| {
            v.par_sort_by(|a, b| {
                assert!(calls.fetch_add(1, Ordering::Relaxed) < 60, "comparator failure");
                a.1.cmp(&b.1)
            })
        })
    }));
    assert!(result.is_err());
    let mut ids: Vec<usize> = v.iter().map(|t| t.1).collect();
    ids.sort_unstable();
    assert!(ids.iter().enumerate().all(|(i, &id)| i == id));
    drop(v);
    assert_eq!(drops.load(Ordering::Relaxed), 80);
}

#[test]
fn try_for_each_stops_and_drops_owned_items() {
    let pool = pool();
    let drops = Arc::new(AtomicUsize::new(0));
    let v: Vec<Tracked> = (0..24).map(|i| Tracked(Arc::clone(&drops), i)).collect();
    let out: Result<(), usize> =
        pool.install(|| v.into_par_iter().try_for_each(|t| if t.1 == 9 { Err(t.1) } else { Ok(()) }));
    assert_eq!(out, Err(9));
    assert_eq!(drops.load(Ordering::Relaxed), 24);
}

#[test]
fn branchless_filter_collect() {
    let pool = pool();
    // Crosses the 256-item fill block on both leaves.
    let v: Vec<u32> = (0..700).collect();
    let out: Vec<u32> = pool.install(|| v.par_iter().filter(|x| *x % 3 == 0).copied().collect());
    assert!(out.iter().copied().eq((0..700).filter(|x| x % 3 == 0)));
    let owned: Vec<u32> = pool.install(|| v.clone().into_par_iter().filter(|x| x % 5 == 1).collect());
    assert!(owned.iter().copied().eq((0..700).filter(|x| x % 5 == 1)));
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.install(|| {
            v.par_iter()
                .filter(|x| {
                    assert!(**x != 600);
                    true
                })
                .copied()
                .collect::<Vec<u32>>()
        })
    }));
    assert!(panicked.is_err());
}
