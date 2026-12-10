// File: simulta/crates/simulta-core/tests/worker_state_memory.rs
//! Per-worker state and start/stop hooks (S2), and arena memory budgets (M6).

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use simulta_core::{
    MemoryBudget, ThreadPool, ThreadPoolBuilder, WorkerLocalError, current_memory_budget, scope, topology::Topology,
};

fn pool(threads: usize) -> ThreadPool {
    ThreadPoolBuilder::new().num_threads(threads).topology(Topology::simulated(1, threads)).build().expect("pool")
}

mod worker_state {
    use super::*;

    #[test]
    fn hooks_run_once_per_worker() {
        let started = Arc::new(AtomicUsize::new(0));
        let stopped = Arc::new(AtomicUsize::new(0));
        let (s, t) = (Arc::clone(&started), Arc::clone(&stopped));
        let pool = ThreadPoolBuilder::new()
            .num_threads(3)
            .reserve_threads(0)
            .topology(Topology::simulated(1, 3))
            .on_worker_start(move |_| {
                s.fetch_add(1, Ordering::SeqCst);
            })
            .on_worker_stop(move |_| {
                t.fetch_add(1, Ordering::SeqCst);
            })
            .build()
            .expect("pool");
        pool.install(|| ());
        let deadline = Instant::now() + Duration::from_secs(5);
        while started.load(Ordering::SeqCst) < 3 {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        drop(pool);
        while stopped.load(Ordering::SeqCst) < 3 {
            assert!(Instant::now() < deadline, "stop hooks did not run");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(started.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn one_value_per_worker_merged_at_the_end() {
        let pool = pool(4);
        let inits = AtomicUsize::new(0);
        let local = pool.worker_local(|| {
            inits.fetch_add(1, Ordering::Relaxed);
            Vec::<usize>::new()
        });
        pool.install(|| {
            scope(|s| {
                for i in 0..2_000 {
                    let local = &local;
                    s.spawn(move |_| local.with(|v| v.push(i)));
                }
            })
        });
        let created = inits.load(Ordering::Relaxed);
        assert!((1..=pool.current_num_threads() * 2).contains(&created), "{created} values");
        let mut all: Vec<usize> = local.into_values().into_iter().flatten().collect();
        all.sort_unstable();
        assert_eq!(all, (0..2_000).collect::<Vec<_>>());
    }

    #[test]
    fn misuse_is_reported() {
        let pool = pool(2);
        let other = super::pool(1);
        let local = pool.worker_local(|| 0u32);
        assert_eq!(local.try_with(|_| ()), Err(WorkerLocalError::NotAWorker));
        assert_eq!(other.install(|| local.try_with(|_| ())), Err(WorkerLocalError::NotAWorker));
        let nested = pool.install(|| local.with(|_| local.try_with(|_| ())));
        assert_eq!(nested, Err(WorkerLocalError::Reentrant));
        // The flag is released after the outer borrow.
        assert_eq!(pool.install(|| local.try_with(|v| *v)), Ok(0));
    }
}

mod memory {
    use super::*;

    #[test]
    fn budgets_refuse_past_the_limit() {
        let budget = MemoryBudget::with_limit(1_000);
        let mut a = budget.try_reserve(600).expect("fits");
        assert!(budget.try_reserve(500).is_err());
        assert_eq!(budget.refused(), 1);
        assert!(a.try_grow(400).is_ok());
        assert!(a.try_grow(1).is_err());
        a.shrink(500);
        assert_eq!(budget.used(), 500);
        assert!(a.try_resize(900).is_ok());
        drop(a);
        assert_eq!(budget.used(), 0);
        assert_eq!(budget.peak(), 1_000);
        let mut forced = budget.reservation();
        forced.grow(5_000);
        assert_eq!(budget.used(), 5_000);
        assert_eq!(forced.free(), 5_000);
        assert_eq!(budget.available(), Some(1_000));
    }

    #[test]
    fn current_budget_follows_the_arena() {
        let pool = pool(2);
        let a = pool.arena_builder(2).memory_limit(4_096).build();
        let b = pool.arena_builder(2).memory_limit(1 << 20).build();
        assert!(current_memory_budget().is_none());
        assert!(pool.install(current_memory_budget).is_none());
        let inside_a = a.install(current_memory_budget).expect("budget inside arena");
        assert!(inside_a.same_as(&a.memory()));
        let nested = a.install(|| b.install(current_memory_budget)).expect("nested");
        assert!(nested.same_as(&b.memory()));

        let refused = a.install(|| {
            let budget = current_memory_budget().expect("budget");
            let _held = budget.try_reserve(4_000).expect("fits");
            budget.try_reserve(200).is_err()
        });
        assert!(refused);
        let usage = a.usage();
        assert_eq!((usage.memory_used, usage.memory_peak, usage.memory_refused), (0, 4_000, 1));
        assert_eq!(b.memory().used(), 0, "other arena untouched");
    }
}
