// File: simulta/crates/simulta-core/tests/runtime.rs
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use simulta_core::topology::Topology;
use simulta_core::{
    CancelToken, IdleConfig, NumaPolicy, PlacementStrategy, Priority, ThreadPoolBuilder, join, scope, scope_with_cancel,
};

fn fib(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let (a, b) = join(|| fib(n - 1), || fib(n - 2));
    a + b
}

#[test]
fn join_computes_fib() {
    assert_eq!(fib(25), 75025);
}

#[test]
fn pool_install_uses_pool() {
    let pool = ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    assert_eq!(pool.current_num_threads(), 3);
    let inside = pool.install(|| (simulta_core::current_num_threads(), pool.current_thread_index().is_some()));
    assert_eq!(inside, (3, true));
    assert_eq!(pool.install(|| fib(20)), 6765);
}

#[test]
fn scope_borrows_and_waits() {
    let mut data = vec![0u64; 1000];
    scope(|s| {
        for (i, chunk) in data.chunks_mut(100).enumerate() {
            s.spawn(move |_| {
                for v in chunk.iter_mut() {
                    *v = i as u64;
                }
            });
        }
    });
    assert_eq!(data[999], 9);
    assert_eq!(data.iter().sum::<u64>(), (0..10).map(|i| i * 100).sum());
}

#[test]
fn nested_scopes() {
    let counter = AtomicUsize::new(0);
    scope(|s| {
        for _ in 0..8 {
            s.spawn(|s2| {
                for _ in 0..8 {
                    s2.spawn(|_| {
                        counter.fetch_add(1, Ordering::Relaxed);
                    });
                }
            });
        }
    });
    assert_eq!(counter.load(Ordering::Relaxed), 64);
}

#[test]
fn join_propagates_panic_after_both_finish() {
    let other_ran = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&other_ran);
    let result = std::panic::catch_unwind(move || {
        join(
            || panic!("left failed"),
            move || {
                std::thread::sleep(Duration::from_millis(10));
                flag.store(true, Ordering::SeqCst);
            },
        )
    });
    assert!(result.is_err());
    assert!(other_ran.load(Ordering::SeqCst));
}

#[test]
fn scope_panic_cancels_pending_jobs() {
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let executed = AtomicUsize::new(0);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.scope(|s| {
            for _ in 0..100 {
                s.spawn(|_| {
                    executed.fetch_add(1, Ordering::Relaxed);
                });
            }
            // Local deque is LIFO: the last spawned job runs first on a single worker.
            s.spawn(|_| panic!("boom"));
        })
    }));
    assert!(result.is_err());
    assert!(executed.load(Ordering::Relaxed) < 100);
}

#[test]
fn external_cancel_skips_jobs() {
    let token = CancelToken::new();
    token.cancel();
    let executed = AtomicUsize::new(0);
    scope_with_cancel(token, |s| {
        for _ in 0..10 {
            s.spawn(|_| {
                executed.fetch_add(1, Ordering::Relaxed);
            });
        }
    });
    assert_eq!(executed.load(Ordering::Relaxed), 0);
}

#[test]
fn spawn_and_priorities() {
    let pool = ThreadPoolBuilder::new().num_threads(2).timing(true).build().unwrap();
    let (tx, rx) = mpsc::channel();
    for (i, prio) in [Priority::Low, Priority::Normal, Priority::High].into_iter().enumerate() {
        let tx = tx.clone();
        pool.spawn_with(prio, move || tx.send(i).unwrap());
    }
    drop(tx);
    let mut got: Vec<usize> = rx.iter().collect();
    got.sort_unstable();
    assert_eq!(got, vec![0, 1, 2]);
    let m = pool.metrics();
    assert!(m.total_jobs() >= 3);
    assert_eq!(m.injection_latency.count, 3);
    assert!(m.to_prometheus("app").contains("app_worker_jobs_total"));
}

#[test]
fn high_priority_runs_before_low_when_queued() {
    let pool = ThreadPoolBuilder::new().num_threads(1).starvation_interval(1_000_000).build().unwrap();
    let order = Arc::new(Mutex::new(Vec::new()));
    let gate = Arc::new(AtomicBool::new(false));
    let g = Arc::clone(&gate);
    pool.spawn(move || {
        while !g.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
    });
    std::thread::sleep(Duration::from_millis(20));
    for i in 0..5 {
        let o = Arc::clone(&order);
        pool.spawn_with(Priority::Low, move || o.lock().unwrap().push(("low", i)));
    }
    for i in 0..5 {
        let o = Arc::clone(&order);
        pool.spawn_with(Priority::High, move || o.lock().unwrap().push(("high", i)));
    }
    gate.store(true, Ordering::Release);
    let (tx, rx) = mpsc::channel();
    pool.spawn_with(Priority::Low, move || tx.send(()).unwrap());
    rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let order = order.lock().unwrap();
    assert_eq!(order.len(), 10);
    assert!(order[..5].iter().all(|(lane, _)| *lane == "high"));
}

#[test]
fn spawn_panic_is_reported() {
    let caught = Arc::new(AtomicUsize::new(0));
    let c = Arc::clone(&caught);
    let pool = ThreadPoolBuilder::new()
        .num_threads(1)
        .panic_handler(move |_| {
            c.fetch_add(1, Ordering::SeqCst);
        })
        .build()
        .unwrap();
    pool.spawn(|| panic!("detached"));
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while caught.load(Ordering::SeqCst) == 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(caught.load(Ordering::SeqCst), 1);
    assert_eq!(pool.metrics().spawn_panics, 1);
}

#[test]
fn simulated_numa_layout() {
    let pool = ThreadPoolBuilder::new()
        .topology(Topology::simulated(2, 2))
        .placement(PlacementStrategy::Spread)
        .num_threads(4)
        .build()
        .unwrap();
    assert_eq!(pool.num_nodes(), 2);
    let nodes: Vec<usize> = pool.placements().iter().map(|p| p.numa_node_id).collect();
    assert_eq!(nodes, vec![0, 1, 0, 1]);
    assert_eq!(pool.install(|| fib(22)), 17711);

    let compact = ThreadPoolBuilder::new().topology(Topology::simulated(2, 2)).num_threads(2).build().unwrap();
    assert_eq!(compact.num_nodes(), 1);

    let restricted =
        ThreadPoolBuilder::new().topology(Topology::simulated(2, 2)).numa(NumaPolicy::Nodes(vec![1])).build().unwrap();
    assert!(restricted.placements().iter().all(|p| p.numa_node_id == 1));
    assert!(
        ThreadPoolBuilder::new().topology(Topology::simulated(2, 2)).numa(NumaPolicy::Nodes(vec![7])).build().is_err()
    );
}

#[test]
fn low_latency_mode_works() {
    let pool = ThreadPoolBuilder::new().num_threads(2).idle(IdleConfig::low_latency()).build().unwrap();
    assert_eq!(pool.install(|| fib(18)), 2584);
    drop(pool);
}

#[test]
fn pinned_pool_runs() {
    let pool = ThreadPoolBuilder::new().pin_threads(true).build().unwrap();
    assert_eq!(pool.install(|| fib(15)), 610);
}

#[test]
fn help_until_runs_work_on_worker() {
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let done = pool.install(|| {
        let flag = Arc::new(AtomicBool::new(false));
        let f = Arc::clone(&flag);
        let handle = simulta_core::current_worker().unwrap();
        simulta_core::spawn(move || {
            f.store(true, Ordering::SeqCst);
            handle.wake();
        });
        assert!(simulta_core::help_until(|| flag.load(Ordering::SeqCst)));
        flag.load(Ordering::SeqCst)
    });
    assert!(done);
    assert!(!simulta_core::help_until(|| true));
}

#[test]
fn stress_many_joins_from_many_threads() {
    let pool = Arc::new(ThreadPoolBuilder::new().num_threads(4).build().unwrap());
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let pool = Arc::clone(&pool);
            std::thread::spawn(move || {
                for _ in 0..50 {
                    assert_eq!(pool.install(|| fib(12)), 144);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
}

mod isolation {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use simulta_core::{ThreadPoolBuilder, isolate, join, scope};

    thread_local! {
        static IN_OUTER: Cell<bool> = const { Cell::new(false) };
    }

    fn inner_work(depth: u32) -> u64 {
        if depth == 0 {
            std::hint::black_box((0..200u64).sum::<u64>())
        } else {
            let (a, b) = join(|| inner_work(depth - 1), || inner_work(depth - 1));
            a + b
        }
    }

    /// Outer tasks set a thread-local flag while they wait on inner parallel work. A thread
    /// that picks up a second outer task while still inside the first one observes the flag
    /// already set: that is exactly the re-entrancy isolation is meant to prevent.
    fn run_outer(isolated: bool) -> usize {
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let violations = AtomicUsize::new(0);
        pool.install(|| {
            scope(|s| {
                for _ in 0..64 {
                    s.spawn(|_| {
                        if IN_OUTER.with(|f| f.replace(true)) {
                            violations.fetch_add(1, Ordering::Relaxed);
                        }
                        if isolated {
                            isolate(|| inner_work(8));
                        } else {
                            inner_work(8);
                        }
                        IN_OUTER.with(|f| f.set(false));
                    });
                }
            });
        });
        violations.load(Ordering::Relaxed)
    }

    #[test]
    fn isolation_prevents_reentering_outer_tasks() {
        for _ in 0..20 {
            assert_eq!(run_outer(true), 0);
        }
    }

    /// Demonstrates the hazard on this machine (not asserted: depends on stealing timing).
    #[test]
    #[ignore = "diagnostic"]
    fn reentrancy_without_isolation() {
        let total: usize = (0..20).map(|_| run_outer(false)).sum();
        println!("violations without isolation: {total}");
    }

    #[test]
    fn isolation_returns_results_and_propagates_panics() {
        let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        assert_eq!(pool.install(|| isolate(|| inner_work(6))), 64 * 200 * 199 / 2);
        let r = std::panic::catch_unwind(|| isolate(|| join(|| 1, || -> i32 { panic!("inner") })));
        assert!(r.is_err());
        // Pool still usable and isolation restored after the panic.
        assert_eq!(isolate(|| inner_work(3)), 8 * 200 * 199 / 2);
    }

    #[test]
    fn nested_isolation_single_thread() {
        let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let total = pool.install(|| {
            scope(|s| {
                s.spawn(|_| {
                    isolate(|| {
                        let (a, b) = join(|| isolate(|| inner_work(4)), || inner_work(4));
                        assert_eq!(a, b);
                    });
                });
            });
            isolate(|| inner_work(5))
        });
        assert_eq!(total, 32 * 200 * 199 / 2);
    }
}

mod batching {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use simulta_core::{ThreadPoolBuilder, batch, batch_chunks, batch_reduce};

    #[test]
    fn covers_every_index_exactly_once() {
        for len in [1usize, 2, 3, 7, 64, 1000, 12_345] {
            let hits: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
            batch(len, |range| {
                for i in range {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                }
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "len {len}");
        }
        batch(0, |_| panic!("must not run for empty input"));
    }

    #[test]
    fn chunk_indices_and_reduce_order() {
        let seen = AtomicU64::new(0);
        batch_chunks(100, 10, |index, range| {
            assert_eq!(range, index * 10..index * 10 + 10);
            seen.fetch_or(1 << index, Ordering::Relaxed);
        });
        assert_eq!(seen.load(Ordering::Relaxed), (1 << 10) - 1);
        let joined = batch_reduce(26, 5, |r| r.map(|i| (b'a' + i as u8) as char).collect::<String>(), |a, b| a + &b);
        assert_eq!(joined.as_deref(), Some("abcdefghijklmnopqrstuvwxyz"));
        assert_eq!(batch_reduce(0, 4, |r| r.len(), |a, b| a + b), None);
    }

    #[test]
    fn runs_inside_pool_nested_and_under_load() {
        let pool = ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let total = pool.install(|| {
            batch_reduce(
                64,
                8,
                |outer| {
                    outer.map(|_| batch_reduce(1000, 0, |r| r.sum::<usize>(), |a, b| a + b).unwrap()).sum::<usize>()
                },
                |a, b| a + b,
            )
        });
        assert_eq!(total, Some(64 * 499_500));
        // Tiny batches may finish on the caller before parked workers wake up; chunks that
        // take a while are guaranteed to be shared.
        pool.install(|| batch_chunks(8, 8, |_, _| std::thread::sleep(std::time::Duration::from_millis(5))));
        assert!(pool.metrics().workers.iter().map(|w| w.batches).sum::<u64>() > 0);

        // Many external threads issuing batches concurrently against the same pool.
        let pool = std::sync::Arc::new(pool);
        let handles: Vec<_> = (0..6)
            .map(|_| {
                let pool = std::sync::Arc::clone(&pool);
                std::thread::spawn(move || {
                    for _ in 0..200 {
                        let s = pool.install(|| batch_reduce(5000, 0, |r| r.sum::<usize>(), |a, b| a + b));
                        assert_eq!(s, Some(5000 * 4999 / 2));
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn panic_in_chunk_propagates() {
        let r = std::panic::catch_unwind(|| {
            batch(1000, |range| {
                if range.contains(&500) {
                    panic!("chunk failed");
                }
            })
        });
        assert!(r.is_err());
        let ok = batch_reduce(10, 0, |r| r.len(), |a, b| a + b);
        assert_eq!(ok, Some(10));
    }
}

mod spinning {
    use simulta_core::{IdleConfig, ThreadPoolBuilder, join};

    fn fib(n: u64) -> u64 {
        if n < 2 {
            return n;
        }
        let (a, b) = join(|| fib(n - 1), || fib(n - 2));
        a + b
    }

    #[test]
    fn works_with_every_spinning_limit() {
        for max_spinning in [1usize, 2, 8] {
            let pool = ThreadPoolBuilder::new().num_threads(4).max_spinning(max_spinning).build().unwrap();
            for _ in 0..20 {
                assert_eq!(pool.install(|| fib(18)), 2584);
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        }
        let busy = ThreadPoolBuilder::new().num_threads(3).idle(IdleConfig::low_latency()).build().unwrap();
        assert_eq!(busy.install(|| fib(20)), 6765);
    }

    #[test]
    fn work_arriving_after_idle_period_is_picked_up_quickly() {
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for _ in 0..30 {
            std::thread::sleep(std::time::Duration::from_millis(2));
            let started = std::time::Instant::now();
            assert_eq!(pool.install(|| fib(10)), 55);
            assert!(started.elapsed() < std::time::Duration::from_millis(50));
        }
    }
}

mod hybrid {
    use std::sync::mpsc;
    use std::time::Duration;

    use simulta_core::topology::Topology;
    use simulta_core::{CoreFilter, Priority, ThreadPoolBuilder};

    #[test]
    fn performance_cores_are_filled_first() {
        let pool = ThreadPoolBuilder::new().topology(Topology::simulated_hybrid(2, 4)).num_threads(3).build().unwrap();
        let kinds: Vec<bool> = pool.placements().iter().map(|p| p.efficiency_core).collect();
        assert_eq!(kinds, vec![false, false, true]);
    }

    #[test]
    fn core_filters() {
        let p = ThreadPoolBuilder::new()
            .topology(Topology::simulated_hybrid(2, 4))
            .cores(CoreFilter::Performance)
            .build()
            .unwrap();
        assert_eq!(p.current_num_threads(), 2);
        assert!(p.placements().iter().all(|w| !w.efficiency_core));

        let e = ThreadPoolBuilder::new()
            .topology(Topology::simulated_hybrid(2, 4))
            .cores(CoreFilter::Efficiency)
            .build()
            .unwrap();
        assert_eq!(e.current_num_threads(), 4);
        assert!(e.placements().iter().all(|w| w.efficiency_core));

        assert!(
            ThreadPoolBuilder::new().topology(Topology::simulated(1, 4)).cores(CoreFilter::Efficiency).build().is_err()
        );
    }

    #[test]
    fn hybrid_pool_runs_all_lanes() {
        let pool = ThreadPoolBuilder::new().topology(Topology::simulated_hybrid(1, 2)).build().unwrap();
        let (tx, rx) = mpsc::channel();
        for prio in [Priority::High, Priority::Normal, Priority::Low] {
            for _ in 0..50 {
                let tx = tx.clone();
                pool.spawn_with(prio, move || tx.send(()).unwrap());
            }
        }
        drop(tx);
        for _ in 0..150 {
            rx.recv_timeout(Duration::from_secs(5)).unwrap();
        }
    }
}

mod compensation {
    use std::sync::{Arc, Barrier, mpsc};
    use std::time::Duration;

    use simulta_core::{ThreadPoolBuilder, blocking};

    /// Four jobs meet at a barrier on a two-worker pool. Without compensation only two can
    /// ever run, so the barrier would never release.
    #[test]
    fn blocking_sections_keep_the_pool_progressing() {
        let pool = Arc::new(ThreadPoolBuilder::new().num_threads(2).build().unwrap());
        let (tx, rx) = mpsc::channel();
        let p = Arc::clone(&pool);
        std::thread::spawn(move || {
            let barrier = Barrier::new(4);
            p.scope(|s| {
                for _ in 0..4 {
                    s.spawn(|_| {
                        blocking(|| barrier.wait());
                    });
                }
            });
            tx.send(()).unwrap();
        });
        rx.recv_timeout(Duration::from_secs(10)).expect("barrier deadlocked");
        let m = pool.metrics();
        assert!(m.workers.iter().any(|w| w.reserve && w.jobs > 0));
        assert_eq!(m.workers.iter().map(|w| w.blocking).sum::<u64>(), 4);
        assert_eq!(pool.current_num_threads(), 2);
    }

    #[test]
    fn reserves_can_be_disabled_and_blocking_is_transparent() {
        let pool = ThreadPoolBuilder::new().num_threads(2).reserve_threads(0).build().unwrap();
        assert_eq!(pool.install(|| blocking(|| 7)), 7);
        assert!(pool.metrics().workers.iter().all(|w| !w.reserve));
        assert_eq!(blocking(|| 3), 3);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.install(|| blocking(|| -> u8 { panic!("io failed") }))
        }));
        assert!(r.is_err());
    }

    #[test]
    fn repeated_blocking_reuses_reserves() {
        let pool = ThreadPoolBuilder::new().num_threads(2).reserve_threads(2).build().unwrap();
        for _ in 0..50 {
            let barrier = Barrier::new(3);
            pool.scope(|s| {
                for _ in 0..3 {
                    s.spawn(|_| {
                        blocking(|| barrier.wait());
                    });
                }
            });
        }
        assert_eq!(pool.metrics().workers.iter().filter(|w| w.reserve).count(), 2);
        assert!(pool.placements().iter().all(|p| !p.reserve));
    }
}

mod affinity {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use simulta_core::{Affinity, ThreadPoolBuilder, batch_affine};

    #[test]
    fn affine_batches_cover_every_index_once() {
        let mut affinity = Affinity::new(16);
        for len in [1usize, 5, 16, 17, 1000, 4097] {
            for _ in 0..5 {
                let hits: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
                batch_affine(&mut affinity, len, |_, range| {
                    for i in range {
                        hits[i].fetch_add(1, Ordering::Relaxed);
                    }
                });
                assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "len {len}");
                let ratio = affinity.last_hit_ratio();
                assert!((0.0..=1.0).contains(&ratio));
            }
        }
    }

    #[test]
    fn mapping_is_replayed_when_all_workers_join() {
        let pool = ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let mut affinity = Affinity::new(12);
        let mut ratios = Vec::new();
        let participants = std::sync::Mutex::new(std::collections::HashSet::new());
        pool.install(|| {
            for _ in 0..10 {
                batch_affine(&mut affinity, 12, |_, _| {
                    participants.lock().unwrap().insert(simulta_core::current_thread_index());
                    std::thread::sleep(Duration::from_millis(2));
                });
                ratios.push(affinity.last_hit_ratio());
            }
        });
        assert!(participants.lock().unwrap().len() > 1, "only one participant");
        let late: f64 = ratios[2..].iter().sum::<f64>() / (ratios.len() - 2) as f64;
        println!("affinity hit ratios: {ratios:?}");
        assert!(late > 0.5, "replay ratio too low: {ratios:?}");
    }
}

mod arenas {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use simulta_core::{ThreadPoolBuilder, batch, join, scope};

    /// Permits are released right after the last job completes, which can be just after
    /// `install` returned; wait for the count to settle.
    fn settles_to_zero(arena: &simulta_core::Arena) -> bool {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while arena.active() != 0 {
            if std::time::Instant::now() > deadline {
                return false;
            }
            std::thread::yield_now();
        }
        true
    }

    struct Gauge {
        now: AtomicUsize,
        max: AtomicUsize,
    }

    impl Gauge {
        fn new() -> Self {
            Gauge { now: AtomicUsize::new(0), max: AtomicUsize::new(0) }
        }

        fn enter(&self) {
            let n = self.now.fetch_add(1, Ordering::SeqCst) + 1;
            self.max.fetch_max(n, Ordering::SeqCst);
        }

        fn exit(&self) {
            self.now.fetch_sub(1, Ordering::SeqCst);
        }
    }

    fn tree(depth: u32, gauge: &Gauge) -> u64 {
        if depth == 0 {
            gauge.enter();
            std::thread::sleep(Duration::from_micros(200));
            gauge.exit();
            return 1;
        }
        let (a, b) = join(|| tree(depth - 1, gauge), || tree(depth - 1, gauge));
        a + b
    }

    #[test]
    fn arena_caps_concurrency_on_shared_pool() {
        let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for limit in [1usize, 2] {
            let arena = pool.arena(limit);
            let gauge = Gauge::new();
            let leaves = arena.install(|| tree(6, &gauge));
            assert_eq!(leaves, 64);
            assert!(gauge.max.load(Ordering::SeqCst) <= limit, "limit {limit} exceeded");
            assert!(settles_to_zero(&arena));

            let gauge = Gauge::new();
            arena.install(|| {
                scope(|s| {
                    for _ in 0..32 {
                        s.spawn(|_| {
                            gauge.enter();
                            std::thread::sleep(Duration::from_micros(200));
                            gauge.exit();
                        });
                    }
                });
                batch(64, |_| {
                    gauge.enter();
                    std::thread::sleep(Duration::from_micros(200));
                    gauge.exit();
                });
            });
            assert!(gauge.max.load(Ordering::SeqCst) <= limit);
        }
    }

    #[test]
    fn arenas_share_threads_and_run_concurrently() {
        let pool = std::sync::Arc::new(ThreadPoolBuilder::new().num_threads(4).build().unwrap());
        let a = std::sync::Arc::new(pool.arena(2));
        let b = std::sync::Arc::new(pool.arena(2));
        let ga = std::sync::Arc::new(Gauge::new());
        let gb = std::sync::Arc::new(Gauge::new());
        let handles: Vec<_> = [(a, std::sync::Arc::clone(&ga)), (b, std::sync::Arc::clone(&gb))]
            .into_iter()
            .map(|(arena, gauge)| std::thread::spawn(move || arena.install(|| tree(6, &gauge))))
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), 64);
        }
        assert!(ga.max.load(Ordering::SeqCst) <= 2);
        assert!(gb.max.load(Ordering::SeqCst) <= 2);
    }

    #[test]
    fn nested_install_from_inside_pool_and_panics() {
        let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let arena = pool.arena(1);
        let v = pool.install(|| arena.install(|| arena.install(|| join(|| 1, || 2))));
        assert_eq!(v, (1, 2));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            arena.install(|| join(|| 1, || -> i32 { panic!("arena job failed") }))
        }));
        assert!(r.is_err());
        assert!(settles_to_zero(&arena));
        assert_eq!(arena.install(|| 5), 5);
    }
}
