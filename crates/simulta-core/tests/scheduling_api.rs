// File: simulta/crates/simulta-core/tests/scheduling_api.rs
//! Broadcasts, FIFO spawns and scopes, in-place scopes, yielding, custom thread spawning,
//! `use_current_thread`, cross-pool waits and shutdown.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use simulta_core::{ScopeBuilder, ThreadPoolBuilder, Yield};

fn pool(threads: usize) -> simulta_core::ThreadPool {
    ThreadPoolBuilder::new().num_threads(threads).build().expect("pool")
}

#[test]
fn broadcast_runs_once_per_worker_in_order() {
    let pool = pool(4);
    let indices = pool.broadcast(|ctx| {
        assert_eq!(ctx.num_threads(), 4);
        assert_eq!(simulta_core::current_thread_index(), Some(ctx.index()));
        ctx.index()
    });
    assert_eq!(indices, vec![0, 1, 2, 3]);
    // From inside the pool, including while the caller's own worker must run its share.
    let nested = pool.install(|| simulta_core::broadcast(|ctx| ctx.index() * 10));
    assert_eq!(nested, vec![0, 10, 20, 30]);
}

#[test]
fn broadcast_reraises_panics_after_all_ran() {
    let pool = pool(3);
    let ran = AtomicUsize::new(0);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.broadcast(|ctx| {
            ran.fetch_add(1, Ordering::SeqCst);
            assert!(ctx.index() != 1, "boom");
        })
    }));
    assert!(result.is_err());
    assert_eq!(ran.load(Ordering::SeqCst), 3);
}

#[test]
fn spawn_broadcast_reaches_every_worker() {
    let pool = pool(3);
    let (tx, rx) = channel();
    pool.spawn_broadcast(move |ctx| tx.send(ctx.index()).expect("send"));
    let mut got: Vec<usize> = rx.iter().take(3).collect();
    got.sort_unstable();
    assert_eq!(got, vec![0, 1, 2]);
}

#[test]
fn spawn_fifo_from_a_worker_starts_in_order() {
    let pool = pool(1);
    let order = Arc::new(Mutex::new(Vec::new()));
    let (tx, rx) = channel();
    let log = Arc::clone(&order);
    pool.spawn(move || {
        for i in 0..20 {
            let (log, tx) = (Arc::clone(&log), tx.clone());
            simulta_core::spawn_fifo(move || {
                log.lock().unwrap().push(i);
                tx.send(()).unwrap();
            });
        }
    });
    rx.iter().take(20).for_each(drop);
    assert_eq!(*order.lock().unwrap(), (0..20).collect::<Vec<_>>());
}

#[test]
fn scope_fifo_starts_in_spawn_order_and_spawn_lifo_reverses() {
    let pool = pool(1);
    let fifo = Mutex::new(Vec::new());
    pool.scope_fifo(|s| {
        for i in 0..10 {
            let fifo = &fifo;
            s.spawn_fifo(move |_| fifo.lock().unwrap().push(i));
        }
    });
    assert_eq!(fifo.into_inner().unwrap(), (0..10).collect::<Vec<_>>());

    let lifo = Mutex::new(Vec::new());
    pool.scope(|s| {
        for i in 0..10 {
            let lifo = &lifo;
            s.spawn(move |_| lifo.lock().unwrap().push(i));
        }
    });
    assert_eq!(lifo.into_inner().unwrap(), (0..10).rev().collect::<Vec<_>>());
}

#[test]
fn in_place_scope_runs_the_body_on_the_caller() {
    let pool = pool(2);
    let caller = std::thread::current().id();
    let spawned = AtomicUsize::new(0);
    let body_thread = pool.in_place_scope(|s| {
        for _ in 0..50 {
            s.spawn(|_| {
                assert!(simulta_core::current_thread_index().is_some(), "spawns run on the pool");
                spawned.fetch_add(1, Ordering::SeqCst);
            });
        }
        std::thread::current().id()
    });
    assert_eq!(body_thread, caller);
    assert_eq!(spawned.load(Ordering::SeqCst), 50);

    let fifo = Mutex::new(Vec::new());
    simulta_core::in_place_scope_fifo(|s| {
        for i in 0..5 {
            let fifo = &fifo;
            s.spawn_fifo(move |_| fifo.lock().unwrap().push(i));
        }
    });
    let mut got = fifo.into_inner().unwrap();
    got.sort_unstable();
    assert_eq!(got, vec![0, 1, 2, 3, 4]);
}

#[test]
fn scope_panics_skip_or_run_remaining_jobs_by_choice() {
    let pool = pool(1);
    for run_all in [false, true] {
        let ran = AtomicUsize::new(0);
        let builder = if run_all { pool.scope_builder().run_all_on_panic() } else { pool.scope_builder() };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            builder.scope(|s| {
                // One worker and LIFO order: the panicking job (spawned last) runs first.
                for _ in 0..5 {
                    s.spawn(|_| {
                        ran.fetch_add(1, Ordering::SeqCst);
                    });
                }
                s.spawn(|_| panic!("first"));
            });
        }));
        assert!(result.is_err());
        let ran = ran.load(Ordering::SeqCst);
        if run_all {
            assert_eq!(ran, 5, "rayon semantics run every job");
        } else {
            assert_eq!(ran, 0, "default semantics skip jobs after a panic");
        }
    }
    // Scope broadcast.
    let hits = AtomicUsize::new(0);
    ScopeBuilder::new().scope(|s| {
        s.spawn_broadcast(|_, _| {
            hits.fetch_add(1, Ordering::SeqCst);
        });
    });
    assert_eq!(hits.load(Ordering::SeqCst), simulta_core::current_num_threads());
}

#[test]
fn yield_and_pending_tasks() {
    assert_eq!(simulta_core::yield_now(), None, "not a worker");
    assert_eq!(simulta_core::yield_local(), None);
    assert_eq!(simulta_core::current_thread_has_pending_tasks(), None);
    let pool = pool(1);
    pool.install(|| {
        assert_eq!(pool.current_thread_has_pending_tasks(), Some(false));
        assert_eq!(pool.yield_local(), Some(Yield::Idle));
        let (tx, rx) = channel();
        simulta_core::spawn(move || tx.send(7).unwrap());
        assert_eq!(pool.current_thread_has_pending_tasks(), Some(true));
        assert_eq!(pool.yield_now(), Some(Yield::Executed));
        assert_eq!(rx.recv().unwrap(), 7);
    });
    let other = self::pool(1);
    other.install(|| assert_eq!(pool.yield_now(), None, "worker of another pool"));
}

#[test]
fn custom_spawner_and_scoped_pools() {
    let started = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&started);
    let pool = ThreadPoolBuilder::new()
        .num_threads(3)
        .thread_name(|i| format!("custom-{i}"))
        .build_with_spawner(move |builder| {
            assert_eq!(builder.name(), format!("custom-{}", builder.index()));
            count.fetch_add(1, Ordering::SeqCst);
            std::thread::Builder::new().name(builder.name().to_owned()).spawn(move || builder.run()).map(drop)
        })
        .expect("pool");
    assert_eq!(started.load(Ordering::SeqCst), 3);
    let names = pool.broadcast(|_| std::thread::current().name().map(str::to_owned));
    assert_eq!(names, (0..3).map(|i| Some(format!("custom-{i}"))).collect::<Vec<_>>());
    pool.shutdown_and_wait();

    // Scoped: workers borrow from this stack frame.
    let local = AtomicUsize::new(0);
    let sum = ThreadPoolBuilder::new()
        .num_threads(2)
        .build_scoped(
            |builder| {
                local.fetch_add(1, Ordering::SeqCst);
                builder.run();
            },
            |pool| pool.install(|| simulta_core::join(|| 20, || 22)),
        )
        .expect("scoped pool");
    assert_eq!(sum, (20, 22));
    assert_eq!(local.load(Ordering::SeqCst), 2);
}

#[test]
fn use_current_thread_makes_the_caller_worker_zero() {
    let handle = std::thread::spawn(|| {
        let pool = ThreadPoolBuilder::new().num_threads(2).use_current_thread(true).build().expect("pool");
        assert_eq!(simulta_core::current_thread_index(), Some(0));
        assert!(matches!(
            ThreadPoolBuilder::new().num_threads(2).use_current_thread(true).build(),
            Err(simulta_core::BuildError::CurrentThreadAlreadyInPool)
        ));
        // The other worker runs spawned work while this thread does something else.
        let (tx, rx) = channel();
        pool.spawn(move || tx.send(simulta_core::current_thread_index()).unwrap());
        assert_eq!(rx.recv_timeout(Duration::from_secs(10)).unwrap(), Some(1));
        // Waiting inside the pool lets this thread take part, including in broadcasts.
        assert_eq!(pool.install(|| simulta_core::broadcast(|ctx| ctx.index())), vec![0, 1]);
    });
    handle.join().expect("thread");
}

#[test]
fn a_worker_waiting_on_another_pool_keeps_running_its_own_jobs() {
    let a = pool(1);
    let b = pool(1);
    // The only worker of `a` waits on `b`; `b`'s job needs a job on `a` to finish, which
    // only that waiting worker can run.
    let result = a.install(|| {
        let done = Arc::new(AtomicUsize::new(0));
        let flag = Arc::clone(&done);
        a.spawn(move || flag.store(5, Ordering::SeqCst));
        b.install(|| {
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            loop {
                let v = done.load(Ordering::SeqCst);
                if v != 0 {
                    return v;
                }
                assert!(std::time::Instant::now() < deadline, "cross-pool wait blocked its worker");
                std::thread::sleep(Duration::from_millis(1));
            }
        })
    });
    assert_eq!(result, 5);
}

#[test]
fn work_pushed_right_before_drop_still_runs() {
    for _ in 0..200 {
        let (tx, rx) = channel();
        let pool = pool(3);
        pool.spawn_broadcast(move |_| tx.send(()).unwrap());
        drop(pool);
        assert_eq!(rx.iter().count(), 3, "every queued job runs and is dropped");
    }
}
