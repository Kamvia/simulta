// File: simulta/crates/simulta-core/tests/requests.rs
//! Request-wide cancellation (S3), per-operator profiles (S4) and per-arena metrics (S6).

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use simulta_core::{
    CancelReason, CancelToken, ThreadPool, ThreadPoolBuilder, current_cancel_token, current_profile,
    profile::MAX_OPERATORS, topology::Topology,
};

fn pool(threads: usize) -> ThreadPool {
    ThreadPoolBuilder::new().num_threads(threads).topology(Topology::simulated(1, threads)).build().expect("pool")
}

struct Unpark(Thread);
impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    let waker = Waker::from(Arc::new(Unpark(thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        if let Poll::Ready(out) = future.as_mut().poll(&mut cx) {
            return out;
        }
        thread::park_timeout(Duration::from_secs(5));
    }
}

mod tokens {
    use super::*;

    #[test]
    fn deadline_fires_and_wakes_waiters() {
        let token = CancelToken::with_timeout(Duration::from_millis(40));
        assert!(!token.is_cancelled());
        let started = Instant::now();
        let reason = block_on(token.cancelled());
        assert_eq!(reason, CancelReason::Timeout);
        assert!(started.elapsed() >= Duration::from_millis(35));
        assert!(started.elapsed() < Duration::from_secs(2), "timer thread did not fire");
        assert_eq!(token.check().unwrap_err().reason, CancelReason::Timeout);
    }

    #[test]
    fn first_reason_wins_and_children_follow() {
        let parent = CancelToken::new();
        let child = parent.child();
        let grandchild = child.child();
        child.cancel_with(CancelReason::Failed);
        assert!(!parent.is_cancelled(), "cancellation flows down only");
        assert_eq!(grandchild.reason(), Some(CancelReason::Failed));
        parent.cancel_with(CancelReason::MemoryLimit);
        assert_eq!(child.reason(), Some(CancelReason::Failed), "first reason wins");
        let late = parent.child();
        assert_eq!(late.reason(), Some(CancelReason::MemoryLimit));
        assert!(!parent.cancel_with(CancelReason::Requested));
    }

    #[test]
    fn earlier_deadline_wins() {
        let token = CancelToken::with_timeout(Duration::from_secs(60));
        token.set_deadline(Instant::now() + Duration::from_millis(20));
        token.set_deadline(Instant::now() + Duration::from_secs(120));
        assert_eq!(block_on(token.cancelled()), CancelReason::Timeout);
    }
}

mod arenas {
    use super::*;

    #[test]
    fn arena_token_is_ambient_inside_spawned_jobs() {
        let pool = pool(2);
        let arena = Arc::new(pool.arena_builder(1).build());
        let token = arena.cancel_token();
        assert!(arena.install(current_cancel_token).expect("token").same_as(&token));
        assert!(pool.install(current_cancel_token).is_none());

        let (ran, skipped) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        arena.cancel();
        for _ in 0..20 {
            let (ran, skipped) = (Arc::clone(&ran), Arc::clone(&skipped));
            arena.spawn(move || {
                // Spawned jobs always run (they may own cleanup); they skip work themselves.
                ran.fetch_add(1, Ordering::SeqCst);
                if current_cancel_token().is_some_and(|t| t.is_cancelled()) {
                    skipped.fetch_add(1, Ordering::SeqCst);
                }
            });
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while ran.load(Ordering::SeqCst) < 20 {
            assert!(Instant::now() < deadline, "spawned jobs must still run");
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(skipped.load(Ordering::SeqCst), 20);
        assert_eq!(arena.snapshot().cancelled, Some(CancelReason::Requested));
    }

    #[test]
    fn timeouts_and_memory_limits_cancel_the_request() {
        let pool = pool(2);
        let timed = pool.arena_builder(2).timeout(Duration::from_millis(30)).build();
        assert_eq!(block_on(timed.cancel_token().cancelled()), CancelReason::Timeout);

        let bounded = pool.arena_builder(2).memory_limit(1_000).cancel_on_memory_limit(true).build();
        let refused = bounded.install(|| simulta_core::current_memory_budget().expect("budget").try_reserve(2_000));
        assert!(refused.is_err());
        assert_eq!(bounded.cancel_token().reason(), Some(CancelReason::MemoryLimit));

        let shared = CancelToken::new();
        let a = pool.arena_builder(1).cancel_token(shared.child()).build();
        let b = pool.arena_builder(1).cancel_token(shared.child()).build();
        shared.cancel();
        assert!(a.cancel_token().is_cancelled() && b.cancel_token().is_cancelled());
    }
}

mod profiles {
    use super::*;

    #[test]
    fn operators_record_into_the_current_arena() {
        let pool = pool(2);
        let arena = pool.arena_builder(2).cpu_time(true).label("q1").expect("label").build();
        arena.install(|| {
            let profile = current_profile().expect("profile inside an arena");
            for _ in 0..3 {
                let timer = profile.start("scan");
                let end = Instant::now() + Duration::from_millis(2);
                while Instant::now() < end {}
                timer.finish(1_000, 1);
            }
            profile.start("project").finish(10, 1);
        });
        assert!(pool.install(current_profile).is_none());
        let ops = arena.profile().snapshot();
        assert_eq!(ops[0].name, "scan", "sorted by busy time");
        assert_eq!((ops[0].calls, ops[0].rows, ops[0].batches), (3, 3_000, 3));
        assert!(ops[0].busy_time >= Duration::from_millis(6));
        assert!(ops[0].cpu_time >= Duration::from_millis(4), "{:?}", ops[0]);
        assert_eq!(ops[1].name, "project");
    }

    #[test]
    fn names_are_bounded() {
        let pool = pool(1);
        let arena = pool.arena(1);
        let profile = arena.profile();
        profile.start("bad name\nwith newline").finish(1, 1);
        for i in 0..MAX_OPERATORS + 50 {
            profile.start(&format!("op{i}")).finish(1, 1);
        }
        let ops = profile.snapshot();
        assert!(ops.len() <= MAX_OPERATORS + 1);
        let other = ops.iter().find(|o| o.name == "other").expect("overflow bucket");
        assert!(other.calls >= 51);
    }
}

mod metrics {
    use super::*;

    #[test]
    fn prometheus_lists_every_live_arena() {
        let pool = pool(2);
        let tenant =
            pool.arena_builder(2).cpu_time(true).memory_limit(4_096).label("tenant \"7\"").expect("label").build();
        let anonymous = pool.arena(1);
        tenant.install(|| current_profile().expect("profile").start("scan").finish(5, 1));
        anonymous.install(|| ());
        let text = pool.to_prometheus("svc");
        assert!(text.contains("# TYPE svc_arena_cpu_seconds_total counter"));
        let label = format!("arena=\"tenant \\\"7\\\"\",id=\"{}\"", tenant.id());
        assert!(text.contains(&format!("svc_arena_memory_limit_bytes{{{label}}} 4096")), "{text}");
        assert!(text.contains(&format!("svc_operator_rows_total{{{label},operator=\"scan\"}} 5")), "{text}");
        assert!(text.contains(&format!("svc_arena_entries_total{{arena=\"\",id=\"{}\"}}", anonymous.id())));
        assert!(text.contains("svc_worker_jobs_total"), "pool metrics come first");
        drop(anonymous);
        assert_eq!(pool.arena_snapshots().len(), 1, "dropped arenas leave the export");
    }
}
