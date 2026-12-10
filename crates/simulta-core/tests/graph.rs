// File: simulta/crates/simulta-core/tests/graph.rs
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use simulta_core::{Graph, GraphError, ThreadPoolBuilder};

#[test]
fn diamond_respects_dependencies() {
    let log = Mutex::new(Vec::new());
    let mut g = Graph::new("diamond");
    let a = g.task("a", || log.lock().unwrap().push('a'));
    let b = g.task("b", || log.lock().unwrap().push('b'));
    let c = g.task("c", || log.lock().unwrap().push('c'));
    let d = g.task("d", || log.lock().unwrap().push('d'));
    g.precede(a, b).precede(a, c).precede(b, d).precede(c, d);
    let exec = g.compile().unwrap();
    for _ in 0..200 {
        log.lock().unwrap().clear();
        exec.run();
        let order = log.lock().unwrap().clone();
        assert_eq!(order.len(), 4);
        assert_eq!(order[0], 'a');
        assert_eq!(order[3], 'd');
    }
}

#[test]
fn wide_fan_out_fan_in_counts() {
    let hits = AtomicUsize::new(0);
    let mut g = Graph::new("fan");
    let start = g.task("start", || {});
    let end = g.task("end", || {
        hits.fetch_add(1000, Ordering::Relaxed);
    });
    for i in 0..256 {
        let t = g.task(&format!("w{i}"), || {
            hits.fetch_add(1, Ordering::Relaxed);
        });
        g.precede(start, t).precede(t, end);
    }
    let exec = g.compile().unwrap();
    exec.run_n(50);
    assert_eq!(hits.load(Ordering::Relaxed), 50 * (256 + 1000));
}

#[test]
fn condition_loop_runs_until_done() {
    let counter = AtomicUsize::new(0);
    let mut g = Graph::new("loop");
    let init = g.task("init", || counter.store(0, Ordering::Relaxed));
    let body = g.task("body", || {
        counter.fetch_add(1, Ordering::Relaxed);
    });
    let check = g.condition("check", || usize::from(counter.load(Ordering::Relaxed) >= 10));
    let done = g.task("done", || {});
    g.precede(init, body).precede(body, check);
    // Branch 0 loops back to the body, branch 1 exits.
    g.precede(check, body).precede(check, done);
    let exec = g.compile().unwrap();
    for _ in 0..20 {
        exec.run();
        assert_eq!(counter.load(Ordering::Relaxed), 10);
    }
    assert!(g_dot_contains_dashed());
}

fn g_dot_contains_dashed() -> bool {
    let mut g = Graph::new("q\"uote");
    let c = g.condition("c", || 0);
    let t = g.task("t", || {});
    g.precede(c, t);
    let dot = g.to_dot();
    dot.contains("style=dashed") && dot.contains("q\\\"uote")
}

#[test]
fn subflow_joins_before_successors() {
    let inner = AtomicUsize::new(0);
    let seen_by_after = AtomicUsize::new(0);
    let mut g = Graph::new("sub");
    let s = g.subflow("spawn", |sf| {
        let a = sf.task("x", || {
            inner.fetch_add(1, Ordering::SeqCst);
        });
        let b = sf.task("y", || {
            inner.fetch_add(1, Ordering::SeqCst);
        });
        sf.precede(a, b);
        for _ in 0..8 {
            sf.task("z", || {
                inner.fetch_add(1, Ordering::SeqCst);
            });
        }
    });
    let after = g.task("after", || seen_by_after.store(inner.load(Ordering::SeqCst), Ordering::SeqCst));
    g.precede(s, after);
    g.compile().unwrap().run();
    assert_eq!(seen_by_after.load(Ordering::SeqCst), 10);
}

#[test]
fn validation_errors() {
    let mut g = Graph::new("cycle");
    let a = g.task("a", || {});
    let b = g.task("b", || {});
    let s = g.task("s", || {});
    g.precede(s, a).precede(a, b).precede(b, a);
    assert!(matches!(g.compile(), Err(GraphError::Cycle(names)) if names.contains(&"a".to_string())));

    let mut g = Graph::new("no-source");
    let c = g.condition("c", || 0);
    let t = g.task("t", || {});
    g.precede(c, t).precede(t, c);
    assert!(g.compile().is_err());

    let mut other = Graph::new("other");
    let foreign = {
        for _ in 0..5 {
            other.task("x", || {});
        }
        other.task("y", || {})
    };
    let mut g = Graph::new("small");
    let a = g.task("a", || {});
    g.precede(a, foreign);
    assert!(matches!(g.compile(), Err(GraphError::UnknownTask(5))));

    assert!(Graph::new("empty").compile().unwrap().is_empty());
}

#[test]
fn panic_stops_graph_and_propagates() {
    let ran_after = AtomicUsize::new(0);
    let mut g = Graph::new("fail");
    let a = g.task("a", || panic!("task a failed"));
    let b = g.task("b", || {
        ran_after.fetch_add(1, Ordering::Relaxed);
    });
    g.precede(a, b);
    let exec = g.compile().unwrap();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| exec.run()));
    assert!(r.is_err());
    assert_eq!(ran_after.load(Ordering::Relaxed), 0);
}

#[test]
fn composition_and_custom_pool() {
    let total = AtomicUsize::new(0);
    let mut inner = Graph::new("inner");
    for _ in 0..4 {
        inner.task("leaf", || {
            total.fetch_add(1, Ordering::Relaxed);
        });
    }
    let inner = inner.compile().unwrap();
    let mut outer = Graph::new("outer");
    let first = outer.task("module-1", || inner.run());
    let second = outer.task("module-2", || inner.run());
    outer.precede(first, second);
    let outer = outer.compile().unwrap();
    let pool = ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    pool.install(|| outer.run_n(10));
    assert_eq!(total.load(Ordering::Relaxed), 10 * 2 * 4);
}
