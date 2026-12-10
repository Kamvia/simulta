// File: simulta/crates/simulta-core/tests/miri.rs
//! Small workloads that exercise every `unsafe` path of the scheduler. Sized for Miri:
//! `cargo +nightly miri test -p simulta-core --test miri`. They also run as normal tests.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, mpsc};

use simulta_core::graph::Graph;
use simulta_core::topology::Topology;
use simulta_core::{
    Affinity, CancelToken, ThreadPool, ThreadPoolBuilder, batch_affine, batch_chunks, batch_reduce, blocking, isolate,
    join, scope, scope_with_cancel,
};

fn pool(threads: usize) -> ThreadPool {
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .topology(Topology::simulated(1, threads))
        .reserve_threads(1)
        .build()
        .expect("pool")
}

fn fib(n: u32) -> u32 {
    if n < 2 {
        return n;
    }
    let (a, b) = join(|| fib(n - 1), || fib(n - 2));
    a + b
}

#[test]
fn join_stack_jobs_and_latches() {
    let pool = pool(2);
    assert_eq!(pool.install(|| fib(6)), 8);
    // External entry: StackJob + LockLatch.
    assert_eq!(pool.install(|| 7), 7);
}

#[test]
fn join_panic_waits_for_sibling() {
    let pool = pool(2);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.install(|| join(|| -> u8 { panic!("left") }, || 1u8))
    }));
    assert!(r.is_err());
}

#[test]
fn scope_borrows_and_heap_jobs() {
    let pool = pool(2);
    let mut data = vec![0u32; 8];
    pool.install(|| {
        scope(|s| {
            for (i, slot) in data.iter_mut().enumerate() {
                s.spawn(move |_| *slot = i as u32 * 2);
            }
        });
    });
    assert_eq!(data, vec![0, 2, 4, 6, 8, 10, 12, 14]);

    let token = CancelToken::new();
    token.cancel();
    let ran = AtomicUsize::new(0);
    scope_with_cancel(token, |s| {
        s.spawn(|_| {
            ran.fetch_add(1, Ordering::Relaxed);
        });
    });
    assert_eq!(ran.load(Ordering::Relaxed), 0);
}

#[test]
fn detached_spawn() {
    let pool = pool(2);
    let (tx, rx) = mpsc::channel();
    for i in 0..4 {
        let tx = tx.clone();
        pool.spawn(move || tx.send(i).unwrap());
    }
    drop(tx);
    let mut got: Vec<i32> = rx.iter().collect();
    got.sort_unstable();
    assert_eq!(got, vec![0, 1, 2, 3]);
}

#[test]
fn batch_descriptor_lifetimes() {
    let pool = pool(2);
    let hits: Vec<AtomicUsize> = (0..17).map(|_| AtomicUsize::new(0)).collect();
    pool.install(|| {
        batch_chunks(17, 4, |_, range| {
            for i in range {
                hits[i].fetch_add(1, Ordering::Relaxed);
            }
        });
    });
    assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    // External caller path.
    assert_eq!(batch_reduce(10, 3, |r| r.sum::<usize>(), |a, b| a + b), Some(45));
    let mut affinity = Affinity::new(4);
    for _ in 0..2 {
        pool.install(|| batch_affine(&mut affinity, 12, |_, r| assert!(r.end <= 12)));
    }
}

#[test]
fn isolation_and_arena_references() {
    let pool = pool(2);
    assert_eq!(pool.install(|| isolate(|| fib(5))), 5);
    for _ in 0..3 {
        let arena = pool.arena(1);
        assert_eq!(arena.install(|| fib(5)), 5);
        // Arena dropped right after install: workers must hold their own reference.
    }
}

#[test]
fn metered_arenas_and_nested_regions() {
    let pool = pool(2);
    for _ in 0..2 {
        let outer = pool.arena_builder(1).cpu_time(true).label("outer").unwrap().build();
        let inner = pool.arena_builder(2).cpu_time(true).build();
        let v = outer.install(|| isolate(|| fib(4)) + inner.install(|| isolate(|| fib(4))));
        assert_eq!(v, 6);
        assert!(outer.usage().entries >= 1);
        // Both arenas dropped while workers may still be leaving them.
    }
}

/// Arenas tagged with a `Group` extension share its limit.
struct Group {
    limit: usize,
    active: AtomicUsize,
    members: std::sync::Mutex<Vec<simulta_core::WeakArena>>,
}

struct GroupPolicy;

impl simulta_core::ArenaPolicy for GroupPolicy {
    fn try_admit(&self, arena: &simulta_core::ArenaHandle<'_>) -> Option<u64> {
        let Some(group) = arena.extension::<Arc<Group>>() else {
            return Some(0);
        };
        let mut current = group.active.load(Ordering::Relaxed);
        loop {
            if current >= group.limit {
                return None;
            }
            match group.active.compare_exchange_weak(current, current + 1, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return Some(1),
                Err(actual) => current = actual,
            }
        }
    }

    fn released(&self, arena: &simulta_core::ArenaHandle<'_>, ticket: u64) {
        let Some(group) = arena.extension::<Arc<Group>>().filter(|_| ticket == 1) else {
            return;
        };
        group.active.fetch_sub(1, Ordering::SeqCst);
        std::sync::atomic::fence(Ordering::SeqCst);
        let members = group.members.lock().expect("members").clone();
        for member in members {
            if let Some(link) = member.upgrade() {
                link.handle().rehome_overflow();
                link.handle().wake_waiter();
            }
        }
    }

    fn has_capacity(&self, arena: &simulta_core::ArenaHandle<'_>) -> bool {
        arena.extension::<Arc<Group>>().is_none_or(|group| {
            std::sync::atomic::fence(Ordering::SeqCst);
            group.active.load(Ordering::SeqCst) < group.limit
        })
    }
}

#[test]
fn arena_policy_shares_a_group_limit() {
    let pool = ThreadPoolBuilder::new()
        .num_threads(2)
        .topology(Topology::simulated(1, 2))
        .arena_policy(Arc::new(GroupPolicy))
        .build()
        .expect("pool");
    let group = Arc::new(Group { limit: 1, active: AtomicUsize::new(0), members: std::sync::Mutex::new(Vec::new()) });
    let a = pool.arena_builder(2).extension(Arc::new(Arc::clone(&group))).build();
    let b = Arc::new(pool.arena_builder(2).extension(Arc::new(Arc::clone(&group))).build());
    group.members.lock().expect("members").extend([a.downgrade(), b.downgrade()]);
    // Spawned while the group is full: refused jobs are re-homed when the permit returns.
    let done = Arc::new(AtomicUsize::new(0));
    for _ in 0..4 {
        let done = Arc::clone(&done);
        b.spawn(move || {
            done.fetch_add(1, Ordering::SeqCst);
        });
    }
    assert_eq!(a.install(|| join(|| fib(8), || fib(7))), (21, 13));
    while done.load(Ordering::SeqCst) != 4 {
        std::thread::yield_now();
    }
    assert!(a.extension::<Arc<Group>>().is_some());
    drop(b);
    drop(a);
    assert_eq!(group.active.load(Ordering::SeqCst), 0);
}

#[test]
fn graph_nodes_and_subflow() {
    let pool = pool(2);
    let count = AtomicUsize::new(0);
    let mut g = Graph::new("miri");
    let start = g.task("start", || {});
    let a = g.task("a", || {
        count.fetch_add(1, Ordering::Relaxed);
    });
    let b = g.subflow("b", |sf| {
        sf.task("x", || {
            count.fetch_add(1, Ordering::Relaxed);
        });
    });
    let c = g.condition("c", || 1);
    let d = g.task("d", || {
        count.fetch_add(1, Ordering::Relaxed);
    });
    // start -> a -> b -> c; c loops back to a (branch 0) or exits to d (branch 1).
    g.precede(start, a).precede(a, b).precede(b, c).precede(c, a).precede(c, d);
    let exec = g.compile().unwrap();
    pool.install(|| exec.run_n(2));
    // Per run: a, the subflow task x, then d.
    assert_eq!(count.load(Ordering::Relaxed), 6);
}

#[test]
fn blocking_reserve_worker() {
    let pool = Arc::new(pool(1));
    let barrier = Barrier::new(2);
    pool.scope(|s| {
        for _ in 0..2 {
            s.spawn(|_| {
                blocking(|| barrier.wait());
            });
        }
    });
}

#[test]
fn worker_local_and_shared_arenas() {
    let pool = pool(2);
    let local = pool.worker_local(Vec::<usize>::new);
    pool.install(|| {
        simulta_core::scope(|s| {
            for i in 0..8 {
                let local = &local;
                s.spawn(move |_| local.with(|v| v.push(i)));
            }
        })
    });
    let mut all: Vec<usize> = local.into_values().into_iter().flatten().collect();
    all.sort_unstable();
    assert_eq!(all, (0..8).collect::<Vec<_>>());

    // Several arenas register in the pool's arena list; dropping them unregisters while
    // workers may still be leaving.
    for _ in 0..2 {
        let a = pool.arena_builder(1).memory_limit(1 << 10).build();
        let b = pool.arena_builder(1).build();
        let v = a.install(|| fib(4)) + b.install(|| fib(4));
        assert_eq!(v, 6);
        let budget = a.install(simulta_core::current_memory_budget).expect("budget");
        assert!(budget.try_reserve(2 << 10).is_err());
    }
}

#[test]
fn broadcasts_fifo_spawns_and_in_place_scopes() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let pool = pool(2);
    // Broadcast jobs live on the caller's stack; the count-down latch frees them.
    let total: usize = pool.broadcast(|ctx| ctx.index() + 1).into_iter().sum();
    assert_eq!(total, 3);
    let nested: Vec<usize> = pool.install(|| simulta_core::broadcast(|ctx| ctx.index()));
    assert_eq!(nested, vec![0, 1]);

    // FIFO scope: placeholder jobs pop from per-worker queues inside the scope.
    let hits = AtomicUsize::new(0);
    pool.scope_fifo(|s| {
        for _ in 0..4 {
            s.spawn_fifo(|s| {
                hits.fetch_add(1, Ordering::SeqCst);
                s.spawn_fifo(|_| {
                    hits.fetch_add(1, Ordering::SeqCst);
                });
            });
        }
        s.spawn_broadcast(|_, _| {
            hits.fetch_add(1, Ordering::SeqCst);
        });
    });
    assert_eq!(hits.load(Ordering::SeqCst), 10);

    // In-place scope from outside the pool: the caller blocks on a shared signal.
    let count = AtomicUsize::new(0);
    pool.in_place_scope(|s| {
        for _ in 0..3 {
            s.spawn(|_| {
                count.fetch_add(1, Ordering::SeqCst);
            });
        }
    });
    assert_eq!(count.load(Ordering::SeqCst), 3);

    // Cross-pool wait: a worker of `other` waits on `pool` with a cross latch.
    let other = self::pool(1);
    assert_eq!(other.install(|| pool.install(|| 41) + 1), 42);

    // Global FIFO spawns from a worker, finished before shutdown completes.
    let done = std::sync::Arc::new(AtomicUsize::new(0));
    let flag = std::sync::Arc::clone(&done);
    pool.install(move || {
        for _ in 0..3 {
            let flag = std::sync::Arc::clone(&flag);
            simulta_core::spawn_fifo(move || {
                flag.fetch_add(1, Ordering::SeqCst);
            });
        }
    });
    pool.shutdown_and_wait();
    assert_eq!(done.load(Ordering::SeqCst), 3);
}
