// File: simulta/crates/simulta-core/tests/arena_policy.rs
//! The `ArenaPolicy` hook: admission, ticket pairing, refusals and re-homing.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use simulta_core::topology::Topology;
use simulta_core::{
    ArenaHandle, ArenaPolicy, ThreadPool, ThreadPoolBuilder, WeakArena, current_arena_extension, scope,
};

/// Arenas carrying a `Group` share its limit; every admission and release is counted.
struct Group {
    limit: usize,
    active: AtomicUsize,
    peak: AtomicUsize,
    members: Mutex<Vec<WeakArena>>,
}

#[derive(Default)]
struct Counting {
    admitted: AtomicU64,
    released: AtomicU64,
    mismatched: AtomicU64,
}

struct GroupPolicy(Arc<Counting>);

impl ArenaPolicy for GroupPolicy {
    fn try_admit(&self, arena: &ArenaHandle<'_>) -> Option<u64> {
        let Some(group) = arena.extension::<Arc<Group>>() else {
            self.0.admitted.fetch_add(1, Ordering::SeqCst);
            return Some(7);
        };
        let mut current = group.active.load(Ordering::Relaxed);
        loop {
            if current >= group.limit {
                return None;
            }
            match group.active.compare_exchange_weak(current, current + 1, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => {
                    group.peak.fetch_max(current + 1, Ordering::SeqCst);
                    self.0.admitted.fetch_add(1, Ordering::SeqCst);
                    return Some(arena.id());
                }
                Err(actual) => current = actual,
            }
        }
    }

    fn released(&self, arena: &ArenaHandle<'_>, ticket: u64) {
        self.0.released.fetch_add(1, Ordering::SeqCst);
        let Some(group) = arena.extension::<Arc<Group>>() else {
            if ticket != 7 {
                self.0.mismatched.fetch_add(1, Ordering::SeqCst);
            }
            return;
        };
        if ticket != arena.id() {
            self.0.mismatched.fetch_add(1, Ordering::SeqCst);
        }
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

    fn has_capacity(&self, arena: &ArenaHandle<'_>) -> bool {
        arena.extension::<Arc<Group>>().is_none_or(|group| {
            std::sync::atomic::fence(Ordering::SeqCst);
            group.active.load(Ordering::SeqCst) < group.limit
        })
    }
}

fn pool(threads: usize, counting: &Arc<Counting>) -> ThreadPool {
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .topology(Topology::simulated(1, threads))
        .arena_policy(Arc::new(GroupPolicy(Arc::clone(counting))))
        .build()
        .expect("pool")
}

fn group(limit: usize) -> Arc<Group> {
    Arc::new(Group { limit, active: AtomicUsize::new(0), peak: AtomicUsize::new(0), members: Mutex::new(Vec::new()) })
}

fn burn(micros: u64) {
    let end = Instant::now() + Duration::from_micros(micros);
    while Instant::now() < end {
        std::hint::spin_loop();
    }
}

fn eventually(cond: impl Fn() -> bool) -> bool {
    let end = Instant::now() + Duration::from_secs(5);
    while Instant::now() < end {
        if cond() {
            return true;
        }
        std::thread::sleep(Duration::from_micros(100));
    }
    cond()
}

#[test]
fn group_limit_is_shared_and_tickets_pair_up() {
    let counting = Arc::new(Counting::default());
    let pool = pool(4, &counting);
    let shared = group(2);
    let arenas: Vec<_> =
        (0..3).map(|_| Arc::new(pool.arena_builder(4).extension(Arc::new(Arc::clone(&shared))).build())).collect();
    shared.members.lock().expect("members").extend(arenas.iter().map(|a| a.downgrade()));
    let done = Arc::new(AtomicUsize::new(0));
    for arena in &arenas {
        for _ in 0..50 {
            let done = Arc::clone(&done);
            arena.spawn(move || {
                burn(200);
                done.fetch_add(1, Ordering::SeqCst);
            });
        }
    }
    scope(|s| {
        for arena in &arenas {
            s.spawn(move |_| {
                arena.install(|| {
                    scope(|inner| {
                        for _ in 0..20 {
                            inner.spawn(|_| burn(100));
                        }
                    });
                });
            });
        }
    });
    assert!(eventually(|| done.load(Ordering::SeqCst) == 150), "spawned jobs stranded");
    assert!(eventually(|| arenas.iter().all(|a| a.active() == 0)));
    assert!(shared.peak.load(Ordering::SeqCst) <= 2, "group limit exceeded");
    assert_eq!(shared.active.load(Ordering::SeqCst), 0);
    assert_eq!(counting.admitted.load(Ordering::SeqCst), counting.released.load(Ordering::SeqCst));
    assert_eq!(counting.mismatched.load(Ordering::SeqCst), 0);
    assert!(arenas.iter().map(|a| a.usage().policy_refusals).sum::<u64>() > 0, "refusals are counted");
}

#[test]
fn extensions_are_visible_from_handles_and_inside() {
    let counting = Arc::new(Counting::default());
    let pool = pool(2, &counting);
    let arena = pool.arena_builder(2).extension(Arc::new(String::from("tenant-a"))).build();
    assert_eq!(arena.extension::<String>().as_deref().map(String::as_str), Some("tenant-a"));
    assert!(arena.extension::<u32>().is_none());
    assert_eq!(arena.handle().extension::<String>().map(String::as_str), Some("tenant-a"));
    let inside = arena.install(current_arena_extension::<String>);
    assert_eq!(inside.as_deref().map(String::as_str), Some("tenant-a"));
    assert!(current_arena_extension::<String>().is_none(), "outside any arena");
    let weak = arena.downgrade();
    assert!(weak.upgrade().is_some());
    assert!(weak.ptr_eq(&arena.handle().downgrade()));
    drop(arena);
    assert!(eventually(|| weak.upgrade().is_none()));
}

#[test]
fn pools_without_a_policy_admit_on_the_arena_limit_alone() {
    let pool = ThreadPoolBuilder::new().num_threads(2).build().expect("pool");
    let arena = pool.arena_builder(1).build();
    assert_eq!(arena.install(|| simulta_core::join(|| 1, || 2)), (1, 2));
    assert_eq!(arena.usage().policy_refusals, 0);
}
