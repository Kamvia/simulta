// File: simulta/crates/simulta-core/tests/arena_lifetime.rs
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use simulta_core::{Arena, ThreadPoolBuilder, join};

static NOW: AtomicUsize = AtomicUsize::new(0);
static VIOLATIONS: AtomicUsize = AtomicUsize::new(0);

fn tree(depth: u32, limit: usize) -> u64 {
    if depth == 0 {
        if NOW.fetch_add(1, Ordering::SeqCst) + 1 > limit {
            VIOLATIONS.fetch_add(1, Ordering::SeqCst);
        }
        std::thread::sleep(Duration::from_micros(100));
        NOW.fetch_sub(1, Ordering::SeqCst);
        return 1;
    }
    let (a, b) = join(|| tree(depth - 1, limit), || tree(depth - 1, limit));
    a + b
}

#[test]
fn arenas_dropped_right_after_install() {
    let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    for _ in 0..300 {
        let arena: Arena = pool.arena(2);
        assert_eq!(arena.install(|| tree(5, 2)), 32);
    }
    assert_eq!(VIOLATIONS.load(Ordering::SeqCst), 0);
}
