// File: simulta/crates/simulta-core/tests/arena_throttled_join.rs
//! An arena narrower than its pool, entered from a thread outside the pool, must run deep
//! `join` trees without nesting refused jobs on a member's stack.

use simulta_core::{ThreadPoolBuilder, join};

fn sum(lo: u64, hi: u64) -> u64 {
    if hi - lo <= 4 {
        return (lo..hi).sum();
    }
    let mid = lo + (hi - lo) / 2;
    let (a, b) = join(|| sum(lo, mid), || sum(mid, hi));
    a + b
}

fn run(threads: usize, max_concurrency: usize) {
    let pool = ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    let arena = pool.arena_builder(max_concurrency).build();
    let n = 2_000_000u64;
    for _ in 0..5 {
        assert_eq!(arena.install(|| sum(0, n)), n * (n - 1) / 2);
    }
}

#[test]
fn single_permit_arena_on_two_workers() {
    run(2, 1);
}

#[test]
fn narrow_arena_on_wide_pool() {
    run(6, 1);
    run(6, 3);
}
