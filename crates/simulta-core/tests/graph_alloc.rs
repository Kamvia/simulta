// File: simulta/crates/simulta-core/tests/graph_alloc.rs
//! Runs alone in its own test binary: the counting allocator sees every thread.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use simulta_core::{Graph, ThreadPoolBuilder};

/// Counts allocations made while `TRACK` is set, to prove repeated runs are allocation-free.
struct CountingAlloc;

static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards to the system allocator; only adds a counter.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) {
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: forwarded contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded contract.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn repeated_runs_do_not_allocate() {
    let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let sum = AtomicUsize::new(0);
    let mut g = Graph::new("noalloc");
    let start = g.task("start", || {});
    let end = g.task("end", || {});
    for _ in 0..32 {
        let t = g.task("w", || {
            sum.fetch_add(1, Ordering::Relaxed);
        });
        g.precede(start, t).precede(t, end);
    }
    let exec = g.compile().unwrap();
    pool.install(|| {
        exec.run_n(100);
        ALLOCS.store(0, Ordering::SeqCst);
        TRACK.store(true, Ordering::SeqCst);
        exec.run_n(1000);
        TRACK.store(false, Ordering::SeqCst);
    });
    assert_eq!(sum.load(Ordering::Relaxed), 1100 * 32);
    let allocs = ALLOCS.load(Ordering::SeqCst);
    // Deque buffers may grow once under contention; steady-state runs allocate nothing.
    println!("allocations during 1000 runs: {allocs}");
    assert!(allocs <= 2, "allocations during 1000 runs: {allocs}");
}
