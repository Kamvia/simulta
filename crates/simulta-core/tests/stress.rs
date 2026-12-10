// File: simulta/crates/simulta-core/tests/stress.rs
//! Stress and soak tests: the cancel timer under load, concurrent child cancellation, and a
//! mixed multi-tenant soak with cancellations, memory budgets and spills.
//!
//! The soak runs for `SIMULTA_SOAK_SECS` seconds (default 3).

use std::future::Future;
use std::io::Write;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::time::{Duration, Instant};

use simulta_core::{
    CancelReason, CancelToken, SpillManager, ThreadPoolBuilder, current_cancel_token, current_memory_budget,
    current_spill_manager, topology::Topology,
};

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// xorshift64*; deterministic per seed.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

struct CountingWaker(AtomicUsize, Arc<AtomicUsize>);

impl Wake for CountingWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        // Count each future once, however often it is woken.
        if self.0.fetch_add(1, Ordering::AcqRel) == 0 {
            self.1.fetch_add(1, Ordering::AcqRel);
        }
    }
}

fn wait_for(what: &str, limit: Duration, mut done: impl FnMut() -> bool) {
    let end = Instant::now() + limit;
    while !done() {
        assert!(Instant::now() < end, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn timer_fires_every_deadline_and_wakes_every_waiter() {
    let _guard = serial();
    const TOKENS: usize = 20_000;
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let woken = Arc::new(AtomicUsize::new(0));
    let start = Instant::now();
    let mut tokens = Vec::with_capacity(TOKENS);
    let mut futures = Vec::with_capacity(TOKENS);
    for i in 0..TOKENS {
        let token = CancelToken::new();
        let deadline = start + Duration::from_micros(rng.below(80_000));
        token.set_deadline(deadline);
        // A later deadline must not replace an earlier one.
        if i % 3 == 0 {
            token.set_deadline(deadline + Duration::from_secs(3600));
        }
        let mut future = Box::pin(token.cancelled());
        let waker = Waker::from(Arc::new(CountingWaker(AtomicUsize::new(0), Arc::clone(&woken))));
        if let Poll::Ready(reason) = Future::poll(Pin::as_mut(&mut future), &mut Context::from_waker(&waker)) {
            assert_eq!(reason, CancelReason::Timeout);
            // The timer may also have woken this waker (a spurious wake-up); count once.
            waker.wake_by_ref();
        }
        tokens.push((token, deadline));
        futures.push(future);
    }
    // Nobody polls again: only the timer thread can complete the count.
    wait_for("timer wake-ups", Duration::from_secs(10), || woken.load(Ordering::Acquire) == TOKENS);
    let now = Instant::now();
    for (token, deadline) in &tokens {
        assert!(token.is_cancelled());
        assert_eq!(token.reason(), Some(CancelReason::Timeout));
        assert!(*deadline <= now);
    }
}

#[test]
fn children_registered_while_the_parent_is_cancelled_are_cancelled() {
    let _guard = serial();
    for round in 0..200u64 {
        let parent = CancelToken::new();
        let threads = 8;
        let barrier = Arc::new(Barrier::new(threads + 1));
        let mut handles = Vec::new();
        for _ in 0..threads {
            let parent = parent.clone();
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                (0..64).map(|_| parent.child().child()).collect::<Vec<_>>()
            }));
        }
        barrier.wait();
        if round % 2 == 0 {
            std::thread::yield_now();
        }
        parent.cancel();
        for handle in handles {
            for child in handle.join().expect("child thread") {
                assert_eq!(child.reason(), Some(CancelReason::Requested), "round {round}: a child missed the cancel");
            }
        }
    }
}

#[test]
fn deadlines_propagate_to_children_and_cancel_wins_over_timeout() {
    let _guard = serial();
    let parent = CancelToken::with_timeout(Duration::from_millis(30));
    let child = parent.child();
    assert_eq!(child.deadline(), parent.deadline());
    let early = parent.child();
    early.cancel();
    wait_for("child timeout", Duration::from_secs(5), || child.is_cancelled());
    assert_eq!(child.reason(), Some(CancelReason::Timeout));
    assert_eq!(early.reason(), Some(CancelReason::Requested), "the first reason wins");
}

fn soak_seconds() -> u64 {
    std::env::var("SIMULTA_SOAK_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(3).clamp(1, 86_400)
}

#[test]
fn soak_mixed_tenants_cancellations_budgets_and_spills() {
    let _guard = serial();
    let threads = 4;
    let pool =
        ThreadPoolBuilder::new().num_threads(threads).topology(Topology::simulated(1, threads)).build().expect("pool");
    let spill = SpillManager::temp(Some(64 << 20)).expect("spill dir");
    let spill_dir = spill.dir().to_path_buf();
    let end = Instant::now() + Duration::from_secs(soak_seconds());
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let submitted = Arc::new(AtomicUsize::new(0));
    let finished = Arc::new(AtomicUsize::new(0));
    let skipped = Arc::new(AtomicUsize::new(0));
    let mut generation = 0u64;
    while Instant::now() < end {
        generation += 1;
        let mut arenas = Vec::new();
        for tenant in 0..6u64 {
            let mut builder = pool
                .arena_builder(1 + rng.below(threads as u64) as usize)
                .memory_limit(1 << 20)
                .label(&format!("tenant-{tenant}"))
                .expect("label");
            if tenant % 2 == 0 {
                builder = builder.spill(spill.clone());
            }
            if tenant % 3 == 0 {
                builder = builder.timeout(Duration::from_millis(1 + rng.below(20)));
            }
            arenas.push(Arc::new(builder.build()));
        }
        for _ in 0..400 {
            let arena = &arenas[rng.below(arenas.len() as u64) as usize];
            let bytes = 1 + rng.below(256 << 10) as usize;
            let spin = rng.below(200);
            let (submitted, finished, skipped) = (Arc::clone(&submitted), Arc::clone(&finished), Arc::clone(&skipped));
            submitted.fetch_add(1, Ordering::Relaxed);
            arena.spawn(move || {
                let _done = Done(finished);
                if current_cancel_token().is_some_and(|t| t.is_cancelled()) {
                    skipped.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                let budget = current_memory_budget().expect("arena budget");
                match budget.try_reserve(bytes) {
                    Ok(reservation) => {
                        let end = Instant::now() + Duration::from_micros(spin);
                        while Instant::now() < end {
                            std::hint::spin_loop();
                        }
                        drop(reservation);
                    }
                    Err(_) => {
                        if let Some(manager) = current_spill_manager()
                            && let Ok(mut file) = manager.create("soak")
                        {
                            let _ = file.write_all(&vec![0x5A; bytes.min(64 << 10)]);
                        }
                    }
                }
            });
        }
        if generation.is_multiple_of(2) {
            arenas[rng.below(arenas.len() as u64) as usize].cancel();
        }
        wait_for("generation drain", Duration::from_secs(60), || {
            finished.load(Ordering::Acquire) == submitted.load(Ordering::Acquire)
        });
        for arena in &arenas {
            wait_for("arena settle", Duration::from_secs(10), || arena.active() == 0);
            assert_eq!(arena.memory().used(), 0, "reservations leaked in {:?}", arena.label());
        }
        assert_eq!(spill.used_bytes(), 0, "spill files leaked");
    }
    assert!(generation > 0);
    assert!(finished.load(Ordering::Relaxed) > skipped.load(Ordering::Relaxed), "the soak did no work");
    drop(pool);
    drop(spill);
    assert!(!spill_dir.exists(), "spill directory removed with its manager");
}

/// Counts a job as finished even if it panics.
struct Done(Arc<AtomicUsize>);

impl Drop for Done {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }
}
