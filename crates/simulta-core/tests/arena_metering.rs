// File: simulta/crates/simulta-core/tests/arena_metering.rs
//! Per-arena CPU-time accounting and isolation regions nested in arenas.
#![cfg(unix)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use simulta_core::{Arena, CpuClock, ThreadPool, ThreadPoolBuilder, isolate, join, scope, topology::Topology};

/// Tests compare against whole-process CPU time, so they must not overlap.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn pool(threads: usize) -> ThreadPool {
    ThreadPoolBuilder::new().num_threads(threads).topology(Topology::simulated(1, threads)).build().expect("pool")
}

fn process_cpu() -> Duration {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `usage` is a valid out-pointer for `getrusage`.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    assert_eq!(rc, 0);
    // SAFETY: initialized by the successful call above.
    let usage = unsafe { usage.assume_init() };
    let tv = |t: libc::timeval| Duration::new(t.tv_sec as u64, t.tv_usec as u32 * 1_000);
    tv(usage.ru_utime) + tv(usage.ru_stime)
}

fn thread_cpu() -> Duration {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid out-pointer for `clock_gettime`.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    assert_eq!(rc, 0);
    Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
}

/// Burns `micros` microseconds of this thread's CPU time. Measured on the thread CPU clock
/// rather than wall time, so preemption on a loaded machine cannot shorten the work.
fn burn(micros: u64) -> u64 {
    let end = thread_cpu() + Duration::from_micros(micros);
    let mut x = 0u64;
    while thread_cpu() < end {
        for _ in 0..64 {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        }
    }
    x
}

fn burn_tree(depth: u32, micros: u64) -> u64 {
    if depth == 0 {
        return burn(micros);
    }
    let (a, b) = join(|| burn_tree(depth - 1, micros), || burn_tree(depth - 1, micros));
    a ^ b
}

fn settle(arena: &Arena) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while arena.active() != 0 {
        assert!(Instant::now() < deadline, "arena did not settle");
        std::thread::yield_now();
    }
}

#[test]
fn cpu_time_matches_process_cpu() {
    let _serial = serial();
    let pool = pool(2);
    let arena = pool.arena_builder(2).cpu_time(true).label("query-1").expect("label").build();
    pool.install(|| burn(1_000)); // warm the workers up
    let before = process_cpu();
    arena.install(|| burn_tree(7, 2_000));
    settle(&arena);
    let spent = process_cpu() - before;
    let usage = arena.usage();
    assert_eq!(usage.cpu_clock, CpuClock::Thread);
    assert_eq!(arena.label(), Some("query-1"));
    let ratio = usage.cpu_time.as_secs_f64() / spent.as_secs_f64();
    assert!(ratio <= 1.02, "arena cpu {:?} exceeds process cpu {spent:?}", usage.cpu_time);
    assert!(ratio >= 0.95, "arena cpu {:?} far below process cpu {spent:?}", usage.cpu_time);
    assert!(usage.busy_time >= usage.cpu_time.mul_f64(0.9), "busy {:?} cpu {:?}", usage.busy_time, usage.cpu_time);
}

#[test]
fn cpu_time_is_disabled_by_default() {
    let _serial = serial();
    let pool = pool(2);
    let arena = pool.arena(2);
    arena.install(|| burn_tree(3, 500));
    settle(&arena);
    let usage = arena.usage();
    assert_eq!(usage.cpu_clock, CpuClock::Disabled);
    assert_eq!(usage.cpu_time, Duration::ZERO);
    assert!(usage.busy_time >= Duration::from_millis(3), "busy {:?}", usage.busy_time);
}

#[test]
fn nested_arenas_do_not_double_count() {
    let _serial = serial();
    let pool = pool(2);
    let outer = pool.arena_builder(2).cpu_time(true).build();
    let inner = pool.arena_builder(2).cpu_time(true).build();
    pool.install(|| burn(1_000));
    let before = process_cpu();
    outer.install(|| {
        burn(20_000);
        inner.install(|| burn_tree(5, 2_000));
    });
    settle(&outer);
    settle(&inner);
    let spent = process_cpu() - before;
    let (o, i) = (outer.cpu_time(), inner.cpu_time());
    assert!((o + i).as_secs_f64() <= spent.as_secs_f64() * 1.02, "outer {o:?} + inner {i:?} > process {spent:?}");
    assert!(o >= Duration::from_millis(15), "outer {o:?}");
    assert!(i >= Duration::from_millis(40), "inner {i:?}");
    assert!(o < Duration::from_millis(40), "outer {o:?} includes inner time");
}

#[test]
fn concurrent_tenants_are_metered_separately() {
    let _serial = serial();
    let pool = Arc::new(pool(2));
    let heavy = Arc::new(pool.arena_builder(1).cpu_time(true).label("tenant-heavy").expect("label").build());
    let light = Arc::new(pool.arena_builder(1).cpu_time(true).label("tenant-light").expect("label").build());
    let a = {
        let heavy = Arc::clone(&heavy);
        std::thread::spawn(move || heavy.install(|| burn_tree(5, 2_000)))
    };
    let b = {
        let light = Arc::clone(&light);
        std::thread::spawn(move || light.install(|| burn_tree(3, 2_000)))
    };
    a.join().expect("heavy");
    b.join().expect("light");
    settle(&heavy);
    settle(&light);
    let (h, l) = (heavy.cpu_time().as_secs_f64(), light.cpu_time().as_secs_f64());
    // 32 versus 8 leaves of 2 ms each.
    assert!(h > 0.050 && l > 0.012, "heavy {h} light {l}");
    let ratio = h / l;
    assert!((2.5..=6.0).contains(&ratio), "heavy/light ratio {ratio}");
}

#[test]
fn usage_since_gives_interval_deltas() {
    let _serial = serial();
    let pool = pool(2);
    let arena = pool.arena_builder(2).cpu_time(true).build();
    arena.install(|| burn(5_000));
    settle(&arena);
    let first = arena.usage();
    arena.install(|| burn(5_000));
    settle(&arena);
    let delta = arena.usage().since(&first);
    assert_eq!(delta.entries, 1);
    assert!(
        delta.cpu_time >= Duration::from_millis(4) && delta.cpu_time < Duration::from_millis(50),
        "interval cpu {:?}",
        delta.cpu_time
    );
}

#[test]
fn labels_are_validated() {
    let _serial = serial();
    let pool = pool(1);
    assert!(pool.arena_builder(1).label("").is_err());
    assert!(pool.arena_builder(1).label("tenant\n42").is_err());
    assert!(pool.arena_builder(1).label(&"x".repeat(129)).is_err());
    assert!(pool.arena_builder(1).label("tenant 42/query-7").is_ok());
}

#[test]
fn isolation_inside_an_arena_keeps_its_concurrency_limit() {
    let _serial = serial();
    let pool = pool(4);
    let arena = pool.arena_builder(1).cpu_time(true).build();
    let now = AtomicUsize::new(0);
    let max = AtomicUsize::new(0);
    let leaf = || {
        let n = now.fetch_add(1, Ordering::SeqCst) + 1;
        max.fetch_max(n, Ordering::SeqCst);
        burn(300);
        now.fetch_sub(1, Ordering::SeqCst);
    };
    arena.install(|| {
        isolate(|| {
            scope(|s| {
                for _ in 0..32 {
                    s.spawn(|_| leaf());
                }
            });
        });
        isolate(|| {
            fn tree(depth: u32, leaf: &(dyn Fn() + Sync)) {
                if depth == 0 {
                    leaf();
                } else {
                    join(|| tree(depth - 1, leaf), || tree(depth - 1, leaf));
                }
            }
            tree(5, &leaf);
        });
    });
    settle(&arena);
    assert_eq!(max.load(Ordering::SeqCst), 1, "isolated work escaped the arena limit");
    assert!(arena.cpu_time() >= Duration::from_millis(15));
}

#[test]
fn nested_isolation_regions_inside_an_arena_complete() {
    let _serial = serial();
    let pool = pool(4);
    let arena = pool.arena(2);
    let count = AtomicUsize::new(0);
    arena.install(|| {
        scope(|s| {
            for _ in 0..8 {
                s.spawn(|_| {
                    isolate(|| {
                        join(
                            || isolate(|| join(|| count.fetch_add(1, Ordering::SeqCst), || burn(100))),
                            || count.fetch_add(1, Ordering::SeqCst),
                        );
                    });
                });
            }
        });
    });
    settle(&arena);
    assert_eq!(count.load(Ordering::SeqCst), 16);
}

#[test]
fn spawned_jobs_run_inside_the_arena() {
    let _serial = serial();
    let pool = pool(4);
    let arena = Arc::new(pool.arena_builder(1).cpu_time(true).build());
    let now = Arc::new(AtomicUsize::new(0));
    let max = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicUsize::new(0));
    for _ in 0..16 {
        let (now, max, done) = (Arc::clone(&now), Arc::clone(&max), Arc::clone(&done));
        arena.spawn(move || {
            let n = now.fetch_add(1, Ordering::SeqCst) + 1;
            max.fetch_max(n, Ordering::SeqCst);
            burn(500);
            now.fetch_sub(1, Ordering::SeqCst);
            done.fetch_add(1, Ordering::SeqCst);
        });
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    while done.load(Ordering::SeqCst) < 16 {
        assert!(Instant::now() < deadline, "spawned jobs did not finish");
        std::thread::sleep(Duration::from_millis(1));
    }
    settle(&arena);
    assert_eq!(max.load(Ordering::SeqCst), 1, "spawned jobs exceeded the arena limit");
    assert!(arena.cpu_time() >= Duration::from_millis(6), "{:?}", arena.cpu_time());
    assert!(arena.entries() >= 1);
}
