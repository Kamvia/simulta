// File: simulta/crates/simulta/benches/arenas.rs
//! Arena measurements that criterion does not express well: CPU-time accounting accuracy and
//! memory budget behaviour. Prints Markdown tables.

use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use simulta::{Arena, ThreadPool, ThreadPoolBuilder};

fn burn(micros: u64) {
    let end = Instant::now() + Duration::from_micros(micros);
    while Instant::now() < end {
        std::hint::spin_loop();
    }
}

fn settle(arenas: &[&Arc<Arena>]) {
    let end = Instant::now() + Duration::from_secs(30);
    while arenas.iter().any(|a| a.active() > 0) && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn cpu_accounting(pool: &ThreadPool, jobs: usize, micros: u64) {
    let threads = pool.current_num_threads();
    let arena = Arc::new(pool.arena_builder(threads).cpu_time(true).build());
    let measured = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicUsize::new(0));
    let before = arena.usage();
    for _ in 0..jobs {
        let (measured, done) = (Arc::clone(&measured), Arc::clone(&done));
        arena.spawn(move || {
            let start = Instant::now();
            burn(micros);
            measured.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            done.fetch_add(1, Ordering::Relaxed);
        });
    }
    while done.load(Ordering::Relaxed) < jobs {
        std::thread::sleep(Duration::from_millis(2));
    }
    settle(&[&arena]);
    let usage = arena.usage().since(&before);
    let truth = Duration::from_nanos(measured.load(Ordering::Relaxed)).as_secs_f64();
    let error = |v: Duration| (v.as_secs_f64() - truth) / truth * 100.0;
    println!(
        "| {jobs} x {micros} µs | {truth:.3}s | {:.3}s ({:+.2}%) | {:.3}s ({:+.2}%) |",
        usage.busy_time.as_secs_f64(),
        error(usage.busy_time),
        usage.cpu_time.as_secs_f64(),
        error(usage.cpu_time),
    );
}

fn memory_budget(pool: &ThreadPool, limit: usize) {
    let threads = pool.current_num_threads();
    let arena = Arc::new(pool.arena_builder(threads).memory_limit(limit).build());
    let budget = arena.memory();
    // Uncontended reserve and release.
    let rounds = 1_000_000u32;
    let start = Instant::now();
    for i in 0..rounds {
        black_box(budget.try_reserve(64 + (i as usize & 1023)).ok());
    }
    let single = start.elapsed().as_nanos() as f64 / f64::from(rounds);
    // Every worker reserving at once, with sizes that often exceed the limit together.
    let refused = Arc::new(AtomicU64::new(0));
    let per_thread = 200_000u64;
    let start = Instant::now();
    arena.install(|| {
        simulta_core::scope(|s| {
            for t in 0..threads {
                let (budget, refused) = (budget.clone(), Arc::clone(&refused));
                s.spawn(move |_| {
                    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ t as u64;
                    for _ in 0..per_thread {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        let size = (x as usize) % (limit / threads.max(1)).max(1) * 2;
                        match budget.try_reserve(size) {
                            Ok(r) => drop(black_box(r)),
                            Err(_) => {
                                refused.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                });
            }
        });
    });
    let total = per_thread * threads as u64;
    let contended = start.elapsed().as_nanos() as f64 / total as f64;
    let usage = arena.usage();
    assert!(usage.memory_peak <= limit, "budget exceeded: peak {} > limit {limit}", usage.memory_peak);
    println!(
        "| {} MiB | {threads} | {single:.1} ns | {contended:.1} ns | {} KiB | {:.2}% | {} |",
        limit >> 20,
        usage.memory_peak >> 10,
        refused.load(Ordering::Relaxed) as f64 / total as f64 * 100.0,
        budget.used(),
    );
}

fn main() {
    // `cargo bench` passes `--bench`; nothing to parse.
    let pool = ThreadPoolBuilder::new().build().expect("pool");
    println!("### CPU-time accounting\n");
    println!("| Work | Measured in jobs | Arena busy time | Arena CPU time |");
    println!("|---|---:|---:|---:|");
    for (jobs, micros) in [(100_000, 10), (20_000, 100), (2_000, 1_000)] {
        cpu_accounting(&pool, jobs, micros);
    }
    println!("\n### Memory budget\n");
    println!(
        "| Limit | Threads | Reserve+release (1 thread) | Reserve+release (all, contended) | Peak | Refused | Used after |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|");
    for limit in [1 << 20, 64 << 20] {
        memory_budget(&pool, limit);
    }
}
