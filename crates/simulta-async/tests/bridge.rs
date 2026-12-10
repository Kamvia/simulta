// File: simulta/crates/simulta-async/tests/bridge.rs
use std::time::Duration;

use simulta_async::{BlockingPool, PoolAsyncExt, block_on, spawn_blocking, spawn_compute};
use simulta_core::{Priority, ThreadPoolBuilder};

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compute_from_tokio() {
    let value = spawn_compute(|| (0u64..1_000_000).sum::<u64>()).await.unwrap();
    assert_eq!(value, 499_999_500_000);

    let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let v = pool.spawn_compute_with(Priority::High, || 7 * 6).await.unwrap();
    assert_eq!(v, 42);
}

#[tokio::test]
async fn panics_become_errors() {
    let err = spawn_compute(|| -> u32 { panic!("bad input") }).await.unwrap_err();
    assert!(err.is_panic());
    assert!(err.to_string().contains("bad input"));
}

#[tokio::test]
async fn blocking_lane() {
    let v = spawn_blocking(|| {
        std::thread::sleep(Duration::from_millis(5));
        "done"
    })
    .await
    .unwrap();
    assert_eq!(v, "done");
}

#[test]
fn block_on_inside_single_worker_does_not_deadlock() {
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let v = pool.install(|| {
        let a = spawn_compute(|| 20);
        let b = spawn_compute(|| 22);
        block_on(a).unwrap() + block_on(b).unwrap()
    });
    assert_eq!(v, 42);
}

#[test]
fn block_on_outside_pool() {
    assert_eq!(spawn_compute(|| 5).wait().unwrap(), 5);
}

#[test]
fn dropped_handle_cancels_queued_job() {
    let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let gate = std::sync::Arc::new(std::sync::Barrier::new(2));
    let g = std::sync::Arc::clone(&gate);
    pool.spawn(move || {
        g.wait();
        std::thread::sleep(Duration::from_millis(20));
    });
    gate.wait();
    let r = std::sync::Arc::clone(&ran);
    let handle = pool.spawn_compute(move || r.store(true, std::sync::atomic::Ordering::SeqCst));
    drop(handle);
    std::thread::sleep(Duration::from_millis(60));
    assert!(!ran.load(std::sync::atomic::Ordering::SeqCst));
}

#[test]
fn blocking_pool_limits() {
    let pool = BlockingPool::builder().max_threads(2).queue_limit(1).name("io pool!").build();
    let handles: Vec<_> = (0..4)
        .map(|i| {
            pool.spawn(move || {
                std::thread::sleep(Duration::from_millis(30));
                i
            })
        })
        .collect();
    let results: Vec<_> = handles.into_iter().map(|h| h.wait()).collect();
    assert!(results.iter().filter(|r| r.is_ok()).count() >= 1);
    assert!(results.iter().any(|r| r.as_ref().is_err_and(|e| e.is_rejected())));
    assert!(pool.threads() <= 2);
}
