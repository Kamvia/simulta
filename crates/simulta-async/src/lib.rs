// File: simulta/crates/simulta-async/src/lib.rs
//! Bridge between async code and the simulta compute runtime.
//!
//! - [`spawn_compute`] offloads CPU-bound work to the pool and returns a future that works
//!   on any executor (tokio, async-std, smol, custom).
//! - [`spawn_blocking`] runs blocking I/O on an elastic thread pool, so it never starves
//!   compute workers.
//! - [`block_on`] waits for a future; on a pool worker it keeps executing pool jobs instead of
//!   blocking the thread.

mod block_on;
mod blocking;
mod handle;

pub use block_on::block_on;
pub use blocking::{BlockingPool, BlockingPoolBuilder, spawn_blocking};
pub use handle::{ComputeHandle, JoinError};

use simulta_core::{Priority, ThreadPool};

/// Runs `func` on the current pool (or the global pool) and returns an awaitable handle.
///
/// Dropping the handle before the job starts cancels it; use [`ComputeHandle::detach`] to
/// keep it running.
pub fn spawn_compute<F, R>(func: F) -> ComputeHandle<R>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    spawn_compute_with(Priority::Normal, func)
}

/// Like [`spawn_compute`], entering a specific priority lane.
pub fn spawn_compute_with<F, R>(priority: Priority, func: F) -> ComputeHandle<R>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    let (completer, handle) = handle::pair();
    simulta_core::spawn_with(priority, move || completer.run(func));
    handle
}

/// Async extensions for [`ThreadPool`].
pub trait PoolAsyncExt {
    fn spawn_compute<F, R>(&self, func: F) -> ComputeHandle<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static;

    fn spawn_compute_with<F, R>(&self, priority: Priority, func: F) -> ComputeHandle<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static;
}

impl PoolAsyncExt for ThreadPool {
    fn spawn_compute<F, R>(&self, func: F) -> ComputeHandle<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        self.spawn_compute_with(Priority::Normal, func)
    }

    fn spawn_compute_with<F, R>(&self, priority: Priority, func: F) -> ComputeHandle<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let (completer, handle) = handle::pair();
        self.spawn_with(priority, move || completer.run(func));
        handle
    }
}
