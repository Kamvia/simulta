// File: simulta/crates/simulta-async/src/blocking.rs
use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread;
use std::time::Duration;

use crate::handle::{self, ComputeHandle};

type Task = Box<dyn FnOnce() + Send + 'static>;

const DEFAULT_MAX_THREADS: usize = 512;
const DEFAULT_KEEP_ALIVE: Duration = Duration::from_secs(10);
const DEFAULT_QUEUE_LIMIT: usize = 1 << 20;

struct Queue {
    tasks: VecDeque<Task>,
    threads: usize,
    idle: usize,
    shutdown: bool,
}

struct Inner {
    queue: Mutex<Queue>,
    cv: Condvar,
    max_threads: usize,
    queue_limit: usize,
    keep_alive: Duration,
    name: String,
}

/// Builder for [`BlockingPool`].
#[derive(Debug, Clone)]
pub struct BlockingPoolBuilder {
    max_threads: usize,
    queue_limit: usize,
    keep_alive: Duration,
    name: String,
}

impl Default for BlockingPoolBuilder {
    fn default() -> Self {
        BlockingPoolBuilder {
            max_threads: DEFAULT_MAX_THREADS,
            queue_limit: DEFAULT_QUEUE_LIMIT,
            keep_alive: DEFAULT_KEEP_ALIVE,
            name: "simulta-blocking".to_owned(),
        }
    }
}

impl BlockingPoolBuilder {
    pub fn max_threads(mut self, n: usize) -> Self {
        self.max_threads = n.max(1);
        self
    }

    /// Maximum queued tasks; further submissions are rejected.
    pub fn queue_limit(mut self, n: usize) -> Self {
        self.queue_limit = n.max(1);
        self
    }

    pub fn keep_alive(mut self, keep_alive: Duration) -> Self {
        self.keep_alive = keep_alive;
        self
    }

    /// Thread name prefix; restricted to `[A-Za-z0-9_-]`, max 12 chars.
    pub fn name(mut self, name: &str) -> Self {
        let clean: String =
            name.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').take(12).collect();
        if !clean.is_empty() {
            self.name = clean;
        }
        self
    }

    pub fn build(self) -> BlockingPool {
        BlockingPool {
            inner: Arc::new(Inner {
                queue: Mutex::new(Queue { tasks: VecDeque::new(), threads: 0, idle: 0, shutdown: false }),
                cv: Condvar::new(),
                max_threads: self.max_threads,
                queue_limit: self.queue_limit,
                keep_alive: self.keep_alive,
                name: self.name,
            }),
        }
    }
}

/// Elastic pool for blocking calls. Threads are created on demand up to `max_threads` and
/// retire after `keep_alive` of idleness.
pub struct BlockingPool {
    inner: Arc<Inner>,
}

impl fmt::Debug for BlockingPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let q = self.inner.queue.lock().unwrap_or_else(PoisonError::into_inner);
        f.debug_struct("BlockingPool")
            .field("threads", &q.threads)
            .field("idle", &q.idle)
            .field("queued", &q.tasks.len())
            .finish()
    }
}

impl BlockingPool {
    pub fn builder() -> BlockingPoolBuilder {
        BlockingPoolBuilder::default()
    }

    pub fn spawn<F, R>(&self, func: F) -> ComputeHandle<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let (completer, handle) = handle::pair();
        let mut queue = self.inner.queue.lock().unwrap_or_else(PoisonError::into_inner);
        if queue.shutdown {
            drop(queue);
            completer.reject("blocking pool is shut down");
            return handle;
        }
        if queue.tasks.len() >= self.inner.queue_limit {
            drop(queue);
            completer.reject("blocking pool queue is full");
            return handle;
        }
        queue.tasks.push_back(Box::new(move || completer.run(func)));

        if queue.idle > 0 {
            self.inner.cv.notify_one();
        } else if queue.threads < self.inner.max_threads {
            queue.threads += 1;
            let id = queue.threads;
            drop(queue);
            let inner = Arc::clone(&self.inner);
            let spawned =
                thread::Builder::new().name(format!("{}-{id}", self.inner.name)).spawn(move || worker_loop(inner));
            if spawned.is_err() {
                let mut queue = self.inner.queue.lock().unwrap_or_else(PoisonError::into_inner);
                queue.threads -= 1;
                if queue.threads == 0 {
                    let orphaned: Vec<Task> = queue.tasks.drain(..).collect();
                    drop(queue);
                    drop(orphaned);
                }
            }
        }
        handle
    }

    /// Number of live threads.
    pub fn threads(&self) -> usize {
        self.inner.queue.lock().unwrap_or_else(PoisonError::into_inner).threads
    }
}

impl Drop for BlockingPool {
    fn drop(&mut self) {
        let mut queue = self.inner.queue.lock().unwrap_or_else(PoisonError::into_inner);
        queue.shutdown = true;
        drop(queue);
        self.inner.cv.notify_all();
    }
}

fn worker_loop(inner: Arc<Inner>) {
    let mut queue = inner.queue.lock().unwrap_or_else(PoisonError::into_inner);
    loop {
        if let Some(task) = queue.tasks.pop_front() {
            drop(queue);
            task();
            queue = inner.queue.lock().unwrap_or_else(PoisonError::into_inner);
            continue;
        }
        if queue.shutdown {
            break;
        }
        queue.idle += 1;
        let (guard, timeout) = inner.cv.wait_timeout(queue, inner.keep_alive).unwrap_or_else(PoisonError::into_inner);
        queue = guard;
        queue.idle -= 1;
        if timeout.timed_out() && queue.tasks.is_empty() {
            break;
        }
    }
    queue.threads -= 1;
}

fn global() -> &'static BlockingPool {
    static POOL: OnceLock<BlockingPool> = OnceLock::new();
    POOL.get_or_init(|| BlockingPoolBuilder::default().build())
}

/// Runs blocking `func` on the global blocking pool.
pub fn spawn_blocking<F, R>(func: F) -> ComputeHandle<R>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    global().spawn(func)
}
