// File: simulta/compat/rayon-core/src/lib.rs
//! The public API of `rayon-core` 1.13, implemented on the simulta scheduler.
//!
//! Upstream `rayon` (iterators, slices, strings, collections, plumbing) depends only on this
//! API, so patching both crates gives every rayon user simulta's scheduler without code
//! changes. Behaviour follows rayon where the two differ:
//!
//! - a panic in a spawned job without a panic handler aborts the process;
//! - every job spawned into a scope runs even after another one panicked;
//! - worker threads are named only when `thread_name` is set.

#![deny(unsafe_code)]
#![allow(clippy::needless_doctest_main)]

use std::any::Any;
use std::error::Error;
use std::fmt;
use std::io;
use std::sync::{Arc, Once};

pub use simulta_core::{BroadcastContext, FnContext, Scope, ScopeFifo, Yield};

mod private {
    /// Seals [`super::ThreadSpawn`].
    pub trait Sealed {}
}

// ---------------------------------------------------------------------------- global pool

static GLOBAL_DEFAULTS: Once = Once::new();

/// Makes sure the global pool, if this crate creates it, has rayon's defaults (abort on
/// unhandled spawn panics). A no-op once the global pool exists.
#[inline]
fn global_defaults() {
    GLOBAL_DEFAULTS.call_once(|| {
        let _ = ThreadPoolBuilder::new().build_global_lazily();
    });
}

fn abort_on_panic(_payload: Box<dyn Any + Send>) {
    std::process::abort();
}

// ---------------------------------------------------------------------------- free functions

/// Upper bound on the number of threads a pool can have.
pub fn max_num_threads() -> usize {
    simulta_core::max_num_threads()
}

/// Number of threads in the current pool, or in the global pool outside any pool.
pub fn current_num_threads() -> usize {
    global_defaults();
    simulta_core::current_num_threads()
}

/// Index of the current thread within its pool, if it is a worker.
pub fn current_thread_index() -> Option<usize> {
    simulta_core::current_thread_index()
}

/// Whether the current worker has jobs in its own deque; `None` outside a pool.
pub fn current_thread_has_pending_tasks() -> Option<bool> {
    simulta_core::current_thread_has_pending_tasks()
}

/// Runs one pending job if the current thread is a worker; `None` otherwise.
pub fn yield_now() -> Option<Yield> {
    simulta_core::yield_now()
}

/// Runs one job from the current worker's own queues; `None` outside a pool.
pub fn yield_local() -> Option<Yield> {
    simulta_core::yield_local()
}

/// Runs both closures, potentially in parallel, and returns both results.
pub fn join<A, B, RA, RB>(oper_a: A, oper_b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    global_defaults();
    simulta_core::join(oper_a, oper_b)
}

/// Like [`join`], passing each closure a [`FnContext`].
pub fn join_context<A, B, RA, RB>(oper_a: A, oper_b: B) -> (RA, RB)
where
    A: FnOnce(FnContext) -> RA + Send,
    B: FnOnce(FnContext) -> RB + Send,
    RA: Send,
    RB: Send,
{
    global_defaults();
    simulta_core::join_context(oper_a, oper_b)
}

/// Spawns `func` into the current pool (or the global pool) without waiting for it.
pub fn spawn<F>(func: F)
where
    F: FnOnce() + Send + 'static,
{
    global_defaults();
    simulta_core::spawn(func);
}

/// Like [`spawn`]; jobs spawned this way by the same thread start in spawn order.
pub fn spawn_fifo<F>(func: F)
where
    F: FnOnce() + Send + 'static,
{
    global_defaults();
    simulta_core::spawn_fifo(func);
}

/// Runs `op` on every thread of the current pool and returns the results in thread order.
pub fn broadcast<OP, R>(op: OP) -> Vec<R>
where
    OP: Fn(BroadcastContext<'_>) -> R + Sync,
    R: Send,
{
    global_defaults();
    simulta_core::broadcast(op)
}

/// Runs `op` on every thread of the current pool without waiting.
pub fn spawn_broadcast<OP>(op: OP)
where
    OP: Fn(BroadcastContext<'_>) + Send + Sync + 'static,
{
    global_defaults();
    simulta_core::spawn_broadcast(op);
}

/// Creates a scope: every job spawned into it completes before `scope` returns.
pub fn scope<'scope, OP, R>(op: OP) -> R
where
    OP: FnOnce(&Scope<'scope>) -> R + Send,
    R: Send,
{
    global_defaults();
    simulta_core::ScopeBuilder::new().run_all_on_panic().scope(op)
}

/// A scope whose spawns from the same thread start in spawn order.
pub fn scope_fifo<'scope, OP, R>(op: OP) -> R
where
    OP: FnOnce(&ScopeFifo<'scope>) -> R + Send,
    R: Send,
{
    global_defaults();
    simulta_core::ScopeBuilder::new().run_all_on_panic().scope_fifo(op)
}

/// A scope whose body runs on the calling thread.
pub fn in_place_scope<'scope, OP, R>(op: OP) -> R
where
    OP: FnOnce(&Scope<'scope>) -> R,
{
    global_defaults();
    simulta_core::ScopeBuilder::new().run_all_on_panic().in_place_scope(op)
}

/// FIFO variant of [`in_place_scope`].
pub fn in_place_scope_fifo<'scope, OP, R>(op: OP) -> R
where
    OP: FnOnce(&ScopeFifo<'scope>) -> R,
{
    global_defaults();
    simulta_core::ScopeBuilder::new().run_all_on_panic().in_place_scope_fifo(op)
}

// ---------------------------------------------------------------------------- ThreadPool

/// A thread pool. Dropping it lets its threads exit once queued work is done.
pub struct ThreadPool {
    inner: simulta_core::ThreadPool,
}

impl ThreadPool {
    /// Deprecated in rayon in favour of [`ThreadPoolBuilder::build`].
    ///
    /// # Errors
    /// If the pool cannot be built.
    #[deprecated(note = "Use `ThreadPoolBuilder::build`")]
    #[allow(deprecated)]
    pub fn new(configuration: Configuration) -> Result<ThreadPool, Box<dyn Error>> {
        configuration.build()
    }

    /// Runs `op` within this pool; parallel work started by `op` uses this pool.
    pub fn install<OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce() -> R + Send,
        R: Send,
    {
        self.inner.install(op)
    }

    /// Runs `op` on every thread of this pool and returns the results in thread order.
    pub fn broadcast<OP, R>(&self, op: OP) -> Vec<R>
    where
        OP: Fn(BroadcastContext<'_>) -> R + Sync,
        R: Send,
    {
        self.inner.broadcast(op)
    }

    pub fn current_num_threads(&self) -> usize {
        self.inner.current_num_threads()
    }

    /// Index of the current thread within this pool, if it is one of its workers.
    pub fn current_thread_index(&self) -> Option<usize> {
        self.inner.current_thread_index()
    }

    pub fn current_thread_has_pending_tasks(&self) -> Option<bool> {
        self.inner.current_thread_has_pending_tasks()
    }

    pub fn join<A, B, RA, RB>(&self, oper_a: A, oper_b: B) -> (RA, RB)
    where
        A: FnOnce() -> RA + Send,
        B: FnOnce() -> RB + Send,
        RA: Send,
        RB: Send,
    {
        self.inner.join(oper_a, oper_b)
    }

    pub fn scope<'scope, OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce(&Scope<'scope>) -> R + Send,
        R: Send,
    {
        self.inner.scope_builder().run_all_on_panic().scope(op)
    }

    pub fn scope_fifo<'scope, OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce(&ScopeFifo<'scope>) -> R + Send,
        R: Send,
    {
        self.inner.scope_builder().run_all_on_panic().scope_fifo(op)
    }

    pub fn in_place_scope<'scope, OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce(&Scope<'scope>) -> R,
    {
        self.inner.scope_builder().run_all_on_panic().in_place_scope(op)
    }

    pub fn in_place_scope_fifo<'scope, OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce(&ScopeFifo<'scope>) -> R,
    {
        self.inner.scope_builder().run_all_on_panic().in_place_scope_fifo(op)
    }

    pub fn spawn<OP>(&self, op: OP)
    where
        OP: FnOnce() + Send + 'static,
    {
        self.inner.spawn(op);
    }

    pub fn spawn_fifo<OP>(&self, op: OP)
    where
        OP: FnOnce() + Send + 'static,
    {
        self.inner.spawn_fifo(op);
    }

    pub fn spawn_broadcast<OP>(&self, op: OP)
    where
        OP: Fn(BroadcastContext<'_>) + Send + Sync + 'static,
    {
        self.inner.spawn_broadcast(op);
    }

    pub fn yield_now(&self) -> Option<Yield> {
        self.inner.yield_now()
    }

    pub fn yield_local(&self) -> Option<Yield> {
        self.inner.yield_local()
    }
}

impl fmt::Debug for ThreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadPool").field("num_threads", &self.current_num_threads()).finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------- ThreadBuilder

/// A worker thread to start, handed to a custom spawn handler.
pub struct ThreadBuilder {
    inner: simulta_core::ThreadBuilder,
    named: bool,
}

impl ThreadBuilder {
    /// Index of the thread within its pool.
    pub fn index(&self) -> usize {
        self.inner.index()
    }

    /// Name configured with `thread_name`, if any.
    pub fn name(&self) -> Option<&str> {
        self.named.then(|| self.inner.name())
    }

    /// Stack size configured with `stack_size`, if any.
    pub fn stack_size(&self) -> Option<usize> {
        self.inner.stack_size()
    }

    /// Runs the worker's main loop on the current thread until the pool terminates.
    pub fn run(self) {
        self.inner.run();
    }
}

impl fmt::Debug for ThreadBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadBuilder")
            .field("index", &self.index())
            .field("name", &self.name())
            .field("stack_size", &self.stack_size())
            .finish_non_exhaustive()
    }
}

/// How a pool starts its threads. Sealed: use [`ThreadPoolBuilder::spawn_handler`].
pub trait ThreadSpawn: private::Sealed {
    #[doc(hidden)]
    fn spawn(&mut self, thread: ThreadBuilder) -> io::Result<()>;
}

/// Starts threads with `std::thread`.
#[derive(Debug, Default)]
pub struct DefaultSpawn;

impl private::Sealed for DefaultSpawn {}

impl ThreadSpawn for DefaultSpawn {
    fn spawn(&mut self, thread: ThreadBuilder) -> io::Result<()> {
        let mut builder = std::thread::Builder::new();
        if let Some(name) = thread.name() {
            builder = builder.name(name.to_owned());
        }
        if let Some(size) = thread.stack_size() {
            builder = builder.stack_size(size);
        }
        builder.spawn(move || thread.run()).map(drop)
    }
}

/// Starts threads with a user closure.
pub struct CustomSpawn<F>(F);

impl<F> private::Sealed for CustomSpawn<F> {}

impl<F> ThreadSpawn for CustomSpawn<F>
where
    F: FnMut(ThreadBuilder) -> io::Result<()>,
{
    fn spawn(&mut self, thread: ThreadBuilder) -> io::Result<()> {
        (self.0)(thread)
    }
}

// ---------------------------------------------------------------------------- ThreadPoolBuilder

type PanicHandler = dyn Fn(Box<dyn Any + Send>) + Send + Sync;
type WorkerHandler = dyn Fn(usize) + Send + Sync;

/// Everything a builder configures apart from how threads are spawned.
#[derive(Default)]
struct Settings {
    num_threads: usize,
    use_current_thread: bool,
    panic_handler: Option<Arc<PanicHandler>>,
    get_thread_name: Option<Box<dyn FnMut(usize) -> String>>,
    stack_size: Option<usize>,
    start_handler: Option<Arc<WorkerHandler>>,
    exit_handler: Option<Arc<WorkerHandler>>,
    breadth_first: bool,
}

impl Settings {
    /// The equivalent simulta builder, and whether threads are named.
    fn into_simulta(self) -> (simulta_core::ThreadPoolBuilder, bool) {
        let named = self.get_thread_name.is_some();
        let mut builder = simulta_core::ThreadPoolBuilder::new()
            .num_threads(self.num_threads)
            .use_current_thread(self.use_current_thread)
            .breadth_first(self.breadth_first);
        if let Some(name) = self.get_thread_name {
            builder = builder.thread_name(name);
        }
        if let Some(size) = self.stack_size {
            builder = builder.stack_size(size);
        }
        builder = match self.panic_handler {
            Some(handler) => builder.panic_handler(move |payload| handler(payload)),
            None => builder.panic_handler(abort_on_panic),
        };
        if let Some(handler) = self.start_handler {
            builder = builder.on_worker_start(move |index| handler(index));
        }
        if let Some(handler) = self.exit_handler {
            builder = builder.on_worker_stop(move |index| handler(index));
        }
        (builder, named)
    }
}

/// Configures and builds a [`ThreadPool`] or the global pool.
pub struct ThreadPoolBuilder<S = DefaultSpawn> {
    settings: Settings,
    spawn_handler: S,
}

impl Default for ThreadPoolBuilder {
    fn default() -> Self {
        ThreadPoolBuilder { settings: Settings::default(), spawn_handler: DefaultSpawn }
    }
}

impl ThreadPoolBuilder {
    /// A builder with default settings.
    pub fn new() -> Self {
        Self::default()
    }

    /// Runs `with_pool` with a pool whose threads are scoped threads started through
    /// `wrapper`, which must call [`ThreadBuilder::run`]. Returns after every thread exited.
    ///
    /// # Errors
    /// If the pool cannot be built.
    pub fn build_scoped<W, F, R>(self, wrapper: W, with_pool: F) -> Result<R, ThreadPoolBuildError>
    where
        W: Fn(ThreadBuilder) + Sync,
        F: FnOnce(&ThreadPool) -> R,
    {
        std::thread::scope(|scope| {
            let wrapper = &wrapper;
            let pool = self
                .spawn_handler(|thread: ThreadBuilder| {
                    let mut builder = std::thread::Builder::new();
                    if let Some(name) = thread.name() {
                        builder = builder.name(name.to_owned());
                    }
                    if let Some(size) = thread.stack_size() {
                        builder = builder.stack_size(size);
                    }
                    builder.spawn_scoped(scope, move || wrapper(thread)).map(drop)
                })
                .build()?;
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| with_pool(&pool)));
            pool.inner.shutdown_and_wait();
            match result {
                Ok(value) => Ok(value),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        })
    }
}

impl<S> ThreadPoolBuilder<S>
where
    S: ThreadSpawn,
{
    /// Builds a pool.
    ///
    /// # Errors
    /// If a thread cannot be spawned, or `use_current_thread` is set on a thread that is
    /// already part of a pool.
    pub fn build(self) -> Result<ThreadPool, ThreadPoolBuildError> {
        let ThreadPoolBuilder { settings, mut spawn_handler } = self;
        let (builder, named) = settings.into_simulta();
        let inner = builder
            .build_with_spawner(|inner| spawn_handler.spawn(ThreadBuilder { inner, named }))
            .map_err(ThreadPoolBuildError::from)?;
        Ok(ThreadPool { inner })
    }

    /// Initializes the global pool. Fails if it already exists (explicitly built, or
    /// created on first use).
    ///
    /// # Errors
    /// As [`build`](Self::build), or if the global pool was already initialized.
    pub fn build_global(self) -> Result<(), ThreadPoolBuildError> {
        let ThreadPoolBuilder { settings, mut spawn_handler } = self;
        let (builder, named) = settings.into_simulta();
        let result = builder
            .build_global_with_spawner(|inner| spawn_handler.spawn(ThreadBuilder { inner, named }))
            .map_err(ThreadPoolBuildError::from);
        // The global pool exists now either way; skip the lazy defaults.
        GLOBAL_DEFAULTS.call_once(|| {});
        result
    }
}

impl ThreadPoolBuilder {
    /// Builds the global pool with rayon's defaults without touching `GLOBAL_DEFAULTS`
    /// (it runs inside that `Once`).
    fn build_global_lazily(self) -> Result<(), ThreadPoolBuildError> {
        let ThreadPoolBuilder { settings, mut spawn_handler } = self;
        let (builder, named) = settings.into_simulta();
        builder
            .build_global_with_spawner(|inner| spawn_handler.spawn(ThreadBuilder { inner, named }))
            .map_err(ThreadPoolBuildError::from)
    }
}

impl<S> ThreadPoolBuilder<S> {
    /// Starts threads with `spawn` instead of `std::thread`.
    pub fn spawn_handler<F>(self, spawn: F) -> ThreadPoolBuilder<CustomSpawn<F>>
    where
        F: FnMut(ThreadBuilder) -> io::Result<()>,
    {
        ThreadPoolBuilder { settings: self.settings, spawn_handler: CustomSpawn(spawn) }
    }

    /// Names threads with `closure(index)`.
    pub fn thread_name<F>(mut self, closure: F) -> Self
    where
        F: FnMut(usize) -> String + 'static,
    {
        self.settings.get_thread_name = Some(Box::new(closure));
        self
    }

    /// Number of threads; 0 means automatic (`RAYON_NUM_THREADS`, then the CPU count).
    pub fn num_threads(mut self, num_threads: usize) -> Self {
        self.settings.num_threads = num_threads;
        self
    }

    /// Makes the building thread worker 0 of the pool.
    pub fn use_current_thread(mut self) -> Self {
        self.settings.use_current_thread = true;
        self
    }

    /// Handles panics of spawned jobs; without a handler they abort the process.
    pub fn panic_handler<H>(mut self, panic_handler: H) -> Self
    where
        H: Fn(Box<dyn Any + Send>) + Send + Sync + 'static,
    {
        self.settings.panic_handler = Some(Arc::new(panic_handler));
        self
    }

    pub fn stack_size(mut self, stack_size: usize) -> Self {
        self.settings.stack_size = Some(stack_size);
        self
    }

    /// Local queues run their oldest job first.
    #[deprecated(note = "use a `scope_fifo` and `spawn_fifo` for similar effect")]
    pub fn breadth_first(mut self) -> Self {
        self.settings.breadth_first = true;
        self
    }

    /// Called on each thread with its index when it starts.
    pub fn start_handler<H>(mut self, start_handler: H) -> Self
    where
        H: Fn(usize) + Send + Sync + 'static,
    {
        self.settings.start_handler = Some(Arc::new(start_handler));
        self
    }

    /// Called on each thread with its index when it exits.
    pub fn exit_handler<H>(mut self, exit_handler: H) -> Self
    where
        H: Fn(usize) + Send + Sync + 'static,
    {
        self.settings.exit_handler = Some(Arc::new(exit_handler));
        self
    }
}

impl<S> fmt::Debug for ThreadPoolBuilder<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = &self.settings;
        f.debug_struct("ThreadPoolBuilder")
            .field("num_threads", &s.num_threads)
            .field("use_current_thread", &s.use_current_thread)
            .field("get_thread_name", &s.get_thread_name.is_some())
            .field("panic_handler", &s.panic_handler.is_some())
            .field("stack_size", &s.stack_size)
            .field("start_handler", &s.start_handler.is_some())
            .field("exit_handler", &s.exit_handler.is_some())
            .field("breadth_first", &s.breadth_first)
            .finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------- errors

/// Why a pool could not be built.
#[derive(Debug)]
pub struct ThreadPoolBuildError {
    kind: ErrorKind,
}

#[derive(Debug)]
enum ErrorKind {
    GlobalPoolAlreadyInitialized,
    CurrentThreadAlreadyInPool,
    IoError(io::Error),
    Other(String),
}

impl From<simulta_core::BuildError> for ThreadPoolBuildError {
    fn from(err: simulta_core::BuildError) -> Self {
        let kind = match err {
            simulta_core::BuildError::GlobalPoolAlreadyInitialized => ErrorKind::GlobalPoolAlreadyInitialized,
            simulta_core::BuildError::CurrentThreadAlreadyInPool => ErrorKind::CurrentThreadAlreadyInPool,
            simulta_core::BuildError::Io(err) => ErrorKind::IoError(err),
            other => ErrorKind::Other(other.to_string()),
        };
        ThreadPoolBuildError { kind }
    }
}

impl fmt::Display for ThreadPoolBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            ErrorKind::GlobalPoolAlreadyInitialized => {
                f.write_str("The global thread pool has already been initialized.")
            }
            ErrorKind::CurrentThreadAlreadyInPool => {
                f.write_str("The current thread is already part of another thread pool.")
            }
            ErrorKind::IoError(err) => fmt::Display::fmt(err, f),
            ErrorKind::Other(msg) => f.write_str(msg),
        }
    }
}

impl Error for ThreadPoolBuildError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match &self.kind {
            ErrorKind::IoError(err) => Some(err),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------- deprecated

/// Deprecated configuration type; use [`ThreadPoolBuilder`].
#[deprecated(note = "Use `ThreadPoolBuilder`")]
pub struct Configuration {
    builder: ThreadPoolBuilder,
}

#[allow(deprecated)]
impl Default for Configuration {
    fn default() -> Self {
        Configuration { builder: ThreadPoolBuilder::new() }
    }
}

#[allow(deprecated)]
impl Configuration {
    pub fn new() -> Configuration {
        Self::default()
    }

    /// # Errors
    /// If the pool cannot be built.
    pub fn build(self) -> Result<ThreadPool, Box<dyn Error + 'static>> {
        self.builder.build().map_err(Box::from)
    }

    pub fn thread_name<F>(mut self, closure: F) -> Self
    where
        F: FnMut(usize) -> String + 'static,
    {
        self.builder = self.builder.thread_name(closure);
        self
    }

    pub fn num_threads(mut self, num_threads: usize) -> Configuration {
        self.builder = self.builder.num_threads(num_threads);
        self
    }

    pub fn panic_handler<H>(mut self, panic_handler: H) -> Configuration
    where
        H: Fn(Box<dyn Any + Send>) + Send + Sync + 'static,
    {
        self.builder = self.builder.panic_handler(panic_handler);
        self
    }

    pub fn stack_size(mut self, stack_size: usize) -> Self {
        self.builder = self.builder.stack_size(stack_size);
        self
    }

    pub fn breadth_first(mut self) -> Self {
        self.builder = self.builder.breadth_first();
        self
    }

    pub fn start_handler<H>(mut self, start_handler: H) -> Configuration
    where
        H: Fn(usize) + Send + Sync + 'static,
    {
        self.builder = self.builder.start_handler(start_handler);
        self
    }

    pub fn exit_handler<H>(mut self, exit_handler: H) -> Configuration
    where
        H: Fn(usize) + Send + Sync + 'static,
    {
        self.builder = self.builder.exit_handler(exit_handler);
        self
    }
}

#[allow(deprecated)]
impl fmt::Debug for Configuration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.builder.fmt(f)
    }
}

/// Deprecated; use [`ThreadPoolBuilder::build_global`].
///
/// # Errors
/// If the global pool cannot be built or already exists.
#[deprecated(note = "use `ThreadPoolBuilder::build_global`")]
#[allow(deprecated)]
pub fn initialize(config: Configuration) -> Result<(), Box<dyn Error>> {
    config.builder.build_global().map_err(Box::from)
}
