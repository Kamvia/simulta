// File: simulta/crates/simulta-pipeline/src/builder.rs
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, bounded};

use crate::emitter::Emitter;
use crate::error::PipelineError;
use crate::event::CheckpointStore;
use crate::operator::{Batch, Downsample, FnMutOp, MapOp, Operator, Stateful};
use crate::stats::{POLL, PipelineReport, Shared, StageStats};

type Body = Box<dyn FnOnce() + Send + 'static>;

const DEFAULT_CAPACITY: usize = 1024;
const MAX_CAPACITY: usize = 1 << 24;
const MAX_REPLICAS: usize = 1024;
const MAX_NAME: usize = 32;
const MAX_CPU_ID: usize = 1 << 16;

struct StageSpec {
    name: String,
    bodies: Vec<Body>,
    pins: Vec<usize>,
    stats: Arc<StageStats>,
}

struct Plan {
    name: String,
    capacity: usize,
    stages: Vec<StageSpec>,
    shared: Arc<Shared>,
    error: Option<String>,
    store: Option<Arc<dyn CheckpointStore>>,
    start_offset: u64,
}

impl Plan {
    fn validate_name(&mut self, name: &str) -> String {
        let valid = !name.is_empty()
            && name.len() <= MAX_NAME
            && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
        if !valid && self.error.is_none() {
            self.error = Some(format!(
                "stage name {:?} must be 1..={MAX_NAME} chars of [A-Za-z0-9._-]",
                name.chars().take(MAX_NAME + 8).collect::<String>()
            ));
        }
        name.chars().take(MAX_NAME).collect()
    }

    fn add_stage(&mut self, name: String, replicas: usize, bodies: Vec<Body>, stats: Arc<StageStats>) {
        debug_assert_eq!(stats.replicas, replicas);
        self.stages.push(StageSpec { name, bodies, pins: Vec::new(), stats });
    }
}

/// Entry point for building a pipeline.
#[derive(Debug, Clone)]
pub struct Pipeline {
    name: String,
    capacity: usize,
    cancel: Option<simulta_core::CancelToken>,
    store: Option<Arc<dyn CheckpointStore>>,
}

impl Pipeline {
    /// `name` prefixes thread names; restricted to `[A-Za-z0-9._-]`, max 32 chars.
    pub fn new(name: &str) -> Self {
        let clean: String =
            name.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')).take(MAX_NAME).collect();
        Pipeline {
            name: if clean.is_empty() { "pipeline".to_owned() } else { clean },
            capacity: DEFAULT_CAPACITY,
            cancel: None,
            store: None,
        }
    }

    /// Default channel capacity between stages.
    pub fn capacity(mut self, capacity: usize) -> Self {
        self.capacity = capacity.clamp(1, MAX_CAPACITY);
        self
    }

    /// Request-wide token: once cancelled, every stage stops at its next item and
    /// [`PipelineHandle::join`] returns [`PipelineError::Cancelled`].
    pub fn cancel_token(mut self, token: simulta_core::CancelToken) -> Self {
        self.cancel = Some(token);
        self
    }

    /// Durable store for checkpoints of event-time stages; see [`crate::event`].
    pub fn checkpoint_store(mut self, store: Arc<dyn CheckpointStore>) -> Self {
        self.store = Some(store);
        self
    }

    /// Source that resumes where the latest committed checkpoint left off: `open` receives
    /// the number of items already processed (0 without a committed checkpoint) and returns
    /// the remaining items.
    pub fn resumable_source<I, F>(self, stage: &str, open: F) -> PipelineBuilder<I::Item>
    where
        F: FnOnce(u64) -> I,
        I: IntoIterator,
        I::IntoIter: Send + 'static,
        I::Item: Send + 'static,
    {
        let offset = self.store.as_ref().and_then(|s| s.latest()).map_or(0, |c| c.offset);
        let mut builder = self.source(stage, open(offset));
        builder.plan.start_offset = offset;
        builder
    }

    /// Source stage that drains an iterator.
    pub fn source<I>(self, stage: &str, iter: I) -> PipelineBuilder<I::Item>
    where
        I: IntoIterator,
        I::IntoIter: Send + 'static,
        I::Item: Send + 'static,
    {
        let mut it = Some(iter.into_iter());
        self.source_fn(stage, move || it.as_mut().and_then(Iterator::next))
    }

    /// Source stage that calls `next` until it returns `None`.
    pub fn source_fn<T, F>(self, stage: &str, mut next: F) -> PipelineBuilder<T>
    where
        T: Send + 'static,
        F: FnMut() -> Option<T> + Send + 'static,
    {
        let mut plan = Plan {
            name: self.name,
            capacity: self.capacity,
            stages: Vec::new(),
            shared: Arc::new(Shared::with_cancel(self.cancel)),
            error: None,
            store: self.store,
            start_offset: 0,
        };
        let name = plan.validate_name(stage);
        let (tx, rx) = bounded(plan.capacity);
        let stats = Arc::new(StageStats::new(name.clone(), 1));
        let shared = Arc::clone(&plan.shared);
        let st = Arc::clone(&stats);
        let body: Body = Box::new(move || {
            let mut out = Emitter::new(tx, Arc::clone(&st), Arc::clone(&shared));
            loop {
                if shared.stopped() {
                    break;
                }
                let started = Instant::now();
                let blocked_before = out.blocked_ns();
                let Some(item) = next() else { break };
                st.items_in.fetch_add(1, Ordering::Relaxed);
                let ok = out.emit(item);
                record_busy(&st, started, out.blocked_ns() - blocked_before);
                if !ok {
                    break;
                }
            }
        });
        plan.add_stage(name, 1, vec![body], stats);
        PipelineBuilder { plan, rx }
    }
}

/// Pipeline under construction whose last stage emits `T`.
pub struct PipelineBuilder<T> {
    plan: Plan,
    rx: Receiver<T>,
}

impl<T> PipelineBuilder<T> {
    pub(crate) fn store(&self) -> Option<Arc<dyn CheckpointStore>> {
        self.plan.store.clone()
    }

    /// Source offset and next checkpoint id after a restore.
    pub(crate) fn resume_point(&self) -> (u64, u64) {
        let next = self.plan.store.as_ref().and_then(|s| s.latest()).map_or(1, |c| c.id + 1);
        (self.plan.start_offset, next)
    }

    pub(crate) fn config_error(&mut self, msg: String) {
        if self.plan.error.is_none() {
            self.plan.error = Some(msg);
        }
    }
}

impl<T> fmt::Debug for PipelineBuilder<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PipelineBuilder")
            .field("name", &self.plan.name)
            .field("stages", &self.plan.stages.iter().map(|s| s.name.as_str()).collect::<Vec<_>>())
            .finish()
    }
}

fn record_busy(stats: &StageStats, started: Instant, blocked_ns: u64) {
    let elapsed = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    stats.busy_ns.fetch_add(elapsed.saturating_sub(blocked_ns), Ordering::Relaxed);
}

/// Receives the next item, waking periodically to observe a pipeline stop.
fn recv_or_stop<T>(rx: &Receiver<T>, shared: &Shared) -> Option<T> {
    loop {
        if shared.stopped() {
            return None;
        }
        match rx.recv_timeout(POLL) {
            Ok(item) => return Some(item),
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => return None,
        }
    }
}

fn send_or_stop<T>(tx: &Sender<T>, mut item: T, shared: &Shared) -> bool {
    loop {
        if shared.stopped() {
            return false;
        }
        match tx.send_timeout(item, POLL) {
            Ok(()) => return true,
            Err(crossbeam_channel::SendTimeoutError::Timeout(back)) => item = back,
            Err(crossbeam_channel::SendTimeoutError::Disconnected(_)) => return false,
        }
    }
}

fn run_operator<I, O, Op>(rx: Receiver<I>, mut out: Emitter<O>, mut op: Op, stats: &StageStats, shared: &Shared)
where
    Op: Operator<I, O>,
{
    let mut exhausted = false;
    loop {
        if shared.stopped() {
            break;
        }
        match rx.recv_timeout(POLL) {
            Ok(item) => {
                stats.items_in.fetch_add(1, Ordering::Relaxed);
                let started = Instant::now();
                let blocked_before = out.blocked_ns();
                op.process(item, &mut out);
                record_busy(stats, started, out.blocked_ns() - blocked_before);
                if out.is_closed() {
                    break;
                }
            }
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => {
                exhausted = true;
                break;
            }
        }
    }
    if exhausted {
        op.finish(&mut out);
    }
}

impl<T: Send + 'static> PipelineBuilder<T> {
    /// Channel capacity for stages added after this call.
    pub fn capacity(mut self, capacity: usize) -> Self {
        self.plan.capacity = capacity.clamp(1, MAX_CAPACITY);
        self
    }

    /// Pins the threads of the most recently added stage; replica `i` uses `cpus[i % len]`.
    pub fn pin(mut self, cpus: &[usize]) -> Self {
        if cpus.is_empty() || cpus.iter().any(|&c| c >= MAX_CPU_ID) {
            if self.plan.error.is_none() {
                self.plan.error = Some("pin requires a non-empty list of valid CPU ids".into());
            }
            return self;
        }
        if let Some(stage) = self.plan.stages.last_mut() {
            stage.pins = cpus.to_vec();
        }
        self
    }

    /// Adds a single-threaded stage running `op`.
    pub fn operator<O, Op>(mut self, stage: &str, op: Op) -> PipelineBuilder<O>
    where
        O: Send + 'static,
        Op: Operator<T, O>,
    {
        let name = self.plan.validate_name(stage);
        let (tx, rx) = bounded(self.plan.capacity);
        let stats = Arc::new(StageStats::new(name.clone(), 1));
        let shared = Arc::clone(&self.plan.shared);
        let st = Arc::clone(&stats);
        let input = self.rx;
        let body: Body = Box::new(move || {
            let out = Emitter::new(tx, Arc::clone(&st), Arc::clone(&shared));
            run_operator(input, out, op, &st, &shared);
        });
        self.plan.add_stage(name, 1, vec![body], stats);
        PipelineBuilder { plan: self.plan, rx }
    }

    pub fn map<O, F>(self, stage: &str, f: F) -> PipelineBuilder<O>
    where
        O: Send + 'static,
        F: Fn(T) -> O + Send + Sync + 'static,
    {
        self.operator(stage, MapOp(Arc::new(f)))
    }

    pub fn filter<P>(self, stage: &str, predicate: P) -> PipelineBuilder<T>
    where
        P: Fn(&T) -> bool + Send + 'static,
    {
        self.operator(
            stage,
            FnMutOp(move |item: T, out: &mut Emitter<T>| {
                if predicate(&item) {
                    out.emit(item);
                }
            }),
        )
    }

    pub fn filter_map<O, F>(self, stage: &str, f: F) -> PipelineBuilder<O>
    where
        O: Send + 'static,
        F: Fn(T) -> Option<O> + Send + 'static,
    {
        self.operator(
            stage,
            FnMutOp(move |item: T, out: &mut Emitter<O>| {
                if let Some(v) = f(item) {
                    out.emit(v);
                }
            }),
        )
    }

    pub fn inspect<F>(self, stage: &str, f: F) -> PipelineBuilder<T>
    where
        F: Fn(&T) + Send + 'static,
    {
        self.operator(
            stage,
            FnMutOp(move |item: T, out: &mut Emitter<T>| {
                f(&item);
                out.emit(item);
            }),
        )
    }

    /// Stateful stage: `on_item` sees mutable state per item, `on_finish` flushes at end of input.
    pub fn stateful<O, S, F, G>(self, stage: &str, state: S, on_item: F, on_finish: G) -> PipelineBuilder<O>
    where
        O: Send + 'static,
        S: Send + 'static,
        F: FnMut(&mut S, T, &mut Emitter<O>) + Send + 'static,
        G: FnOnce(S, &mut Emitter<O>) + Send + 'static,
    {
        self.operator(stage, Stateful::new(state, on_item, on_finish))
    }

    pub fn batch(self, stage: &str, size: usize) -> PipelineBuilder<Vec<T>> {
        self.operator(stage, Batch::new(size))
    }

    pub fn downsample(self, stage: &str, factor: u64) -> PipelineBuilder<T> {
        self.operator(stage, Downsample::new(factor))
    }

    /// Replicated stateless stage; output order is not preserved.
    pub fn par_map<O, F>(mut self, stage: &str, replicas: usize, f: F) -> PipelineBuilder<O>
    where
        O: Send + 'static,
        F: Fn(T) -> O + Send + Sync + 'static,
    {
        let replicas = self.checked_replicas(replicas);
        let name = self.plan.validate_name(stage);
        let (tx, rx) = bounded(self.plan.capacity);
        let stats = Arc::new(StageStats::new(name.clone(), replicas));
        let f = Arc::new(f);
        let bodies = (0..replicas)
            .map(|_| {
                let input = self.rx.clone();
                let tx = tx.clone();
                let st = Arc::clone(&stats);
                let shared = Arc::clone(&self.plan.shared);
                let op = MapOp(Arc::clone(&f));
                Box::new(move || {
                    let out = Emitter::new(tx, Arc::clone(&st), Arc::clone(&shared));
                    run_operator(input, out, op, &st, &shared);
                }) as Body
            })
            .collect();
        drop(tx);
        self.plan.add_stage(name, replicas, bodies, stats);
        PipelineBuilder { plan: self.plan, rx }
    }

    /// Replicated stateless stage that preserves input order.
    ///
    /// A dispatcher tags items with sequence numbers, `replicas` workers process them and a
    /// merger re-orders results. In-flight items are bounded by the stage capacity, so a slow
    /// item cannot cause unbounded buffering.
    pub fn par_map_ordered<O, F>(mut self, stage: &str, replicas: usize, f: F) -> PipelineBuilder<O>
    where
        O: Send + 'static,
        F: Fn(T) -> O + Send + Sync + 'static,
    {
        let replicas = self.checked_replicas(replicas);
        let name = self.plan.validate_name(stage);
        let capacity = self.plan.capacity;
        let window = capacity.max(replicas * 2);
        let stats = Arc::new(StageStats::new(name.clone(), replicas));
        let shared = Arc::clone(&self.plan.shared);
        let f = Arc::new(f);

        let (work_tx, work_rx) = bounded::<(u64, T)>(capacity);
        let (done_tx, done_rx) = bounded::<(u64, O)>(capacity);
        let (permit_tx, permit_rx) = bounded::<()>(window);
        for _ in 0..window {
            let _ = permit_tx.try_send(());
        }
        let (out_tx, out_rx) = bounded::<O>(capacity);

        let mut bodies: Vec<Body> = Vec::with_capacity(replicas + 2);

        {
            let input = self.rx;
            let st = Arc::clone(&stats);
            let shared = Arc::clone(&shared);
            bodies.push(Box::new(move || {
                let mut seq = 0u64;
                while let Some(item) = recv_or_stop(&input, &shared) {
                    st.items_in.fetch_add(1, Ordering::Relaxed);
                    if recv_or_stop(&permit_rx, &shared).is_none() {
                        break;
                    }
                    if !send_or_stop(&work_tx, (seq, item), &shared) {
                        break;
                    }
                    seq += 1;
                }
            }));
        }

        for _ in 0..replicas {
            let work_rx = work_rx.clone();
            let done_tx = done_tx.clone();
            let st = Arc::clone(&stats);
            let shared = Arc::clone(&shared);
            let f = Arc::clone(&f);
            bodies.push(Box::new(move || {
                while let Some((seq, item)) = recv_or_stop(&work_rx, &shared) {
                    let started = Instant::now();
                    let result = f(item);
                    record_busy(&st, started, 0);
                    if !send_or_stop(&done_tx, (seq, result), &shared) {
                        break;
                    }
                }
            }));
        }
        drop(work_rx);
        drop(done_tx);

        {
            let st = Arc::clone(&stats);
            let shared = Arc::clone(&shared);
            bodies.push(Box::new(move || {
                let mut out = Emitter::new(out_tx, Arc::clone(&st), Arc::clone(&shared));
                let mut pending: BTreeMap<u64, O> = BTreeMap::new();
                let mut next = 0u64;
                'outer: while let Some((seq, value)) = recv_or_stop(&done_rx, &shared) {
                    pending.insert(seq, value);
                    while let Some(value) = pending.remove(&next) {
                        if !out.emit(value) {
                            break 'outer;
                        }
                        next += 1;
                        let _ = permit_tx.try_send(());
                    }
                }
            }));
        }

        self.plan.add_stage(name, replicas, bodies, stats);
        PipelineBuilder { plan: self.plan, rx: out_rx }
    }

    fn checked_replicas(&mut self, replicas: usize) -> usize {
        if (replicas == 0 || replicas > MAX_REPLICAS) && self.plan.error.is_none() {
            self.plan.error = Some(format!("replicas must be within 1..={MAX_REPLICAS}"));
        }
        replicas.clamp(1, MAX_REPLICAS)
    }

    /// Terminal stage consuming every item.
    pub fn sink<F>(mut self, stage: &str, mut f: F) -> ReadyPipeline
    where
        F: FnMut(T) + Send + 'static,
    {
        let name = self.plan.validate_name(stage);
        let stats = Arc::new(StageStats::new(name.clone(), 1));
        let shared = Arc::clone(&self.plan.shared);
        let st = Arc::clone(&stats);
        let input = self.rx;
        let body: Body = Box::new(move || {
            while let Some(item) = recv_or_stop(&input, &shared) {
                st.items_in.fetch_add(1, Ordering::Relaxed);
                let started = Instant::now();
                f(item);
                record_busy(&st, started, 0);
            }
        });
        self.plan.add_stage(name, 1, vec![body], stats);
        ReadyPipeline { plan: self.plan }
    }

    /// Finishes the pipeline and returns the receiver of the last stage's output.
    pub fn output(self) -> (ReadyPipeline, Receiver<T>) {
        (ReadyPipeline { plan: self.plan }, self.rx)
    }
}

/// A fully defined pipeline that has not started.
pub struct ReadyPipeline {
    plan: Plan,
}

impl fmt::Debug for ReadyPipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReadyPipeline")
            .field("name", &self.plan.name)
            .field("stages", &self.plan.stages.iter().map(|s| s.name.as_str()).collect::<Vec<_>>())
            .finish()
    }
}

impl ReadyPipeline {
    /// Starts every stage thread.
    pub fn run(self) -> Result<PipelineHandle, PipelineError> {
        let Plan { name, stages, shared, error, .. } = self.plan;
        if let Some(msg) = error {
            return Err(PipelineError::InvalidConfig(msg));
        }

        let stats: Vec<Arc<StageStats>> = stages.iter().map(|s| Arc::clone(&s.stats)).collect();
        let mut threads: Vec<JoinHandle<()>> = Vec::new();
        let started = Instant::now();

        for stage in stages {
            let StageSpec { name: stage_name, bodies, pins, stats: st } = stage;
            for (i, body) in bodies.into_iter().enumerate() {
                let cpu = (!pins.is_empty()).then(|| pins[i % pins.len()]);
                let shared_t = Arc::clone(&shared);
                let st_t = Arc::clone(&st);
                let label = stage_name.clone();
                let spawned = thread::Builder::new().name(format!("{name}-{stage_name}-{i}")).spawn(move || {
                    if let Some(cpu) = cpu
                        && simulta_core::topology::pin_current_thread(cpu)
                    {
                        st_t.pinned.fetch_add(1, Ordering::Relaxed);
                    }
                    if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
                        shared_t.fail(PipelineError::StagePanicked {
                            stage: label,
                            message: simulta_core::panic_message(payload.as_ref()),
                        });
                    }
                });
                match spawned {
                    Ok(handle) => threads.push(handle),
                    Err(source) => {
                        shared.stop();
                        for handle in threads {
                            let _ = handle.join();
                        }
                        return Err(PipelineError::Spawn { stage: stage_name, source });
                    }
                }
            }
        }

        Ok(PipelineHandle { threads, shared, stats, started })
    }
}

/// Handle to a running pipeline.
pub struct PipelineHandle {
    threads: Vec<JoinHandle<()>>,
    shared: Arc<Shared>,
    stats: Vec<Arc<StageStats>>,
    started: Instant,
}

impl fmt::Debug for PipelineHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PipelineHandle")
            .field("threads", &self.threads.len())
            .field("stopped", &self.shared.stopped())
            .finish()
    }
}

impl PipelineHandle {
    /// Requests every stage to stop at the next item boundary.
    pub fn stop(&self) {
        self.shared.stop();
    }

    pub fn is_finished(&self) -> bool {
        self.threads.iter().all(JoinHandle::is_finished)
    }

    /// Live metrics.
    pub fn report(&self) -> PipelineReport {
        PipelineReport::collect(&self.stats, self.started.elapsed())
    }

    /// Waits for all stages and returns final metrics, or the first stage failure.
    pub fn join(self) -> Result<PipelineReport, PipelineError> {
        for handle in self.threads {
            let _ = handle.join();
        }
        let report = PipelineReport::collect(&self.stats, self.started.elapsed());
        match self.shared.take_error() {
            Some(err) => Err(err),
            None => match self.shared.cancelled() {
                Some(reason) => Err(PipelineError::Cancelled { reason, report }),
                None => Ok(report),
            },
        }
    }
}
