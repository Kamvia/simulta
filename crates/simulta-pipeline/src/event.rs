// File: simulta/crates/simulta-pipeline/src/event.rs
//! Event time, watermarks, keyed state, timers and aligned checkpoints for streaming stages.
//!
//! [`PipelineBuilder::event_time`] turns items into [`Element`]s: events stamped with their
//! event time, watermarks (no event older than the watermark is expected anymore, so windows up
//! to it can close) and, with a checkpoint store, checkpoint barriers. Keyed stages
//! ([`PipelineBuilder::keyed_process`], [`PipelineBuilder::tumbling_window`]) keep state and
//! event-time timers per key and snapshot them when a barrier passes. A barrier that reaches
//! [`PipelineBuilder::complete_checkpoints`] has been snapshotted by every stage before it, so
//! the checkpoint is committed together with the source offset it started from; after a
//! restart, keyed state is restored from the latest committed checkpoint and a
//! [`Pipeline::resumable_source`](crate::Pipeline::resumable_source) resumes at its offset.
//!
//! Event-time pipelines are linear (no replicated stages between `event_time` and
//! `complete_checkpoints`), so barriers need no alignment.

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::hash::Hash;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::builder::PipelineBuilder;
use crate::emitter::Emitter;
use crate::operator::Operator;

/// Stream element of an event-time pipeline.
#[derive(Debug, Clone, PartialEq)]
pub enum Element<T> {
    Event {
        ts: i64,
        value: T,
    },
    /// No later event has a timestamp below this (milliseconds).
    Watermark(i64),
    Barrier(Barrier),
}

/// Checkpoint marker: everything before it in the stream belongs to checkpoint `id`, which
/// starts at `offset` items into the source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Barrier {
    pub id: u64,
    pub offset: u64,
}

/// A committed checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommittedCheckpoint {
    pub id: u64,
    /// Source items consumed when the checkpoint was taken.
    pub offset: u64,
}

/// Durable storage for stage snapshots.
pub trait CheckpointStore: Send + Sync + fmt::Debug + 'static {
    /// Stores the snapshot of `stage` for checkpoint `id`.
    ///
    /// # Errors
    /// A message describing the storage failure; the pipeline then stops with
    /// [`crate::PipelineError::Checkpoint`].
    fn save(&self, id: u64, stage: &str, state: &[u8]) -> Result<(), String>;

    /// Marks checkpoint `id` complete: every stage saved it.
    ///
    /// # Errors
    /// As for [`save`](Self::save).
    fn commit(&self, checkpoint: CommittedCheckpoint) -> Result<(), String>;

    /// The latest committed checkpoint.
    fn latest(&self) -> Option<CommittedCheckpoint>;

    /// Snapshot of `stage` in checkpoint `id`.
    fn load(&self, id: u64, stage: &str) -> Option<Vec<u8>>;
}

/// In-memory store, for tests and for pipelines restarted inside one process.
type Snapshots = HashMap<(u64, String), Vec<u8>>;

#[derive(Debug, Default)]
pub struct MemoryCheckpointStore {
    inner: Mutex<(Snapshots, Option<CommittedCheckpoint>)>,
}

impl MemoryCheckpointStore {
    pub fn new() -> Self {
        Self::default()
    }
}

impl CheckpointStore for MemoryCheckpointStore {
    fn save(&self, id: u64, stage: &str, state: &[u8]) -> Result<(), String> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner).0.insert((id, stage.to_owned()), state.to_vec());
        Ok(())
    }

    fn commit(&self, checkpoint: CommittedCheckpoint) -> Result<(), String> {
        let mut inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        // Older snapshots are no longer needed.
        inner.0.retain(|(id, _), _| *id >= checkpoint.id);
        inner.1 = Some(checkpoint);
        Ok(())
    }

    fn latest(&self) -> Option<CommittedCheckpoint> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner).1
    }

    fn load(&self, id: u64, stage: &str) -> Option<Vec<u8>> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner).0.get(&(id, stage.to_owned())).cloned()
    }
}

/// Directory store: one file per stage snapshot, plus a `COMMITTED` file written atomically
/// (write to a temporary file, then rename). Stage names are restricted to `[A-Za-z0-9._-]`
/// by the pipeline builder, so they are safe as file names.
#[derive(Debug)]
pub struct DirCheckpointStore {
    pub(crate) dir: PathBuf,
}

impl DirCheckpointStore {
    /// # Errors
    /// If the directory cannot be created.
    pub fn new(dir: impl Into<PathBuf>) -> std::io::Result<Self> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)?;
        Ok(DirCheckpointStore { dir })
    }

    pub(crate) fn snapshot_path(&self, id: u64, stage: &str) -> Option<PathBuf> {
        let safe = !stage.is_empty()
            && !stage.starts_with('.')
            && stage.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
        safe.then(|| self.dir.join(format!("{id:020}-{stage}.state")))
    }

    fn write_atomic(&self, name: &str, bytes: &[u8]) -> std::io::Result<()> {
        use std::io::Write;
        let tmp = self.dir.join(format!(".{name}.tmp"));
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        std::fs::rename(&tmp, self.dir.join(name))
    }
}

impl CheckpointStore for DirCheckpointStore {
    fn save(&self, id: u64, stage: &str, state: &[u8]) -> Result<(), String> {
        let path = self.snapshot_path(id, stage).ok_or_else(|| format!("invalid stage name {stage:?}"))?;
        let name = path.file_name().and_then(|n| n.to_str()).ok_or("invalid file name")?.to_owned();
        self.write_atomic(&name, state).map_err(|e| format!("saving {name}: {e}"))
    }

    fn commit(&self, checkpoint: CommittedCheckpoint) -> Result<(), String> {
        let mut record = Vec::with_capacity(16);
        record.extend_from_slice(&checkpoint.id.to_le_bytes());
        record.extend_from_slice(&checkpoint.offset.to_le_bytes());
        self.write_atomic("COMMITTED", &record).map_err(|e| format!("committing checkpoint: {e}"))?;
        // Remove snapshots of older checkpoints; failures only leave garbage behind.
        if let Ok(entries) = std::fs::read_dir(&self.dir) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(name) = name.to_str() else { continue };
                let older = name
                    .get(..20)
                    .and_then(|id| id.parse::<u64>().ok())
                    .is_some_and(|id| id < checkpoint.id && name.ends_with(".state"));
                if older {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
        Ok(())
    }

    fn latest(&self) -> Option<CommittedCheckpoint> {
        let bytes = std::fs::read(self.dir.join("COMMITTED")).ok()?;
        if bytes.len() != 16 {
            return None;
        }
        let id = u64::from_le_bytes(bytes[..8].try_into().ok()?);
        let offset = u64::from_le_bytes(bytes[8..].try_into().ok()?);
        Some(CommittedCheckpoint { id, offset })
    }

    fn load(&self, id: u64, stage: &str) -> Option<Vec<u8>> {
        std::fs::read(self.snapshot_path(id, stage)?).ok()
    }
}

/// Encodes and decodes one key's state for checkpoints.
pub trait StateCodec<K, S>: Send + Sync + 'static {
    fn encode(&self, key: &K, state: &S) -> Vec<u8>;
    /// `None` for bytes this codec did not produce.
    fn decode(&self, bytes: &[u8]) -> Option<(K, S)>;
}

impl<K, S, E, D> StateCodec<K, S> for (E, D)
where
    E: Fn(&K, &S) -> Vec<u8> + Send + Sync + 'static,
    D: Fn(&[u8]) -> Option<(K, S)> + Send + Sync + 'static,
{
    fn encode(&self, key: &K, state: &S) -> Vec<u8> {
        (self.0)(key, state)
    }
    fn decode(&self, bytes: &[u8]) -> Option<(K, S)> {
        (self.1)(bytes)
    }
}

/// Output and timer registration for one keyed callback.
#[derive(Debug)]
pub struct KeyedContext<O> {
    out: Vec<(i64, O)>,
    timers: Vec<i64>,
    clear: bool,
    watermark: i64,
}

impl<O> KeyedContext<O> {
    /// Emits `value` with event time `ts`.
    pub fn emit(&mut self, ts: i64, value: O) {
        self.out.push((ts, value));
    }

    /// Calls `on_timer` for this key once the watermark reaches `ts`.
    pub fn set_timer(&mut self, ts: i64) {
        self.timers.push(ts);
    }

    /// Drops this key's state (and pending timers) after the callback.
    pub fn clear_state(&mut self) {
        self.clear = true;
    }

    /// The current watermark.
    pub fn watermark(&self) -> i64 {
        self.watermark
    }
}

type OnEvent<K, S, T, O> = Box<dyn FnMut(&K, &mut S, i64, T, &mut KeyedContext<O>) + Send>;
type OnTimer<K, S, O> = Box<dyn FnMut(&K, &mut S, i64, &mut KeyedContext<O>) + Send>;

/// Definition of a keyed stage: key extraction, initial state, callbacks and checkpointing.
pub struct KeyedProcess<K, S, T, O> {
    key: Box<dyn Fn(&T) -> K + Send>,
    init: Box<dyn Fn(&K) -> S + Send>,
    on_event: OnEvent<K, S, T, O>,
    on_timer: Option<OnTimer<K, S, O>>,
    pub(crate) codec: Option<Arc<dyn StateCodec<K, S>>>,
}

impl<K, S, T, O> fmt::Debug for KeyedProcess<K, S, T, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeyedProcess").field("checkpointed", &self.codec.is_some()).finish_non_exhaustive()
    }
}

impl<K, S, T, O> KeyedProcess<K, S, T, O> {
    pub fn new<FK, FI, FE>(key: FK, init: FI, on_event: FE) -> Self
    where
        FK: Fn(&T) -> K + Send + 'static,
        FI: Fn(&K) -> S + Send + 'static,
        FE: FnMut(&K, &mut S, i64, T, &mut KeyedContext<O>) + Send + 'static,
    {
        KeyedProcess {
            key: Box::new(key),
            init: Box::new(init),
            on_event: Box::new(on_event),
            on_timer: None,
            codec: None,
        }
    }

    /// Called for each timer set with [`KeyedContext::set_timer`] once the watermark passes it.
    #[must_use]
    pub fn on_timer<FT>(mut self, on_timer: FT) -> Self
    where
        FT: FnMut(&K, &mut S, i64, &mut KeyedContext<O>) + Send + 'static,
    {
        self.on_timer = Some(Box::new(on_timer));
        self
    }

    /// Snapshots state at checkpoint barriers and restores it on restart.
    #[must_use]
    pub fn checkpointed(mut self, codec: impl StateCodec<K, S>) -> Self {
        self.codec = Some(Arc::new(codec));
        self
    }
}

/// Counters of an event-time stage, shared with the caller.
#[derive(Debug, Default)]
pub struct EventStats {
    late_events: AtomicU64,
    checkpoints: AtomicU64,
}

impl EventStats {
    /// Events that arrived behind the watermark and were dropped.
    pub fn late_events(&self) -> u64 {
        self.late_events.load(Ordering::Relaxed)
    }

    /// Barriers snapshotted (keyed stages) or committed (`complete_checkpoints`).
    pub fn checkpoints(&self) -> u64 {
        self.checkpoints.load(Ordering::Relaxed)
    }
}

pub(crate) struct EventTimeOp<F> {
    pub(crate) ts: F,
    pub(crate) lateness: i64,
    pub(crate) max_ts: i64,
    pub(crate) watermark: i64,
    pub(crate) since_watermark: u32,
    pub(crate) checkpoint_every: u64,
    pub(crate) offset: u64,
    pub(crate) next_checkpoint: u64,
}

/// Watermarks are emitted at most once per this many events, plus at end of input.
const WATERMARK_EVERY: u32 = 64;

impl<T, F> Operator<T, Element<T>> for EventTimeOp<F>
where
    T: Send + 'static,
    F: Fn(&T) -> i64 + Send + 'static,
{
    fn process(&mut self, item: T, out: &mut Emitter<Element<T>>) {
        let ts = (self.ts)(&item);
        self.max_ts = self.max_ts.max(ts);
        if !out.emit(Element::Event { ts, value: item }) {
            return;
        }
        self.offset += 1;
        self.since_watermark += 1;
        let candidate = self.max_ts.saturating_sub(self.lateness);
        if self.since_watermark >= WATERMARK_EVERY && candidate > self.watermark {
            self.watermark = candidate;
            self.since_watermark = 0;
            out.emit(Element::Watermark(candidate));
        }
        if self.checkpoint_every > 0 && self.offset.is_multiple_of(self.checkpoint_every) {
            out.emit(Element::Barrier(Barrier { id: self.next_checkpoint, offset: self.offset }));
            self.next_checkpoint += 1;
        }
    }

    fn finish(&mut self, out: &mut Emitter<Element<T>>) {
        // End of input: every window can close.
        out.emit(Element::Watermark(i64::MAX));
    }
}

pub(crate) struct KeyedOp<K, S, T, O> {
    pub(crate) def: KeyedProcess<K, S, T, O>,
    pub(crate) state: HashMap<K, S>,
    pub(crate) timers: BTreeSet<(i64, K)>,
    pub(crate) watermark: i64,
    pub(crate) stage: String,
    pub(crate) store: Option<Arc<dyn CheckpointStore>>,
    pub(crate) stats: Arc<EventStats>,
}

fn put_u32(buf: &mut Vec<u8>, v: usize) {
    buf.extend_from_slice(&u32::try_from(v).unwrap_or(u32::MAX).to_le_bytes());
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.0.len() < n {
            return None;
        }
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Some(head)
    }
    fn u32(&mut self) -> Option<usize> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?) as usize)
    }
    fn i64(&mut self) -> Option<i64> {
        Some(i64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
}

impl<K, S, T, O> KeyedOp<K, S, T, O>
where
    K: Hash + Eq + Ord + Clone + Send + 'static,
    S: Send + 'static,
    T: Send + 'static,
    O: Send + 'static,
{
    /// Snapshot format: watermark, entry count, then per entry the codec bytes and the key's
    /// timers. Lengths are little-endian `u32`, timestamps `i64`.
    pub(crate) fn encode(&self, codec: &dyn StateCodec<K, S>) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&self.watermark.to_le_bytes());
        put_u32(&mut buf, self.state.len());
        for (key, state) in &self.state {
            let bytes = codec.encode(key, state);
            put_u32(&mut buf, bytes.len());
            buf.extend_from_slice(&bytes);
            let timers: Vec<i64> = self.timers.iter().filter(|(_, k)| k == key).map(|(t, _)| *t).collect();
            put_u32(&mut buf, timers.len());
            for t in timers {
                buf.extend_from_slice(&t.to_le_bytes());
            }
        }
        buf
    }

    /// Restores a snapshot; `None` if the bytes are malformed (nothing is restored then).
    pub(crate) fn restore(&mut self, bytes: &[u8]) -> Option<()> {
        let codec = self.def.codec.clone()?;
        let mut r = Reader(bytes);
        let watermark = r.i64()?;
        let entries = r.u32()?;
        // Every entry takes at least 8 bytes (length and timer count), so the untrusted count
        // cannot make the preallocation larger than the input.
        let mut state = HashMap::with_capacity(entries.min(r.0.len() / 8));
        let mut timers = BTreeSet::new();
        for _ in 0..entries {
            let len = r.u32()?;
            let (key, value) = codec.decode(r.take(len)?)?;
            let count = r.u32()?;
            for _ in 0..count {
                timers.insert((r.i64()?, key.clone()));
            }
            state.insert(key, value);
        }
        if !r.0.is_empty() {
            return None;
        }
        self.watermark = watermark;
        self.state = state;
        self.timers = timers;
        Some(())
    }

    fn apply(&mut self, key: &K, ctx: KeyedContext<O>, out: &mut Emitter<Element<O>>) {
        for t in ctx.timers {
            self.timers.insert((t, key.clone()));
        }
        if ctx.clear {
            self.state.remove(key);
            self.timers.retain(|(_, k)| k != key);
        }
        for (ts, value) in ctx.out {
            if !out.emit(Element::Event { ts, value }) {
                return;
            }
        }
    }

    fn context(&self) -> KeyedContext<O> {
        KeyedContext { out: Vec::new(), timers: Vec::new(), clear: false, watermark: self.watermark }
    }
}

impl<K, S, T, O> Operator<Element<T>, Element<O>> for KeyedOp<K, S, T, O>
where
    K: Hash + Eq + Ord + Clone + Send + 'static,
    S: Send + 'static,
    T: Send + 'static,
    O: Send + 'static,
{
    fn process(&mut self, item: Element<T>, out: &mut Emitter<Element<O>>) {
        match item {
            Element::Event { ts, value } => {
                if ts < self.watermark {
                    self.stats.late_events.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                let key = (self.def.key)(&value);
                let mut ctx = self.context();
                let state = self.state.entry(key.clone()).or_insert_with(|| (self.def.init)(&key));
                (self.def.on_event)(&key, state, ts, value, &mut ctx);
                self.apply(&key, ctx, out);
            }
            Element::Watermark(w) => {
                if w <= self.watermark {
                    return;
                }
                self.watermark = w;
                while let Some((t, key)) = self.timers.first().cloned() {
                    if t > w {
                        break;
                    }
                    self.timers.pop_first();
                    let mut ctx = self.context();
                    if let (Some(on_timer), Some(state)) = (self.def.on_timer.as_mut(), self.state.get_mut(&key)) {
                        on_timer(&key, state, t, &mut ctx);
                    }
                    self.apply(&key, ctx, out);
                }
                out.emit(Element::Watermark(w));
            }
            Element::Barrier(barrier) => {
                if let (Some(codec), Some(store)) = (self.def.codec.clone(), self.store.as_ref()) {
                    let bytes = self.encode(codec.as_ref());
                    if let Err(e) = store.save(barrier.id, &self.stage, &bytes) {
                        out.fail_checkpoint(format!("stage '{}': {e}", self.stage));
                        return;
                    }
                    self.stats.checkpoints.fetch_add(1, Ordering::Relaxed);
                }
                out.emit(Element::Barrier(barrier));
            }
        }
    }
}

pub(crate) struct CompleteOp {
    pub(crate) store: Option<Arc<dyn CheckpointStore>>,
    pub(crate) stats: Arc<EventStats>,
}

impl<T: Send + 'static> Operator<Element<T>, (i64, T)> for CompleteOp {
    fn process(&mut self, item: Element<T>, out: &mut Emitter<(i64, T)>) {
        match item {
            Element::Event { ts, value } => {
                out.emit((ts, value));
            }
            Element::Watermark(_) => {}
            Element::Barrier(barrier) => {
                if let Some(store) = &self.store {
                    if let Err(e) = store.commit(CommittedCheckpoint { id: barrier.id, offset: barrier.offset }) {
                        out.fail_checkpoint(e);
                        return;
                    }
                    self.stats.checkpoints.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }
}

/// One tumbling-window result.
#[derive(Debug, Clone, PartialEq)]
pub struct Window<K, A> {
    pub key: K,
    /// Inclusive start, milliseconds.
    pub start: i64,
    /// Exclusive end, milliseconds.
    pub end: i64,
    pub value: A,
}

impl<T: Send + 'static> PipelineBuilder<T> {
    /// Stamps items with event time `ts(item)` (milliseconds) and emits watermarks trailing
    /// the highest timestamp seen by `lateness_ms`; events older than the watermark are late
    /// and dropped by keyed stages. With a checkpoint store, a barrier follows every
    /// `checkpoint_every` items (0 disables checkpoints).
    pub fn event_time<F>(
        self,
        stage: &str,
        ts: F,
        lateness_ms: i64,
        checkpoint_every: u64,
    ) -> PipelineBuilder<Element<T>>
    where
        F: Fn(&T) -> i64 + Send + 'static,
    {
        let (offset, next_checkpoint) = self.resume_point();
        let checkpoint_every = if self.store().is_some() { checkpoint_every } else { 0 };
        self.operator(
            stage,
            EventTimeOp {
                ts,
                lateness: lateness_ms.max(0),
                max_ts: i64::MIN,
                watermark: i64::MIN,
                since_watermark: 0,
                checkpoint_every,
                offset,
                next_checkpoint,
            },
        )
    }
}

impl<T: Send + 'static> PipelineBuilder<Element<T>> {
    /// Keyed stage with per-key state and event-time timers, checkpointed if the definition
    /// has a codec and the pipeline a store (state is then restored on restart). Returns the
    /// stage's counters along with the builder.
    pub fn keyed_process<K, S, O>(
        self,
        stage: &str,
        def: KeyedProcess<K, S, T, O>,
    ) -> (PipelineBuilder<Element<O>>, Arc<EventStats>)
    where
        K: Hash + Eq + Ord + Clone + Send + 'static,
        S: Send + 'static,
        O: Send + 'static,
    {
        let stats = Arc::new(EventStats::default());
        let store = self.store();
        let mut op = KeyedOp {
            def,
            state: HashMap::new(),
            timers: BTreeSet::new(),
            watermark: i64::MIN,
            stage: stage.to_owned(),
            store: store.clone(),
            stats: Arc::clone(&stats),
        };
        let mut builder = self;
        if let Some(store) = &store
            && op.def.codec.is_some()
            && let Some(latest) = store.latest()
        {
            let restored = store.load(latest.id, stage).and_then(|bytes| op.restore(&bytes));
            if restored.is_none() {
                builder.config_error(format!("stage '{stage}': checkpoint {} is missing or corrupt", latest.id));
            }
        }
        (builder.operator(stage, op), stats)
    }

    /// Tumbling event-time windows of `size_ms` per key: `fold` accumulates events into
    /// `init()`, and each window is emitted (with event time `end - 1`) once the watermark
    /// passes its end.
    pub fn tumbling_window<K, A, FK, FI, FF>(
        self,
        stage: &str,
        size_ms: i64,
        key: FK,
        init: FI,
        fold: FF,
    ) -> (PipelineBuilder<Element<Window<K, A>>>, Arc<EventStats>)
    where
        K: Hash + Eq + Ord + Clone + Send + 'static,
        A: Send + 'static,
        FK: Fn(&T) -> K + Send + 'static,
        FI: Fn() -> A + Send + 'static,
        FF: Fn(&mut A, T) + Send + 'static,
    {
        let size = size_ms.max(1);
        let def = KeyedProcess::new(
            key,
            |_key: &K| std::collections::BTreeMap::<i64, A>::new(),
            move |_key, windows, ts, value, ctx| {
                let start = ts.div_euclid(size) * size;
                let acc = windows.entry(start).or_insert_with(|| {
                    ctx.set_timer(start.saturating_add(size - 1));
                    init()
                });
                fold(acc, value);
            },
        )
        .on_timer(move |key, windows, t, ctx| {
            let start = t - (size - 1);
            if let Some(value) = windows.remove(&start) {
                ctx.emit(t, Window { key: key.clone(), start, end: start + size, value });
            }
            if windows.is_empty() {
                ctx.clear_state();
            }
        });
        self.keyed_process(stage, def)
    }

    /// Ends the event-time section: strips watermarks, emits `(event_time, value)` and
    /// commits each checkpoint whose barrier gets here.
    pub fn complete_checkpoints(self, stage: &str) -> (PipelineBuilder<(i64, T)>, Arc<EventStats>) {
        let stats = Arc::new(EventStats::default());
        let store = self.store();
        (self.operator(stage, CompleteOp { store, stats: Arc::clone(&stats) }), stats)
    }
}
