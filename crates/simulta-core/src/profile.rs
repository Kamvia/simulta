// File: simulta/crates/simulta-core/src/profile.rs
//! Per-operator profiles: busy time, CPU time, rows and batches per named operator.
//!
//! Every arena owns a [`Profile`]; kernels and query operators record into the profile of the
//! arena they run in ([`current_profile`]), so one arena per query yields an
//! `EXPLAIN ANALYZE`-style breakdown, and one arena per tenant explains its compute bill.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Distinct operator names a profile keeps; further names are folded into `other`, so a
/// caller cannot grow a profile without bound.
pub const MAX_OPERATORS: usize = 256;
const MAX_NAME_LEN: usize = 64;
const OTHER: &str = "other";

/// Counters of one operator.
#[derive(Debug, Default)]
pub struct OperatorStats {
    calls: AtomicU64,
    busy_ns: AtomicU64,
    cpu_ns: AtomicU64,
    rows: AtomicU64,
    batches: AtomicU64,
}

impl OperatorStats {
    /// Adds one unit of work: `busy` wall time, `cpu` CPU time, and its output size.
    pub fn record(&self, busy: Duration, cpu: Duration, rows: u64, batches: u64) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.busy_ns.fetch_add(u64::try_from(busy.as_nanos()).unwrap_or(u64::MAX), Ordering::Relaxed);
        self.cpu_ns.fetch_add(u64::try_from(cpu.as_nanos()).unwrap_or(u64::MAX), Ordering::Relaxed);
        self.rows.fetch_add(rows, Ordering::Relaxed);
        self.batches.fetch_add(batches, Ordering::Relaxed);
    }
}

/// Snapshot of one operator's counters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OperatorSnapshot {
    pub name: String,
    pub calls: u64,
    pub busy_time: Duration,
    /// Zero unless the arena measures CPU time.
    pub cpu_time: Duration,
    pub rows: u64,
    pub batches: u64,
}

/// Named operator counters of one arena.
pub struct Profile {
    operators: Mutex<HashMap<Arc<str>, Arc<OperatorStats>>>,
    cpu_clock: bool,
}

impl fmt::Debug for Profile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Profile").field("operators", &self.snapshot()).finish()
    }
}

/// Times one unit of work of an operator; created by [`Profile::start`].
#[derive(Debug)]
pub struct OperatorTimer {
    stats: Arc<OperatorStats>,
    started: Instant,
    cpu_started: Option<u64>,
}

impl OperatorTimer {
    /// Records the elapsed time and the output size.
    pub fn finish(self, rows: u64, batches: u64) {
        let busy = self.started.elapsed();
        let cpu = self
            .cpu_started
            .map_or(Duration::ZERO, |start| Duration::from_nanos(crate::arena::thread_cpu_ns().saturating_sub(start)));
        self.stats.record(busy, cpu, rows, batches);
    }
}

impl Profile {
    pub(crate) fn new(cpu_clock: bool) -> Self {
        Profile { operators: Mutex::new(HashMap::new()), cpu_clock }
    }

    /// Counters of operator `name` (printable ASCII, at most 64 bytes; other names and names
    /// past [`MAX_OPERATORS`] are counted under `other`).
    pub fn operator(&self, name: &str) -> Arc<OperatorStats> {
        let valid = !name.is_empty() && name.len() <= MAX_NAME_LEN && name.bytes().all(|b| b.is_ascii_graphic());
        let mut operators = self.operators.lock().unwrap_or_else(PoisonError::into_inner);
        if valid && let Some(stats) = operators.get(name) {
            return Arc::clone(stats);
        }
        let key: &str = if valid && operators.len() < MAX_OPERATORS { name } else { OTHER };
        Arc::clone(operators.entry(Arc::from(key)).or_default())
    }

    /// Starts timing one unit of work of `name`; CPU time is measured if the arena does.
    pub fn start(&self, name: &str) -> OperatorTimer {
        OperatorTimer {
            stats: self.operator(name),
            started: Instant::now(),
            cpu_started: self.cpu_clock.then(crate::arena::thread_cpu_ns),
        }
    }

    /// All operators, sorted by busy time, highest first.
    pub fn snapshot(&self) -> Vec<OperatorSnapshot> {
        let operators = self.operators.lock().unwrap_or_else(PoisonError::into_inner);
        let mut out: Vec<OperatorSnapshot> = operators
            .iter()
            .map(|(name, s)| OperatorSnapshot {
                name: name.to_string(),
                calls: s.calls.load(Ordering::Relaxed),
                busy_time: Duration::from_nanos(s.busy_ns.load(Ordering::Relaxed)),
                cpu_time: Duration::from_nanos(s.cpu_ns.load(Ordering::Relaxed)),
                rows: s.rows.load(Ordering::Relaxed),
                batches: s.batches.load(Ordering::Relaxed),
            })
            .collect();
        out.sort_by(|a, b| b.busy_time.cmp(&a.busy_time).then_with(|| a.name.cmp(&b.name)));
        out
    }
}

/// Profile of the arena the current worker runs in, if any.
pub fn current_profile() -> Option<Arc<Profile>> {
    let current = crate::registry::WorkerThread::current();
    // SAFETY: a non-null pointer refers to the live WorkerThread of this OS thread.
    let worker = unsafe { current.as_ref() }?;
    // SAFETY: the worker is inside the region of this tag, so its arena is alive.
    let arena = unsafe { crate::arena::from_tag(worker.isolation()) }?;
    Some(Arc::clone(arena.profile()))
}
