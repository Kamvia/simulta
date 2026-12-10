// File: simulta/crates/simulta-pipeline/src/stats.rs
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use crate::error::PipelineError;

type StageSeries = (&'static str, &'static str, &'static str, fn(&StageSnapshot) -> u64);

pub(crate) const POLL: Duration = Duration::from_millis(25);

/// State shared by every stage of one pipeline.
#[derive(Default)]
pub(crate) struct Shared {
    stop: AtomicBool,
    error: Mutex<Option<PipelineError>>,
    cancel: Option<simulta_core::CancelToken>,
}

impl Shared {
    pub(crate) fn with_cancel(cancel: Option<simulta_core::CancelToken>) -> Self {
        Shared { cancel, ..Shared::default() }
    }

    #[inline]
    pub(crate) fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire) || self.cancel.as_ref().is_some_and(simulta_core::CancelToken::is_cancelled)
    }

    /// Why the request token stopped the pipeline, if it did.
    pub(crate) fn cancelled(&self) -> Option<simulta_core::CancelReason> {
        self.cancel.as_ref().and_then(simulta_core::CancelToken::reason)
    }

    pub(crate) fn stop(&self) {
        self.stop.store(true, Ordering::Release);
    }

    pub(crate) fn fail(&self, error: PipelineError) {
        let mut slot = self.error.lock().unwrap_or_else(PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(error);
        }
        drop(slot);
        self.stop();
    }

    pub(crate) fn take_error(&self) -> Option<PipelineError> {
        self.error.lock().unwrap_or_else(PoisonError::into_inner).take()
    }
}

pub(crate) struct StageStats {
    pub(crate) name: String,
    pub(crate) replicas: usize,
    pub(crate) items_in: AtomicU64,
    pub(crate) items_out: AtomicU64,
    pub(crate) busy_ns: AtomicU64,
    pub(crate) blocked_ns: AtomicU64,
    pub(crate) pinned: AtomicUsize,
}

impl StageStats {
    pub(crate) fn new(name: String, replicas: usize) -> Self {
        StageStats {
            name,
            replicas,
            items_in: AtomicU64::new(0),
            items_out: AtomicU64::new(0),
            busy_ns: AtomicU64::new(0),
            blocked_ns: AtomicU64::new(0),
            pinned: AtomicUsize::new(0),
        }
    }
}

/// Counters of a single stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageSnapshot {
    pub name: String,
    pub replicas: usize,
    pub items_in: u64,
    pub items_out: u64,
    /// Time spent inside operator code, excluding time blocked on a full output channel.
    pub busy_ns: u64,
    /// Time spent waiting on a full output channel (downstream backpressure).
    pub blocked_ns: u64,
    /// Items emitted by the previous stage and not yet received by this one.
    pub queue_depth: u64,
    pub pinned_threads: usize,
}

/// Snapshot of all stages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineReport {
    pub stages: Vec<StageSnapshot>,
    pub elapsed: Duration,
}

impl PipelineReport {
    pub(crate) fn collect(stats: &[std::sync::Arc<StageStats>], elapsed: Duration) -> Self {
        let mut previous_out: Option<u64> = None;
        let stages = stats
            .iter()
            .map(|s| {
                let items_in = s.items_in.load(Ordering::Relaxed);
                let items_out = s.items_out.load(Ordering::Relaxed);
                let snap = StageSnapshot {
                    name: s.name.clone(),
                    replicas: s.replicas,
                    items_in,
                    items_out,
                    busy_ns: s.busy_ns.load(Ordering::Relaxed),
                    blocked_ns: s.blocked_ns.load(Ordering::Relaxed),
                    queue_depth: previous_out.map_or(0, |p| p.saturating_sub(items_in)),
                    pinned_threads: s.pinned.load(Ordering::Relaxed),
                };
                previous_out = Some(items_out);
                snap
            })
            .collect();
        PipelineReport { stages, elapsed }
    }

    /// Stage with the highest busy time per replica.
    pub fn bottleneck(&self) -> Option<&StageSnapshot> {
        self.stages.iter().max_by_key(|s| s.busy_ns / s.replicas.max(1) as u64)
    }

    /// Prometheus text exposition. `prefix` is sanitized; label values are escaped.
    pub fn to_prometheus(&self, prefix: &str) -> String {
        let p: String = {
            let mut s: String = prefix
                .chars()
                .take(64)
                .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == ':' { c } else { '_' })
                .collect();
            if s.is_empty() || s.as_bytes()[0].is_ascii_digit() {
                s.insert_str(0, "pipeline_");
            }
            s
        };
        let mut out = String::new();
        let series: [StageSeries; 5] = [
            ("items_in_total", "counter", "Items received", |s| s.items_in),
            ("items_out_total", "counter", "Items emitted", |s| s.items_out),
            ("busy_nanoseconds_total", "counter", "Operator time", |s| s.busy_ns),
            ("blocked_nanoseconds_total", "counter", "Backpressure wait time", |s| s.blocked_ns),
            ("queue_depth", "gauge", "Items waiting in the input channel", |s| s.queue_depth),
        ];
        for (name, kind, help, get) in series {
            let _ = writeln!(out, "# HELP {p}_stage_{name} {help}");
            let _ = writeln!(out, "# TYPE {p}_stage_{name} {kind}");
            for s in &self.stages {
                let _ = writeln!(out, "{p}_stage_{name}{{stage=\"{}\"}} {}", escape_label(&s.name), get(s));
            }
        }
        out
    }
}

fn escape_label(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}
