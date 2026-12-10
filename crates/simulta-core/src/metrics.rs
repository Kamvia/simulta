// File: simulta/crates/simulta-core/src/metrics.rs
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

const BUCKETS: usize = 40;

type CounterSeries = (&'static str, &'static str, fn(&WorkerMetrics) -> u64);

#[derive(Default)]
pub(crate) struct WorkerCounters {
    pub(crate) jobs: AtomicU64,
    pub(crate) local_pops: AtomicU64,
    pub(crate) steals_local: AtomicU64,
    pub(crate) steals_remote: AtomicU64,
    pub(crate) injected: [AtomicU64; 3],
    pub(crate) parks: AtomicU64,
    pub(crate) reinjected: AtomicU64,
    pub(crate) batches: AtomicU64,
    pub(crate) blocking: AtomicU64,
    pub(crate) busy_ns: AtomicU64,
    pub(crate) pinned: AtomicBool,
}

/// Lock-free log2-bucketed latency histogram (nanoseconds).
pub(crate) struct LatencyHistogram {
    buckets: [AtomicU64; BUCKETS],
    count: AtomicU64,
    sum_ns: AtomicU64,
    max_ns: AtomicU64,
}

impl Default for LatencyHistogram {
    fn default() -> Self {
        LatencyHistogram {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            count: AtomicU64::new(0),
            sum_ns: AtomicU64::new(0),
            max_ns: AtomicU64::new(0),
        }
    }
}

impl LatencyHistogram {
    #[inline]
    pub(crate) fn record(&self, ns: u64) {
        let bucket = ((u64::BITS - ns.leading_zeros()) as usize).min(BUCKETS - 1);
        self.buckets[bucket].fetch_add(1, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_ns.fetch_add(ns, Ordering::Relaxed);
        self.max_ns.fetch_max(ns, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(&self) -> LatencySnapshot {
        let counts: Vec<u64> = self.buckets.iter().map(|b| b.load(Ordering::Relaxed)).collect();
        LatencySnapshot {
            bucket_upper_ns: (0..BUCKETS).map(bucket_upper).collect(),
            bucket_counts: counts,
            count: self.count.load(Ordering::Relaxed),
            sum_ns: self.sum_ns.load(Ordering::Relaxed),
            max_ns: self.max_ns.load(Ordering::Relaxed),
        }
    }
}

fn bucket_upper(bucket: usize) -> u64 {
    if bucket >= 63 { u64::MAX } else { (1u64 << bucket).saturating_sub(1) }
}

/// Point-in-time copy of a latency histogram.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatencySnapshot {
    /// Inclusive upper bound of each bucket in nanoseconds.
    pub bucket_upper_ns: Vec<u64>,
    pub bucket_counts: Vec<u64>,
    pub count: u64,
    pub sum_ns: u64,
    pub max_ns: u64,
}

impl LatencySnapshot {
    /// Upper bound estimate of the `q` quantile (0.0..=1.0) in nanoseconds.
    pub fn quantile_ns(&self, q: f64) -> u64 {
        if self.count == 0 {
            return 0;
        }
        let q = q.clamp(0.0, 1.0);
        let target = ((self.count as f64) * q).ceil().max(1.0) as u64;
        let mut seen = 0u64;
        for (upper, count) in self.bucket_upper_ns.iter().zip(&self.bucket_counts) {
            seen += count;
            if seen >= target {
                return (*upper).min(self.max_ns);
            }
        }
        self.max_ns
    }

    pub fn mean_ns(&self) -> u64 {
        self.sum_ns.checked_div(self.count).unwrap_or(0)
    }
}

/// Counters of a single worker thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerMetrics {
    pub index: usize,
    /// Pool-local NUMA node index.
    pub node: usize,
    /// Operating system NUMA node id.
    pub numa_node_id: usize,
    pub cpu: Option<usize>,
    pub pinned: bool,
    pub jobs: u64,
    pub local_pops: u64,
    pub steals_local: u64,
    pub steals_remote: u64,
    pub injected_high: u64,
    pub injected_normal: u64,
    pub injected_low: u64,
    pub parks: u64,
    /// Foreign jobs handed back to the pool by workers waiting in an isolation region.
    pub reinjected: u64,
    /// Batches this worker joined through its mailbox.
    pub batches: u64,
    /// Blocking sections entered by jobs on this worker.
    pub blocking: u64,
    /// Compensation worker started by `blocking` (not counted in `current_num_threads`).
    pub reserve: bool,
    /// Time spent executing jobs; zero unless timing is enabled.
    pub busy_ns: u64,
}

/// Snapshot of pool-wide metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct PoolMetrics {
    pub workers: Vec<WorkerMetrics>,
    /// Time from injection into a lane until a worker picks the job up.
    pub injection_latency: LatencySnapshot,
    pub spawn_panics: u64,
    pub uptime: Duration,
    pub timing_enabled: bool,
}

impl PoolMetrics {
    pub fn total_jobs(&self) -> u64 {
        self.workers.iter().map(|w| w.jobs).sum()
    }

    pub fn total_steals(&self) -> u64 {
        self.workers.iter().map(|w| w.steals_local + w.steals_remote).sum()
    }

    pub fn total_remote_steals(&self) -> u64 {
        self.workers.iter().map(|w| w.steals_remote).sum()
    }

    /// Fraction of wall time workers spent executing jobs (0.0..=1.0); requires timing.
    pub fn utilization(&self) -> f64 {
        let wall = self.uptime.as_nanos() as f64 * self.workers.len() as f64;
        if wall == 0.0 {
            return 0.0;
        }
        let busy: u64 = self.workers.iter().map(|w| w.busy_ns).sum();
        (busy as f64 / wall).clamp(0.0, 1.0)
    }

    /// Renders the metrics in the Prometheus text exposition format.
    ///
    /// `prefix` is sanitized to the Prometheus metric name charset.
    pub fn to_prometheus(&self, prefix: &str) -> String {
        let p = sanitize_metric_prefix(prefix);
        let mut out = String::with_capacity(4096);

        let counters: [CounterSeries; 12] = [
            ("jobs_total", "Jobs executed", |w| w.jobs),
            ("local_pops_total", "Jobs taken from the local deque", |w| w.local_pops),
            ("steals_local_total", "Jobs stolen from same-node workers", |w| w.steals_local),
            ("steals_remote_total", "Jobs stolen from remote-node workers", |w| w.steals_remote),
            ("injected_high_total", "Jobs taken from the high lane", |w| w.injected_high),
            ("injected_normal_total", "Jobs taken from the normal lane", |w| w.injected_normal),
            ("injected_low_total", "Jobs taken from the low lane", |w| w.injected_low),
            ("parks_total", "Times the worker parked", |w| w.parks),
            ("blocking_total", "Blocking sections entered", |w| w.blocking),
            ("batches_total", "Batches joined through the mailbox", |w| w.batches),
            ("reinjected_total", "Foreign jobs re-injected by isolated waiters", |w| w.reinjected),
            ("busy_nanoseconds_total", "Nanoseconds spent executing jobs", |w| w.busy_ns),
        ];
        for (name, help, get) in counters {
            let _ = writeln!(out, "# HELP {p}_worker_{name} {help}");
            let _ = writeln!(out, "# TYPE {p}_worker_{name} counter");
            for w in &self.workers {
                let _ =
                    writeln!(out, "{p}_worker_{name}{{worker=\"{}\",node=\"{}\"}} {}", w.index, w.numa_node_id, get(w));
            }
        }

        let _ = writeln!(out, "# HELP {p}_workers Number of worker threads");
        let _ = writeln!(out, "# TYPE {p}_workers gauge");
        let _ = writeln!(out, "{p}_workers {}", self.workers.len());

        let _ = writeln!(out, "# HELP {p}_spawn_panics_total Panics caught in spawned jobs");
        let _ = writeln!(out, "# TYPE {p}_spawn_panics_total counter");
        let _ = writeln!(out, "{p}_spawn_panics_total {}", self.spawn_panics);

        let h = &self.injection_latency;
        let _ = writeln!(out, "# HELP {p}_injection_latency_seconds Lane wait time of injected jobs");
        let _ = writeln!(out, "# TYPE {p}_injection_latency_seconds histogram");
        let mut cumulative = 0u64;
        for (upper, count) in h.bucket_upper_ns.iter().zip(&h.bucket_counts) {
            cumulative += count;
            let _ =
                writeln!(out, "{p}_injection_latency_seconds_bucket{{le=\"{:.9}\"}} {cumulative}", *upper as f64 / 1e9);
        }
        let _ = writeln!(out, "{p}_injection_latency_seconds_bucket{{le=\"+Inf\"}} {}", h.count);
        let _ = writeln!(out, "{p}_injection_latency_seconds_sum {:.9}", h.sum_ns as f64 / 1e9);
        let _ = writeln!(out, "{p}_injection_latency_seconds_count {}", h.count);
        out
    }
}

/// Restricts a metric prefix to `[a-zA-Z_:][a-zA-Z0-9_:]*`.
/// Escapes a Prometheus label value (backslash, double quote, newline).
fn escape_label(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}

/// Renders arena snapshots in the Prometheus text format, labelled by arena id and label
/// (the tenant or query). Arena counters restart when an arena is dropped; read
/// [`crate::Arena::usage`] at the end of a request for billing.
///
/// Every snapshot passed in becomes one series per metric, so pass long-lived arenas (one per
/// tenant), not one per query.
pub fn arenas_to_prometheus(prefix: &str, arenas: &[crate::ArenaSnapshot]) -> String {
    let p = sanitize_metric_prefix(prefix);
    let mut out = String::with_capacity(512 + arenas.len() * 1024);
    let labels = |a: &crate::ArenaSnapshot| {
        format!("arena=\"{}\",id=\"{}\"", escape_label(a.label.as_deref().unwrap_or("")), a.id)
    };
    type Series = (&'static str, &'static str, &'static str, fn(&crate::ArenaSnapshot) -> f64);
    let series: [Series; 11] = [
        ("cpu_seconds_total", "counter", "CPU time consumed inside the arena", |a| a.usage.cpu_time.as_secs_f64()),
        ("busy_seconds_total", "counter", "Worker time spent inside the arena", |a| a.usage.busy_time.as_secs_f64()),
        ("entries_total", "counter", "Times a worker entered the arena", |a| a.usage.entries as f64),
        ("rejections_total", "counter", "Jobs handed back because the arena was full or over its share", |a| {
            a.usage.rejections as f64
        }),
        ("policy_refusals_total", "counter", "Entries refused by the pool's arena policy", |a| {
            a.usage.policy_refusals as f64
        }),
        ("memory_used_bytes", "gauge", "Bytes reserved against the arena's budget", |a| a.usage.memory_used as f64),
        ("memory_peak_bytes", "gauge", "Highest reservation total", |a| a.usage.memory_peak as f64),
        ("memory_refused_total", "counter", "Reservations refused by the memory limit", |a| {
            a.usage.memory_refused as f64
        }),
        ("active_workers", "gauge", "Workers currently inside the arena", |a| a.active as f64),
        ("max_concurrency", "gauge", "Concurrency limit", |a| a.max_concurrency as f64),
        ("cancelled", "gauge", "1 once the arena's request is cancelled", |a| {
            f64::from(u8::from(a.cancelled.is_some()))
        }),
    ];
    for (name, kind, help, get) in series {
        let _ = writeln!(out, "# HELP {p}_arena_{name} {help}");
        let _ = writeln!(out, "# TYPE {p}_arena_{name} {kind}");
        for a in arenas {
            let _ = writeln!(out, "{p}_arena_{name}{{{}}} {}", labels(a), get(a));
        }
    }
    let _ = writeln!(out, "# HELP {p}_arena_memory_limit_bytes Memory limit of the arena");
    let _ = writeln!(out, "# TYPE {p}_arena_memory_limit_bytes gauge");
    for a in arenas {
        if let Some(limit) = a.memory_limit {
            let _ = writeln!(out, "{p}_arena_memory_limit_bytes{{{}}} {limit}", labels(a));
        }
    }
    type OpSeries = (&'static str, &'static str, fn(&crate::profile::OperatorSnapshot) -> f64);
    let ops: [OpSeries; 5] = [
        ("busy_seconds_total", "Wall time of the operator's work units", |o| o.busy_time.as_secs_f64()),
        ("cpu_seconds_total", "CPU time of the operator's work units", |o| o.cpu_time.as_secs_f64()),
        ("rows_total", "Rows produced", |o| o.rows as f64),
        ("batches_total", "Batches produced", |o| o.batches as f64),
        ("calls_total", "Work units recorded", |o| o.calls as f64),
    ];
    for (name, help, get) in ops {
        let _ = writeln!(out, "# HELP {p}_operator_{name} {help}");
        let _ = writeln!(out, "# TYPE {p}_operator_{name} counter");
        for a in arenas {
            for o in &a.operators {
                let _ = writeln!(
                    out,
                    "{p}_operator_{name}{{{},operator=\"{}\"}} {}",
                    labels(a),
                    escape_label(&o.name),
                    get(o)
                );
            }
        }
    }
    out
}

pub(crate) fn sanitize_metric_prefix(prefix: &str) -> String {
    let mut out: String = prefix
        .chars()
        .take(64)
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == ':' { c } else { '_' })
        .collect();
    if out.is_empty() {
        out.push_str("simulta");
    }
    if out.as_bytes()[0].is_ascii_digit() {
        out.insert(0, '_');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_quantiles_are_monotonic() {
        let h = LatencyHistogram::default();
        for ns in [10u64, 100, 1_000, 10_000, 100_000] {
            h.record(ns);
        }
        let s = h.snapshot();
        assert_eq!(s.count, 5);
        assert!(s.quantile_ns(0.5) <= s.quantile_ns(0.99));
        assert_eq!(s.max_ns, 100_000);
    }

    #[test]
    fn prefix_is_sanitized() {
        assert_eq!(sanitize_metric_prefix("my app{x}"), "my_app_x_");
        assert_eq!(sanitize_metric_prefix("9lives"), "_9lives");
        assert_eq!(sanitize_metric_prefix(""), "simulta");
    }
}
