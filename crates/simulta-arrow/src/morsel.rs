// File: simulta/crates/simulta-arrow/src/morsel.rs
//! Morsels: zero-copy row ranges of record batches, the unit of work stealing.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_schema::ArrowError;
use arrow_select::filter::filter_record_batch;
use simulta_iter::prelude::*;

use crate::context::OpContext;

/// Default morsel size in rows; inside the 10k to 100k range where per-morsel overhead is
/// negligible and a morsel still fits in L2 for typical row widths.
pub const DEFAULT_MORSEL_ROWS: usize = 32_768;

/// Morsel rows are rounded up to this multiple so slice offsets stay aligned: validity
/// bitmaps start on byte boundaries and 8-byte values on 512-byte boundaries, which keeps
/// vectorized kernels on their aligned path.
pub const MORSEL_ALIGNMENT: usize = 64;
const MIN_ADAPTIVE_ROWS: usize = 1_024;
const MAX_ADAPTIVE_ROWS: usize = 1 << 20;

/// Morsel sizing for the kernels in this crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MorselConfig {
    rows: usize,
    target: Option<Duration>,
}

impl Default for MorselConfig {
    fn default() -> Self {
        MorselConfig { rows: DEFAULT_MORSEL_ROWS, target: None }
    }
}

impl MorselConfig {
    /// Fixed morsels of `rows` rows, rounded up to a multiple of [`MORSEL_ALIGNMENT`].
    ///
    /// # Errors
    /// If `rows` is zero.
    pub fn with_rows(rows: usize) -> Result<Self, ArrowError> {
        if rows == 0 {
            return Err(ArrowError::InvalidArgumentError("morsel rows must be positive".into()));
        }
        Ok(MorselConfig { rows: rows.div_ceil(MORSEL_ALIGNMENT) * MORSEL_ALIGNMENT, target: None })
    }

    /// Adaptive morsels for [`par_map`] and [`par_filter`]: sized so one morsel takes about
    /// `target` (for example 1 ms), learned from the measured time per row while the kernel
    /// runs, between 1,024 and 1,048,576 rows. Cheap kernels get large morsels (less
    /// overhead), expensive ones small morsels (better balance). Other kernels use the
    /// starting size.
    pub fn adaptive(target: Duration) -> Self {
        MorselConfig { rows: DEFAULT_MORSEL_ROWS, target: Some(target.max(Duration::from_micros(10))) }
    }

    /// (Starting) morsel size in rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn target(&self) -> Option<Duration> {
        self.target
    }
}

/// Splits batches into morsels of at most `config.rows()` rows. Zero-copy: morsels are
/// slices sharing the input buffers. Empty batches are dropped.
pub fn morsels(batches: &[RecordBatch], config: MorselConfig) -> Vec<RecordBatch> {
    let rows = config.rows;
    let mut out = Vec::with_capacity(batches.iter().map(|b| b.num_rows().div_ceil(rows)).sum());
    for batch in batches {
        let mut offset = 0;
        while offset < batch.num_rows() {
            let len = rows.min(batch.num_rows() - offset);
            out.push(batch.slice(offset, len));
            offset += len;
        }
    }
    out
}

/// Applies `op` to every morsel in parallel, one morsel per stolen unit, and returns the
/// outputs in input order. The first error stops all workers and is returned.
///
/// # Errors
/// The first error returned by `op`.
pub fn par_map<F>(batches: &[RecordBatch], config: MorselConfig, op: F) -> Result<Vec<RecordBatch>, ArrowError>
where
    F: Fn(&RecordBatch) -> Result<RecordBatch, ArrowError> + Sync + Send,
{
    par_map_named("arrow.map", batches, config, op)
}

pub(crate) fn par_map_named<F>(
    name: &'static str,
    batches: &[RecordBatch],
    config: MorselConfig,
    op: F,
) -> Result<Vec<RecordBatch>, ArrowError>
where
    F: Fn(&RecordBatch) -> Result<RecordBatch, ArrowError> + Sync + Send,
{
    let ctx = OpContext::current(name);
    if let Some(target) = config.target {
        return par_map_adaptive(&ctx, batches, config.rows, target, &op);
    }
    let parts = morsels(batches, config);
    parts
        .par_iter()
        .with_max_len(1)
        .map(|m| {
            ctx.run(|| {
                let out = op(m)?;
                let rows = out.num_rows();
                Ok((out, rows))
            })
        })
        .try_collect()
}

/// Keeps the rows for which `predicate` returns true, in input order.
///
/// # Errors
/// Errors from `predicate`, a predicate of the wrong length, or from the filter kernel.
pub fn par_filter<F>(
    batches: &[RecordBatch],
    config: MorselConfig,
    predicate: F,
) -> Result<Vec<RecordBatch>, ArrowError>
where
    F: Fn(&RecordBatch) -> Result<arrow_array::ArrayRef, ArrowError> + Sync + Send,
{
    let filtered = par_map_named("arrow.filter", batches, config, |morsel| {
        let mask = predicate(morsel)?;
        if mask.len() != morsel.num_rows() {
            return Err(ArrowError::InvalidArgumentError(format!(
                "predicate returned {} values for {} rows",
                mask.len(),
                morsel.num_rows()
            )));
        }
        let mask = mask
            .as_boolean_opt()
            .ok_or_else(|| ArrowError::InvalidArgumentError("predicate must return a boolean array".into()))?;
        filter_record_batch(morsel, mask)
    })?;
    Ok(filtered.into_iter().filter(|b| b.num_rows() > 0).collect())
}

/// Total rows across `batches`.
pub fn row_count(batches: &[RecordBatch]) -> usize {
    batches.iter().map(RecordBatch::num_rows).sum()
}

/// Workers claim row ranges from a shared cursor; the morsel size follows the measured cost
/// per row so each claim takes about `target`. Results are put back in input order.
fn par_map_adaptive<F>(
    ctx: &OpContext,
    batches: &[RecordBatch],
    start_rows: usize,
    target: Duration,
    op: &F,
) -> Result<Vec<RecordBatch>, ArrowError>
where
    F: Fn(&RecordBatch) -> Result<RecordBatch, ArrowError> + Sync + Send,
{
    // Global row offset of each batch's first row.
    let mut starts = Vec::with_capacity(batches.len());
    let mut total = 0usize;
    for b in batches {
        starts.push(total);
        total += b.num_rows();
    }
    let cursor = AtomicUsize::new(0);
    let size = AtomicUsize::new(start_rows.clamp(MIN_ADAPTIVE_ROWS, MAX_ADAPTIVE_ROWS));
    let results: Mutex<Vec<(usize, RecordBatch)>> = Mutex::new(Vec::new());
    let failure: Mutex<Option<ArrowError>> = Mutex::new(None);
    let stop = AtomicBool::new(false);
    let target_ns = target.as_nanos() as f64;

    let claim = || -> Option<(usize, usize, usize)> {
        let mut start = cursor.load(Ordering::Relaxed);
        loop {
            if start >= total {
                return None;
            }
            let b = starts.partition_point(|&s| s <= start) - 1;
            let offset = start - starts[b];
            let len = size.load(Ordering::Relaxed).min(batches[b].num_rows() - offset);
            match cursor.compare_exchange_weak(start, start + len, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return Some((b, offset, len)),
                Err(actual) => start = actual,
            }
        }
    };

    simulta_core::scope(|s| {
        for _ in 0..simulta_core::current_num_threads().max(1) {
            s.spawn(|_| {
                while !stop.load(Ordering::Relaxed) {
                    let Some((b, offset, len)) = claim() else { break };
                    let morsel = batches[b].slice(offset, len);
                    let started = Instant::now();
                    let out = ctx.run(|| {
                        let out = op(&morsel)?;
                        let rows = out.num_rows();
                        Ok((out, rows))
                    });
                    match out {
                        Ok(out) => {
                            let per_row = started.elapsed().as_nanos() as f64 / len.max(1) as f64;
                            let ideal = (target_ns / per_row.max(0.01)) as usize;
                            let ideal = ideal.clamp(MIN_ADAPTIVE_ROWS, MAX_ADAPTIVE_ROWS);
                            let current = size.load(Ordering::Relaxed);
                            // Move halfway toward the measured ideal; keep the alignment.
                            let next = (current + ideal) / 2;
                            size.store(next.div_ceil(MORSEL_ALIGNMENT) * MORSEL_ALIGNMENT, Ordering::Relaxed);
                            results.lock().unwrap_or_else(PoisonError::into_inner).push((starts[b] + offset, out));
                        }
                        Err(e) => {
                            stop.store(true, Ordering::Relaxed);
                            failure.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(e);
                        }
                    }
                }
            });
        }
    });
    if let Some(e) = failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
        return Err(e);
    }
    let mut results = results.into_inner().unwrap_or_else(PoisonError::into_inner);
    results.sort_unstable_by_key(|(start, _)| *start);
    Ok(results.into_iter().map(|(_, b)| b).collect())
}
