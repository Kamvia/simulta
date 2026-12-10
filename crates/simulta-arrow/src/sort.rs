// File: simulta/crates/simulta-arrow/src/sort.rs
//! Parallel multi-column sort of record batches (pipeline breaker).
//!
//! Keys of every morsel are encoded in parallel into the Arrow row format, whose byte order
//! equals the requested sort order. Row references are then sorted with simulta's stable
//! parallel merge sort, comparing encoded rows with `memcmp`, and the output is gathered in
//! parallel, one morsel-sized chunk per task.

use arrow_array::RecordBatch;
use arrow_row::{RowConverter, Rows, SortField};
use arrow_schema::{ArrowError, SchemaRef, SortOptions};
use arrow_select::interleave::interleave_record_batch;
use simulta_iter::prelude::*;

use crate::context::OpContext;
use crate::memory::Memory;
use crate::morsel::{MorselConfig, morsels};
use crate::schema::check_same_schema;

/// One sort key column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SortKey {
    pub column: usize,
    pub descending: bool,
    pub nulls_first: bool,
}

impl SortKey {
    /// Ascending with nulls first, the Arrow default.
    pub fn asc(column: usize) -> Self {
        SortKey { column, descending: false, nulls_first: true }
    }

    /// Descending with nulls first, the Arrow default.
    pub fn desc(column: usize) -> Self {
        SortKey { column, descending: true, nulls_first: true }
    }

    #[must_use]
    pub fn nulls_last(mut self) -> Self {
        self.nulls_first = false;
        self
    }
}

/// Sorts all rows of `batches` by `keys`. Stable: rows with equal keys keep input order.
/// Output batches hold at most `config.rows()` rows each.
///
/// # Errors
/// If `keys` is empty or references a missing column, if the batches have different
/// schemas, or if a key type cannot be row-encoded.
pub fn par_sort(
    batches: &[RecordBatch],
    keys: &[SortKey],
    config: MorselConfig,
) -> Result<Vec<RecordBatch>, ArrowError> {
    let Some(schema) = check_same_schema(batches)? else {
        return Ok(Vec::new());
    };
    let converter = converter_for(&schema, keys)?;
    let parts = morsels(batches, config);
    if parts.is_empty() {
        return Ok(Vec::new());
    }
    // Output batches are a copy of the input; encoded keys and the order come on top.
    let memory = Memory::new(None, "sort");
    let ctx = OpContext::current("arrow.sort");
    memory.try_grow(batches.iter().map(RecordBatch::get_array_memory_size).sum())?;

    let rows: Vec<Rows> = parts
        .par_iter()
        .with_max_len(1)
        .map(|morsel| {
            ctx.run(|| {
                let columns: Vec<_> = keys.iter().map(|k| morsel.column(k.column).clone()).collect();
                let rows = converter.convert_columns(&columns)?;
                memory.try_grow(rows.size())?;
                Ok((rows, 0))
            })
        })
        .try_collect()?;
    let total: usize = rows.iter().map(Rows::num_rows).sum();
    memory.try_grow(total * 48)?;

    // Short keys (the common case: a few fixed-width columns) are copied inline next to their
    // row reference, so the sort scans contiguous memory. Longer keys keep an 8-byte prefix
    // and fall back to the encoded rows on ties.
    let width = rows.iter().flat_map(|r| r.iter().map(|row| row.data().len())).max().unwrap_or(0);
    ctx.check()?;
    let order: Vec<(u32, u32)> = match width {
        0..=16 => sort_inline::<16>(&rows)?,
        17..=24 => sort_inline::<24>(&rows)?,
        25..=32 => sort_inline::<32>(&rows)?,
        _ => sort_prefixed(&rows)?,
    };
    drop(rows);

    let sources: Vec<&RecordBatch> = parts.iter().collect();
    order
        .par_chunks(config.rows())
        .map(|chunk| {
            ctx.run(|| {
                let indices: Vec<(usize, usize)> = chunk.iter().map(|&(m, r)| (m as usize, r as usize)).collect();
                Ok((interleave_record_batch(&sources, &indices)?, chunk.len()))
            })
        })
        .try_collect()
}

fn converter_for(schema: &SchemaRef, keys: &[SortKey]) -> Result<RowConverter, ArrowError> {
    if keys.is_empty() {
        return Err(ArrowError::InvalidArgumentError("at least one sort key is required".into()));
    }
    let fields = keys
        .iter()
        .map(|k| {
            let field = schema.fields().get(k.column).ok_or_else(|| {
                ArrowError::InvalidArgumentError(format!("sort key column {} out of range", k.column))
            })?;
            Ok(SortField::new_with_options(
                field.data_type().clone(),
                SortOptions { descending: k.descending, nulls_first: k.nulls_first },
            ))
        })
        .collect::<Result<Vec<_>, ArrowError>>()?;
    RowConverter::new(fields)
}

fn references(rows: &[Rows]) -> Result<impl Iterator<Item = (u32, u32)> + '_, ArrowError> {
    u32::try_from(rows.len()).map_err(|_| ArrowError::InvalidArgumentError("too many morsels".into()))?;
    for r in rows {
        u32::try_from(r.num_rows()).map_err(|_| ArrowError::InvalidArgumentError("morsel too large".into()))?;
    }
    Ok(rows.iter().enumerate().flat_map(|(m, r)| (0..r.num_rows() as u32).map(move |i| (m as u32, i))))
}

/// Stable sort on keys copied inline, zero-padded to `W` bytes. Padding keeps the order: a
/// row-format key is never a strict prefix of another key of the same converter.
fn sort_inline<const W: usize>(rows: &[Rows]) -> Result<Vec<(u32, u32)>, ArrowError> {
    let mut keyed: Vec<([u8; W], u32, u32)> = Vec::with_capacity(rows.iter().map(Rows::num_rows).sum());
    for (m, i) in references(rows)? {
        let data = rows[m as usize].row(i as usize).data();
        let mut key = [0u8; W];
        key[..data.len()].copy_from_slice(data);
        keyed.push((key, m, i));
    }
    keyed.par_sort_by(|a, b| a.0.cmp(&b.0));
    Ok(keyed.into_iter().map(|(_, m, i)| (m, i)).collect())
}

fn sort_prefixed(rows: &[Rows]) -> Result<Vec<(u32, u32)>, ArrowError> {
    let mut keyed: Vec<(u64, u32, u32)> = Vec::with_capacity(rows.iter().map(Rows::num_rows).sum());
    for (m, i) in references(rows)? {
        keyed.push((prefix(rows[m as usize].row(i as usize).data()), m, i));
    }
    keyed.par_sort_by(|a, b| {
        a.0.cmp(&b.0).then_with(|| rows[a.1 as usize].row(a.2 as usize).cmp(&rows[b.1 as usize].row(b.2 as usize)))
    });
    Ok(keyed.into_iter().map(|(_, m, i)| (m, i)).collect())
}

/// Big-endian value of the first 8 bytes (zero-padded): orders like the bytes themselves.
#[inline]
fn prefix(bytes: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    let n = bytes.len().min(8);
    buf[..n].copy_from_slice(&bytes[..n]);
    u64::from_be_bytes(buf)
}
