// File: simulta/crates/simulta-arrow/src/aggregate.rs
//! Parallel hash aggregation (pipeline breaker).
//!
//! Phase 1: each leaf of the parallel iteration folds its morsels into `P` partial hash
//! tables, choosing the table by a hash of the row-encoded group key. Phase 2: partition `p`
//! of every leaf is merged by one task, so merges run in parallel without locks. Phase 3:
//! each merged partition is decoded into an output batch.
//!
//! SQL semantics: `COUNT(*)` counts rows, the other functions ignore nulls, `SUM`, `MIN` and
//! `MAX` of a group without values are null, and integer `SUM` overflow is an error. A global
//! aggregate (no grouping columns) always returns exactly one row.

use std::sync::Arc;

use ahash::RandomState;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int64Type};
use arrow_array::{Array, ArrayRef, Float64Array, Int64Array, RecordBatch};
use arrow_cast::cast;
use arrow_row::{RowConverter, SortField};
use arrow_schema::{ArrowError, DataType, Field, Schema, SchemaRef};
use hashbrown::HashTable;
use simulta_iter::prelude::*;

use crate::context::OpContext;
use crate::memory::Memory;
use crate::morsel::{MorselConfig, morsels};
use crate::schema::{check_columns, check_same_schema};

/// Aggregate functions supported by [`HashAggregate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggregateFunction {
    /// `COUNT(*)`: rows per group.
    CountAll,
    /// `COUNT(column)`: non-null values per group.
    Count,
    Sum,
    Min,
    Max,
}

/// One output aggregate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Aggregate {
    pub function: AggregateFunction,
    /// Input column; ignored for `CountAll`.
    pub column: usize,
    /// Output column name.
    pub name: String,
}

impl Aggregate {
    pub fn count_all(name: impl Into<String>) -> Self {
        Aggregate { function: AggregateFunction::CountAll, column: 0, name: name.into() }
    }
    pub fn count(column: usize, name: impl Into<String>) -> Self {
        Aggregate { function: AggregateFunction::Count, column, name: name.into() }
    }
    pub fn sum(column: usize, name: impl Into<String>) -> Self {
        Aggregate { function: AggregateFunction::Sum, column, name: name.into() }
    }
    pub fn min(column: usize, name: impl Into<String>) -> Self {
        Aggregate { function: AggregateFunction::Min, column, name: name.into() }
    }
    pub fn max(column: usize, name: impl Into<String>) -> Self {
        Aggregate { function: AggregateFunction::Max, column, name: name.into() }
    }
}

/// Numeric domain an aggregate accumulates in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Domain {
    Rows,
    Int,
    Float,
}

#[derive(Debug, Clone, Copy)]
enum Acc {
    Count(i64),
    SumInt(Option<i64>),
    SumFloat(Option<f64>),
    MinInt(Option<i64>),
    MaxInt(Option<i64>),
    MinFloat(Option<f64>),
    MaxFloat(Option<f64>),
}

struct Entry {
    hash: u64,
    key: Box<[u8]>,
    accs: Box<[Acc]>,
}

/// Parallel `GROUP BY` with the aggregates above.
#[derive(Debug, Clone)]
pub struct HashAggregate {
    group_by: Vec<usize>,
    aggregates: Vec<Aggregate>,
    config: MorselConfig,
    partitions: usize,
    budget: Option<simulta_core::MemoryBudget>,
}

impl HashAggregate {
    /// Groups by the `group_by` columns (none for a global aggregate).
    pub fn new(group_by: Vec<usize>, aggregates: Vec<Aggregate>) -> Self {
        let partitions = (simulta_core::current_num_threads() * 4).clamp(8, 256);
        HashAggregate { group_by, aggregates, config: MorselConfig::default(), partitions, budget: None }
    }

    #[must_use]
    pub fn with_morsels(mut self, config: MorselConfig) -> Self {
        self.config = config;
        self
    }

    /// Reserve working memory against `budget` instead of the current arena's budget.
    #[must_use]
    pub fn with_budget(mut self, budget: simulta_core::MemoryBudget) -> Self {
        self.budget = Some(budget);
        self
    }

    /// Number of hash partitions merged in parallel (default: four per worker).
    #[must_use]
    pub fn with_partitions(mut self, partitions: usize) -> Self {
        self.partitions = partitions.clamp(1, 4096);
        self
    }

    /// Output schema for input `schema`: grouping columns, then one column per aggregate.
    ///
    /// # Errors
    /// For out-of-range columns or unsupported input types.
    pub fn output_schema(&self, schema: &SchemaRef) -> Result<SchemaRef, ArrowError> {
        check_columns(schema, &self.group_by, "group by")?;
        let mut fields: Vec<Field> = self.group_by.iter().map(|&c| schema.field(c).clone()).collect();
        for (agg, domain) in self.aggregates.iter().zip(self.domains(schema)?) {
            let (data_type, nullable) = match (agg.function, domain) {
                (AggregateFunction::CountAll | AggregateFunction::Count, _) => (DataType::Int64, false),
                (_, Domain::Float) => (DataType::Float64, true),
                _ => (DataType::Int64, true),
            };
            fields.push(Field::new(&agg.name, data_type, nullable));
        }
        Ok(Arc::new(Schema::new(fields)))
    }

    fn domains(&self, schema: &SchemaRef) -> Result<Vec<Domain>, ArrowError> {
        self.aggregates
            .iter()
            .map(|agg| {
                if agg.function == AggregateFunction::CountAll {
                    return Ok(Domain::Rows);
                }
                check_columns(schema, &[agg.column], "aggregate")?;
                if agg.function == AggregateFunction::Count {
                    return Ok(Domain::Rows);
                }
                match schema.field(agg.column).data_type() {
                    DataType::Int8
                    | DataType::Int16
                    | DataType::Int32
                    | DataType::Int64
                    | DataType::UInt8
                    | DataType::UInt16
                    | DataType::UInt32 => Ok(Domain::Int),
                    DataType::Float16 | DataType::Float32 | DataType::Float64 => Ok(Domain::Float),
                    other => Err(ArrowError::NotYetImplemented(format!(
                        "{:?} over {other} in column {}",
                        agg.function, agg.column
                    ))),
                }
            })
            .collect()
    }

    /// Runs the aggregation. Output rows are in no particular order.
    ///
    /// # Errors
    /// Schema mismatches, unsupported types, or integer overflow in `SUM`.
    pub fn execute(&self, batches: &[RecordBatch]) -> Result<Vec<RecordBatch>, ArrowError> {
        let Some(schema) = check_same_schema(batches)? else {
            return Err(ArrowError::InvalidArgumentError("aggregation needs at least one input batch".into()));
        };
        let out_schema = self.output_schema(&schema)?;
        let domains = self.domains(&schema)?;
        let converter = if self.group_by.is_empty() {
            None
        } else {
            Some(RowConverter::new(
                self.group_by.iter().map(|&c| SortField::new(schema.field(c).data_type().clone())).collect(),
            )?)
        };
        let partitions = if self.group_by.is_empty() { 1 } else { self.partitions };
        let state = RandomState::new();
        let parts = morsels(batches, self.config);
        let memory = Memory::new(self.budget.clone(), "hash aggregate");
        let op = OpContext::current("arrow.hash_aggregate");
        let ctx = Ctx {
            aggregates: &self.aggregates,
            domains: &domains,
            converter: converter.as_ref(),
            state: &state,
            memory: &memory,
        };

        // Phase 1: per-leaf partial tables.
        let partials: Vec<Vec<HashTable<Entry>>> = parts
            .par_iter()
            .try_fold(
                || (0..partitions).map(|_| HashTable::new()).collect::<Vec<_>>(),
                |mut tables, morsel| {
                    op.run(|| ctx.accumulate(&mut tables, morsel, &self.group_by).map(|()| ((), morsel.num_rows())))?;
                    Ok::<_, ArrowError>(tables)
                },
            )
            .try_collect()?;

        // Phase 2: merge each partition across leaves, in parallel.
        let mut by_partition: Vec<Vec<HashTable<Entry>>> = (0..partitions).map(|_| Vec::new()).collect();
        for leaf in partials {
            for (p, table) in leaf.into_iter().enumerate() {
                if !table.is_empty() {
                    by_partition[p].push(table);
                }
            }
        }
        let merged: Vec<HashTable<Entry>> =
            by_partition.into_par_iter().map(|tables| ctx.merge(tables)).try_collect()?;

        // Phase 3: decode.
        if self.group_by.is_empty() {
            let accs =
                merged.into_iter().next().and_then(|t| t.into_iter().next()).map_or_else(|| ctx.fresh(), |e| e.accs);
            return Ok(vec![ctx.emit(&out_schema, &[], vec![accs])?]);
        }
        let batches: Vec<RecordBatch> = merged
            .into_par_iter()
            .filter(|t| !t.is_empty())
            .map(|table| {
                let converter = converter.as_ref().expect("grouped aggregate has a converter");
                let parser = converter.parser();
                let mut keys: Vec<Box<[u8]>> = Vec::with_capacity(table.len());
                let mut accs: Vec<Box<[Acc]>> = Vec::with_capacity(table.len());
                for entry in table {
                    keys.push(entry.key);
                    accs.push(entry.accs);
                }
                let key_columns = converter.convert_rows(keys.iter().map(|k| parser.parse(k)))?;
                ctx.emit(&out_schema, &key_columns, accs)
            })
            .try_collect()?;
        Ok(batches)
    }
}

/// Input of one aggregate for one morsel, already cast to its domain.
enum Input {
    Rows,
    Count(ArrayRef),
    Int(Int64Array),
    Float(Float64Array),
}

struct Ctx<'a> {
    aggregates: &'a [Aggregate],
    domains: &'a [Domain],
    converter: Option<&'a RowConverter>,
    state: &'a RandomState,
    memory: &'a Memory,
}

impl Ctx<'_> {
    fn fresh(&self) -> Box<[Acc]> {
        self.aggregates
            .iter()
            .zip(self.domains)
            .map(|(agg, domain)| match (agg.function, domain) {
                (AggregateFunction::CountAll | AggregateFunction::Count, _) => Acc::Count(0),
                (AggregateFunction::Sum, Domain::Float) => Acc::SumFloat(None),
                (AggregateFunction::Sum, _) => Acc::SumInt(None),
                (AggregateFunction::Min, Domain::Float) => Acc::MinFloat(None),
                (AggregateFunction::Min, _) => Acc::MinInt(None),
                (AggregateFunction::Max, Domain::Float) => Acc::MaxFloat(None),
                (AggregateFunction::Max, _) => Acc::MaxInt(None),
            })
            .collect()
    }

    fn inputs(&self, morsel: &RecordBatch) -> Result<Vec<Input>, ArrowError> {
        self.aggregates
            .iter()
            .zip(self.domains)
            .map(|(agg, domain)| {
                Ok(match (agg.function, domain) {
                    (AggregateFunction::CountAll, _) => Input::Rows,
                    (AggregateFunction::Count, _) => Input::Count(Arc::clone(morsel.column(agg.column))),
                    (_, Domain::Float) => Input::Float(
                        cast(morsel.column(agg.column), &DataType::Float64)?.as_primitive::<Float64Type>().clone(),
                    ),
                    _ => Input::Int(
                        cast(morsel.column(agg.column), &DataType::Int64)?.as_primitive::<Int64Type>().clone(),
                    ),
                })
            })
            .collect()
    }

    fn accumulate(
        &self,
        tables: &mut [HashTable<Entry>],
        morsel: &RecordBatch,
        group_by: &[usize],
    ) -> Result<(), ArrowError> {
        let inputs = self.inputs(morsel)?;
        let rows = match self.converter {
            Some(converter) => {
                let columns: Vec<ArrayRef> = group_by.iter().map(|&c| Arc::clone(morsel.column(c))).collect();
                Some(converter.convert_columns(&columns)?)
            }
            None => None,
        };
        let partitions = tables.len();
        let entry_bytes = std::mem::size_of::<Entry>() + self.aggregates.len() * std::mem::size_of::<Acc>() + 16;
        let mut added = 0usize;
        for i in 0..morsel.num_rows() {
            let key: &[u8] = rows.as_ref().map_or(&[], |r| r.row(i).data());
            let hash = self.state.hash_one(key);
            let table = &mut tables[partition_of(hash, partitions)];
            let entry = match table.find_mut(hash, |e| e.hash == hash && *e.key == *key) {
                Some(entry) => entry,
                None => {
                    added += entry_bytes + key.len();
                    table
                        .insert_unique(hash, Entry { hash, key: key.into(), accs: self.fresh() }, |e| e.hash)
                        .into_mut()
                }
            };
            for (acc, input) in entry.accs.iter_mut().zip(&inputs) {
                update(acc, input, i)?;
            }
        }
        self.memory.try_grow(added)
    }

    fn merge(&self, tables: Vec<HashTable<Entry>>) -> Result<HashTable<Entry>, ArrowError> {
        let mut iter = tables.into_iter();
        let Some(mut base) = iter.next() else {
            return Ok(HashTable::new());
        };
        for table in iter {
            for entry in table {
                match base.find_mut(entry.hash, |e| e.hash == entry.hash && e.key == entry.key) {
                    Some(existing) => {
                        for (a, b) in existing.accs.iter_mut().zip(entry.accs.iter()) {
                            combine(a, *b)?;
                        }
                    }
                    None => {
                        base.insert_unique(entry.hash, entry, |e| e.hash);
                    }
                }
            }
        }
        Ok(base)
    }

    fn emit(&self, schema: &SchemaRef, keys: &[ArrayRef], accs: Vec<Box<[Acc]>>) -> Result<RecordBatch, ArrowError> {
        let mut columns: Vec<ArrayRef> = keys.to_vec();
        for a in 0..self.aggregates.len() {
            let column: ArrayRef = match (self.aggregates[a].function, self.domains[a]) {
                (AggregateFunction::CountAll | AggregateFunction::Count, _) => {
                    Arc::new(Int64Array::from_iter_values(accs.iter().map(|row| match row[a] {
                        Acc::Count(n) => n,
                        _ => 0,
                    })))
                }
                (_, Domain::Float) => Arc::new(accs.iter().map(|row| float_value(row[a])).collect::<Float64Array>()),
                _ => Arc::new(accs.iter().map(|row| int_value(row[a])).collect::<Int64Array>()),
            };
            columns.push(column);
        }
        RecordBatch::try_new(Arc::clone(schema), columns)
    }
}

/// Partition choice decorrelated from the bits hashbrown uses inside each table.
#[inline]
fn partition_of(hash: u64, partitions: usize) -> usize {
    let mixed = (hash ^ (hash >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    ((u128::from(mixed >> 32) * partitions as u128) >> 32) as usize
}

#[inline]
fn update(acc: &mut Acc, input: &Input, i: usize) -> Result<(), ArrowError> {
    match input {
        Input::Rows => {
            if let Acc::Count(n) = acc {
                *n += 1;
            }
        }
        Input::Count(array) => {
            if array.is_valid(i)
                && let Acc::Count(n) = acc
            {
                *n += 1;
            }
        }
        Input::Int(array) => {
            if array.is_valid(i) {
                let v = array.value(i);
                combine(acc, int_acc(acc, v))?;
            }
        }
        Input::Float(array) => {
            if array.is_valid(i) {
                let v = array.value(i);
                combine(acc, float_acc(acc, v))?;
            }
        }
    }
    Ok(())
}

fn int_acc(like: &Acc, v: i64) -> Acc {
    match like {
        Acc::SumInt(_) => Acc::SumInt(Some(v)),
        Acc::MinInt(_) => Acc::MinInt(Some(v)),
        _ => Acc::MaxInt(Some(v)),
    }
}

fn float_acc(like: &Acc, v: f64) -> Acc {
    match like {
        Acc::SumFloat(_) => Acc::SumFloat(Some(v)),
        Acc::MinFloat(_) => Acc::MinFloat(Some(v)),
        _ => Acc::MaxFloat(Some(v)),
    }
}

fn combine(acc: &mut Acc, other: Acc) -> Result<(), ArrowError> {
    fn pick<T: Copy>(a: Option<T>, b: Option<T>, keep_a: impl Fn(T, T) -> bool) -> Option<T> {
        match (a, b) {
            (Some(x), Some(y)) => Some(if keep_a(x, y) { x } else { y }),
            (x, y) => x.or(y),
        }
    }
    *acc = match (*acc, other) {
        (Acc::Count(a), Acc::Count(b)) => Acc::Count(a + b),
        (Acc::SumInt(a), Acc::SumInt(b)) => Acc::SumInt(match (a, b) {
            (Some(x), Some(y)) => {
                Some(x.checked_add(y).ok_or_else(|| ArrowError::ComputeError("integer overflow in SUM".into()))?)
            }
            (x, y) => x.or(y),
        }),
        (Acc::SumFloat(a), Acc::SumFloat(b)) => Acc::SumFloat(match (a, b) {
            (Some(x), Some(y)) => Some(x + y),
            (x, y) => x.or(y),
        }),
        (Acc::MinInt(a), Acc::MinInt(b)) => Acc::MinInt(pick(a, b, |x, y| x <= y)),
        (Acc::MaxInt(a), Acc::MaxInt(b)) => Acc::MaxInt(pick(a, b, |x, y| x >= y)),
        (Acc::MinFloat(a), Acc::MinFloat(b)) => Acc::MinFloat(pick(a, b, |x: f64, y| x.total_cmp(&y).is_le())),
        (Acc::MaxFloat(a), Acc::MaxFloat(b)) => Acc::MaxFloat(pick(a, b, |x: f64, y| x.total_cmp(&y).is_ge())),
        (a, b) => {
            return Err(ArrowError::ComputeError(format!("mismatched accumulators {a:?} and {b:?}")));
        }
    };
    Ok(())
}

fn int_value(acc: Acc) -> Option<i64> {
    match acc {
        Acc::SumInt(v) | Acc::MinInt(v) | Acc::MaxInt(v) => v,
        _ => None,
    }
}

fn float_value(acc: Acc) -> Option<f64> {
    match acc {
        Acc::SumFloat(v) | Acc::MinFloat(v) | Acc::MaxFloat(v) => v,
        _ => None,
    }
}
