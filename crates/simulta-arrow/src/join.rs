// File: simulta/crates/simulta-arrow/src/join.rs
//! Parallel hash join: partitioned build (pipeline breaker) and parallel probe.
//!
//! Build phase 1 encodes the keys of every build morsel in parallel and scatters row
//! references into `P` partitions by key hash. Phase 2 builds the `P` hash tables in
//! parallel, one task per partition, without locks. Probing is read-only and runs one task
//! per probe morsel. Rows with a null in any key column never match (SQL equality).

use std::sync::Arc;

use ahash::RandomState;
use arrow_array::{Array, ArrayRef, RecordBatch, UInt32Array, new_empty_array};
use arrow_buffer::NullBuffer;
use arrow_row::{RowConverter, Rows, SortField};
use arrow_schema::{ArrowError, DataType, Schema, SchemaRef};
use arrow_select::interleave::interleave;
use arrow_select::take::take;
use hashbrown::HashTable;
use simulta_iter::prelude::*;

use crate::context::OpContext;
use crate::memory::Memory;
use crate::morsel::{MorselConfig, morsels};
use crate::schema::{check_columns, check_same_schema};

struct Bucket {
    hash: u64,
    key: Box<[u8]>,
    rows: Vec<(u32, u32)>,
}

/// Hash table over the build side of an inner equi-join.
pub struct JoinTable {
    build: Vec<RecordBatch>,
    schema: SchemaRef,
    key_types: Vec<DataType>,
    converter: RowConverter,
    state: RandomState,
    partitions: Vec<HashTable<Bucket>>,
    rows: usize,
    /// Held while the table lives.
    memory: Memory,
}

impl std::fmt::Debug for JoinTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JoinTable")
            .field("rows", &self.rows)
            .field("partitions", &self.partitions.len())
            .field("key_types", &self.key_types)
            .field("reserved_bytes", &self.memory.size())
            .finish_non_exhaustive()
    }
}

/// Valid (non-null in every key column) mask of `columns`, or `None` if all are valid.
fn key_validity(columns: &[ArrayRef]) -> Option<NullBuffer> {
    columns.iter().fold(None, |acc: Option<NullBuffer>, c| NullBuffer::union(acc.as_ref(), c.logical_nulls().as_ref()))
}

fn partition_of(hash: u64, partitions: usize) -> usize {
    let mixed = (hash ^ (hash >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    ((u128::from(mixed >> 32) * partitions as u128) >> 32) as usize
}

fn to_u32(value: usize, what: &str) -> Result<u32, ArrowError> {
    u32::try_from(value).map_err(|_| ArrowError::InvalidArgumentError(format!("{what} exceeds u32")))
}

impl JoinTable {
    /// Builds the table from `batches` keyed on `keys`.
    ///
    /// # Errors
    /// Empty `batches` or `keys`, schema mismatches, out-of-range key columns, or key types
    /// the row format cannot encode.
    pub fn build(batches: &[RecordBatch], keys: &[usize], config: MorselConfig) -> Result<Self, ArrowError> {
        let Some(schema) = check_same_schema(batches)? else {
            return Err(ArrowError::InvalidArgumentError("join build side needs at least one batch".into()));
        };
        if keys.is_empty() {
            return Err(ArrowError::InvalidArgumentError("at least one join key is required".into()));
        }
        check_columns(&schema, keys, "join key")?;
        let key_types: Vec<DataType> = keys.iter().map(|&c| schema.field(c).data_type().clone()).collect();
        let converter = RowConverter::new(key_types.iter().cloned().map(SortField::new).collect())?;
        let state = RandomState::new();
        let partition_count = (simulta_core::current_num_threads() * 4).clamp(8, 256);
        let memory = Memory::new(None, "hash join build");
        let ctx = OpContext::current("arrow.join_build");
        let build = morsels(batches, config);
        to_u32(build.len(), "build morsel count")?;

        // Phase 1: encode keys and scatter (hash, row) per partition, per morsel.
        type Scatter = Vec<Vec<(u64, u32)>>;
        let encoded: Vec<(Rows, Scatter)> = build
            .par_iter()
            .with_max_len(1)
            .map(|morsel| {
                ctx.run(|| {
                    let columns: Vec<ArrayRef> = keys.iter().map(|&c| Arc::clone(morsel.column(c))).collect();
                    let rows = converter.convert_columns(&columns)?;
                    memory.try_grow(rows.size() + morsel.num_rows() * std::mem::size_of::<(u64, u32)>())?;
                    let valid = key_validity(&columns);
                    let mut scatter: Scatter = vec![Vec::new(); partition_count];
                    for i in 0..morsel.num_rows() {
                        if valid.as_ref().is_some_and(|v| v.is_null(i)) {
                            continue;
                        }
                        let hash = state.hash_one(rows.row(i).data());
                        scatter[partition_of(hash, partition_count)].push((hash, to_u32(i, "morsel row")?));
                    }
                    Ok(((rows, scatter), morsel.num_rows()))
                })
            })
            .try_collect()?;

        // Phase 2: one task per partition builds its table, visiting morsels in input order so
        // matches come out in build order.
        let bucket_bytes = std::mem::size_of::<Bucket>() + 16;
        let partitions: Vec<HashTable<Bucket>> = (0..partition_count)
            .into_par_iter()
            .map(|p| {
                ctx.check()?;
                let mut table: HashTable<Bucket> = HashTable::new();
                let mut bytes = 0usize;
                for (m, (rows, scatter)) in encoded.iter().enumerate() {
                    let m = m as u32;
                    for &(hash, r) in &scatter[p] {
                        let key = rows.row(r as usize).data();
                        bytes += std::mem::size_of::<(u32, u32)>();
                        match table.find_mut(hash, |b| b.hash == hash && *b.key == *key) {
                            Some(bucket) => bucket.rows.push((m, r)),
                            None => {
                                bytes += bucket_bytes + key.len();
                                table.insert_unique(hash, Bucket { hash, key: key.into(), rows: vec![(m, r)] }, |b| {
                                    b.hash
                                });
                            }
                        }
                    }
                }
                memory.try_grow(bytes)?;
                Ok::<_, ArrowError>(table)
            })
            .try_collect()?;
        // Encoded keys and scatter lists are gone; the tables stay reserved.
        let transient: usize =
            encoded.iter().map(|(rows, _)| rows.size() + rows.num_rows() * std::mem::size_of::<(u64, u32)>()).sum();
        drop(encoded);
        memory.shrink(transient);
        let rows = build.iter().map(RecordBatch::num_rows).sum();
        Ok(JoinTable { build, schema, key_types, converter, state, partitions, rows, memory })
    }

    /// Bytes reserved for the hash tables against the arena's memory budget (zero outside an
    /// arena).
    pub fn reserved_bytes(&self) -> usize {
        self.memory.size()
    }

    /// Rows on the build side, including rows with null keys.
    pub fn build_rows(&self) -> usize {
        self.rows
    }

    /// Output schema: probe columns followed by build columns.
    pub fn output_schema(&self, probe: &SchemaRef) -> SchemaRef {
        let fields: Vec<_> = probe.fields().iter().chain(self.schema.fields().iter()).cloned().collect();
        Arc::new(Schema::new(fields))
    }

    /// Inner join of one probe batch keyed on `keys`. Output rows follow probe order, then
    /// build order for multiple matches.
    ///
    /// # Errors
    /// If the probe key count or types differ from the build keys.
    pub fn probe_inner(&self, probe: &RecordBatch, keys: &[usize]) -> Result<RecordBatch, ArrowError> {
        let probe_schema = probe.schema();
        check_columns(&probe_schema, keys, "probe key")?;
        let types: Vec<&DataType> = keys.iter().map(|&c| probe_schema.field(c).data_type()).collect();
        if types.len() != self.key_types.len() || types.iter().zip(&self.key_types).any(|(a, b)| *a != b) {
            return Err(ArrowError::InvalidArgumentError(format!(
                "probe key types {types:?} do not match build key types {:?}",
                self.key_types
            )));
        }
        let columns: Vec<ArrayRef> = keys.iter().map(|&c| Arc::clone(probe.column(c))).collect();
        let rows = self.converter.convert_columns(&columns)?;
        let valid = key_validity(&columns);

        let mut probe_idx: Vec<u32> = Vec::new();
        let mut build_idx: Vec<(usize, usize)> = Vec::new();
        for i in 0..probe.num_rows() {
            if valid.as_ref().is_some_and(|v| v.is_null(i)) {
                continue;
            }
            let key = rows.row(i).data();
            let hash = self.state.hash_one(key);
            let table = &self.partitions[partition_of(hash, self.partitions.len())];
            if let Some(bucket) = table.find(hash, |b| b.hash == hash && *b.key == *key) {
                let i = to_u32(i, "probe row")?;
                for &(m, r) in &bucket.rows {
                    probe_idx.push(i);
                    build_idx.push((m as usize, r as usize));
                }
            }
        }

        let out_schema = self.output_schema(&probe_schema);
        let probe_indices = UInt32Array::from(probe_idx);
        let mut out: Vec<ArrayRef> = Vec::with_capacity(out_schema.fields().len());
        for column in probe.columns() {
            out.push(take(column.as_ref(), &probe_indices, None)?);
        }
        for c in 0..self.schema.fields().len() {
            if build_idx.is_empty() {
                out.push(new_empty_array(self.schema.field(c).data_type()));
            } else {
                let values: Vec<&dyn Array> = self.build.iter().map(|b| b.column(c).as_ref()).collect();
                out.push(interleave(&values, &build_idx)?);
            }
        }
        RecordBatch::try_new(out_schema, out)
    }

    /// Inner join of all probe batches, one task per probe morsel, in probe order. Empty
    /// outputs are dropped.
    ///
    /// # Errors
    /// As [`probe_inner`](Self::probe_inner); the first error stops all workers.
    pub fn par_probe_inner(
        &self,
        probe: &[RecordBatch],
        keys: &[usize],
        config: MorselConfig,
    ) -> Result<Vec<RecordBatch>, ArrowError> {
        let joined =
            crate::morsel::par_map_named("arrow.join_probe", probe, config, |morsel| self.probe_inner(morsel, keys))?;
        Ok(joined.into_iter().filter(|b| b.num_rows() > 0).collect())
    }
}
