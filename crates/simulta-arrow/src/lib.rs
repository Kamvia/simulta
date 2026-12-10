// File: simulta/crates/simulta-arrow/src/lib.rs
//! Morsel-driven parallel Arrow kernels on the simulta runtime.
//!
//! Input record batches are cut into morsels (zero-copy slices of 10k to 100k rows) and
//! workers steal one morsel at a time, so every core stays busy even when batches differ in
//! cost. Streaming kernels ([`par_map`], [`par_filter`]) preserve input order. Pipeline
//! breakers ([`HashAggregate`], [`JoinTable`], [`par_sort`]) partition their state so the
//! merge phase also runs in parallel. Run them inside an [`simulta_core::Arena`] to cap their
//! cores, meter their CPU time and bound their working memory: kernels reserve hash tables,
//! encoded keys and sort buffers against the arena's memory budget and fail with
//! `ArrowError::MemoryError` instead of exceeding it. Inside an arena, kernels also stop at
//! the next morsel once the request's cancel token fires, and record busy time, CPU time and
//! rows per kernel (`arrow.map`, `arrow.filter`, `arrow.hash_aggregate`, `arrow.join_build`,
//! `arrow.join_probe`, `arrow.sort`) into the arena's profile.

mod aggregate;
mod context;
mod join;
mod memory;
mod morsel;
mod schema;
mod sort;

pub use aggregate::{Aggregate, AggregateFunction, HashAggregate};
pub use join::JoinTable;
pub use morsel::{DEFAULT_MORSEL_ROWS, MORSEL_ALIGNMENT, MorselConfig, morsels, par_filter, par_map, row_count};
pub use sort::{SortKey, par_sort};
