// File: simulta/crates/simulta-iter/src/lib.rs
//! Parallel iterators for the simulta runtime.
//!
//! Source-compatible with the commonly used rayon surface: `par_iter`, `par_iter_mut`,
//! `into_par_iter`, `par_chunks`, `par_sort*`, `par_sort_unstable*`, `map`, `filter`, `fold`, `reduce`,
//! `sum`, `collect`, `try_for_each`, `try_reduce`, `enumerate`, `zip`, `with_min_len` and friends. Adds cooperative
//! cancellation via [`ParallelIterator::with_cancel`].

mod adapters;
mod bridge;
mod collect;
mod fallible;
mod folders;
mod iter;
pub mod prelude;
mod producer;
mod sort;
mod sources;
mod stable;

pub use adapters::{
    Cancellable, Cloned, Copied, Deterministic, Enumerate, Filter, FilterMap, FlatMapIter, Fold, Inspect, LeafTime,
    LeafTimer, Map, MaxLen, MinLen, TimedIter, Zip,
};
pub use bridge::{IterBridge, ParallelBridge, ParallelExtend};
pub use collect::FromParallelIterator;
pub use fallible::{Fallible, TryFold};
pub use iter::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator, IntoParallelRefMutIterator,
    ParallelIterator,
};
pub use producer::{Folder, Producer, ProducerCallback, bridge};
pub use simulta_core::CancelToken;
pub use sort::ParallelSliceMut;
pub use sources::{
    Chunks, ChunksMut, ParallelSlice, RangeIter, SliceIter, SliceIterMut, VecIntoIter, simd_lanes, simd_width_bytes,
};
