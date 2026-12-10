// File: simulta/crates/simulta-iter/src/sources/mod.rs
mod chunks;
mod range;
mod slice;
mod vec;

pub(crate) use chunks::simd_chunk_size;
pub use chunks::{Chunks, ChunksMut, ParallelSlice, simd_lanes, simd_width_bytes};
pub use range::RangeIter;
pub use slice::{SliceIter, SliceIterMut};
pub use vec::VecIntoIter;
