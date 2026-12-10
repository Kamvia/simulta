// File: simulta/crates/simulta-iter/src/prelude.rs
pub use crate::bridge::{ParallelBridge, ParallelExtend};
pub use crate::collect::FromParallelIterator;
pub use crate::fallible::Fallible;
pub use crate::iter::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator, IntoParallelRefMutIterator,
    ParallelIterator,
};
pub use crate::sort::ParallelSliceMut;
pub use crate::sources::ParallelSlice;
