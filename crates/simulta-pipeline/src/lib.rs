// File: simulta/crates/simulta-pipeline/src/lib.rs
//! Streaming dataflow pipelines.
//!
//! Each stage runs on dedicated threads connected by bounded channels, so a slow stage
//! applies backpressure upstream instead of growing memory. Stages can be stateful
//! (windowing, downsampling, batching), replicated (`par_map`, optionally order-preserving)
//! and pinned to specific CPUs, e.g. cores of one NUMA node.

mod builder;
mod emitter;
mod error;
pub mod event;
#[cfg(feature = "fuzzing")]
#[doc(hidden)]
pub mod fuzzing;
mod operator;
mod stats;

pub use builder::{Pipeline, PipelineBuilder, PipelineHandle, ReadyPipeline};
pub use emitter::Emitter;
pub use error::PipelineError;
pub use event::{
    Barrier, CheckpointStore, CommittedCheckpoint, DirCheckpointStore, Element, EventStats, KeyedContext, KeyedProcess,
    MemoryCheckpointStore, StateCodec, Window,
};
pub use operator::{Batch, Downsample, Operator, Stateful};
pub use stats::{PipelineReport, StageSnapshot};
