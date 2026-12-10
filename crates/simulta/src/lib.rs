// File: simulta/crates/simulta/src/lib.rs
//! Production-grade data parallelism.
//!
//! Migrating from rayon is usually a one-line change:
//! `use rayon::prelude::*;` becomes `use simulta::prelude::*;`. For all of rayon unchanged,
//! including third-party crates, patch `rayon` and `rayon-core` to the crates in `compat/`.

pub use simulta_core::{
    Affinity, Arena, ArenaBuilder, ArenaLabelError, ArenaUsage, BuildError, CancelToken, CoreFilter, CpuClock,
    FnContext, IdleConfig, LatencySnapshot, NumaPolicy, PlacementStrategy, PoolMetrics, Priority, Scope, ThreadPool,
    ThreadPoolBuilder, WorkerHandle, WorkerMetrics, WorkerPlacement, batch, batch_affine, batch_chunks, batch_reduce,
    blocking, current_node, current_num_threads, current_thread_index, current_worker, global_metrics, graph,
    help_until, isolate, join, join_context, panic_message, scope, scope_with_cancel, spawn, spawn_on_node, spawn_with,
    topology,
};
pub use simulta_core::{
    ArenaHandle, ArenaLink, ArenaPolicy, SharedSpillFile, SpillCipher, SpillWriter, WeakArena, arenas_to_prometheus,
    current_arena_extension,
};
pub use simulta_core::{
    ArenaSnapshot, CancelReason, Cancelled, MemoryBudget, MemoryExceeded, OperatorSnapshot, Profile, Reservation,
    SpillFile, SpillManager, SpillReader, WorkerLocal, WorkerLocalError, current_cancel_token, current_memory_budget,
    current_profile, current_spill_manager, profile, spill,
};
pub use simulta_core::{
    BroadcastContext, ScopeBuilder, ScopeFifo, ThreadBuilder, Yield, broadcast, current_thread_has_pending_tasks,
    in_place_scope, in_place_scope_fifo, max_num_threads, scope_fifo, spawn_broadcast, spawn_fifo, yield_local,
    yield_now,
};

#[cfg(feature = "config")]
pub use simulta_core::{IdleProfile, NumaMode, PoolConfig};

/// Parallel iterator traits and adapters.
pub mod iter {
    pub use simulta_iter::*;
}

/// Bridge to async executors.
#[cfg(feature = "async")]
pub mod task {
    pub use simulta_async::*;
}

/// Streaming dataflow pipelines.
#[cfg(feature = "pipeline")]
pub mod pipeline {
    pub use simulta_pipeline::*;
}

/// Morsel-driven parallel Arrow kernels.
#[cfg(feature = "arrow")]
pub mod arrow {
    pub use simulta_arrow::*;
}

pub mod prelude {
    pub use simulta_iter::prelude::*;
}

/// Compiles and runs every Rust example in the repository README as a doc test.
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
pub struct ReadmeDoctests;
