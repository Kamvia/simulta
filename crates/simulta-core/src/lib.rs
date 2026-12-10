// File: simulta/crates/simulta-core/src/lib.rs
//! Work-stealing compute runtime.
//!
//! Drop-in replacement for the fork-join core of rayon (`join`, `scope`, `spawn`,
//! `ThreadPool`, `ThreadPoolBuilder`) with NUMA-aware placement, distance-ordered
//! stealing, priority lanes with starvation protection, configurable idle policy
//! (spin / yield / park), cooperative cancellation and built-in metrics.

mod arena;
mod batch;
mod budget;
mod cancel;
#[cfg(feature = "config")]
mod config;
#[cfg(feature = "fuzzing")]
#[doc(hidden)]
pub mod fuzzing;
pub mod graph;
mod job;
mod join;
mod latch;
mod metrics;
mod pool;
pub mod profile;
mod registry;
pub mod schedule;
mod scope;
mod sleep;
mod spawn;
pub mod spill;
mod sync;
pub mod topology;
mod unwind;
mod worker_local;

pub use arena::{
    Arena, ArenaBuilder, ArenaHandle, ArenaLabelError, ArenaLink, ArenaPolicy, ArenaSnapshot, ArenaUsage, CpuClock,
    WeakArena, current_arena_extension, current_cancel_token, current_spill_manager,
};
pub use batch::{Affinity, batch, batch_affine, batch_chunks, batch_reduce};
pub use budget::{MemoryBudget, MemoryExceeded, Reservation, current_memory_budget};
pub use cancel::{CancelReason, CancelToken, Cancelled, CancelledFuture};
#[cfg(feature = "config")]
pub use config::{IdleProfile, NumaMode, PoolConfig};
pub use graph::{Executable, Graph, GraphError, Subflow, TaskId};
pub use join::{FnContext, join, join_context};
pub use metrics::{LatencySnapshot, PoolMetrics, WorkerMetrics, arenas_to_prometheus};
pub use pool::{
    BuildError, CoreFilter, IdleConfig, NumaPolicy, PlacementStrategy, ThreadPool, ThreadPoolBuilder, WorkerPlacement,
    broadcast, current_node, current_num_threads, current_thread_has_pending_tasks, current_thread_index,
    global_metrics, max_num_threads, spawn_broadcast, spawn_fifo, yield_local, yield_now,
};
pub use profile::{OperatorSnapshot, Profile, current_profile};
pub use registry::{
    BroadcastContext, Priority, ThreadBuilder, WorkerHandle, Yield, blocking, current_worker, help_until, isolate,
};
pub use scope::{
    Scope, ScopeBuilder, ScopeFifo, in_place_scope, in_place_scope_fifo, scope, scope_fifo, scope_with_cancel,
};
pub use spawn::{spawn, spawn_on_node, spawn_with};
pub use spill::{SharedSpillFile, SpillCipher, SpillFile, SpillManager, SpillReader, SpillWriter};
pub use unwind::panic_message;
pub use worker_local::{WorkerLocal, WorkerLocalError};
