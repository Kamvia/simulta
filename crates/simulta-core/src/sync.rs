// File: simulta/crates/simulta-core/src/sync.rs
//! Synchronization primitives used by the protocols that are model-checked with loom.
//! Built with `--cfg loom`, these resolve to loom's instrumented types.

#[cfg(loom)]
pub(crate) use loom::sync::atomic;
#[cfg(loom)]
pub(crate) use loom::sync::{Condvar, Mutex, MutexGuard};
#[cfg(not(loom))]
pub(crate) use std::sync::atomic;
#[cfg(not(loom))]
pub(crate) use std::sync::{Condvar, Mutex, MutexGuard};
