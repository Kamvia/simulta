// File: simulta/crates/simulta-core/src/spawn.rs
use crate::registry::{self, Priority};

/// Spawns a detached job on the current pool (or the global pool).
///
/// Panics inside the job are caught and passed to the pool's panic handler.
pub fn spawn<F>(func: F)
where
    F: FnOnce() + Send + 'static,
{
    registry::current_or_global().spawn(Priority::Normal, None, func);
}

/// Spawns a detached job into a specific priority lane.
pub fn spawn_with<F>(priority: Priority, func: F)
where
    F: FnOnce() + Send + 'static,
{
    registry::current_or_global().spawn(priority, None, func);
}

/// Spawns a detached job onto the lanes of a NUMA node index of the current pool.
pub fn spawn_on_node<F>(node: usize, priority: Priority, func: F)
where
    F: FnOnce() + Send + 'static,
{
    registry::current_or_global().spawn(priority, Some(node), func);
}
