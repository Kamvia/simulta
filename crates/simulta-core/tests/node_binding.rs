// File: simulta/crates/simulta-core/tests/node_binding.rs
//! Unpinned workers of a multi-node pool are bound to their node's CPUs (Linux).
#![cfg(target_os = "linux")]

use simulta_core::topology::Topology;
use simulta_core::{NumaPolicy, ThreadPoolBuilder};

fn current_cpus() -> Vec<usize> {
    // SAFETY: an all-zero `cpu_set_t` is a valid empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: `set` is valid for writes of the size passed; pid 0 is the calling thread.
    let rc = unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &raw mut set) };
    assert_eq!(rc, 0, "sched_getaffinity failed");
    // SAFETY: `set` was initialized by the kernel above.
    (0..64).filter(|&c| unsafe { libc::CPU_ISSET(c, &set) }).collect()
}

fn two_cpus_available() -> bool {
    let cpus = current_cpus();
    cpus.contains(&0) && cpus.contains(&1)
}

#[test]
fn workers_are_bound_to_their_node() {
    if !two_cpus_available() {
        eprintln!("skipped: needs CPUs 0 and 1");
        return;
    }
    // Node 0 = CPU 0, node 1 = CPU 1.
    let pool = ThreadPoolBuilder::new().topology(Topology::simulated(2, 1)).num_threads(2).build().unwrap();
    let placements = pool.placements();
    for (index, cpus) in pool.broadcast(|ctx| (ctx.index(), current_cpus())) {
        let node = placements.iter().find(|p| p.index == index).expect("placement").numa_node_id;
        assert_eq!(cpus, vec![node], "worker {index} bound to its node's CPU");
    }
}

#[test]
fn numa_disabled_leaves_affinity_alone() {
    if !two_cpus_available() {
        eprintln!("skipped: needs CPUs 0 and 1");
        return;
    }
    let before = current_cpus();
    let pool = ThreadPoolBuilder::new()
        .topology(Topology::simulated(2, 1))
        .numa(NumaPolicy::Disabled)
        .num_threads(2)
        .build()
        .unwrap();
    for (_, cpus) in pool.broadcast(|ctx| (ctx.index(), current_cpus())) {
        assert_eq!(cpus, before);
    }
}
