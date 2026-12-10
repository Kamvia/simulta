// File: simulta/crates/simulta-core/src/fuzzing.rs
//! Parser entry points for fuzzing. Enabled by the `fuzzing` feature; not a public API.

use crate::topology::{parse_cpu_list, parse_windows_info, windows_topology};

/// Parses `data` as `GetLogicalProcessorInformationEx` output and builds a topology from it.
/// Must never panic; every CPU in the result must come from the parsed records.
pub fn windows_info(data: &[u8]) {
    let Some(info) = parse_windows_info(data) else { return };
    let mut allowed: Vec<usize> = info
        .cores
        .iter()
        .flat_map(|(_, cpus)| cpus.iter().copied())
        .chain(info.nodes.iter().flat_map(|(_, cpus)| cpus.iter().copied()))
        .collect();
    allowed.sort_unstable();
    allowed.dedup();
    allowed.truncate(4096);
    if let Some(topology) = windows_topology(&info, &allowed) {
        for cpu in topology.nodes().iter().flat_map(|n| n.cpus.iter()) {
            assert!(allowed.binary_search(&cpu.id).is_ok(), "cpu {} not in the parsed records", cpu.id);
        }
    }
}

/// Parses `data` as a Linux cpulist (`0-3,8,10-11`). Must never panic or allocate without bound.
pub fn cpu_list(data: &[u8]) {
    let Ok(text) = std::str::from_utf8(data) else { return };
    if let Some(cpus) = parse_cpu_list(text) {
        assert!(cpus.windows(2).all(|w| w[0] < w[1]), "cpu list not sorted and deduplicated");
    }
}
