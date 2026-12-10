// File: simulta/crates/simulta-core/src/topology.rs
//! CPU and NUMA topology discovery and thread pinning.
//!
//! TODO: Topology detection works correctly (nodes, distances, core kinds, affinity masks),
//! but the NUMA placement strategy built on it does not yet deliver consistent performance
//! gains in a work-stealing pool. See [`NumaPolicy`](crate::NumaPolicy) for details.

use std::collections::BTreeMap;

const MAX_CPU_ID: usize = 1 << 16;
const LOCAL_DISTANCE: u32 = 10;
const REMOTE_DISTANCE: u32 = 20;

/// Core class on heterogeneous (hybrid / big.LITTLE) processors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
pub enum CoreKind {
    /// Performance core (Intel P-core, ARM "big").
    Performance,
    /// Efficiency core (Intel E-core, ARM "LITTLE").
    Efficiency,
    /// No hybrid information: treated like a performance core.
    #[default]
    Unknown,
}

impl CoreKind {
    pub fn is_efficiency(self) -> bool {
        self == CoreKind::Efficiency
    }
}

/// A logical CPU the process is allowed to run on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Cpu {
    pub id: usize,
    /// Physical core id within its package, when known.
    pub core_id: Option<usize>,
    /// Physical package (socket) id, when known.
    pub package_id: Option<usize>,
    pub kind: CoreKind,
    /// Relative compute capacity (Linux `cpu_capacity`, 1024 = fastest), when known.
    pub capacity: Option<u32>,
}

impl Cpu {
    pub const fn logical(id: usize) -> Self {
        Cpu { id, core_id: None, package_id: None, kind: CoreKind::Unknown, capacity: None }
    }
}

/// A NUMA node and the allowed CPUs attached to it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NumaNode {
    /// Operating system node id.
    pub id: usize,
    pub cpus: Vec<Cpu>,
    /// Relative access distance to other nodes keyed by node id (10 = local).
    pub distances: BTreeMap<usize, u32>,
}

/// Machine topology restricted to the CPUs in the process affinity mask.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Topology {
    nodes: Vec<NumaNode>,
}

impl Topology {
    /// Detects the topology from the operating system. Falls back to a single node.
    pub fn detect() -> Self {
        let allowed = allowed_cpus();
        #[cfg(target_os = "linux")]
        if let Some(topology) = linux::detect(&allowed) {
            return topology;
        }
        #[cfg(all(target_os = "windows", target_pointer_width = "64"))]
        if let Some(topology) = windows::detect(&allowed) {
            return topology;
        }
        #[cfg(target_os = "macos")]
        if let Some(topology) = macos::detect(&allowed) {
            return topology;
        }
        Self::flat(allowed.into_iter().map(Cpu::logical).collect())
    }

    /// Single-node topology over `cpus`.
    pub fn flat(cpus: Vec<Cpu>) -> Self {
        Topology { nodes: vec![NumaNode { id: 0, cpus, distances: BTreeMap::new() }] }
    }

    /// Builds a topology from explicit nodes; empty nodes are dropped.
    pub fn from_nodes(mut nodes: Vec<NumaNode>) -> Self {
        nodes.retain(|n| !n.cpus.is_empty());
        nodes.sort_by_key(|n| n.id);
        if nodes.is_empty() {
            return Self::flat(Vec::new());
        }
        Topology { nodes }
    }

    /// Synthetic topology with `nodes` nodes of `cpus_per_node` logical CPUs each.
    ///
    /// CPU ids are sequential, so combine it with pinning disabled unless the ids exist.
    pub fn simulated(nodes: usize, cpus_per_node: usize) -> Self {
        let nodes = nodes.max(1);
        let list = (0..nodes)
            .map(|node| NumaNode {
                id: node,
                cpus: (0..cpus_per_node.max(1))
                    .map(|i| Cpu {
                        id: node * cpus_per_node.max(1) + i,
                        core_id: Some(i),
                        package_id: Some(node),
                        kind: CoreKind::Unknown,
                        capacity: None,
                    })
                    .collect(),
                distances: (0..nodes)
                    .map(|other| (other, if other == node { LOCAL_DISTANCE } else { REMOTE_DISTANCE }))
                    .collect(),
            })
            .collect();
        Topology { nodes: list }
    }

    /// Synthetic single-node hybrid topology: `performance` P-cores followed by
    /// `efficiency` E-cores (capacities 1024 and 512).
    pub fn simulated_hybrid(performance: usize, efficiency: usize) -> Self {
        let cpus = (0..performance + efficiency)
            .map(|id| {
                let efficient = id >= performance;
                Cpu {
                    id,
                    core_id: Some(id),
                    package_id: Some(0),
                    kind: if efficient { CoreKind::Efficiency } else { CoreKind::Performance },
                    capacity: Some(if efficient { 512 } else { 1024 }),
                }
            })
            .collect();
        Self::flat(cpus)
    }

    /// True when both performance and efficiency cores are present.
    pub fn is_hybrid(&self) -> bool {
        let mut kinds = self.nodes.iter().flat_map(|n| n.cpus.iter().map(|c| c.kind));
        kinds.clone().any(|k| k == CoreKind::Performance) && kinds.any(|k| k == CoreKind::Efficiency)
    }

    pub fn nodes(&self) -> &[NumaNode] {
        &self.nodes
    }

    pub fn num_cpus(&self) -> usize {
        self.nodes.iter().map(|n| n.cpus.len()).sum()
    }

    /// Distance between two node ids; defaults to 10 (same) or 20 (different).
    pub fn distance(&self, from: usize, to: usize) -> u32 {
        self.nodes.iter().find(|n| n.id == from).and_then(|n| n.distances.get(&to).copied()).unwrap_or(if from == to {
            LOCAL_DISTANCE
        } else {
            REMOTE_DISTANCE
        })
    }
}

/// Pins the calling thread to a logical CPU. Returns false if the OS refused.
pub fn pin_current_thread(cpu: usize) -> bool {
    core_affinity::set_for_current(core_affinity::CoreId { id: cpu })
}

/// Restricts the calling thread to a set of logical CPUs (one NUMA node). Returns false if
/// the set is empty, the platform is not supported, or the OS refused.
#[cfg(target_os = "linux")]
pub fn bind_current_thread_to_cpus(cpus: &[usize]) -> bool {
    let limit = 8 * std::mem::size_of::<libc::cpu_set_t>();
    if cpus.is_empty() || cpus.iter().any(|&c| c >= limit) {
        return false;
    }
    // SAFETY: `cpu_set_t` is a plain bitmask for which all-zero is a valid (empty) value.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    for &cpu in cpus {
        // SAFETY: `cpu` is below the bit capacity of `set`, checked above.
        unsafe { libc::CPU_SET(cpu, &mut set) };
    }
    // SAFETY: `set` is a valid, initialized `cpu_set_t` and the size passed matches it; pid 0
    // means the calling thread.
    unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &raw const set) == 0 }
}

/// Restricts the calling thread to a set of logical CPUs. Not supported on this platform.
#[cfg(not(target_os = "linux"))]
pub fn bind_current_thread_to_cpus(cpus: &[usize]) -> bool {
    let _ = cpus;
    false
}

fn allowed_cpus() -> Vec<usize> {
    match core_affinity::get_core_ids() {
        Some(ids) if !ids.is_empty() => {
            let mut ids: Vec<usize> = ids.into_iter().map(|c| c.id).filter(|&id| id < MAX_CPU_ID).collect();
            ids.sort_unstable();
            ids.dedup();
            ids
        }
        _ => (0..std::thread::available_parallelism().map_or(1, |n| n.get())).collect(),
    }
}

/// Parses a Linux cpulist such as `0-3,8,10-11`. Returns `None` on malformed input.
///
/// Memory is bounded by `MAX_CPU_ID` whatever the input: ids are collected in a bitmap, so
/// repeated or overlapping ranges do not grow the result.
pub fn parse_cpu_list(input: &str) -> Option<Vec<usize>> {
    let input = input.trim();
    if input.is_empty() {
        return Some(Vec::new());
    }
    let mut seen = vec![false; MAX_CPU_ID];
    for part in input.split(',') {
        let part = part.trim();
        let (lo, hi) = match part.split_once('-') {
            Some((lo, hi)) => (lo.trim().parse::<usize>().ok()?, hi.trim().parse::<usize>().ok()?),
            None => {
                let id = part.parse::<usize>().ok()?;
                (id, id)
            }
        };
        if lo > hi || hi >= MAX_CPU_ID {
            return None;
        }
        seen[lo..=hi].fill(true);
    }
    Some(seen.iter().enumerate().filter_map(|(id, &on)| on.then_some(id)).collect())
}

/// Parsed `GetLogicalProcessorInformationEx(RelationAll)` output (64-bit layout).
#[derive(Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(all(target_os = "windows", target_pointer_width = "64")), allow(dead_code))]
pub(crate) struct WindowsInfo {
    /// (node number, logical CPUs as `group * 64 + bit`)
    pub(crate) nodes: Vec<(usize, Vec<usize>)>,
    /// (efficiency class, logical CPUs) per physical core, in enumeration order.
    pub(crate) cores: Vec<(u8, Vec<usize>)>,
    /// Logical CPUs per package, in enumeration order.
    pub(crate) packages: Vec<Vec<usize>>,
}

const RELATION_PROCESSOR_CORE: u32 = 0;
const RELATION_NUMA_NODE: u32 = 1;
const RELATION_PROCESSOR_PACKAGE: u32 = 3;
/// `GROUP_AFFINITY` on 64-bit Windows: 8-byte mask, 2-byte group, 6 reserved bytes.
const GROUP_AFFINITY_SIZE: usize = 16;

fn read_u32(buf: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(buf.get(at..at + 4)?.try_into().ok()?))
}

fn read_u16(buf: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(buf.get(at..at + 2)?.try_into().ok()?))
}

/// CPUs in `count` `GROUP_AFFINITY` records starting at `at`.
fn group_cpus(record: &[u8], at: usize, count: usize) -> Option<Vec<usize>> {
    let mut cpus = Vec::new();
    for g in 0..count {
        let base = at + g * GROUP_AFFINITY_SIZE;
        let mask = u64::from_le_bytes(record.get(base..base + 8)?.try_into().ok()?);
        let group = usize::from(read_u16(record, base + 8)?);
        cpus.extend((0..64).filter(|bit| mask & (1u64 << bit) != 0).map(|bit| group * 64 + bit));
    }
    Some(cpus)
}

/// Parses the variable-size records of `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX`. Every read
/// is bounds-checked; `None` for malformed input.
#[cfg_attr(not(all(target_os = "windows", target_pointer_width = "64")), allow(dead_code))]
pub(crate) fn parse_windows_info(buf: &[u8]) -> Option<WindowsInfo> {
    let mut info = WindowsInfo::default();
    let mut offset = 0usize;
    while offset < buf.len() {
        let relationship = read_u32(buf, offset)?;
        let size = read_u32(buf, offset + 4)? as usize;
        if size < 8 || offset.checked_add(size)? > buf.len() {
            return None;
        }
        let record = &buf[offset + 8..offset + size];
        match relationship {
            RELATION_PROCESSOR_CORE | RELATION_PROCESSOR_PACKAGE => {
                // Flags u8, EfficiencyClass u8, Reserved [u8; 20], GroupCount u16, GroupMask[].
                let class = *record.get(1)?;
                let groups = usize::from(read_u16(record, 22)?);
                let cpus = group_cpus(record, 24, groups)?;
                if relationship == RELATION_PROCESSOR_CORE {
                    info.cores.push((class, cpus));
                } else {
                    info.packages.push(cpus);
                }
            }
            RELATION_NUMA_NODE => {
                // NodeNumber u32, Reserved [u8; 18], GroupCount u16 (0 means 1), GroupMask[].
                let node = read_u32(record, 0)? as usize;
                let groups = usize::from(read_u16(record, 22)?).max(1);
                info.nodes.push((node, group_cpus(record, 24, groups)?));
            }
            _ => {}
        }
        offset += size;
    }
    Some(info)
}

/// Topology from parsed Windows information, restricted to `allowed` CPUs.
#[cfg_attr(not(all(target_os = "windows", target_pointer_width = "64")), allow(dead_code))]
pub(crate) fn windows_topology(info: &WindowsInfo, allowed: &[usize]) -> Option<Topology> {
    let allowed: std::collections::BTreeSet<usize> = allowed.iter().copied().collect();
    let classes: std::collections::BTreeSet<u8> = info.cores.iter().map(|(c, _)| *c).collect();
    let hybrid = classes.len() > 1;
    let top = classes.iter().next_back().copied().unwrap_or(0);
    let mut core_of = BTreeMap::new();
    let mut kind_of = BTreeMap::new();
    for (core, (class, cpus)) in info.cores.iter().enumerate() {
        for &cpu in cpus {
            core_of.insert(cpu, core);
            let kind = match (hybrid, *class == top) {
                (false, _) => CoreKind::Unknown,
                (true, true) => CoreKind::Performance,
                (true, false) => CoreKind::Efficiency,
            };
            kind_of.insert(cpu, kind);
        }
    }
    let mut package_of = BTreeMap::new();
    for (package, cpus) in info.packages.iter().enumerate() {
        for &cpu in cpus {
            package_of.insert(cpu, package);
        }
    }
    let nodes: Vec<NumaNode> = info
        .nodes
        .iter()
        .map(|(id, cpus)| NumaNode {
            id: *id,
            cpus: cpus
                .iter()
                .filter(|c| allowed.contains(c))
                .map(|&id| Cpu {
                    id,
                    core_id: core_of.get(&id).copied(),
                    package_id: package_of.get(&id).copied(),
                    kind: kind_of.get(&id).copied().unwrap_or_default(),
                    capacity: None,
                })
                .collect(),
            distances: BTreeMap::new(),
        })
        .collect();
    let topology = Topology::from_nodes(nodes);
    (topology.num_cpus() > 0).then_some(topology)
}

#[cfg(all(target_os = "windows", target_pointer_width = "64"))]
mod windows {
    use super::{Topology, parse_windows_info, windows_topology};
    use windows_sys::Win32::System::SystemInformation::{GetLogicalProcessorInformationEx, RelationAll};

    pub(super) fn detect(allowed: &[usize]) -> Option<Topology> {
        let mut len: u32 = 0;
        // SAFETY: a null buffer with length 0 only queries the required size.
        unsafe { GetLogicalProcessorInformationEx(RelationAll, std::ptr::null_mut(), &raw mut len) };
        if len == 0 || len > (1 << 24) {
            return None;
        }
        // u64 storage keeps the records 8-byte aligned, as the API expects.
        let mut buf = vec![0u64; (len as usize).div_ceil(8)];
        // SAFETY: `buf` holds at least `len` writable bytes.
        let ok = unsafe { GetLogicalProcessorInformationEx(RelationAll, buf.as_mut_ptr().cast(), &raw mut len) };
        if ok == 0 {
            return None;
        }
        // SAFETY: the API wrote `len` bytes into `buf`, which is at least that long.
        let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), len as usize) };
        windows_topology(&parse_windows_info(bytes)?, allowed)
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use super::{CoreKind, Cpu, Topology};

    fn sysctl_u32(name: &std::ffi::CStr) -> Option<u32> {
        let mut value: i32 = 0;
        let mut size = std::mem::size_of::<i32>();
        // SAFETY: `name` is NUL-terminated; `value` and `size` describe a writable i32.
        let rc = unsafe {
            libc::sysctlbyname(name.as_ptr(), (&raw mut value).cast(), &raw mut size, std::ptr::null_mut(), 0)
        };
        (rc == 0 && size == std::mem::size_of::<i32>()).then(|| u32::try_from(value).ok()).flatten()
    }

    /// Apple silicon reports performance levels (0 = performance, 1 = efficiency) but not which
    /// logical CPU belongs to which, and macOS does not support pinning; CPUs are therefore
    /// classified by count only, which sizes pools filtered by core kind correctly.
    pub(super) fn detect(allowed: &[usize]) -> Option<Topology> {
        if sysctl_u32(c"hw.nperflevels")? < 2 {
            return None;
        }
        let performance = sysctl_u32(c"hw.perflevel0.logicalcpu")? as usize;
        let cpus = allowed
            .iter()
            .enumerate()
            .map(|(i, &id)| Cpu {
                kind: if i < performance { CoreKind::Performance } else { CoreKind::Efficiency },
                ..Cpu::logical(id)
            })
            .collect();
        Some(Topology::flat(cpus))
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::{CoreKind, Cpu, NumaNode, Topology, parse_cpu_list};
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs::{self, File};
    use std::io::Read;
    use std::path::Path;

    const SYSFS_NODE: &str = "/sys/devices/system/node";
    const SYSFS_CPU: &str = "/sys/devices/system/cpu";
    const MAX_FILE: u64 = 64 * 1024;

    fn read_small(path: &Path) -> Option<String> {
        let mut buf = String::new();
        File::open(path).ok()?.take(MAX_FILE).read_to_string(&mut buf).ok()?;
        Some(buf)
    }

    fn read_usize(path: &Path) -> Option<usize> {
        read_small(path)?.trim().parse().ok()
    }

    struct Hybrid {
        performance: BTreeSet<usize>,
        efficiency: BTreeSet<usize>,
    }

    /// Intel hybrid parts expose per-class PMU devices listing their CPUs.
    fn hybrid_lists() -> Hybrid {
        let read = |path: &str| -> BTreeSet<usize> {
            read_small(Path::new(path)).and_then(|s| parse_cpu_list(&s)).unwrap_or_default().into_iter().collect()
        };
        Hybrid { performance: read("/sys/devices/cpu_core/cpus"), efficiency: read("/sys/devices/cpu_atom/cpus") }
    }

    fn cpu_info(id: usize, hybrid: &Hybrid) -> Cpu {
        let cpu_dir = Path::new(SYSFS_CPU).join(format!("cpu{id}"));
        let base = cpu_dir.join("topology");
        let kind = if hybrid.performance.contains(&id) {
            CoreKind::Performance
        } else if hybrid.efficiency.contains(&id) {
            CoreKind::Efficiency
        } else {
            CoreKind::Unknown
        };
        Cpu {
            id,
            core_id: read_usize(&base.join("core_id")),
            package_id: read_usize(&base.join("physical_package_id")),
            kind,
            capacity: read_usize(&cpu_dir.join("cpu_capacity")).and_then(|c| u32::try_from(c).ok()),
        }
    }

    /// Without hybrid PMU lists, asymmetric `cpu_capacity` values (ARM big.LITTLE)
    /// classify cores: the highest capacity is performance, everything else efficiency.
    fn classify_by_capacity(nodes: &mut [NumaNode]) {
        let all = || nodes.iter().flat_map(|n| n.cpus.iter());
        if all().any(|c| c.kind != CoreKind::Unknown) {
            return;
        }
        let caps: BTreeSet<u32> = all().filter_map(|c| c.capacity).collect();
        let Some(&max) = caps.last() else { return };
        if caps.len() < 2 {
            return;
        }
        for cpu in nodes.iter_mut().flat_map(|n| n.cpus.iter_mut()) {
            if let Some(cap) = cpu.capacity {
                cpu.kind = if cap == max { CoreKind::Performance } else { CoreKind::Efficiency };
            }
        }
    }

    pub(super) fn detect(allowed: &[usize]) -> Option<Topology> {
        let allowed: BTreeSet<usize> = allowed.iter().copied().collect();
        let hybrid = hybrid_lists();
        let mut raw: Vec<(usize, Vec<usize>, Vec<u32>)> = Vec::new();

        for entry in fs::read_dir(SYSFS_NODE).ok()?.flatten() {
            let name = entry.file_name();
            let Some(id) = name.to_str().and_then(|n| n.strip_prefix("node")).and_then(|n| n.parse::<usize>().ok())
            else {
                continue;
            };
            let path = entry.path();
            let Some(cpus) = read_small(&path.join("cpulist")).and_then(|s| parse_cpu_list(&s)) else {
                continue;
            };
            let distances = read_small(&path.join("distance"))
                .map(|s| s.split_whitespace().filter_map(|d| d.parse::<u32>().ok()).collect())
                .unwrap_or_default();
            raw.push((id, cpus, distances));
        }
        if raw.is_empty() {
            return None;
        }
        raw.sort_by_key(|(id, _, _)| *id);
        let ids: Vec<usize> = raw.iter().map(|(id, _, _)| *id).collect();

        let mut assigned = BTreeSet::new();
        let mut nodes: Vec<NumaNode> = raw
            .into_iter()
            .map(|(id, cpus, distances)| {
                let cpus: Vec<Cpu> = cpus
                    .into_iter()
                    .filter(|c| allowed.contains(c))
                    .inspect(|c| {
                        assigned.insert(*c);
                    })
                    .map(|c| cpu_info(c, &hybrid))
                    .collect();
                let distances: BTreeMap<usize, u32> = ids.iter().copied().zip(distances).collect();
                NumaNode { id, cpus, distances }
            })
            .collect();

        let orphans: Vec<Cpu> = allowed.difference(&assigned).copied().map(|c| cpu_info(c, &hybrid)).collect();
        if !orphans.is_empty() {
            nodes[0].cpus.extend(orphans);
            nodes[0].cpus.sort_by_key(|c| c.id);
        }
        classify_by_capacity(&mut nodes);
        Some(Topology::from_nodes(nodes))
    }
}

#[cfg(test)]
mod windows_tests {
    use super::*;

    fn group(mask: u64, group: u16) -> Vec<u8> {
        let mut g = mask.to_le_bytes().to_vec();
        g.extend_from_slice(&group.to_le_bytes());
        g.extend_from_slice(&[0; 6]);
        g
    }

    fn core_record(relationship: u32, class: u8, groups: &[Vec<u8>]) -> Vec<u8> {
        let mut body = vec![0u8; 24];
        body[1] = class;
        body[22..24].copy_from_slice(&(groups.len() as u16).to_le_bytes());
        for g in groups {
            body.extend_from_slice(g);
        }
        let mut rec = relationship.to_le_bytes().to_vec();
        rec.extend_from_slice(&((body.len() + 8) as u32).to_le_bytes());
        rec.extend(body);
        rec
    }

    fn node_record(node: u32, groups: &[Vec<u8>]) -> Vec<u8> {
        let mut body = vec![0u8; 24];
        body[0..4].copy_from_slice(&node.to_le_bytes());
        body[22..24].copy_from_slice(&(groups.len() as u16).to_le_bytes());
        for g in groups {
            body.extend_from_slice(g);
        }
        let mut rec = 1u32.to_le_bytes().to_vec();
        rec.extend_from_slice(&((body.len() + 8) as u32).to_le_bytes());
        rec.extend(body);
        rec
    }

    #[test]
    fn hybrid_two_node_machine() {
        // Node 0: CPUs 0-3 (two P-cores with SMT); node 1: CPUs 4-5 (two E-cores).
        let mut buf = Vec::new();
        buf.extend(core_record(0, 1, &[group(0b0011, 0)]));
        buf.extend(core_record(0, 1, &[group(0b1100, 0)]));
        buf.extend(core_record(0, 0, &[group(0b01_0000, 0)]));
        buf.extend(core_record(0, 0, &[group(0b10_0000, 0)]));
        buf.extend(core_record(3, 0, &[group(0b11_1111, 0)]));
        buf.extend(node_record(0, &[group(0b1111, 0)]));
        buf.extend(node_record(1, &[group(0b11_0000, 0)]));
        buf.extend(core_record(2, 0, &[group(0b1, 0)])); // a cache record, ignored
        let info = parse_windows_info(&buf).expect("parse");
        assert_eq!(info.cores.len(), 4);
        let topo = windows_topology(&info, &[0, 1, 2, 3, 4, 5]).expect("topology");
        assert_eq!(topo.nodes().len(), 2);
        assert!(topo.is_hybrid());
        let node1 = &topo.nodes()[1];
        assert!(node1.cpus.iter().all(|c| c.kind == CoreKind::Efficiency));
        assert_eq!(topo.nodes()[0].cpus[1].core_id, Some(0), "SMT siblings share a core");
        assert_eq!(topo.nodes()[0].cpus[0].package_id, Some(0));
        let restricted = windows_topology(&info, &[4]).expect("restricted");
        assert_eq!(restricted.num_cpus(), 1);
    }

    #[test]
    fn processor_groups_and_malformed_input() {
        let buf = node_record(0, &[group(0b1, 0), group(0b1, 1)]);
        let info = parse_windows_info(&buf).expect("parse");
        assert_eq!(info.nodes[0].1, vec![0, 64]);
        assert!(parse_windows_info(&buf[..buf.len() - 1]).is_none(), "truncated record");
        let mut bad = buf.clone();
        bad[4..8].copy_from_slice(&4u32.to_le_bytes());
        assert!(parse_windows_info(&bad).is_none(), "size smaller than the header");
        assert_eq!(parse_windows_info(&[]), Some(WindowsInfo::default()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cpu_lists() {
        assert_eq!(parse_cpu_list("0-3,8,10-11\n"), Some(vec![0, 1, 2, 3, 8, 10, 11]));
        assert_eq!(parse_cpu_list(""), Some(vec![]));
        assert_eq!(parse_cpu_list("3-1"), None);
        assert_eq!(parse_cpu_list("a"), None);
        assert_eq!(parse_cpu_list("0-999999"), None);
    }

    #[test]
    fn detect_returns_cpus() {
        assert!(Topology::detect().num_cpus() >= 1);
    }

    #[test]
    fn simulated_hybrid() {
        let t = Topology::simulated_hybrid(2, 4);
        assert!(t.is_hybrid());
        assert_eq!(t.nodes()[0].cpus.iter().filter(|c| c.kind.is_efficiency()).count(), 4);
        assert!(!Topology::simulated(1, 4).is_hybrid());
    }

    #[test]
    fn simulated_distances() {
        let t = Topology::simulated(2, 4);
        assert_eq!(t.num_cpus(), 8);
        assert_eq!(t.distance(0, 0), 10);
        assert_eq!(t.distance(0, 1), 20);
    }
}
