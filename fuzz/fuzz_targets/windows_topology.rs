// File: simulta/fuzz/fuzz_targets/windows_topology.rs
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    simulta_core::fuzzing::windows_info(data);
});
