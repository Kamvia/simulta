// File: simulta/fuzz/fuzz_targets/cpu_list.rs
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    simulta_core::fuzzing::cpu_list(data);
});
