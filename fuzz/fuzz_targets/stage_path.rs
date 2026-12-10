// File: simulta/fuzz/fuzz_targets/stage_path.rs
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    simulta_pipeline::fuzzing::stage_path(data);
});
