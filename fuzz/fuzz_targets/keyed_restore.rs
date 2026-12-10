// File: simulta/fuzz/fuzz_targets/keyed_restore.rs
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    simulta_pipeline::fuzzing::keyed_restore(data);
});
