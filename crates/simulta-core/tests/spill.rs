// File: simulta/crates/simulta-core/tests/spill.rs
//! Spill files.

use std::io::{ErrorKind, Read, Write};

use simulta_core::{SpillManager, ThreadPoolBuilder, current_spill_manager, topology::Topology};

#[test]
fn files_round_trip_and_clean_up() {
    let manager = SpillManager::temp(None).expect("spill dir");
    let dir = manager.dir().to_path_buf();
    assert!(dir.is_dir());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&dir).expect("meta").permissions().mode() & 0o777, 0o700);
    }
    let mut file = manager.create("sort-run/../x").expect("create");
    assert!(file.path().starts_with(&dir), "purpose cannot escape the directory");
    let payload: Vec<u8> = (0..100_000u32).flat_map(u32::to_le_bytes).collect();
    file.write_all(&payload).expect("write");
    assert_eq!(manager.used_bytes(), payload.len() as u64);
    let path = file.path().to_path_buf();
    let mut reader = file.into_reader().expect("reader");
    let mut back = Vec::new();
    reader.read_to_end(&mut back).expect("read");
    assert_eq!(back, payload);
    drop(reader);
    assert!(!path.exists(), "dropped spill files are deleted");
    assert_eq!(manager.used_bytes(), 0);
    assert_eq!(manager.spilled_bytes(), payload.len() as u64);
    drop(manager);
    assert!(!dir.exists(), "the directory goes with the manager");
}

#[test]
fn quota_is_enforced() {
    let manager = SpillManager::temp(Some(1_000)).expect("spill dir");
    let mut a = manager.create("a").expect("create");
    a.write_all(&[0u8; 800]).expect("fits");
    let mut b = manager.create("b").expect("create");
    let err = b.write_all(&[0u8; 300]).expect_err("over quota");
    assert_eq!(err.kind(), ErrorKind::StorageFull);
    drop(a);
    b.write_all(&[0u8; 300]).expect("fits after the first file is gone");
    assert_eq!(manager.peak_bytes(), 800);
}

#[test]
fn arenas_expose_their_spill_manager() {
    let pool = ThreadPoolBuilder::new().num_threads(2).topology(Topology::simulated(1, 2)).build().expect("pool");
    let manager = SpillManager::temp(Some(1 << 20)).expect("spill dir");
    let arena = pool.arena_builder(2).spill(manager.clone()).build();
    let dir = arena.install(|| current_spill_manager().expect("inside arena").dir().to_path_buf());
    assert_eq!(dir, manager.dir());
    assert!(pool.install(current_spill_manager).is_none());
}
