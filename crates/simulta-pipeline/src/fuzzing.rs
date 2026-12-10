// File: simulta/crates/simulta-pipeline/src/fuzzing.rs
//! Checkpoint decoding entry points for fuzzing. Enabled by the `fuzzing` feature; not a
//! public API.

use std::collections::{BTreeSet, HashMap};
use std::path::{Component, Path};
use std::sync::Arc;

use crate::event::{DirCheckpointStore, EventStats, KeyedOp, KeyedProcess};

type Op = KeyedOp<u64, u64, u64, u64>;

fn op() -> Op {
    let codec = (
        |k: &u64, s: &u64| {
            let mut b = k.to_le_bytes().to_vec();
            b.extend_from_slice(&s.to_le_bytes());
            b
        },
        |b: &[u8]| {
            let k = u64::from_le_bytes(b.get(..8)?.try_into().ok()?);
            let s = u64::from_le_bytes(b.get(8..16)?.try_into().ok()?);
            (b.len() == 16).then_some((k, s))
        },
    );
    KeyedOp {
        def: KeyedProcess::new(|t: &u64| *t, |_| 0, |_, _, _, _, _| {}).checkpointed(codec),
        state: HashMap::new(),
        timers: BTreeSet::new(),
        watermark: i64::MIN,
        stage: "fuzz".to_owned(),
        store: None,
        stats: Arc::new(EventStats::default()),
    }
}

/// Restores a keyed-state snapshot from untrusted bytes. Malformed input must be rejected
/// without panicking and without partially restoring; accepted input must round-trip.
pub fn keyed_restore(data: &[u8]) {
    let mut first = op();
    if first.restore(data).is_none() {
        assert!(first.state.is_empty() && first.timers.is_empty(), "partial restore");
        return;
    }
    let codec = first.def.codec.clone().expect("checkpointed");
    let encoded = first.encode(codec.as_ref());
    let mut second = op();
    assert!(second.restore(&encoded).is_some(), "re-encoded snapshot rejected");
    assert_eq!(first.watermark, second.watermark);
    assert_eq!(first.state, second.state);
    assert_eq!(first.timers, second.timers);
}

/// Maps an untrusted stage name to a snapshot path. An accepted name must stay a single
/// normal file name inside the checkpoint directory.
pub fn stage_path(data: &[u8]) {
    let Some((id, stage)) = data.split_first_chunk::<8>() else { return };
    let Ok(stage) = std::str::from_utf8(stage) else { return };
    let store = DirCheckpointStore { dir: Path::new("/checkpoints").to_path_buf() };
    let Some(path) = store.snapshot_path(u64::from_le_bytes(*id), stage) else { return };
    let relative = path.strip_prefix(&store.dir).expect("snapshot outside the checkpoint directory");
    let mut parts = relative.components();
    assert!(matches!(parts.next(), Some(Component::Normal(_))), "not a plain file name: {relative:?}");
    assert!(parts.next().is_none(), "nested path: {relative:?}");
}
