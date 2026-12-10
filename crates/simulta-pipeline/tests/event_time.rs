// File: simulta/crates/simulta-pipeline/tests/event_time.rs
//! Event time, watermarks, keyed state, windows and checkpoint/restore.

use std::collections::BTreeMap;
use std::sync::Arc;

use simulta_pipeline::{
    CheckpointStore, DirCheckpointStore, Element, KeyedProcess, MemoryCheckpointStore, Pipeline, PipelineError, Window,
};

#[derive(Debug, Clone, PartialEq)]
struct Trade {
    ts: i64,
    symbol: u8,
    qty: i64,
}

/// Mostly increasing timestamps with bounded disorder (up to 40 ms back).
fn trades(n: usize) -> Vec<Trade> {
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let jitter = (s % 41) as i64;
            Trade { ts: (i as i64) * 10 - jitter, symbol: (s >> 20) as u8 % 4, qty: (s >> 32) as i64 % 100 }
        })
        .collect()
}

#[test]
fn tumbling_windows_match_a_batch_computation() {
    let input = trades(5_000);
    let mut expected: BTreeMap<(u8, i64), i64> = BTreeMap::new();
    for t in &input {
        *expected.entry((t.symbol, t.ts.div_euclid(1_000) * 1_000)).or_default() += t.qty;
    }

    let (windows, stats) = Pipeline::new("windows")
        .source("src", input)
        .event_time("ts", |t: &Trade| t.ts, 50, 0)
        .tumbling_window("sum_1s", 1_000, |t: &Trade| t.symbol, || 0i64, |acc, t| *acc += t.qty);
    let (ready, rx) = windows.complete_checkpoints("out").0.output();
    let handle = ready.run().expect("run");
    let mut actual: BTreeMap<(u8, i64), i64> = BTreeMap::new();
    for (ts, w) in rx {
        let w: Window<u8, i64> = w;
        assert_eq!(ts, w.end - 1);
        assert_eq!(w.end - w.start, 1_000);
        assert!(actual.insert((w.key, w.start), w.value).is_none(), "window emitted twice");
    }
    handle.join().expect("join");
    assert_eq!(stats.late_events(), 0, "disorder stays within the allowed lateness");
    assert_eq!(actual, expected);
}

#[test]
fn late_events_are_counted_and_dropped() {
    let mut input = trades(1_000);
    // A straggler far behind the watermark.
    input.insert(900, Trade { ts: 5, symbol: 1, qty: 1_000_000 });
    let (windows, stats) = Pipeline::new("late")
        .source("src", input)
        .event_time("ts", |t: &Trade| t.ts, 50, 0)
        .tumbling_window("sum", 1_000, |t: &Trade| t.symbol, || 0i64, |acc, t| *acc += t.qty);
    let (ready, rx) = windows.complete_checkpoints("out").0.output();
    let handle = ready.run().expect("run");
    let total: i64 = rx.iter().map(|(_, w)| w.value).sum();
    handle.join().expect("join");
    assert_eq!(stats.late_events(), 1);
    assert!(total < 1_000_000, "late event must not be counted");
}

#[test]
fn timers_fire_when_the_watermark_passes() {
    // Emit each symbol's quantity sum 100 ms after its first trade.
    let def = KeyedProcess::new(
        |t: &Trade| t.symbol,
        |_| (0i64, false),
        |_sym, state: &mut (i64, bool), ts, t: Trade, ctx| {
            if !state.1 {
                state.1 = true;
                ctx.set_timer(ts + 100);
            }
            state.0 += t.qty;
        },
    )
    .on_timer(|sym, state, t, ctx| {
        ctx.emit(t, (*sym, state.0));
        ctx.clear_state();
    });
    let input: Vec<Trade> = (0..400).map(|i| Trade { ts: i * 2, symbol: (i % 2) as u8, qty: 1 }).collect();
    let (keyed, _) = Pipeline::new("timers")
        .source("src", input)
        .event_time("ts", |t: &Trade| t.ts, 0, 0)
        .keyed_process("burst", def);
    let (ready, rx) = keyed.complete_checkpoints("out").0.output();
    let handle = ready.run().expect("run");
    let fired: Vec<(i64, (u8, i64))> = rx.iter().collect();
    handle.join().expect("join");
    // Every symbol fires once per 100 ms burst: timers at 100 and 101 fire with ~50 trades each,
    // then new state starts at the next trade.
    assert!(fired.len() >= 6, "{fired:?}");
    let total: i64 = fired.iter().map(|(_, (_, n))| n).sum();
    assert_eq!(total, 400, "every trade lands in exactly one burst");
    assert!(fired.windows(2).all(|w| w[0].0 <= w[1].0), "timers fire in event-time order");
}

type Sums = BTreeMap<u64, (u8, i64)>;

/// Running quantity per symbol, emitted per trade with the trade's source offset.
fn running_sums(
    store: Arc<dyn CheckpointStore>,
    input: Vec<Trade>,
    crash_at: Option<u64>,
) -> (Result<(), String>, Sums) {
    let def = KeyedProcess::new(
        |t: &(u64, Trade)| t.1.symbol,
        |_| 0i64,
        |sym, sum: &mut i64, ts, t: (u64, Trade), ctx| {
            *sum += t.1.qty;
            ctx.emit(ts, (t.0, *sym, *sum));
        },
    )
    .checkpointed((
        |sym: &u8, sum: &i64| {
            let mut b = vec![*sym];
            b.extend_from_slice(&sum.to_le_bytes());
            b
        },
        |b: &[u8]| (b.len() == 9).then(|| (b[0], i64::from_le_bytes(b[1..].try_into().expect("8 bytes")))),
    ));
    let committed = Arc::clone(&store);
    let source = Pipeline::new("ckpt").checkpoint_store(store).resumable_source("src", move |offset| {
        input.into_iter().enumerate().skip(offset as usize).map(move |(i, t)| {
            if Some(i as u64) == crash_at {
                // The source can outrun the commit stage; crash only once a checkpoint is durable,
                // so the restart tests do not depend on thread scheduling.
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                while committed.latest().is_none() && std::time::Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                panic!("simulated crash");
            }
            (i as u64, t)
        })
    });
    let (keyed, _) = source.event_time("ts", |t: &(u64, Trade)| t.1.ts, 50, 100).keyed_process("sums", def);
    let (ready, rx) = keyed.complete_checkpoints("commit").0.output();
    let handle = ready.run().expect("run");
    let out: Sums = rx.iter().map(|(_, (offset, sym, sum))| (offset, (sym, sum))).collect();
    (handle.join().map(|_| ()).map_err(|e| e.to_string()), out)
}

#[test]
fn restart_resumes_from_the_last_committed_checkpoint() {
    let input = trades(2_000);
    let (ok, reference) = running_sums(Arc::new(MemoryCheckpointStore::new()), input.clone(), None);
    ok.expect("reference run");
    assert_eq!(reference.len(), 2_000);

    let store: Arc<dyn CheckpointStore> = Arc::new(MemoryCheckpointStore::new());
    let (crashed, _) = running_sums(Arc::clone(&store), input.clone(), Some(1_234));
    assert!(crashed.expect_err("crash").contains("simulated crash"));
    let committed = store.latest().expect("checkpoints committed before the crash");
    assert!(committed.offset > 0 && committed.offset <= 1_234 && committed.offset.is_multiple_of(100), "{committed:?}");

    let (ok, resumed) = running_sums(Arc::clone(&store), input, None);
    ok.expect("resumed run");
    assert_eq!(resumed.keys().next().copied(), Some(committed.offset), "source resumed at the checkpoint");
    for (offset, value) in &resumed {
        assert_eq!(Some(value), reference.get(offset), "state differs at offset {offset}");
    }
    assert_eq!(resumed.len() as u64, 2_000 - committed.offset);
}

#[test]
fn directory_store_survives_restarts_and_rejects_corruption() {
    let dir = std::env::temp_dir().join(format!("simulta-ckpt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let input = trades(1_000);
    {
        let store: Arc<dyn CheckpointStore> = Arc::new(DirCheckpointStore::new(&dir).expect("dir"));
        let (crashed, _) = running_sums(store, input.clone(), Some(650));
        assert!(crashed.is_err());
    }
    let store = DirCheckpointStore::new(&dir).expect("dir");
    let latest = store.latest().expect("committed on disk");
    assert!(store.load(latest.id, "sums").is_some());
    assert!(store.save(latest.id, "../escape", b"x").is_err(), "stage names cannot leave the directory");

    // Corrupt the snapshot: the pipeline refuses to start instead of running on bad state.
    let path = std::fs::read_dir(&dir)
        .expect("read dir")
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|e| e == "state"))
        .expect("snapshot file");
    std::fs::write(&path, b"garbage").expect("corrupt");
    let def = KeyedProcess::new(|t: &Trade| t.symbol, |_| 0i64, |_, _, _, _t: Trade, _ctx: &mut _| {})
        .checkpointed((|_: &u8, _: &i64| Vec::new(), |_: &[u8]| None::<(u8, i64)>));
    let (keyed, _) = Pipeline::new("corrupt")
        .checkpoint_store(Arc::new(DirCheckpointStore::new(&dir).expect("dir")))
        .source("src", input)
        .event_time("ts", |t: &Trade| t.ts, 50, 100)
        .keyed_process::<u8, i64, ()>("sums", def);
    let err = keyed.complete_checkpoints("commit").0.sink("drop", |_| {}).run().expect_err("corrupt checkpoint");
    assert!(matches!(err, PipelineError::InvalidConfig(ref m) if m.contains("corrupt")), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn elements_are_plain_data() {
    let e: Element<u8> = Element::Watermark(5);
    assert_eq!(e.clone(), Element::Watermark(5));
}
