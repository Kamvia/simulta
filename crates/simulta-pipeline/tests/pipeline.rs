// File: simulta/crates/simulta-pipeline/tests/pipeline.rs
use std::sync::{Arc, Mutex};
use std::time::Duration;

use simulta_pipeline::{Pipeline, PipelineError};

#[test]
fn linear_pipeline_with_state() {
    let out = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&out);
    let report = Pipeline::new("lin")
        .capacity(16)
        .source("src", 0u64..10_000)
        .map("square", |x| x * x)
        .filter("even", |x| x % 2 == 0)
        .downsample("down", 10)
        .stateful(
            "running-sum",
            0u64,
            |acc, x, out| {
                *acc += x;
                out.emit(*acc);
            },
            |acc, out| {
                out.emit(acc);
            },
        )
        .batch("batch", 32)
        .sink("collect", move |b| sink.lock().unwrap().extend(b))
        .run()
        .unwrap()
        .join()
        .unwrap();

    let got = out.lock().unwrap();
    let expected: Vec<u64> = {
        let mut acc = 0;
        let mut v: Vec<u64> = (0u64..10_000)
            .map(|x| x * x)
            .filter(|x| x % 2 == 0)
            .step_by(10)
            .map(|x| {
                acc += x;
                acc
            })
            .collect();
        v.push(acc);
        v
    };
    assert_eq!(*got, expected);
    assert_eq!(report.stages.len(), 7);
    assert_eq!(report.stages[0].items_out, 10_000);
    assert!(report.to_prometheus("app").contains("app_stage_items_in_total{stage=\"square\"}"));
}

#[test]
fn ordered_parallel_stage_preserves_order() {
    let (ready, rx) = Pipeline::new("ord")
        .capacity(8)
        .source("src", 0u32..2_000)
        .par_map_ordered("work", 4, |x| {
            if x % 97 == 0 {
                std::thread::sleep(Duration::from_micros(300));
            }
            x * 3
        })
        .output();
    let handle = ready.run().unwrap();
    let got: Vec<u32> = rx.iter().collect();
    handle.join().unwrap();
    assert_eq!(got, (0u32..2_000).map(|x| x * 3).collect::<Vec<_>>());
}

#[test]
fn unordered_parallel_stage_processes_everything() {
    let (ready, rx) = Pipeline::new("par").source("src", 0u64..5_000).par_map("work", 3, |x| x + 1).output();
    let handle = ready.run().unwrap();
    let mut got: Vec<u64> = rx.iter().collect();
    let report = handle.join().unwrap();
    got.sort_unstable();
    assert_eq!(got, (1u64..5_001).collect::<Vec<_>>());
    assert_eq!(report.stages[1].replicas, 3);
}

#[test]
fn backpressure_is_measured() {
    let report = Pipeline::new("bp")
        .capacity(2)
        .source("fast", 0u32..200)
        .sink("slow", |_| std::thread::sleep(Duration::from_micros(200)))
        .run()
        .unwrap()
        .join()
        .unwrap();
    assert!(report.stages[0].blocked_ns > 0);
    assert_eq!(report.bottleneck().map(|s| s.name.as_str()), Some("slow"));
}

#[test]
fn stage_panic_stops_pipeline() {
    let err = Pipeline::new("fail")
        .source("src", 0u32..1_000_000)
        .map("explode", |x| {
            if x == 100 {
                panic!("bad record {x}");
            }
            x
        })
        .sink("sink", |_| {})
        .run()
        .unwrap()
        .join()
        .unwrap_err();
    match err {
        PipelineError::StagePanicked { stage, message } => {
            assert_eq!(stage, "explode");
            assert!(message.contains("bad record 100"));
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn stop_and_invalid_names() {
    let handle = Pipeline::new("stop").source_fn("endless", || Some(1u8)).sink("drop", |_| {}).run().unwrap();
    std::thread::sleep(Duration::from_millis(20));
    handle.stop();
    assert!(handle.join().is_ok());

    let invalid = Pipeline::new("x").source("bad name!", 0..1).sink("s", |_: i32| {}).run();
    assert!(matches!(invalid, Err(PipelineError::InvalidConfig(_))));
    let invalid = Pipeline::new("x").source("s", 0..1).par_map("p", 0, |x: i32| x).sink("k", |_| {}).run();
    assert!(matches!(invalid, Err(PipelineError::InvalidConfig(_))));
}

#[test]
fn pinned_stage_runs() {
    let report =
        Pipeline::new("pin").source("src", 0u32..100).pin(&[0]).sink("sink", |_| {}).run().unwrap().join().unwrap();
    assert_eq!(report.stages[1].items_in, 100);
}

#[test]
fn request_token_stops_an_endless_pipeline() {
    let token = simulta_core::CancelToken::with_timeout(std::time::Duration::from_millis(50));
    let handle = simulta_pipeline::Pipeline::new("endless")
        .cancel_token(token.clone())
        .source_fn("src", || Some(1u64))
        .map("inc", |x| x + 1)
        .sink("drop", |_| {})
        .run()
        .expect("run");
    match handle.join() {
        Err(simulta_pipeline::PipelineError::Cancelled { reason, report }) => {
            assert_eq!(reason, simulta_core::CancelReason::Timeout);
            assert!(!report.stages.is_empty());
        }
        other => panic!("expected cancellation, got {other:?}"),
    }
}
