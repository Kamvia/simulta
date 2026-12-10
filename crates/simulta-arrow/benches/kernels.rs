// File: simulta/crates/simulta-arrow/benches/kernels.rs
//! Morsel kernels at several worker counts.
//!
//! `SIMULTA_BENCH_THREADS`: comma-separated worker counts, `all` for every CPU (default `1,all`).
//! `SIMULTA_NUMA=off` runs with NUMA placement disabled.

use std::hint::black_box;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use criterion::{Criterion, criterion_group, criterion_main};
use simulta_arrow::{Aggregate, HashAggregate, JoinTable, MorselConfig, SortKey, par_filter, par_sort};
use simulta_core::{ThreadPool, ThreadPoolBuilder};

fn data(rows: usize, groups: i64, seed: u64) -> Vec<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("key", DataType::Int64, false),
        Field::new("value", DataType::Int64, false),
        Field::new("price", DataType::Float64, false),
    ]));
    let mut s = seed | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let per_batch = 65_536;
    (0..rows.div_ceil(per_batch))
        .map(|_| {
            let n = per_batch.min(rows);
            let keys: Vec<i64> = (0..n).map(|_| (next() % groups as u64) as i64).collect();
            let values: Vec<i64> = (0..n).map(|_| (next() % 1_000) as i64).collect();
            let prices: Vec<f64> = (0..n).map(|_| (next() % 100_000) as f64 / 100.0).collect();
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(keys)) as ArrayRef,
                    Arc::new(Int64Array::from(values)),
                    Arc::new(Float64Array::from(prices)),
                ],
            )
            .expect("batch")
        })
        .collect()
}

fn pools() -> Vec<(String, ThreadPool)> {
    let spec = std::env::var("SIMULTA_BENCH_THREADS").unwrap_or_else(|_| "1,all".to_owned());
    spec.split(',')
        .map(str::trim)
        .filter_map(|part| match part {
            "all" => Some(("all_workers".to_owned(), 0)),
            n => n.parse::<usize>().ok().filter(|&n| n > 0).map(|n| (format!("{n}_workers"), n)),
        })
        .map(|(name, n)| (name, ThreadPoolBuilder::new().num_threads(n).build().expect("pool")))
        .collect()
}

fn bench(c: &mut Criterion) {
    let input = data(2_000_000, 1_000, 1);
    let build = data(200_000, 200_000, 2);
    let config = MorselConfig::default();
    let aggregate =
        HashAggregate::new(vec![0], vec![Aggregate::count_all("n"), Aggregate::sum(1, "s"), Aggregate::max(2, "m")]);
    for (name, pool) in pools() {
        let mut group = c.benchmark_group(format!("arrow_kernels/{name}"));
        group.sample_size(10);
        group.bench_function("filter_2m", |b| {
            b.iter(|| {
                pool.install(|| {
                    par_filter(&input, config, |m| {
                        let v = m.column(1).as_primitive::<Int64Type>();
                        Ok(Arc::new(v.iter().map(|x| x.map(|x| x < 100)).collect::<BooleanArray>()) as ArrayRef)
                    })
                })
                .expect("filter")
            })
        });
        group.bench_function("hash_aggregate_2m_1k_groups", |b| {
            b.iter(|| black_box(pool.install(|| aggregate.execute(&input)).expect("aggregate")))
        });
        group.bench_function("hash_join_build_200k_probe_2m", |b| {
            b.iter(|| {
                pool.install(|| {
                    let table = JoinTable::build(&build, &[0], config)?;
                    table.par_probe_inner(&input, &[0], config)
                })
                .expect("join")
            })
        });
        group.bench_function("sort_2m_two_keys", |b| {
            b.iter(|| {
                black_box(
                    pool.install(|| par_sort(&input, &[SortKey::asc(0), SortKey::desc(2)], config)).expect("sort"),
                )
            })
        });
        group.finish();
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
