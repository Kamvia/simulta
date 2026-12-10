// File: simulta/crates/simulta-arrow/tests/kernels.rs
//! Morsel kernels checked against straightforward sequential reference implementations.

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float64Type, Int32Type, Int64Type};
use arrow_array::{Array, ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use simulta_arrow::{
    Aggregate, HashAggregate, JoinTable, MorselConfig, SortKey, morsels, par_filter, par_map, par_sort, row_count,
};
use simulta_core::{ThreadPool, ThreadPoolBuilder, topology::Topology};

fn pool() -> ThreadPool {
    ThreadPoolBuilder::new().num_threads(4).topology(Topology::simulated(1, 4)).build().expect("pool")
}

fn noise(seed: u64) -> impl FnMut() -> u64 {
    let mut s = seed | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

/// Columns: k (Int32, nullable, few values), name (Utf8, few values), v (Int64, nullable), f (Float64).
fn table(rows: usize, batches: usize, seed: u64) -> Vec<RecordBatch> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("name", DataType::Utf8, false),
        Field::new("v", DataType::Int64, true),
        Field::new("f", DataType::Float64, false),
    ]));
    let mut next = noise(seed);
    (0..batches)
        .map(|_| {
            let mut k = Vec::with_capacity(rows);
            let mut name = Vec::with_capacity(rows);
            let mut v = Vec::with_capacity(rows);
            let mut f = Vec::with_capacity(rows);
            for _ in 0..rows {
                let x = next();
                k.push(if x.is_multiple_of(23) { None } else { Some((x % 37) as i32) });
                name.push(["ab", "cd", "ef", "gh"][(x >> 8) as usize % 4]);
                v.push(if x.is_multiple_of(11) { None } else { Some((x >> 16) as i64 % 1_000_000 - 500_000) });
                f.push(((x >> 20) % 10_000) as f64 / 7.0);
            }
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(k)) as ArrayRef,
                    Arc::new(StringArray::from(name)),
                    Arc::new(Int64Array::from(v)),
                    Arc::new(Float64Array::from(f)),
                ],
            )
            .expect("batch")
        })
        .collect()
}

type Row = (Option<i32>, String, Option<i64>, f64);

fn rows_of(batches: &[RecordBatch]) -> Vec<Row> {
    let mut out = Vec::new();
    for b in batches {
        let k = b.column(0).as_primitive::<Int32Type>();
        let n = b.column(1).as_string::<i32>();
        let v = b.column(2).as_primitive::<Int64Type>();
        let f = b.column(3).as_primitive::<Float64Type>();
        for i in 0..b.num_rows() {
            out.push((
                k.is_valid(i).then(|| k.value(i)),
                n.value(i).to_string(),
                v.is_valid(i).then(|| v.value(i)),
                f.value(i),
            ));
        }
    }
    out
}

#[test]
fn morsels_are_zero_copy_slices_covering_every_row() {
    let input = table(10_000, 3, 1);
    let parts = morsels(&input, MorselConfig::with_rows(4_096).expect("rows"));
    assert_eq!(parts.len(), 9);
    assert!(parts.iter().all(|m| m.num_rows() <= 4_096));
    assert_eq!(row_count(&parts), 30_000);
    assert_eq!(rows_of(&parts), rows_of(&input));
    assert!(MorselConfig::with_rows(0).is_err());
}

#[test]
fn par_map_and_filter_preserve_order() {
    let input = table(50_000, 4, 2);
    let config = MorselConfig::with_rows(10_000).expect("rows");
    let projected = pool().install(|| par_map(&input, config, |b| b.project(&[2, 0]))).expect("map");
    assert_eq!(row_count(&projected), 200_000);
    assert_eq!(projected[0].schema().field(0).name(), "v");

    let kept = pool()
        .install(|| {
            par_filter(&input, config, |b| {
                let v = b.column(2).as_primitive::<Int64Type>();
                Ok(Arc::new(v.iter().map(|x| Some(x.is_some_and(|x| x > 0))).collect::<BooleanArray>()) as ArrayRef)
            })
        })
        .expect("filter");
    let expected: Vec<Row> = rows_of(&input).into_iter().filter(|r| r.2.is_some_and(|x| x > 0)).collect();
    assert_eq!(rows_of(&kept), expected);

    let err = par_map(&input, config, |_| Err(arrow_schema::ArrowError::ComputeError("decode".into())));
    assert!(err.is_err());
}

#[test]
fn par_sort_matches_stable_reference() {
    let input = table(40_000, 5, 3);
    let keys = [SortKey::asc(1), SortKey::desc(0).nulls_last(), SortKey::asc(2)];
    let sorted =
        pool().install(|| par_sort(&input, &keys, MorselConfig::with_rows(8_192).expect("rows"))).expect("sort");
    assert!(sorted.iter().all(|b| b.num_rows() <= 8_192));

    let mut expected = rows_of(&input);
    // name asc; k desc, nulls last; v asc, nulls first. Stable.
    expected.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| match (a.0, b.0) {
                (Some(x), Some(y)) => y.cmp(&x),
                (None, None) => std::cmp::Ordering::Equal,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (Some(_), None) => std::cmp::Ordering::Less,
            })
            .then_with(|| a.2.cmp(&b.2))
    });
    assert_eq!(rows_of(&sorted), expected);
}

#[test]
fn hash_aggregate_matches_reference() {
    let input = table(30_000, 6, 4);
    let agg = HashAggregate::new(
        vec![0, 1],
        vec![
            Aggregate::count_all("n"),
            Aggregate::count(2, "n_v"),
            Aggregate::sum(2, "sum_v"),
            Aggregate::min(2, "min_v"),
            Aggregate::max(2, "max_v"),
            Aggregate::sum(3, "sum_f"),
            Aggregate::max(3, "max_f"),
        ],
    )
    .with_morsels(MorselConfig::with_rows(5_000).expect("rows"));
    let out = pool().install(|| agg.execute(&input)).expect("aggregate");

    #[derive(Default, Debug, PartialEq)]
    struct G {
        n: i64,
        n_v: i64,
        sum_v: Option<i64>,
        min_v: Option<i64>,
        max_v: Option<i64>,
        sum_f: f64,
        max_f: f64,
    }
    let mut expected: BTreeMap<(Option<i32>, String), G> = BTreeMap::new();
    for (k, name, v, f) in rows_of(&input) {
        let g = expected.entry((k, name)).or_default();
        g.n += 1;
        if let Some(v) = v {
            g.n_v += 1;
            g.sum_v = Some(g.sum_v.unwrap_or(0) + v);
            g.min_v = Some(g.min_v.map_or(v, |m| m.min(v)));
            g.max_v = Some(g.max_v.map_or(v, |m| m.max(v)));
        }
        g.sum_f += f;
        g.max_f = g.max_f.max(f);
    }

    let mut actual: BTreeMap<(Option<i32>, String), G> = BTreeMap::new();
    for b in &out {
        assert_eq!(b.num_columns(), 9);
        let k = b.column(0).as_primitive::<Int32Type>();
        let name = b.column(1).as_string::<i32>();
        let i64s = |c: usize| b.column(c).as_primitive::<Int64Type>().clone();
        let (n, n_v, sum_v, min_v, max_v) = (i64s(2), i64s(3), i64s(4), i64s(5), i64s(6));
        let sum_f = b.column(7).as_primitive::<Float64Type>();
        let max_f = b.column(8).as_primitive::<Float64Type>();
        for i in 0..b.num_rows() {
            let opt = |a: &Int64Array| a.is_valid(i).then(|| a.value(i));
            let previous = actual.insert(
                (k.is_valid(i).then(|| k.value(i)), name.value(i).to_string()),
                G {
                    n: n.value(i),
                    n_v: n_v.value(i),
                    sum_v: opt(&sum_v),
                    min_v: opt(&min_v),
                    max_v: opt(&max_v),
                    sum_f: sum_f.value(i),
                    max_f: max_f.value(i),
                },
            );
            assert!(previous.is_none(), "duplicate group");
        }
    }
    assert_eq!(actual.len(), expected.len());
    for (key, e) in &expected {
        let a = &actual[key];
        assert_eq!((a.n, a.n_v, a.sum_v, a.min_v, a.max_v), (e.n, e.n_v, e.sum_v, e.min_v, e.max_v), "{key:?}");
        assert!((a.sum_f - e.sum_f).abs() <= 1e-6 * e.sum_f.abs().max(1.0), "{key:?}");
        assert_eq!(a.max_f, e.max_f);
    }
}

#[test]
fn global_aggregate_and_errors() {
    let input = table(1_000, 2, 5);
    let out = HashAggregate::new(vec![], vec![Aggregate::count_all("n"), Aggregate::sum(2, "s")])
        .execute(&input)
        .expect("agg");
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].num_rows(), 1);
    assert_eq!(out[0].column(0).as_primitive::<Int64Type>().value(0), 2_000);

    let empty = vec![input[0].slice(0, 0)];
    let out = HashAggregate::new(vec![], vec![Aggregate::count_all("n"), Aggregate::max(2, "m")])
        .execute(&empty)
        .expect("agg");
    assert_eq!(out[0].num_rows(), 1);
    assert_eq!(out[0].column(0).as_primitive::<Int64Type>().value(0), 0);
    assert!(out[0].column(1).is_null(0));

    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
    let big =
        RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(vec![i64::MAX, 1])) as ArrayRef]).expect("batch");
    let overflow = HashAggregate::new(vec![], vec![Aggregate::sum(0, "s")]).execute(&[big]);
    assert!(overflow.is_err(), "integer overflow must be an error");

    assert!(HashAggregate::new(vec![9], vec![]).execute(&input).is_err());
    assert!(HashAggregate::new(vec![], vec![Aggregate::sum(1, "s")]).execute(&input).is_err(), "SUM over Utf8");
}

#[test]
fn hash_join_matches_nested_loop() {
    let build = table(3_000, 2, 6);
    let probe = table(20_000, 3, 7);
    let config = MorselConfig::with_rows(4_000).expect("rows");
    let joined = pool()
        .install(|| {
            let table = JoinTable::build(&build, &[0, 1], config)?;
            table.par_probe_inner(&probe, &[0, 1], config)
        })
        .expect("join");

    let build_rows = rows_of(&build);
    let mut index: BTreeMap<(i32, String), Vec<&Row>> = BTreeMap::new();
    for r in &build_rows {
        if let Some(k) = r.0 {
            index.entry((k, r.1.clone())).or_default().push(r);
        }
    }
    let mut expected: Vec<(Row, Row)> = Vec::new();
    for p in rows_of(&probe) {
        if let Some(k) = p.0
            && let Some(matches) = index.get(&(k, p.1.clone()))
        {
            for &b in matches {
                expected.push((p.clone(), b.clone()));
            }
        }
    }

    let mut actual: Vec<(Row, Row)> = Vec::new();
    for b in &joined {
        assert_eq!(b.num_columns(), 8);
        let left = b.project(&[0, 1, 2, 3]).expect("left");
        let right = b.project(&[4, 5, 6, 7]).expect("right");
        actual.extend(rows_of(&[left]).into_iter().zip(rows_of(&[right])));
    }
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual, expected, "probe order, then build order");
}

#[test]
fn join_rejects_mismatched_keys() {
    let build = table(100, 1, 8);
    let table = JoinTable::build(&build, &[0], MorselConfig::default()).expect("build");
    assert!(table.probe_inner(&build[0], &[1]).is_err(), "Int32 key probed with Utf8");
    assert!(table.probe_inner(&build[0], &[0, 1]).is_err(), "key count differs");
    assert!(JoinTable::build(&build, &[], MorselConfig::default()).is_err());
}

#[test]
fn kernels_respect_the_arena_memory_budget() {
    let pool = pool();
    let input = table(20_000, 4, 9);
    let agg = HashAggregate::new(vec![0, 1], vec![Aggregate::count_all("n"), Aggregate::sum(2, "s")]);

    let roomy = pool.arena_builder(4).memory_limit(64 << 20).build();
    let out = roomy.install(|| agg.execute(&input)).expect("fits");
    assert!(!out.is_empty());
    let table = roomy.install(|| JoinTable::build(&input, &[0], MorselConfig::default())).expect("build fits");
    assert!(table.reserved_bytes() > 0);
    assert_eq!(roomy.memory().used(), table.reserved_bytes(), "only the live table stays reserved");
    drop(table);
    assert_eq!(roomy.memory().used(), 0);
    let sorted = roomy.install(|| par_sort(&input, &[SortKey::asc(2)], MorselConfig::default())).expect("sort fits");
    assert_eq!(row_count(&sorted), 80_000);
    assert_eq!(roomy.memory().used(), 0);
    assert!(roomy.usage().memory_peak > 0);

    let tight = pool.arena_builder(4).memory_limit(16 << 10).build();
    let err = tight.install(|| JoinTable::build(&input, &[0], MorselConfig::default())).expect_err("too big");
    assert!(matches!(err, arrow_schema::ArrowError::MemoryError(_)), "{err}");
    let err = tight.install(|| par_sort(&input, &[SortKey::asc(2)], MorselConfig::default())).expect_err("too big");
    assert!(matches!(err, arrow_schema::ArrowError::MemoryError(_)), "{err}");
    let err = HashAggregate::new(vec![2], vec![Aggregate::count_all("n")])
        .with_budget(simulta_core::MemoryBudget::with_limit(8 << 10))
        .execute(&input)
        .expect_err("too many groups");
    assert!(matches!(err, arrow_schema::ArrowError::MemoryError(_)), "{err}");
    assert_eq!(tight.memory().used(), 0, "failed kernels release what they reserved");
    assert!(tight.usage().memory_refused >= 2);
}

#[test]
fn kernels_stop_on_cancel_and_record_profiles() {
    let pool = pool();
    let input = table(20_000, 4, 10);
    let config = MorselConfig::with_rows(2_000).expect("rows");

    let arena = pool.arena_builder(4).cpu_time(true).build();
    let agg = HashAggregate::new(vec![0], vec![Aggregate::count_all("n")]).with_morsels(config);
    arena.install(|| agg.execute(&input)).expect("aggregate");
    arena.install(|| par_sort(&input, &[SortKey::asc(2)], config)).expect("sort");
    let ops = arena.profile().snapshot();
    let find = |name: &str| ops.iter().find(|o| o.name == name).unwrap_or_else(|| panic!("{name} missing: {ops:?}"));
    let aggregate = find("arrow.hash_aggregate");
    assert!(aggregate.rows >= 80_000, "{aggregate:?}");
    assert!(aggregate.calls >= 40);
    assert!(find("arrow.sort").rows >= 80_000);

    let cancelled = pool.arena_builder(4).build();
    cancelled.cancel();
    let err = cancelled.install(|| agg.execute(&input)).expect_err("cancelled");
    let cause = match &err {
        arrow_schema::ArrowError::ExternalError(e) => e.downcast_ref::<simulta_core::Cancelled>().copied(),
        _ => None,
    };
    assert_eq!(cause.map(|c| c.reason), Some(simulta_core::CancelReason::Requested), "{err}");
    let err = cancelled.install(|| par_map(&input, config, |b| Ok(b.clone()))).expect_err("cancelled");
    assert!(err.to_string().contains("cancelled"), "{err}");
    assert!(cancelled.install(|| JoinTable::build(&input, &[0], config)).is_err());
}

#[test]
fn adaptive_morsels_follow_kernel_cost_and_keep_order() {
    let pool = pool();
    let input = table(200_000, 3, 11);
    let config = MorselConfig::adaptive(std::time::Duration::from_micros(500));
    // Cheap kernel: morsels grow.
    let cheap = pool.install(|| par_map(&input, config, |b| Ok(b.clone()))).expect("cheap");
    assert_eq!(rows_of(&cheap), rows_of(&input), "order preserved");
    let largest = cheap.iter().map(RecordBatch::num_rows).max().unwrap_or(0);
    assert!(largest > simulta_arrow::DEFAULT_MORSEL_ROWS, "cheap kernel kept small morsels: {largest}");
    // Expensive kernel (about 1 µs per row): morsels shrink toward 500 rows (floor 1,024).
    let costly = pool
        .install(|| {
            par_map(&input, config, |b| {
                let end = std::time::Instant::now() + std::time::Duration::from_nanos(1_000 * b.num_rows() as u64);
                while std::time::Instant::now() < end {}
                Ok(b.clone())
            })
        })
        .expect("costly");
    assert_eq!(rows_of(&costly), rows_of(&input));
    let smallest_full = costly.iter().map(RecordBatch::num_rows).filter(|&n| n > 0).min().unwrap_or(0);
    assert!(smallest_full <= 4_096, "expensive kernel kept large morsels: {smallest_full}");
    assert_eq!(MorselConfig::with_rows(1_000).expect("rows").rows(), 1_024, "aligned to 64 rows");
    let err = pool.install(|| par_map(&input, config, |_| Err(arrow_schema::ArrowError::ComputeError("boom".into()))));
    assert!(err.is_err());
}
