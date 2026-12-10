// File: simulta/crates/simulta-iter/tests/could_have.rs
//! Collection coverage for `ParallelExtend`/`FromParallelIterator` (C2), runtime SIMD lane
//! detection (C3) and timed leaf sizing for parallel iterators (C4).

use std::collections::{BinaryHeap, LinkedList, VecDeque};
use std::time::{Duration, Instant};

use simulta_core::ThreadPoolBuilder;
use simulta_iter::prelude::*;
use simulta_iter::{LeafTimer, simd_lanes, simd_width_bytes};

fn pool() -> simulta_core::ThreadPool {
    ThreadPoolBuilder::new().num_threads(4).build().expect("pool")
}

/// For timing assertions: no more workers than CPUs, so leaves are not preempted.
fn timing_pool() -> simulta_core::ThreadPool {
    let cpus = std::thread::available_parallelism().map_or(2, usize::from);
    ThreadPoolBuilder::new().num_threads(cpus.min(4)).build().expect("pool")
}

#[test]
fn extend_and_collect_cover_more_collections() {
    let v: Vec<u32> = (0..10_000).collect();

    let mut deque: VecDeque<u32> = VecDeque::from([7, 8]);
    deque.par_extend(v.par_iter().map(|x| x * 2));
    assert_eq!(deque.len(), 10_002);
    assert!(deque.iter().skip(2).copied().eq(v.iter().map(|x| x * 2)));
    deque.par_extend(v.par_iter());
    assert_eq!(deque.len(), 20_002);

    let mut list: LinkedList<u32> = LinkedList::new();
    list.par_extend(v.par_iter().copied().filter(|x| x % 2 == 0));
    assert!(list.iter().copied().eq((0..10_000).step_by(2)));

    let mut heap: BinaryHeap<u32> = BinaryHeap::from(vec![5, 50_000]);
    heap.par_extend(v.par_iter().copied());
    assert_eq!(heap.len(), 10_002);
    assert_eq!(heap.peek(), Some(&50_000));
    let sorted = heap.into_sorted_vec();
    assert!(sorted.windows(2).all(|w| w[0] <= w[1]));

    let mut out: Vec<u32> = vec![1];
    out.par_extend(v.par_iter());
    assert_eq!(out.len(), 10_001);
    assert!(out[1..].iter().eq(v.iter()));

    let words = ["alpha", "beta", "gamma"];
    let mut s = String::from(">");
    s.par_extend(words.par_iter().copied());
    assert_eq!(s, ">alphabetagamma");
    let joined: String = words.par_iter().copied().collect();
    assert_eq!(joined, "alphabetagamma");
    let chars = ['a', 'b', 'c'];
    let from_refs: String = chars.par_iter().collect();
    assert_eq!(from_refs, "abc");

    let deque: VecDeque<u32> = v.par_iter().copied().collect();
    assert!(deque.iter().eq(v.iter()));
    let list: LinkedList<u32> = v.par_iter().copied().collect();
    assert!(list.iter().eq(v.iter()));
    let heap: BinaryHeap<u32> = v.par_iter().copied().collect();
    assert_eq!(heap.peek(), Some(&9_999));
    let boxed: Box<[u32]> = v.par_iter().copied().collect();
    assert_eq!(&*boxed, &v[..]);
}

#[test]
fn simd_lanes_follow_the_detected_width() {
    let width = simd_width_bytes();
    assert!([16, 32, 64].contains(&width), "unexpected vector width {width}");
    assert_eq!(simd_lanes::<f32>(), width / 4);
    assert_eq!(simd_lanes::<f64>(), width / 8);
    assert_eq!(simd_lanes::<u8>(), width);
    assert_eq!(simd_lanes::<[u8; 1024]>(), 1, "wider than a register");
    assert_eq!(simd_lanes::<()>(), 1, "zero-sized");

    let lanes = simd_lanes::<f32>();
    let data: Vec<f32> = (0..100_003).map(|i| i as f32).collect();
    let sizes: Vec<usize> = data.par_simd_chunks_auto().map(<[f32]>::len).collect();
    assert_eq!(sizes.iter().sum::<usize>(), data.len());
    let (last, body) = sizes.split_last().expect("chunks");
    assert!(body.iter().all(|n| n % lanes == 0), "every chunk but the last is a lane multiple");
    assert!(*last <= sizes[0]);

    let mut data = data;
    data.par_simd_chunks_mut_auto().for_each(|chunk| chunk.iter_mut().for_each(|x| *x += 1.0));
    assert!(data.iter().enumerate().all(|(i, x)| *x == i as f32 + 1.0));
}

fn spin(d: Duration) {
    let end = Instant::now() + d;
    while Instant::now() < end {
        std::hint::spin_loop();
    }
}

/// Items per sequential leaf, in order.
fn leaf_sizes<I: IndexedParallelIterator>(iter: I) -> Vec<usize> {
    iter.fold(|| 0usize, |n, _| n + 1).filter(|n| *n > 0).collect()
}

#[test]
fn leaf_time_results_match_sequential() {
    let pool = pool();
    let v: Vec<u64> = (0..200_000).collect();
    let target = Duration::from_micros(100);
    let sum: u64 = pool.install(|| v.par_iter().with_leaf_time(target).map(|x| x * 3).sum());
    assert_eq!(sum, v.iter().map(|x| x * 3).sum());
    let kept: Vec<u64> =
        pool.install(|| v.par_iter().with_leaf_time(target).filter(|x| *x % 7 == 0).copied().collect());
    assert!(kept.iter().copied().eq((0..200_000).filter(|x| x % 7 == 0)));
    let mapped: Vec<u64> = pool.install(|| v.par_iter().map(|x| x + 1).with_leaf_time(target).collect());
    assert!(mapped.iter().copied().eq(1..200_001));
    let found = pool.install(|| v.par_iter().with_leaf_time(target).find_first(|x| **x >= 123_456));
    assert_eq!(found, Some(&123_456));
}

#[test]
fn expensive_items_get_short_leaves() {
    let pool = timing_pool();
    // 20 µs per item, 200 µs per leaf: about 10 items per leaf once measured.
    let timer = LeafTimer::new(Duration::from_micros(200));
    let sizes = pool.install(|| {
        leaf_sizes((0..2_000u32).into_par_iter().with_leaf_timer(&timer).inspect(|_| spin(Duration::from_micros(20))))
    });
    assert_eq!(sizes.iter().sum::<usize>(), 2_000);
    let ideal = timer.leaf_len().expect("measured");
    assert!(
        (3..=40).contains(&ideal),
        "ideal leaf {ideal} items for 20 us items and a 200 us target; item {:?}; sizes {sizes:?}",
        timer.item_time()
    );
    let mut sorted = sizes.clone();
    sorted.sort_unstable();
    let median = sorted[sorted.len() / 2];
    assert!(median <= 32, "median leaf {median} items; sizes {sizes:?}");
    let item = timer.item_time().expect("measured");
    assert!(item >= Duration::from_micros(15), "item time {item:?}");
}

#[test]
fn cheap_items_get_long_leaves_and_the_estimate_carries_over() {
    let pool = timing_pool();
    let timer = LeafTimer::new(Duration::from_millis(1));
    let v: Vec<u64> = (0..1_000_000).collect();
    // First call learns from small probe leaves.
    let first: u64 = pool.install(|| v.par_iter().with_leaf_timer(&timer).map(|x| x ^ 0x55).sum());
    assert_eq!(first, v.iter().map(|x| x ^ 0x55).sum());
    let ideal = timer.leaf_len().expect("measured");
    assert!(ideal > 10_000, "a cheap item should give long leaves, got {ideal}");
    // Second call starts from the estimate: no probe-sized leaves.
    let sizes = pool.install(|| leaf_sizes(v.par_iter().with_leaf_timer(&timer)));
    assert_eq!(sizes.iter().sum::<usize>(), v.len());
    assert!(sizes.len() < 1_000, "{} leaves for 1M cheap items", sizes.len());
    assert!(sizes.iter().all(|n| *n > 64) || sizes.len() <= 4, "probe-sized leaves on a warmed timer: {sizes:?}");
}

#[test]
fn explicit_bounds_still_apply_under_leaf_time() {
    let pool = pool();
    let timer = LeafTimer::new(Duration::from_millis(5));
    let v: Vec<u32> = (0..50_000).collect();
    let _: u64 = pool.install(|| v.par_iter().with_leaf_timer(&timer).map(|x| u64::from(*x)).sum());
    // The timer wants long leaves; an explicit max of 1,000 still caps them.
    let sizes = pool.install(|| leaf_sizes(v.par_iter().with_max_len(1_000).with_leaf_timer(&timer)));
    assert!(sizes.iter().all(|n| *n <= 1_000), "{sizes:?}");
    assert_eq!(sizes.iter().sum::<usize>(), v.len());
}
