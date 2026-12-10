// File: simulta/crates/simulta-iter/src/bridge.rs
//! `par_bridge` (parallelize a sequential iterator) and `ParallelExtend`.

use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, LinkedList, VecDeque};
use std::hash::{BuildHasher, Hash};
use std::sync::{Mutex, PoisonError};

use crate::iter::{IntoParallelIterator, ParallelIterator};
use crate::producer::{Producer, ProducerCallback};

/// Items a worker takes from the shared iterator per lock acquisition.
const BRIDGE_BATCH: usize = 16;

/// Converts a sequential iterator into a parallel iterator; see [`ParallelBridge::par_bridge`].
pub trait ParallelBridge: Sized {
    /// Runs the downstream work on the pool while items are pulled from `self` under a lock,
    /// a few at a time. Item order is not preserved (unlike `collect` on indexed iterators,
    /// results arrive in completion order). Worth it when the per-item work dominates the
    /// cost of producing items: rows from a decoder, lines from a reader, messages from a
    /// channel.
    fn par_bridge(self) -> IterBridge<Self>;
}

impl<I> ParallelBridge for I
where
    I: Iterator + Send,
    I::Item: Send,
{
    fn par_bridge(self) -> IterBridge<Self> {
        IterBridge { iter: self }
    }
}

/// Parallel iterator returned by [`ParallelBridge::par_bridge`].
#[derive(Debug)]
#[must_use = "parallel iterators are lazy"]
pub struct IterBridge<I> {
    iter: I,
}

struct Shared<I> {
    iter: Mutex<Option<I>>,
}

impl<I> ParallelIterator for IterBridge<I>
where
    I: Iterator + Send,
    I::Item: Send,
{
    type Item = I::Item;

    fn with_producer<CB: ProducerCallback<I::Item>>(self, callback: CB) -> CB::Output {
        let shared = Shared { iter: Mutex::new(Some(self.iter)) };
        // Virtual work units: enough leaves for every worker to pull; each leaf drains the
        // shared iterator until it is exhausted.
        let units = simulta_core::current_num_threads().max(1) * 2;
        callback.callback(BridgeProducer { shared: &shared, units })
    }
}

struct BridgeProducer<'a, I> {
    shared: &'a Shared<I>,
    units: usize,
}

impl<'a, I> Producer for BridgeProducer<'a, I>
where
    I: Iterator + Send,
    I::Item: Send,
{
    type Item = I::Item;
    type IntoIter = BridgeIter<'a, I>;

    fn len(&self) -> usize {
        self.units
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        (
            BridgeProducer { shared: self.shared, units: index },
            BridgeProducer { shared: self.shared, units: self.units - index },
        )
    }
    fn into_iter(self) -> Self::IntoIter {
        BridgeIter { shared: self.shared, buffer: Vec::new(), active: self.units > 0 }
    }
}

struct BridgeIter<'a, I: Iterator> {
    shared: &'a Shared<I>,
    /// Reversed batch: `pop` yields items in source order.
    buffer: Vec<I::Item>,
    active: bool,
}

impl<I: Iterator> Iterator for BridgeIter<'_, I> {
    type Item = I::Item;

    fn next(&mut self) -> Option<I::Item> {
        if let Some(item) = self.buffer.pop() {
            return Some(item);
        }
        if !self.active {
            return None;
        }
        {
            let mut guard = self.shared.iter.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(iter) = guard.as_mut() {
                self.buffer.extend(iter.by_ref().take(BRIDGE_BATCH));
                if self.buffer.len() < BRIDGE_BATCH {
                    *guard = None; // exhausted: drop it so other leaves stop immediately
                }
            }
        }
        if self.buffer.is_empty() {
            self.active = false;
            return None;
        }
        self.buffer.reverse();
        self.buffer.pop()
    }
}

/// Extends a collection with the items of a parallel iterator; order-preserving for
/// ordered collections fed by indexed iterators.
pub trait ParallelExtend<T: Send> {
    fn par_extend<I>(&mut self, par_iter: I)
    where
        I: IntoParallelIterator<Item = T>;
}

impl<T: Send> ParallelExtend<T> for Vec<T> {
    fn par_extend<I>(&mut self, par_iter: I)
    where
        I: IntoParallelIterator<Item = T>,
    {
        let mut more: Vec<T> = par_iter.into_par_iter().collect();
        self.append(&mut more);
    }
}

impl<K, V, S> ParallelExtend<(K, V)> for HashMap<K, V, S>
where
    K: Eq + Hash + Send,
    V: Send,
    S: BuildHasher,
{
    fn par_extend<I>(&mut self, par_iter: I)
    where
        I: IntoParallelIterator<Item = (K, V)>,
    {
        let more: Vec<(K, V)> = par_iter.into_par_iter().collect();
        self.extend(more);
    }
}

impl<T, S> ParallelExtend<T> for HashSet<T, S>
where
    T: Eq + Hash + Send,
    S: BuildHasher,
{
    fn par_extend<I>(&mut self, par_iter: I)
    where
        I: IntoParallelIterator<Item = T>,
    {
        let more: Vec<T> = par_iter.into_par_iter().collect();
        self.extend(more);
    }
}

impl<K: Ord + Send, V: Send> ParallelExtend<(K, V)> for BTreeMap<K, V> {
    fn par_extend<I>(&mut self, par_iter: I)
    where
        I: IntoParallelIterator<Item = (K, V)>,
    {
        let more: Vec<(K, V)> = par_iter.into_par_iter().collect();
        self.extend(more);
    }
}

impl<T: Ord + Send> ParallelExtend<T> for BTreeSet<T> {
    fn par_extend<I>(&mut self, par_iter: I)
    where
        I: IntoParallelIterator<Item = T>,
    {
        let more: Vec<T> = par_iter.into_par_iter().collect();
        self.extend(more);
    }
}

impl ParallelExtend<String> for String {
    fn par_extend<I>(&mut self, par_iter: I)
    where
        I: IntoParallelIterator<Item = String>,
    {
        let parts: Vec<String> = par_iter.into_par_iter().collect();
        self.reserve(parts.iter().map(String::len).sum());
        for part in parts {
            self.push_str(&part);
        }
    }
}

impl ParallelExtend<char> for String {
    fn par_extend<I>(&mut self, par_iter: I)
    where
        I: IntoParallelIterator<Item = char>,
    {
        let chars: Vec<char> = par_iter.into_par_iter().collect();
        self.extend(chars);
    }
}

impl<'a, T: Copy + Send + Sync + 'a> ParallelExtend<&'a T> for Vec<T> {
    fn par_extend<I>(&mut self, par_iter: I)
    where
        I: IntoParallelIterator<Item = &'a T>,
    {
        let mut more: Vec<T> = par_iter.into_par_iter().copied().collect();
        self.append(&mut more);
    }
}

impl<T: Send> ParallelExtend<T> for VecDeque<T> {
    fn par_extend<I>(&mut self, par_iter: I)
    where
        I: IntoParallelIterator<Item = T>,
    {
        let more: Vec<T> = par_iter.into_par_iter().collect();
        self.extend(more);
    }
}

impl<'a, T: Copy + Send + Sync + 'a> ParallelExtend<&'a T> for VecDeque<T> {
    fn par_extend<I>(&mut self, par_iter: I)
    where
        I: IntoParallelIterator<Item = &'a T>,
    {
        let more: Vec<T> = par_iter.into_par_iter().copied().collect();
        self.extend(more);
    }
}

impl<T: Send> ParallelExtend<T> for LinkedList<T> {
    fn par_extend<I>(&mut self, par_iter: I)
    where
        I: IntoParallelIterator<Item = T>,
    {
        let more: Vec<T> = par_iter.into_par_iter().collect();
        self.extend(more);
    }
}

impl<T: Ord + Send> ParallelExtend<T> for BinaryHeap<T> {
    fn par_extend<I>(&mut self, par_iter: I)
    where
        I: IntoParallelIterator<Item = T>,
    {
        let more: Vec<T> = par_iter.into_par_iter().collect();
        // `append` rebuilds in O(n + m) when the incoming part is large, instead of
        // sifting each item.
        self.append(&mut BinaryHeap::from(more));
    }
}

impl<'a> ParallelExtend<&'a str> for String {
    fn par_extend<I>(&mut self, par_iter: I)
    where
        I: IntoParallelIterator<Item = &'a str>,
    {
        let parts: Vec<&str> = par_iter.into_par_iter().collect();
        self.reserve(parts.iter().map(|p| p.len()).sum());
        for part in parts {
            self.push_str(part);
        }
    }
}

impl<'a> ParallelExtend<&'a char> for String {
    fn par_extend<I>(&mut self, par_iter: I)
    where
        I: IntoParallelIterator<Item = &'a char>,
    {
        let chars: Vec<char> = par_iter.into_par_iter().copied().collect();
        self.extend(chars);
    }
}
