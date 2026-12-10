// File: simulta/crates/simulta-iter/src/iter.rs
use std::cmp::Ordering;
use std::iter::{Product, Sum};

use simulta_core::CancelToken;

use crate::adapters::{
    Cancellable, Cloned, Copied, Deterministic, Enumerate, Filter, FilterMap, FlatMapIter, Fold, Inspect, LeafTime,
    LeafTimer, Map, MaxLen, MinLen, Zip,
};
use crate::collect::FromParallelIterator;
use crate::fallible::{
    Fallible, StopFlag, TryFold, TryForEachFolder, TryReduceFolder, TryReduceWithFolder, collect_result,
};
use crate::folders::{
    AnyFolder, CountFolder, FindAnyFolder, FindFirstFolder, ForEachFolder, MaxByFolder, MinByFolder, ProductFolder,
    ReduceFolder, ReduceWithFolder, SumFolder,
};
use crate::producer::{Drive, Folder, ProducerCallback};

/// A parallel iterator.
pub trait ParallelIterator: Sized + Send {
    type Item: Send;

    /// Hands the producer of this chain to `callback`.
    fn with_producer<CB: ProducerCallback<Self::Item>>(self, callback: CB) -> CB::Output;

    /// Drives the iterator through a custom [`Folder`].
    fn drive<F: Folder<Self::Item>>(self, folder: &F) -> F::Result {
        self.with_producer(Drive(folder))
    }

    fn map<F, R>(self, map_op: F) -> Map<Self, F>
    where
        F: Fn(Self::Item) -> R + Sync + Send,
        R: Send,
    {
        Map::new(self, map_op)
    }

    fn filter<P>(self, predicate: P) -> Filter<Self, P>
    where
        P: Fn(&Self::Item) -> bool + Sync + Send,
    {
        Filter::new(self, predicate)
    }

    fn filter_map<F, R>(self, filter_op: F) -> FilterMap<Self, F>
    where
        F: Fn(Self::Item) -> Option<R> + Sync + Send,
        R: Send,
    {
        FilterMap::new(self, filter_op)
    }

    /// Maps each item to a serial iterator and flattens the results.
    fn flat_map_iter<F, U>(self, map_op: F) -> FlatMapIter<Self, F>
    where
        F: Fn(Self::Item) -> U + Sync + Send,
        U: IntoIterator,
        U::Item: Send,
    {
        FlatMapIter::new(self, map_op)
    }

    fn inspect<F>(self, inspect_op: F) -> Inspect<Self, F>
    where
        F: Fn(&Self::Item) + Sync + Send,
    {
        Inspect::new(self, inspect_op)
    }

    fn cloned<'a, T>(self) -> Cloned<Self>
    where
        T: 'a + Clone + Send + Sync,
        Self: ParallelIterator<Item = &'a T>,
    {
        Cloned::new(self)
    }

    fn copied<'a, T>(self) -> Copied<Self>
    where
        T: 'a + Copy + Send + Sync,
        Self: ParallelIterator<Item = &'a T>,
    {
        Copied::new(self)
    }

    /// Folds each sequential leaf into one accumulator; yields one item per leaf.
    fn fold<T, ID, F>(self, identity: ID, fold_op: F) -> Fold<Self, ID, F>
    where
        ID: Fn() -> T + Sync + Send,
        F: Fn(T, Self::Item) -> T + Sync + Send,
        T: Send,
    {
        Fold::new(self, identity, fold_op)
    }

    /// Lower bound on items processed per sequential leaf.
    fn with_min_len(self, min: usize) -> MinLen<Self> {
        MinLen::new(self, min)
    }

    /// Upper bound on items processed per sequential leaf.
    fn with_max_len(self, max: usize) -> MaxLen<Self> {
        MaxLen::new(self, max)
    }

    /// Sizes sequential leaves so each takes about `target`, learned while the iterator
    /// runs: the first leaves are small and timed, and the halves still waiting to run are
    /// then split to the measured size. Cheap items get long leaves (less scheduling
    /// overhead), expensive items short ones (better balance and cancellation latency).
    /// Use [`with_leaf_timer`](Self::with_leaf_timer) to keep the estimate across calls.
    fn with_leaf_time(self, target: std::time::Duration) -> LeafTime<Self> {
        LeafTime::new(self, LeafTimer::new(target))
    }

    /// Like [`with_leaf_time`](Self::with_leaf_time) with a shared, reusable estimate.
    fn with_leaf_timer(self, timer: &LeafTimer) -> LeafTime<Self> {
        LeafTime::new(self, timer.clone())
    }

    /// Reproducible mode: leaves hold at most `basesize` items and the split tree depends
    /// only on the input length. Floating-point `sum`, `reduce`, `fold` and friends return
    /// bit-identical results on every run and for every pool size.
    fn with_deterministic(self, basesize: usize) -> Deterministic<Self> {
        Deterministic::new(self, basesize)
    }

    /// Stops yielding items once `token` is cancelled. Already-running items complete.
    fn with_cancel(self, token: CancelToken) -> Cancellable<Self> {
        Cancellable::new(self, token)
    }

    fn for_each<F>(self, op: F)
    where
        F: Fn(Self::Item) + Sync + Send,
    {
        self.drive(&ForEachFolder(op));
    }

    fn count(self) -> usize {
        self.drive(&CountFolder)
    }

    fn sum<S>(self) -> S
    where
        S: Send + Sum<Self::Item> + Sum<S>,
    {
        self.drive(&SumFolder::new())
    }

    fn product<P>(self) -> P
    where
        P: Send + Product<Self::Item> + Product<P>,
    {
        self.drive(&ProductFolder::new())
    }

    fn reduce<ID, OP>(self, identity: ID, op: OP) -> Self::Item
    where
        ID: Fn() -> Self::Item + Sync + Send,
        OP: Fn(Self::Item, Self::Item) -> Self::Item + Sync + Send,
    {
        self.drive(&ReduceFolder { identity, op })
    }

    fn reduce_with<OP>(self, op: OP) -> Option<Self::Item>
    where
        OP: Fn(Self::Item, Self::Item) -> Self::Item + Sync + Send,
    {
        self.drive(&ReduceWithFolder(op))
    }

    fn min(self) -> Option<Self::Item>
    where
        Self::Item: Ord,
    {
        self.drive(&MinByFolder(|a: &Self::Item, b: &Self::Item| a.cmp(b)))
    }

    fn max(self) -> Option<Self::Item>
    where
        Self::Item: Ord,
    {
        self.drive(&MaxByFolder(|a: &Self::Item, b: &Self::Item| a.cmp(b)))
    }

    fn min_by<F>(self, compare: F) -> Option<Self::Item>
    where
        F: Fn(&Self::Item, &Self::Item) -> Ordering + Sync + Send,
    {
        self.drive(&MinByFolder(compare))
    }

    fn max_by<F>(self, compare: F) -> Option<Self::Item>
    where
        F: Fn(&Self::Item, &Self::Item) -> Ordering + Sync + Send,
    {
        self.drive(&MaxByFolder(compare))
    }

    fn min_by_key<K, F>(self, key: F) -> Option<Self::Item>
    where
        K: Ord,
        F: Fn(&Self::Item) -> K + Sync + Send,
    {
        self.drive(&MinByFolder(move |a: &Self::Item, b: &Self::Item| key(a).cmp(&key(b))))
    }

    fn max_by_key<K, F>(self, key: F) -> Option<Self::Item>
    where
        K: Ord,
        F: Fn(&Self::Item) -> K + Sync + Send,
    {
        self.drive(&MaxByFolder(move |a: &Self::Item, b: &Self::Item| key(a).cmp(&key(b))))
    }

    /// True if any item satisfies `predicate`; stops early once one is found.
    fn any<P>(self, predicate: P) -> bool
    where
        P: Fn(Self::Item) -> bool + Sync + Send,
    {
        self.drive(&AnyFolder::new(predicate))
    }

    /// True if every item satisfies `predicate`; stops early on the first failure.
    fn all<P>(self, predicate: P) -> bool
    where
        P: Fn(Self::Item) -> bool + Sync + Send,
    {
        !self.drive(&AnyFolder::new(move |x| !predicate(x)))
    }

    /// Any item satisfying `predicate`; stops early once one is found.
    fn find_any<P>(self, predicate: P) -> Option<Self::Item>
    where
        P: Fn(&Self::Item) -> bool + Sync + Send,
    {
        self.drive(&FindAnyFolder::new(predicate))
    }

    /// The first item in iteration order satisfying `predicate`.
    fn find_first<P>(self, predicate: P) -> Option<Self::Item>
    where
        P: Fn(&Self::Item) -> bool + Sync + Send,
    {
        self.drive(&FindFirstFolder(predicate))
    }

    /// Runs a fallible `op` on every item. The first failure stops all workers and is
    /// returned; with concurrent failures, which one is returned is unspecified.
    fn try_for_each<F, R>(self, op: F) -> R
    where
        F: Fn(Self::Item) -> R + Sync + Send,
        R: Fallible<Output = ()> + Send,
    {
        let stop = StopFlag::default();
        self.drive(&TryForEachFolder { op, stop: &stop })
    }

    /// Fallible [`fold`](Self::fold): yields one result per leaf. A failure in any leaf
    /// stops the other leaves, which then yield their partial accumulators; the failure is
    /// always among the yielded items. Usually followed by [`try_reduce`](Self::try_reduce).
    fn try_fold<T, R, ID, F>(self, identity: ID, fold_op: F) -> TryFold<Self, ID, F>
    where
        ID: Fn() -> T + Sync + Send,
        F: Fn(T, Self::Item) -> R + Sync + Send,
        R: Fallible<Output = T> + Send,
    {
        TryFold::new(self, identity, fold_op)
    }

    /// Reduces fallible items with a fallible `op`. The first failure, from an item or from
    /// `op`, stops all workers and is returned.
    fn try_reduce<T, ID, OP>(self, identity: ID, op: OP) -> Self::Item
    where
        Self::Item: Fallible<Output = T>,
        ID: Fn() -> T + Sync + Send,
        OP: Fn(T, T) -> Self::Item + Sync + Send,
    {
        let stop = StopFlag::default();
        self.drive(&TryReduceFolder { identity, op, stop: &stop })
    }

    /// Like [`try_reduce`](Self::try_reduce) without an identity; `None` for an empty input.
    fn try_reduce_with<T, OP>(self, op: OP) -> Option<Self::Item>
    where
        Self::Item: Fallible<Output = T>,
        OP: Fn(T, T) -> Self::Item + Sync + Send,
    {
        let stop = StopFlag::default();
        self.drive(&TryReduceWithFolder { op, stop: &stop })
    }

    /// Collects `Ok` values in order, or returns the first observed error after stopping
    /// all workers. Equivalent to `collect::<Result<C, E>>()`.
    fn try_collect<C, T, E>(self) -> Result<C, E>
    where
        Self: ParallelIterator<Item = Result<T, E>>,
        C: FromParallelIterator<T>,
        T: Send,
        E: Send,
    {
        collect_result(self)
    }

    fn collect<C>(self) -> C
    where
        C: FromParallelIterator<Self::Item>,
    {
        C::from_par_iter(self)
    }

    fn collect_vec(self) -> Vec<Self::Item> {
        Vec::from_par_iter(self)
    }
}

/// A parallel iterator with an exact length and positional splitting.
pub trait IndexedParallelIterator: ParallelIterator {
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn enumerate(self) -> Enumerate<Self> {
        Enumerate::new(self)
    }

    /// Pairs items positionally; the result has the length of the shorter side.
    fn zip<Z>(self, other: Z) -> Zip<Self, Z::Iter>
    where
        Z: IntoParallelIterator,
        Z::Iter: IndexedParallelIterator,
    {
        Zip::new(self, other.into_par_iter())
    }
}

/// Conversion into a parallel iterator.
pub trait IntoParallelIterator {
    type Iter: ParallelIterator<Item = Self::Item>;
    type Item: Send;

    fn into_par_iter(self) -> Self::Iter;
}

impl<T: ParallelIterator> IntoParallelIterator for T {
    type Iter = T;
    type Item = T::Item;

    fn into_par_iter(self) -> T {
        self
    }
}

/// `par_iter()` for anything whose shared reference is [`IntoParallelIterator`].
pub trait IntoParallelRefIterator<'data> {
    type Iter: ParallelIterator<Item = Self::Item>;
    type Item: Send + 'data;

    fn par_iter(&'data self) -> Self::Iter;
}

impl<'data, I: 'data + ?Sized> IntoParallelRefIterator<'data> for I
where
    &'data I: IntoParallelIterator,
{
    type Iter = <&'data I as IntoParallelIterator>::Iter;
    type Item = <&'data I as IntoParallelIterator>::Item;

    fn par_iter(&'data self) -> Self::Iter {
        self.into_par_iter()
    }
}

/// `par_iter_mut()` for anything whose mutable reference is [`IntoParallelIterator`].
pub trait IntoParallelRefMutIterator<'data> {
    type Iter: ParallelIterator<Item = Self::Item>;
    type Item: Send + 'data;

    fn par_iter_mut(&'data mut self) -> Self::Iter;
}

impl<'data, I: 'data + ?Sized> IntoParallelRefMutIterator<'data> for I
where
    &'data mut I: IntoParallelIterator,
{
    type Iter = <&'data mut I as IntoParallelIterator>::Iter;
    type Item = <&'data mut I as IntoParallelIterator>::Item;

    fn par_iter_mut(&'data mut self) -> Self::Iter {
        self.into_par_iter()
    }
}
