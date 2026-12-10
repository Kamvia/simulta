// File: simulta/crates/simulta-iter/src/adapters.rs
use std::fmt;
use std::iter;
use std::ops::RangeFrom;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use simulta_core::CancelToken;

use crate::iter::{IndexedParallelIterator, ParallelIterator};
use crate::producer::{Producer, ProducerCallback, fill_filtered};

macro_rules! debug_base {
    ($name:ident < $($g:ident),+ >) => {
        impl<I: fmt::Debug, $($g),+> fmt::Debug for $name<I, $($g),+> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct(stringify!($name)).field("base", &self.base).finish_non_exhaustive()
            }
        }
    };
}

// ---------------------------------------------------------------------------- Map

#[must_use = "parallel iterators are lazy"]
pub struct Map<I, F> {
    base: I,
    f: F,
}
debug_base!(Map<F>);

impl<I, F> Map<I, F> {
    pub(crate) fn new(base: I, f: F) -> Self {
        Map { base, f }
    }
}

impl<I, F, R> ParallelIterator for Map<I, F>
where
    I: ParallelIterator,
    F: Fn(I::Item) -> R + Sync + Send,
    R: Send,
{
    type Item = R;

    fn with_producer<CB: ProducerCallback<R>>(self, callback: CB) -> CB::Output {
        let Map { base, f } = self;
        base.with_producer(MapCallback { callback, f: &f })
    }
}

impl<I, F, R> IndexedParallelIterator for Map<I, F>
where
    I: IndexedParallelIterator,
    F: Fn(I::Item) -> R + Sync + Send,
    R: Send,
{
    fn len(&self) -> usize {
        self.base.len()
    }
}

struct MapCallback<'f, CB, F> {
    callback: CB,
    f: &'f F,
}

impl<'f, T, R, CB, F> ProducerCallback<T> for MapCallback<'f, CB, F>
where
    CB: ProducerCallback<R>,
    F: Fn(T) -> R + Sync,
{
    type Output = CB::Output;

    fn callback<P: Producer<Item = T>>(self, base: P) -> CB::Output {
        self.callback.callback(MapProducer { base, f: self.f })
    }
}

struct MapProducer<'f, P, F> {
    base: P,
    f: &'f F,
}

impl<'f, P, F, R> Producer for MapProducer<'f, P, F>
where
    P: Producer,
    F: Fn(P::Item) -> R + Sync,
{
    type Item = R;
    type IntoIter = iter::Map<P::IntoIter, &'f F>;

    fn len(&self) -> usize {
        self.base.len()
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        let (l, r) = self.base.split_at(index);
        (MapProducer { base: l, f: self.f }, MapProducer { base: r, f: self.f })
    }
    fn into_iter(self) -> Self::IntoIter {
        self.base.into_iter().map(self.f)
    }
    fn min_len(&self) -> usize {
        self.base.min_len()
    }
    fn max_len(&self) -> usize {
        self.base.max_len()
    }
    fn fixed_basesize(&self) -> Option<usize> {
        self.base.fixed_basesize()
    }
}

// ---------------------------------------------------------------------------- Filter

#[must_use = "parallel iterators are lazy"]
pub struct Filter<I, P> {
    base: I,
    predicate: P,
}
debug_base!(Filter<P>);

impl<I, P> Filter<I, P> {
    pub(crate) fn new(base: I, predicate: P) -> Self {
        Filter { base, predicate }
    }
}

impl<I, P> ParallelIterator for Filter<I, P>
where
    I: ParallelIterator,
    P: Fn(&I::Item) -> bool + Sync + Send,
{
    type Item = I::Item;

    fn with_producer<CB: ProducerCallback<I::Item>>(self, callback: CB) -> CB::Output {
        let Filter { base, predicate } = self;
        base.with_producer(FilterCallback { callback, predicate: &predicate })
    }
}

struct FilterCallback<'f, CB, P> {
    callback: CB,
    predicate: &'f P,
}

impl<'f, T, CB, P> ProducerCallback<T> for FilterCallback<'f, CB, P>
where
    CB: ProducerCallback<T>,
    P: Fn(&T) -> bool + Sync,
{
    type Output = CB::Output;

    fn callback<B: Producer<Item = T>>(self, base: B) -> CB::Output {
        self.callback.callback(FilterProducer { base, predicate: self.predicate })
    }
}

struct FilterProducer<'f, B, P> {
    base: B,
    predicate: &'f P,
}

impl<'f, B, P> Producer for FilterProducer<'f, B, P>
where
    B: Producer,
    P: Fn(&B::Item) -> bool + Sync,
{
    type Item = B::Item;
    type IntoIter = iter::Filter<B::IntoIter, &'f P>;

    fn len(&self) -> usize {
        self.base.len()
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        let (l, r) = self.base.split_at(index);
        (FilterProducer { base: l, predicate: self.predicate }, FilterProducer { base: r, predicate: self.predicate })
    }
    fn into_iter(self) -> Self::IntoIter {
        self.base.into_iter().filter(self.predicate)
    }
    fn min_len(&self) -> usize {
        self.base.min_len()
    }
    fn max_len(&self) -> usize {
        self.base.max_len()
    }
    fn fixed_basesize(&self) -> Option<usize> {
        self.base.fixed_basesize()
    }
    fn fill_vec(self, out: &mut Vec<Self::Item>) {
        if std::mem::needs_drop::<B::Item>() {
            out.extend(self.into_iter());
        } else {
            fill_filtered(self.base.into_iter(), self.predicate, |item| item, out);
        }
    }
    fn fill_vec_copied<U: Copy>(self, out: &mut Vec<U>, copy: impl Fn(Self::Item) -> U) {
        // `U: Copy` has no drop glue; `copy` is pure, so applying it to rejected items is
        // unobservable.
        fill_filtered(self.base.into_iter(), self.predicate, copy, out);
    }
}

// ---------------------------------------------------------------------------- FilterMap

#[must_use = "parallel iterators are lazy"]
pub struct FilterMap<I, F> {
    base: I,
    f: F,
}
debug_base!(FilterMap<F>);

impl<I, F> FilterMap<I, F> {
    pub(crate) fn new(base: I, f: F) -> Self {
        FilterMap { base, f }
    }
}

impl<I, F, R> ParallelIterator for FilterMap<I, F>
where
    I: ParallelIterator,
    F: Fn(I::Item) -> Option<R> + Sync + Send,
    R: Send,
{
    type Item = R;

    fn with_producer<CB: ProducerCallback<R>>(self, callback: CB) -> CB::Output {
        let FilterMap { base, f } = self;
        base.with_producer(FilterMapCallback { callback, f: &f })
    }
}

struct FilterMapCallback<'f, CB, F> {
    callback: CB,
    f: &'f F,
}

impl<'f, T, R, CB, F> ProducerCallback<T> for FilterMapCallback<'f, CB, F>
where
    CB: ProducerCallback<R>,
    F: Fn(T) -> Option<R> + Sync,
{
    type Output = CB::Output;

    fn callback<P: Producer<Item = T>>(self, base: P) -> CB::Output {
        self.callback.callback(FilterMapProducer { base, f: self.f })
    }
}

struct FilterMapProducer<'f, P, F> {
    base: P,
    f: &'f F,
}

impl<'f, P, F, R> Producer for FilterMapProducer<'f, P, F>
where
    P: Producer,
    F: Fn(P::Item) -> Option<R> + Sync,
{
    type Item = R;
    type IntoIter = iter::FilterMap<P::IntoIter, &'f F>;

    fn len(&self) -> usize {
        self.base.len()
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        let (l, r) = self.base.split_at(index);
        (FilterMapProducer { base: l, f: self.f }, FilterMapProducer { base: r, f: self.f })
    }
    fn into_iter(self) -> Self::IntoIter {
        self.base.into_iter().filter_map(self.f)
    }
    fn min_len(&self) -> usize {
        self.base.min_len()
    }
    fn max_len(&self) -> usize {
        self.base.max_len()
    }
    fn fixed_basesize(&self) -> Option<usize> {
        self.base.fixed_basesize()
    }
}

// ---------------------------------------------------------------------------- FlatMapIter

#[must_use = "parallel iterators are lazy"]
pub struct FlatMapIter<I, F> {
    base: I,
    f: F,
}
debug_base!(FlatMapIter<F>);

impl<I, F> FlatMapIter<I, F> {
    pub(crate) fn new(base: I, f: F) -> Self {
        FlatMapIter { base, f }
    }
}

impl<I, F, U> ParallelIterator for FlatMapIter<I, F>
where
    I: ParallelIterator,
    F: Fn(I::Item) -> U + Sync + Send,
    U: IntoIterator,
    U::Item: Send,
{
    type Item = U::Item;

    fn with_producer<CB: ProducerCallback<U::Item>>(self, callback: CB) -> CB::Output {
        let FlatMapIter { base, f } = self;
        base.with_producer(FlatMapCallback { callback, f: &f })
    }
}

struct FlatMapCallback<'f, CB, F> {
    callback: CB,
    f: &'f F,
}

impl<'f, T, U, CB, F> ProducerCallback<T> for FlatMapCallback<'f, CB, F>
where
    CB: ProducerCallback<U::Item>,
    F: Fn(T) -> U + Sync,
    U: IntoIterator,
{
    type Output = CB::Output;

    fn callback<P: Producer<Item = T>>(self, base: P) -> CB::Output {
        self.callback.callback(FlatMapProducer { base, f: self.f })
    }
}

struct FlatMapProducer<'f, P, F> {
    base: P,
    f: &'f F,
}

impl<'f, P, F, U> Producer for FlatMapProducer<'f, P, F>
where
    P: Producer,
    F: Fn(P::Item) -> U + Sync,
    U: IntoIterator,
{
    type Item = U::Item;
    type IntoIter = iter::FlatMap<P::IntoIter, U, &'f F>;

    fn len(&self) -> usize {
        self.base.len()
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        let (l, r) = self.base.split_at(index);
        (FlatMapProducer { base: l, f: self.f }, FlatMapProducer { base: r, f: self.f })
    }
    fn into_iter(self) -> Self::IntoIter {
        self.base.into_iter().flat_map(self.f)
    }
    fn min_len(&self) -> usize {
        self.base.min_len()
    }
    fn max_len(&self) -> usize {
        self.base.max_len()
    }
    fn fixed_basesize(&self) -> Option<usize> {
        self.base.fixed_basesize()
    }
}

// ---------------------------------------------------------------------------- Inspect

#[must_use = "parallel iterators are lazy"]
pub struct Inspect<I, F> {
    base: I,
    f: F,
}
debug_base!(Inspect<F>);

impl<I, F> Inspect<I, F> {
    pub(crate) fn new(base: I, f: F) -> Self {
        Inspect { base, f }
    }
}

impl<I, F> ParallelIterator for Inspect<I, F>
where
    I: ParallelIterator,
    F: Fn(&I::Item) + Sync + Send,
{
    type Item = I::Item;

    fn with_producer<CB: ProducerCallback<I::Item>>(self, callback: CB) -> CB::Output {
        let Inspect { base, f } = self;
        base.with_producer(InspectCallback { callback, f: &f })
    }
}

impl<I, F> IndexedParallelIterator for Inspect<I, F>
where
    I: IndexedParallelIterator,
    F: Fn(&I::Item) + Sync + Send,
{
    fn len(&self) -> usize {
        self.base.len()
    }
}

struct InspectCallback<'f, CB, F> {
    callback: CB,
    f: &'f F,
}

impl<'f, T, CB, F> ProducerCallback<T> for InspectCallback<'f, CB, F>
where
    CB: ProducerCallback<T>,
    F: Fn(&T) + Sync,
{
    type Output = CB::Output;

    fn callback<P: Producer<Item = T>>(self, base: P) -> CB::Output {
        self.callback.callback(InspectProducer { base, f: self.f })
    }
}

struct InspectProducer<'f, P, F> {
    base: P,
    f: &'f F,
}

impl<'f, P, F> Producer for InspectProducer<'f, P, F>
where
    P: Producer,
    F: Fn(&P::Item) + Sync,
{
    type Item = P::Item;
    type IntoIter = iter::Inspect<P::IntoIter, &'f F>;

    fn len(&self) -> usize {
        self.base.len()
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        let (l, r) = self.base.split_at(index);
        (InspectProducer { base: l, f: self.f }, InspectProducer { base: r, f: self.f })
    }
    fn into_iter(self) -> Self::IntoIter {
        self.base.into_iter().inspect(self.f)
    }
    fn min_len(&self) -> usize {
        self.base.min_len()
    }
    fn max_len(&self) -> usize {
        self.base.max_len()
    }
    fn fixed_basesize(&self) -> Option<usize> {
        self.base.fixed_basesize()
    }
}

// ---------------------------------------------------------------------------- Cloned / Copied

#[derive(Debug)]
#[must_use = "parallel iterators are lazy"]
pub struct Cloned<I> {
    base: I,
}

impl<I> Cloned<I> {
    pub(crate) fn new(base: I) -> Self {
        Cloned { base }
    }
}

impl<'a, T, I> ParallelIterator for Cloned<I>
where
    I: ParallelIterator<Item = &'a T>,
    T: 'a + Clone + Send + Sync,
{
    type Item = T;

    fn with_producer<CB: ProducerCallback<T>>(self, callback: CB) -> CB::Output {
        self.base.with_producer(ClonedCallback { callback })
    }
}

impl<'a, T, I> IndexedParallelIterator for Cloned<I>
where
    I: IndexedParallelIterator<Item = &'a T>,
    T: 'a + Clone + Send + Sync,
{
    fn len(&self) -> usize {
        self.base.len()
    }
}

struct ClonedCallback<CB> {
    callback: CB,
}

impl<'a, T, CB> ProducerCallback<&'a T> for ClonedCallback<CB>
where
    CB: ProducerCallback<T>,
    T: 'a + Clone,
{
    type Output = CB::Output;

    fn callback<P: Producer<Item = &'a T>>(self, base: P) -> CB::Output {
        self.callback.callback(ClonedProducer { base })
    }
}

struct ClonedProducer<P> {
    base: P,
}

impl<'a, T, P> Producer for ClonedProducer<P>
where
    P: Producer<Item = &'a T>,
    T: 'a + Clone,
{
    type Item = T;
    type IntoIter = iter::Cloned<P::IntoIter>;

    fn len(&self) -> usize {
        self.base.len()
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        let (l, r) = self.base.split_at(index);
        (ClonedProducer { base: l }, ClonedProducer { base: r })
    }
    fn into_iter(self) -> Self::IntoIter {
        self.base.into_iter().cloned()
    }
    fn min_len(&self) -> usize {
        self.base.min_len()
    }
    fn max_len(&self) -> usize {
        self.base.max_len()
    }
    fn fixed_basesize(&self) -> Option<usize> {
        self.base.fixed_basesize()
    }
}

#[derive(Debug)]
#[must_use = "parallel iterators are lazy"]
pub struct Copied<I> {
    base: I,
}

impl<I> Copied<I> {
    pub(crate) fn new(base: I) -> Self {
        Copied { base }
    }
}

impl<'a, T, I> ParallelIterator for Copied<I>
where
    I: ParallelIterator<Item = &'a T>,
    T: 'a + Copy + Send + Sync,
{
    type Item = T;

    fn with_producer<CB: ProducerCallback<T>>(self, callback: CB) -> CB::Output {
        self.base.with_producer(CopiedCallback { callback })
    }
}

impl<'a, T, I> IndexedParallelIterator for Copied<I>
where
    I: IndexedParallelIterator<Item = &'a T>,
    T: 'a + Copy + Send + Sync,
{
    fn len(&self) -> usize {
        self.base.len()
    }
}

struct CopiedCallback<CB> {
    callback: CB,
}

impl<'a, T, CB> ProducerCallback<&'a T> for CopiedCallback<CB>
where
    CB: ProducerCallback<T>,
    T: 'a + Copy,
{
    type Output = CB::Output;

    fn callback<P: Producer<Item = &'a T>>(self, base: P) -> CB::Output {
        self.callback.callback(CopiedProducer { base })
    }
}

struct CopiedProducer<P> {
    base: P,
}

impl<'a, T, P> Producer for CopiedProducer<P>
where
    P: Producer<Item = &'a T>,
    T: 'a + Copy,
{
    type Item = T;
    type IntoIter = iter::Copied<P::IntoIter>;

    fn len(&self) -> usize {
        self.base.len()
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        let (l, r) = self.base.split_at(index);
        (CopiedProducer { base: l }, CopiedProducer { base: r })
    }
    fn into_iter(self) -> Self::IntoIter {
        self.base.into_iter().copied()
    }
    fn min_len(&self) -> usize {
        self.base.min_len()
    }
    fn max_len(&self) -> usize {
        self.base.max_len()
    }
    fn fixed_basesize(&self) -> Option<usize> {
        self.base.fixed_basesize()
    }
    fn fill_vec(self, out: &mut Vec<T>) {
        self.base.fill_vec_copied(out, |item: &T| *item);
    }
}

// ---------------------------------------------------------------------------- Fold

#[must_use = "parallel iterators are lazy"]
pub struct Fold<I, ID, F> {
    base: I,
    identity: ID,
    fold_op: F,
}

impl<I: fmt::Debug, ID, F> fmt::Debug for Fold<I, ID, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fold").field("base", &self.base).finish_non_exhaustive()
    }
}

impl<I, ID, F> Fold<I, ID, F> {
    pub(crate) fn new(base: I, identity: ID, fold_op: F) -> Self {
        Fold { base, identity, fold_op }
    }
}

impl<I, ID, F, U> ParallelIterator for Fold<I, ID, F>
where
    I: ParallelIterator,
    ID: Fn() -> U + Sync + Send,
    F: Fn(U, I::Item) -> U + Sync + Send,
    U: Send,
{
    type Item = U;

    fn with_producer<CB: ProducerCallback<U>>(self, callback: CB) -> CB::Output {
        let Fold { base, identity, fold_op } = self;
        base.with_producer(FoldCallback { callback, identity: &identity, fold_op: &fold_op })
    }
}

struct FoldCallback<'f, CB, ID, F> {
    callback: CB,
    identity: &'f ID,
    fold_op: &'f F,
}

impl<'f, T, U, CB, ID, F> ProducerCallback<T> for FoldCallback<'f, CB, ID, F>
where
    CB: ProducerCallback<U>,
    ID: Fn() -> U + Sync,
    F: Fn(U, T) -> U + Sync,
{
    type Output = CB::Output;

    fn callback<P: Producer<Item = T>>(self, base: P) -> CB::Output {
        self.callback.callback(FoldProducer { base, identity: self.identity, fold_op: self.fold_op })
    }
}

struct FoldProducer<'f, P, ID, F> {
    base: P,
    identity: &'f ID,
    fold_op: &'f F,
}

impl<'f, P, ID, F, U> Producer for FoldProducer<'f, P, ID, F>
where
    P: Producer,
    ID: Fn() -> U + Sync,
    F: Fn(U, P::Item) -> U + Sync,
{
    type Item = U;
    type IntoIter = iter::Once<U>;

    fn len(&self) -> usize {
        self.base.len()
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        let (l, r) = self.base.split_at(index);
        (
            FoldProducer { base: l, identity: self.identity, fold_op: self.fold_op },
            FoldProducer { base: r, identity: self.identity, fold_op: self.fold_op },
        )
    }
    fn into_iter(self) -> Self::IntoIter {
        iter::once(self.base.into_iter().fold((self.identity)(), self.fold_op))
    }
    fn min_len(&self) -> usize {
        self.base.min_len()
    }
    fn max_len(&self) -> usize {
        self.base.max_len()
    }
    fn fixed_basesize(&self) -> Option<usize> {
        self.base.fixed_basesize()
    }
}

// ---------------------------------------------------------------------------- Enumerate

#[derive(Debug)]
#[must_use = "parallel iterators are lazy"]
pub struct Enumerate<I> {
    base: I,
}

impl<I> Enumerate<I> {
    pub(crate) fn new(base: I) -> Self {
        Enumerate { base }
    }
}

impl<I: IndexedParallelIterator> ParallelIterator for Enumerate<I> {
    type Item = (usize, I::Item);

    fn with_producer<CB: ProducerCallback<Self::Item>>(self, callback: CB) -> CB::Output {
        self.base.with_producer(EnumerateCallback { callback })
    }
}

impl<I: IndexedParallelIterator> IndexedParallelIterator for Enumerate<I> {
    fn len(&self) -> usize {
        self.base.len()
    }
}

struct EnumerateCallback<CB> {
    callback: CB,
}

impl<T, CB> ProducerCallback<T> for EnumerateCallback<CB>
where
    CB: ProducerCallback<(usize, T)>,
{
    type Output = CB::Output;

    fn callback<P: Producer<Item = T>>(self, base: P) -> CB::Output {
        self.callback.callback(EnumerateProducer { base, offset: 0 })
    }
}

struct EnumerateProducer<P> {
    base: P,
    offset: usize,
}

impl<P: Producer> Producer for EnumerateProducer<P> {
    type Item = (usize, P::Item);
    type IntoIter = iter::Zip<RangeFrom<usize>, P::IntoIter>;

    fn len(&self) -> usize {
        self.base.len()
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        let (l, r) = self.base.split_at(index);
        (EnumerateProducer { base: l, offset: self.offset }, EnumerateProducer { base: r, offset: self.offset + index })
    }
    fn into_iter(self) -> Self::IntoIter {
        (self.offset..).zip(self.base.into_iter())
    }
    fn min_len(&self) -> usize {
        self.base.min_len()
    }
    fn max_len(&self) -> usize {
        self.base.max_len()
    }
    fn fixed_basesize(&self) -> Option<usize> {
        self.base.fixed_basesize()
    }
}

// ---------------------------------------------------------------------------- Zip

#[derive(Debug)]
#[must_use = "parallel iterators are lazy"]
pub struct Zip<A, B> {
    a: A,
    b: B,
}

impl<A, B> Zip<A, B> {
    pub(crate) fn new(a: A, b: B) -> Self {
        Zip { a, b }
    }
}

impl<A, B> ParallelIterator for Zip<A, B>
where
    A: IndexedParallelIterator,
    B: IndexedParallelIterator,
{
    type Item = (A::Item, B::Item);

    fn with_producer<CB: ProducerCallback<Self::Item>>(self, callback: CB) -> CB::Output {
        let Zip { a, b } = self;
        a.with_producer(ZipCallbackA { callback, b })
    }
}

impl<A, B> IndexedParallelIterator for Zip<A, B>
where
    A: IndexedParallelIterator,
    B: IndexedParallelIterator,
{
    fn len(&self) -> usize {
        self.a.len().min(self.b.len())
    }
}

struct ZipCallbackA<CB, B> {
    callback: CB,
    b: B,
}

impl<TA, CB, B> ProducerCallback<TA> for ZipCallbackA<CB, B>
where
    B: IndexedParallelIterator,
    CB: ProducerCallback<(TA, B::Item)>,
{
    type Output = CB::Output;

    fn callback<PA: Producer<Item = TA>>(self, a: PA) -> CB::Output {
        self.b.with_producer(ZipCallbackB { callback: self.callback, a })
    }
}

struct ZipCallbackB<CB, PA> {
    callback: CB,
    a: PA,
}

impl<TB, CB, PA> ProducerCallback<TB> for ZipCallbackB<CB, PA>
where
    PA: Producer,
    CB: ProducerCallback<(PA::Item, TB)>,
{
    type Output = CB::Output;

    fn callback<PB: Producer<Item = TB>>(self, b: PB) -> CB::Output {
        let n = self.a.len().min(b.len());
        let a = if self.a.len() > n { self.a.split_at(n).0 } else { self.a };
        let b = if b.len() > n { b.split_at(n).0 } else { b };
        self.callback.callback(ZipProducer { a, b })
    }
}

struct ZipProducer<A, B> {
    a: A,
    b: B,
}

impl<A: Producer, B: Producer> Producer for ZipProducer<A, B> {
    type Item = (A::Item, B::Item);
    type IntoIter = iter::Zip<A::IntoIter, B::IntoIter>;

    fn len(&self) -> usize {
        self.a.len().min(self.b.len())
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        let (al, ar) = self.a.split_at(index);
        let (bl, br) = self.b.split_at(index);
        (ZipProducer { a: al, b: bl }, ZipProducer { a: ar, b: br })
    }
    fn into_iter(self) -> Self::IntoIter {
        self.a.into_iter().zip(self.b.into_iter())
    }
    fn min_len(&self) -> usize {
        self.a.min_len().max(self.b.min_len())
    }
    fn max_len(&self) -> usize {
        self.a.max_len().min(self.b.max_len())
    }
    fn fixed_basesize(&self) -> Option<usize> {
        self.a.fixed_basesize().or_else(|| self.b.fixed_basesize())
    }
}

// ---------------------------------------------------------------------------- MinLen / MaxLen

#[derive(Debug)]
#[must_use = "parallel iterators are lazy"]
pub struct MinLen<I> {
    base: I,
    min: usize,
}

impl<I> MinLen<I> {
    pub(crate) fn new(base: I, min: usize) -> Self {
        MinLen { base, min }
    }
}

impl<I: ParallelIterator> ParallelIterator for MinLen<I> {
    type Item = I::Item;

    fn with_producer<CB: ProducerCallback<I::Item>>(self, callback: CB) -> CB::Output {
        self.base.with_producer(LenCallback { callback, min: self.min, max: usize::MAX, fixed: None })
    }
}

impl<I: IndexedParallelIterator> IndexedParallelIterator for MinLen<I> {
    fn len(&self) -> usize {
        self.base.len()
    }
}

#[derive(Debug)]
#[must_use = "parallel iterators are lazy"]
pub struct MaxLen<I> {
    base: I,
    max: usize,
}

impl<I> MaxLen<I> {
    pub(crate) fn new(base: I, max: usize) -> Self {
        MaxLen { base, max }
    }
}

impl<I: ParallelIterator> ParallelIterator for MaxLen<I> {
    type Item = I::Item;

    fn with_producer<CB: ProducerCallback<I::Item>>(self, callback: CB) -> CB::Output {
        self.base.with_producer(LenCallback { callback, min: 1, max: self.max.max(1), fixed: None })
    }
}

impl<I: IndexedParallelIterator> IndexedParallelIterator for MaxLen<I> {
    fn len(&self) -> usize {
        self.base.len()
    }
}

struct LenCallback<CB> {
    callback: CB,
    min: usize,
    max: usize,
    fixed: Option<usize>,
}

impl<T, CB: ProducerCallback<T>> ProducerCallback<T> for LenCallback<CB> {
    type Output = CB::Output;

    fn callback<P: Producer<Item = T>>(self, base: P) -> CB::Output {
        self.callback.callback(LenProducer { base, min: self.min, max: self.max, fixed: self.fixed })
    }
}

struct LenProducer<P> {
    base: P,
    min: usize,
    max: usize,
    fixed: Option<usize>,
}

impl<P: Producer> Producer for LenProducer<P> {
    type Item = P::Item;
    type IntoIter = P::IntoIter;

    fn len(&self) -> usize {
        self.base.len()
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        let (l, r) = self.base.split_at(index);
        (
            LenProducer { base: l, min: self.min, max: self.max, fixed: self.fixed },
            LenProducer { base: r, min: self.min, max: self.max, fixed: self.fixed },
        )
    }
    fn into_iter(self) -> Self::IntoIter {
        self.base.into_iter()
    }
    fn min_len(&self) -> usize {
        self.base.min_len().max(self.min)
    }
    fn max_len(&self) -> usize {
        self.base.max_len().min(self.max)
    }
    fn fixed_basesize(&self) -> Option<usize> {
        self.fixed.or_else(|| self.base.fixed_basesize())
    }
    fn fill_vec(self, out: &mut Vec<Self::Item>) {
        self.base.fill_vec(out);
    }
    fn fill_vec_copied<U: Copy>(self, out: &mut Vec<U>, copy: impl Fn(Self::Item) -> U) {
        self.base.fill_vec_copied(out, copy);
    }
}

// ---------------------------------------------------------------------------- LeafTime

/// Leaf length while no leaf has been timed yet: small, so the first estimate arrives early.
const PROBE_LEAF_LEN: usize = 64;

/// Learned cost per item for [`ParallelIterator::with_leaf_timer`]. Cloning shares the
/// estimate, so one timer reused across calls over similar work starts each call with the
/// right leaf size.
#[derive(Clone)]
pub struct LeafTimer(Arc<LeafTimerState>);

struct LeafTimerState {
    target_ns: f64,
    /// Smoothed nanoseconds per item as `f64` bits; 0 while unknown.
    ns_per_item: AtomicU64,
}

impl fmt::Debug for LeafTimer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LeafTimer").field("target", &self.target()).field("item_time", &self.item_time()).finish()
    }
}

impl LeafTimer {
    /// Aims for sequential leaves of about `target` each (at least 1 µs).
    pub fn new(target: Duration) -> Self {
        let target_ns = target.max(Duration::from_micros(1)).as_nanos() as f64;
        LeafTimer(Arc::new(LeafTimerState { target_ns, ns_per_item: AtomicU64::new(0) }))
    }

    pub fn target(&self) -> Duration {
        Duration::from_nanos(self.0.target_ns as u64)
    }

    /// Smoothed time per item measured so far.
    pub fn item_time(&self) -> Option<Duration> {
        self.0.per_item().map(|ns| Duration::from_nanos(ns.round() as u64))
    }

    /// Leaf length the timer currently aims for.
    pub fn leaf_len(&self) -> Option<usize> {
        self.0.ideal_len()
    }
}

impl LeafTimerState {
    fn per_item(&self) -> Option<f64> {
        let bits = self.ns_per_item.load(Ordering::Relaxed);
        (bits != 0).then(|| f64::from_bits(bits))
    }

    fn ideal_len(&self) -> Option<usize> {
        // Saturating float-to-int conversion; at least one item.
        self.per_item().map(|ns| ((self.target_ns / ns.max(1e-3)) as usize).max(1))
    }

    fn record(&self, items: usize, elapsed: Duration) {
        if items == 0 {
            return;
        }
        let sample = (elapsed.as_nanos() as f64 / items as f64).max(1e-3);
        let _ = self.ns_per_item.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |bits| {
            let next = if bits == 0 {
                sample
            } else {
                // A leaf preempted mid-run reports a wall time far above its real cost; cap
                // each sample at 4x the estimate so such outliers cannot swamp it, while a
                // genuine change in cost still converges within a few leaves.
                let old = f64::from_bits(bits);
                0.75 * old + 0.25 * sample.min(4.0 * old)
            };
            Some(next.to_bits())
        });
    }
}

/// Adapter behind [`ParallelIterator::with_leaf_time`] and
/// [`ParallelIterator::with_leaf_timer`].
#[derive(Debug)]
#[must_use = "parallel iterators are lazy"]
pub struct LeafTime<I> {
    base: I,
    timer: LeafTimer,
}

impl<I> LeafTime<I> {
    pub(crate) fn new(base: I, timer: LeafTimer) -> Self {
        LeafTime { base, timer }
    }
}

impl<I: ParallelIterator> ParallelIterator for LeafTime<I> {
    type Item = I::Item;

    fn with_producer<CB: ProducerCallback<I::Item>>(self, callback: CB) -> CB::Output {
        let LeafTime { base, timer } = self;
        base.with_producer(LeafTimeCallback { callback, state: &timer.0 })
    }
}

impl<I: IndexedParallelIterator> IndexedParallelIterator for LeafTime<I> {
    fn len(&self) -> usize {
        self.base.len()
    }
}

struct LeafTimeCallback<'t, CB> {
    callback: CB,
    state: &'t LeafTimerState,
}

impl<'t, T, CB: ProducerCallback<T>> ProducerCallback<T> for LeafTimeCallback<'t, CB> {
    type Output = CB::Output;

    fn callback<P: Producer<Item = T>>(self, base: P) -> CB::Output {
        self.callback.callback(LeafTimeProducer { base, state: self.state })
    }
}

struct LeafTimeProducer<'t, P> {
    base: P,
    state: &'t LeafTimerState,
}

impl<'t, P: Producer> Producer for LeafTimeProducer<'t, P> {
    type Item = P::Item;
    type IntoIter = TimedIter<'t, P::IntoIter>;

    fn len(&self) -> usize {
        self.base.len()
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        let (l, r) = self.base.split_at(index);
        (LeafTimeProducer { base: l, state: self.state }, LeafTimeProducer { base: r, state: self.state })
    }
    fn into_iter(self) -> Self::IntoIter {
        let _record = RecordOnDrop { positions: self.base.len(), state: self.state, start: Instant::now() };
        TimedIter { inner: self.base.into_iter(), _record }
    }
    fn min_len(&self) -> usize {
        // Explicit bounds win over the learned ones. A leaf splits only while half of it
        // reaches the minimum, so the learned minimum stays at or below half the explicit
        // maximum; otherwise leaves between max and 2 * min could never be split below max.
        let base = self.base.min_len();
        self.state.ideal_len().map_or(base, |ideal| base.max((ideal / 2).min(self.base.max_len() / 2)))
    }
    fn max_len(&self) -> usize {
        let base = self.base.max_len();
        let ours = self.state.ideal_len().map_or(PROBE_LEAF_LEN, |ideal| ideal.saturating_mul(2));
        base.min(ours.max(self.min_len()))
    }
    fn fixed_basesize(&self) -> Option<usize> {
        self.base.fixed_basesize()
    }
    fn fill_vec(self, out: &mut Vec<Self::Item>) {
        let (positions, start) = (self.base.len(), Instant::now());
        self.base.fill_vec(out);
        self.state.record(positions, start.elapsed());
    }
    fn fill_vec_copied<U: Copy>(self, out: &mut Vec<U>, copy: impl Fn(Self::Item) -> U) {
        let (positions, start) = (self.base.len(), Instant::now());
        self.base.fill_vec_copied(out, copy);
        self.state.record(positions, start.elapsed());
    }
}

/// Leaf iterator that reports its time per position to the timer when the folder is done
/// with it (dropped, or consumed by `fold`).
pub struct TimedIter<'t, I> {
    inner: I,
    _record: RecordOnDrop<'t>,
}

impl<I> fmt::Debug for TimedIter<'_, I> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TimedIter").field("positions", &self._record.positions).finish_non_exhaustive()
    }
}

struct RecordOnDrop<'t> {
    positions: usize,
    state: &'t LeafTimerState,
    start: Instant,
}

impl Drop for RecordOnDrop<'_> {
    fn drop(&mut self) {
        self.state.record(self.positions, self.start.elapsed());
    }
}

impl<I: Iterator> Iterator for TimedIter<'_, I> {
    type Item = I::Item;

    #[inline]
    fn next(&mut self) -> Option<I::Item> {
        self.inner.next()
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
    #[inline]
    fn fold<B, F: FnMut(B, I::Item) -> B>(self, init: B, f: F) -> B {
        // Keeps the inner iterator's internal-iteration fast path; the guard records when
        // it goes out of scope after the fold.
        let TimedIter { inner, _record } = self;
        inner.fold(init, f)
    }
}

// ---------------------------------------------------------------------------- Deterministic

/// Splits purely by length into leaves of at most `basesize` items (ThreadsX style), so the
/// shape of the reduction tree does not depend on thread count or stealing.
#[derive(Debug)]
#[must_use = "parallel iterators are lazy"]
pub struct Deterministic<I> {
    base: I,
    basesize: usize,
}

impl<I> Deterministic<I> {
    pub(crate) fn new(base: I, basesize: usize) -> Self {
        Deterministic { base, basesize: basesize.max(1) }
    }
}

impl<I: ParallelIterator> ParallelIterator for Deterministic<I> {
    type Item = I::Item;

    fn with_producer<CB: ProducerCallback<I::Item>>(self, callback: CB) -> CB::Output {
        self.base.with_producer(LenCallback { callback, min: 1, max: usize::MAX, fixed: Some(self.basesize) })
    }
}

impl<I: IndexedParallelIterator> IndexedParallelIterator for Deterministic<I> {
    fn len(&self) -> usize {
        self.base.len()
    }
}

// ---------------------------------------------------------------------------- Cancellable

const CANCEL_CHECK_INTERVAL: u32 = 64;

#[derive(Debug)]
#[must_use = "parallel iterators are lazy"]
pub struct Cancellable<I> {
    base: I,
    token: CancelToken,
}

impl<I> Cancellable<I> {
    pub(crate) fn new(base: I, token: CancelToken) -> Self {
        Cancellable { base, token }
    }
}

impl<I: ParallelIterator> ParallelIterator for Cancellable<I> {
    type Item = I::Item;

    fn with_producer<CB: ProducerCallback<I::Item>>(self, callback: CB) -> CB::Output {
        let Cancellable { base, token } = self;
        base.with_producer(CancelCallback { callback, token: &token })
    }
}

struct CancelCallback<'t, CB> {
    callback: CB,
    token: &'t CancelToken,
}

impl<T, CB: ProducerCallback<T>> ProducerCallback<T> for CancelCallback<'_, CB> {
    type Output = CB::Output;

    fn callback<P: Producer<Item = T>>(self, base: P) -> CB::Output {
        self.callback.callback(CancelProducer { base, token: self.token })
    }
}

struct CancelProducer<'t, P> {
    base: P,
    token: &'t CancelToken,
}

impl<'t, P: Producer> Producer for CancelProducer<'t, P> {
    type Item = P::Item;
    type IntoIter = CancelIter<'t, P::IntoIter>;

    fn len(&self) -> usize {
        if self.token.is_cancelled() { 0 } else { self.base.len() }
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        let (l, r) = self.base.split_at(index);
        (CancelProducer { base: l, token: self.token }, CancelProducer { base: r, token: self.token })
    }
    fn into_iter(self) -> Self::IntoIter {
        CancelIter { inner: self.base.into_iter(), token: self.token, countdown: 0, stopped: false }
    }
    fn min_len(&self) -> usize {
        self.base.min_len()
    }
    fn max_len(&self) -> usize {
        self.base.max_len()
    }
    fn fixed_basesize(&self) -> Option<usize> {
        self.base.fixed_basesize()
    }
}

/// Iterator that stops once its token is cancelled (checked every 64 items).
pub struct CancelIter<'t, I> {
    inner: I,
    token: &'t CancelToken,
    countdown: u32,
    stopped: bool,
}

impl<I> fmt::Debug for CancelIter<'_, I> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CancelIter").field("stopped", &self.stopped).finish_non_exhaustive()
    }
}

impl<I: Iterator> Iterator for CancelIter<'_, I> {
    type Item = I::Item;

    #[inline]
    fn next(&mut self) -> Option<I::Item> {
        if self.stopped {
            return None;
        }
        if self.countdown == 0 {
            if self.token.is_cancelled() {
                self.stopped = true;
                return None;
            }
            self.countdown = CANCEL_CHECK_INTERVAL;
        }
        self.countdown -= 1;
        self.inner.next()
    }
}
