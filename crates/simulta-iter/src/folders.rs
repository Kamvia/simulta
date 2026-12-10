// File: simulta/crates/simulta-iter/src/folders.rs
use std::cmp::Ordering;
use std::collections::LinkedList;
use std::iter::{Product, Sum};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use crate::producer::{Folder, Producer};

pub(crate) struct ForEachFolder<F>(pub(crate) F);

impl<T, F: Fn(T) + Sync> Folder<T> for ForEachFolder<F> {
    type Result = ();

    fn consume<I: Iterator<Item = T>>(&self, iter: I) {
        iter.for_each(&self.0);
    }
    fn combine(&self, _: (), _: ()) {}
}

pub(crate) struct CountFolder;

impl<T> Folder<T> for CountFolder {
    type Result = usize;

    fn consume<I: Iterator<Item = T>>(&self, iter: I) -> usize {
        iter.count()
    }
    fn combine(&self, left: usize, right: usize) -> usize {
        left + right
    }
}

pub(crate) struct SumFolder<S>(PhantomData<fn() -> S>);

impl<S> SumFolder<S> {
    pub(crate) fn new() -> Self {
        SumFolder(PhantomData)
    }
}

impl<T, S> Folder<T> for SumFolder<S>
where
    S: Send + Sum<T> + Sum<S>,
{
    type Result = S;

    fn consume<I: Iterator<Item = T>>(&self, iter: I) -> S {
        iter.sum()
    }
    fn combine(&self, left: S, right: S) -> S {
        [left, right].into_iter().sum()
    }
}

pub(crate) struct ProductFolder<P>(PhantomData<fn() -> P>);

impl<P> ProductFolder<P> {
    pub(crate) fn new() -> Self {
        ProductFolder(PhantomData)
    }
}

impl<T, P> Folder<T> for ProductFolder<P>
where
    P: Send + Product<T> + Product<P>,
{
    type Result = P;

    fn consume<I: Iterator<Item = T>>(&self, iter: I) -> P {
        iter.product()
    }
    fn combine(&self, left: P, right: P) -> P {
        [left, right].into_iter().product()
    }
}

pub(crate) struct ReduceFolder<ID, OP> {
    pub(crate) identity: ID,
    pub(crate) op: OP,
}

impl<T, ID, OP> Folder<T> for ReduceFolder<ID, OP>
where
    T: Send,
    ID: Fn() -> T + Sync,
    OP: Fn(T, T) -> T + Sync,
{
    type Result = T;

    fn consume<I: Iterator<Item = T>>(&self, iter: I) -> T {
        iter.fold((self.identity)(), &self.op)
    }
    fn combine(&self, left: T, right: T) -> T {
        (self.op)(left, right)
    }
}

pub(crate) struct ReduceWithFolder<OP>(pub(crate) OP);

impl<T, OP> Folder<T> for ReduceWithFolder<OP>
where
    T: Send,
    OP: Fn(T, T) -> T + Sync,
{
    type Result = Option<T>;

    fn consume<I: Iterator<Item = T>>(&self, iter: I) -> Option<T> {
        iter.reduce(&self.0)
    }
    fn combine(&self, left: Option<T>, right: Option<T>) -> Option<T> {
        match (left, right) {
            (Some(a), Some(b)) => Some((self.0)(a, b)),
            (a, b) => a.or(b),
        }
    }
}

/// Minimum by comparator; ties resolve to the earliest item, matching `Iterator::min_by`.
pub(crate) struct MinByFolder<F>(pub(crate) F);

impl<T, F> Folder<T> for MinByFolder<F>
where
    T: Send,
    F: Fn(&T, &T) -> Ordering + Sync,
{
    type Result = Option<T>;

    fn consume<I: Iterator<Item = T>>(&self, iter: I) -> Option<T> {
        iter.min_by(&self.0)
    }
    fn combine(&self, left: Option<T>, right: Option<T>) -> Option<T> {
        match (left, right) {
            (Some(a), Some(b)) => Some(if (self.0)(&b, &a) == Ordering::Less { b } else { a }),
            (a, b) => a.or(b),
        }
    }
}

/// Maximum by comparator; ties resolve to the latest item, matching `Iterator::max_by`.
pub(crate) struct MaxByFolder<F>(pub(crate) F);

impl<T, F> Folder<T> for MaxByFolder<F>
where
    T: Send,
    F: Fn(&T, &T) -> Ordering + Sync,
{
    type Result = Option<T>;

    fn consume<I: Iterator<Item = T>>(&self, iter: I) -> Option<T> {
        iter.max_by(&self.0)
    }
    fn combine(&self, left: Option<T>, right: Option<T>) -> Option<T> {
        match (left, right) {
            (Some(a), Some(b)) => Some(if (self.0)(&b, &a) == Ordering::Less { a } else { b }),
            (a, b) => a.or(b),
        }
    }
}

/// Aligned to its own cache lines: every leaf polls `found` while the caller's stack frame,
/// where the folder lives, is written by the scheduler.
#[repr(align(128))]
pub(crate) struct AnyFolder<P> {
    predicate: P,
    found: AtomicBool,
}

impl<P> AnyFolder<P> {
    pub(crate) fn new(predicate: P) -> Self {
        AnyFolder { predicate, found: AtomicBool::new(false) }
    }
}

impl<T, P> Folder<T> for AnyFolder<P>
where
    P: Fn(T) -> bool + Sync,
{
    type Result = bool;

    fn consume<I: Iterator<Item = T>>(&self, iter: I) -> bool {
        for item in iter {
            if self.found.load(AtomicOrdering::Relaxed) {
                return true;
            }
            if (self.predicate)(item) {
                self.found.store(true, AtomicOrdering::Relaxed);
                return true;
            }
        }
        false
    }
    fn combine(&self, left: bool, right: bool) -> bool {
        left || right
    }
}

/// Aligned to its own cache lines: every leaf polls `found` while the caller's stack frame,
/// where the folder lives, is written by the scheduler.
#[repr(align(128))]
pub(crate) struct FindAnyFolder<P> {
    predicate: P,
    found: AtomicBool,
}

impl<P> FindAnyFolder<P> {
    pub(crate) fn new(predicate: P) -> Self {
        FindAnyFolder { predicate, found: AtomicBool::new(false) }
    }
}

impl<T, P> Folder<T> for FindAnyFolder<P>
where
    T: Send,
    P: Fn(&T) -> bool + Sync,
{
    type Result = Option<T>;

    fn consume<I: Iterator<Item = T>>(&self, iter: I) -> Option<T> {
        for item in iter {
            if self.found.load(AtomicOrdering::Relaxed) {
                return None;
            }
            if (self.predicate)(&item) {
                self.found.store(true, AtomicOrdering::Relaxed);
                return Some(item);
            }
        }
        None
    }
    fn combine(&self, left: Option<T>, right: Option<T>) -> Option<T> {
        left.or(right)
    }
}

pub(crate) struct FindFirstFolder<P>(pub(crate) P);

impl<T, P> Folder<T> for FindFirstFolder<P>
where
    T: Send,
    P: Fn(&T) -> bool + Sync,
{
    type Result = Option<T>;

    fn consume<I: Iterator<Item = T>>(&self, mut iter: I) -> Option<T> {
        iter.find(|item| (self.0)(item))
    }
    fn combine(&self, left: Option<T>, right: Option<T>) -> Option<T> {
        left.or(right)
    }
}

pub(crate) struct CollectVecFolder;

impl<T: Send> Folder<T> for CollectVecFolder {
    type Result = LinkedList<Vec<T>>;

    fn consume<I: Iterator<Item = T>>(&self, iter: I) -> LinkedList<Vec<T>> {
        let mut list = LinkedList::new();
        let vec: Vec<T> = iter.collect();
        if !vec.is_empty() {
            list.push_back(vec);
        }
        list
    }
    fn combine(&self, mut left: LinkedList<Vec<T>>, mut right: LinkedList<Vec<T>>) -> LinkedList<Vec<T>> {
        left.append(&mut right);
        left
    }
    fn consume_producer<P: Producer<Item = T>>(&self, producer: P) -> LinkedList<Vec<T>> {
        let mut vec = Vec::new();
        producer.fill_vec(&mut vec);
        let mut list = LinkedList::new();
        if !vec.is_empty() {
            list.push_back(vec);
        }
        list
    }
}
