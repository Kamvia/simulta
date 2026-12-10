// File: simulta/crates/simulta-iter/src/fallible.rs
//! Fallible combinators: `try_for_each`, `try_fold`, `try_reduce`, `try_collect`.
//!
//! The first failure raises a stop flag shared by every leaf of the run. Leaves check it
//! when they start and then every 32 items, so remaining work drains quickly and the failure
//! reaches the caller. When several items fail concurrently, which failure is returned is
//! unspecified.

use std::fmt;
use std::iter;
use std::ops::ControlFlow;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use simulta_core::CancelToken;

use crate::adapters::Cancellable;
use crate::collect::FromParallelIterator;
use crate::iter::{IntoParallelIterator, ParallelIterator};
use crate::producer::{Folder, Producer, ProducerCallback};

/// Items a leaf processes between two reads of the stop flag.
const STOP_CHECK_INTERVAL: u32 = 32;

/// Stop flag shared by the leaves of one fallible run.
///
/// A plain flag rather than a `CancelToken`: it is never cancelled from outside, needs no
/// reason or deadline, and is read on the hot path. It only short-cuts work; results still
/// travel through the folders' return values, so relaxed ordering is enough.
/// Aligned to its own cache lines: it lives in the caller's stack frame next to data the
/// scheduler writes, and every leaf polls it; sharing a line cost about 30% at two threads.
#[derive(Default)]
#[repr(align(128))]
pub(crate) struct StopFlag(AtomicBool);

impl StopFlag {
    #[inline]
    pub(crate) fn set(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    #[inline]
    fn is_set(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    /// Per-leaf reader that looks at the flag on the first item and then every
    /// `STOP_CHECK_INTERVAL` items, keeping the check out of most iterations.
    #[inline]
    fn poller(&self) -> StopPoller<'_> {
        StopPoller { flag: self, countdown: 0 }
    }
}

struct StopPoller<'a> {
    flag: &'a StopFlag,
    countdown: u32,
}

impl StopPoller<'_> {
    #[inline]
    fn should_stop(&mut self) -> bool {
        if self.countdown == 0 {
            self.countdown = STOP_CHECK_INTERVAL - 1;
            return self.flag.is_set();
        }
        self.countdown -= 1;
        false
    }
}

/// Types usable as the result of a fallible operation: `Result`, `Option` and `ControlFlow`.
///
/// A stable stand-in for `std::ops::Try`.
pub trait Fallible: Sized {
    /// Value carried on success.
    type Output;
    /// Value carried on failure, convertible back into `Self`.
    type Residual;

    fn from_output(output: Self::Output) -> Self;
    fn from_residual(residual: Self::Residual) -> Self;
    fn branch(self) -> ControlFlow<Self::Residual, Self::Output>;
}

impl<T, E> Fallible for Result<T, E> {
    type Output = T;
    type Residual = E;

    #[inline]
    fn from_output(output: T) -> Self {
        Ok(output)
    }
    #[inline]
    fn from_residual(residual: E) -> Self {
        Err(residual)
    }
    #[inline]
    fn branch(self) -> ControlFlow<E, T> {
        match self {
            Ok(v) => ControlFlow::Continue(v),
            Err(e) => ControlFlow::Break(e),
        }
    }
}

impl<T> Fallible for Option<T> {
    type Output = T;
    type Residual = ();

    #[inline]
    fn from_output(output: T) -> Self {
        Some(output)
    }
    #[inline]
    fn from_residual((): ()) -> Self {
        None
    }
    #[inline]
    fn branch(self) -> ControlFlow<(), T> {
        match self {
            Some(v) => ControlFlow::Continue(v),
            None => ControlFlow::Break(()),
        }
    }
}

impl<B, C> Fallible for ControlFlow<B, C> {
    type Output = C;
    type Residual = B;

    #[inline]
    fn from_output(output: C) -> Self {
        ControlFlow::Continue(output)
    }
    #[inline]
    fn from_residual(residual: B) -> Self {
        ControlFlow::Break(residual)
    }
    #[inline]
    fn branch(self) -> Self {
        self
    }
}

pub(crate) struct TryForEachFolder<'t, F> {
    pub(crate) op: F,
    pub(crate) stop: &'t StopFlag,
}

impl<T, F, R> Folder<T> for TryForEachFolder<'_, F>
where
    F: Fn(T) -> R + Sync,
    R: Fallible<Output = ()> + Send,
{
    type Result = R;

    fn consume<I: Iterator<Item = T>>(&self, iter: I) -> R {
        let mut poll = self.stop.poller();
        for item in iter {
            if poll.should_stop() {
                break;
            }
            if let ControlFlow::Break(residual) = (self.op)(item).branch() {
                self.stop.set();
                return R::from_residual(residual);
            }
        }
        R::from_output(())
    }

    fn combine(&self, left: R, right: R) -> R {
        match left.branch() {
            ControlFlow::Break(residual) => R::from_residual(residual),
            ControlFlow::Continue(()) => right,
        }
    }
}

pub(crate) struct TryReduceFolder<'t, ID, OP> {
    pub(crate) identity: ID,
    pub(crate) op: OP,
    pub(crate) stop: &'t StopFlag,
}

impl<R, T, ID, OP> Folder<R> for TryReduceFolder<'_, ID, OP>
where
    R: Fallible<Output = T> + Send,
    ID: Fn() -> T + Sync,
    OP: Fn(T, T) -> R + Sync,
{
    type Result = R;

    fn consume<I: Iterator<Item = R>>(&self, iter: I) -> R {
        let mut acc = (self.identity)();
        let mut poll = self.stop.poller();
        for item in iter {
            if poll.should_stop() {
                break;
            }
            let step = match item.branch() {
                ControlFlow::Continue(value) => (self.op)(acc, value).branch(),
                ControlFlow::Break(residual) => ControlFlow::Break(residual),
            };
            match step {
                ControlFlow::Continue(next) => acc = next,
                ControlFlow::Break(residual) => {
                    self.stop.set();
                    return R::from_residual(residual);
                }
            }
        }
        R::from_output(acc)
    }

    fn combine(&self, left: R, right: R) -> R {
        let left = match left.branch() {
            ControlFlow::Continue(value) => value,
            ControlFlow::Break(residual) => return R::from_residual(residual),
        };
        let right = match right.branch() {
            ControlFlow::Continue(value) => value,
            ControlFlow::Break(residual) => return R::from_residual(residual),
        };
        settle(self.stop, (self.op)(left, right))
    }
}

pub(crate) struct TryReduceWithFolder<'t, OP> {
    pub(crate) op: OP,
    pub(crate) stop: &'t StopFlag,
}

impl<R, T, OP> Folder<R> for TryReduceWithFolder<'_, OP>
where
    R: Fallible<Output = T> + Send,
    OP: Fn(T, T) -> R + Sync,
{
    type Result = Option<R>;

    fn consume<I: Iterator<Item = R>>(&self, iter: I) -> Option<R> {
        let mut acc: Option<T> = None;
        let mut poll = self.stop.poller();
        for item in iter {
            if poll.should_stop() {
                break;
            }
            let value = match item.branch() {
                ControlFlow::Continue(value) => value,
                ControlFlow::Break(residual) => {
                    self.stop.set();
                    return Some(R::from_residual(residual));
                }
            };
            acc = Some(match acc {
                None => value,
                Some(prev) => match (self.op)(prev, value).branch() {
                    ControlFlow::Continue(next) => next,
                    ControlFlow::Break(residual) => {
                        self.stop.set();
                        return Some(R::from_residual(residual));
                    }
                },
            });
        }
        acc.map(R::from_output)
    }

    fn combine(&self, left: Option<R>, right: Option<R>) -> Option<R> {
        match (left, right) {
            (Some(left), Some(right)) => {
                let left = match left.branch() {
                    ControlFlow::Continue(value) => value,
                    ControlFlow::Break(residual) => return Some(R::from_residual(residual)),
                };
                let right = match right.branch() {
                    ControlFlow::Continue(value) => value,
                    ControlFlow::Break(residual) => return Some(R::from_residual(residual)),
                };
                Some(settle(self.stop, (self.op)(left, right)))
            }
            (a, b) => a.or(b),
        }
    }
}

/// Raises the stop flag if a combined result failed.
fn settle<R: Fallible>(stop: &StopFlag, merged: R) -> R {
    match merged.branch() {
        ControlFlow::Continue(value) => R::from_output(value),
        ControlFlow::Break(residual) => {
            stop.set();
            R::from_residual(residual)
        }
    }
}

/// Parallel iterator returned by [`ParallelIterator::try_fold`].
pub struct TryFold<I, ID, F> {
    base: I,
    identity: ID,
    fold_op: F,
}

impl<I: fmt::Debug, ID, F> fmt::Debug for TryFold<I, ID, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TryFold").field("base", &self.base).finish_non_exhaustive()
    }
}

impl<I, ID, F> TryFold<I, ID, F> {
    pub(crate) fn new(base: I, identity: ID, fold_op: F) -> Self {
        TryFold { base, identity, fold_op }
    }
}

impl<I, ID, F, T, R> ParallelIterator for TryFold<I, ID, F>
where
    I: ParallelIterator,
    ID: Fn() -> T + Sync + Send,
    F: Fn(T, I::Item) -> R + Sync + Send,
    R: Fallible<Output = T> + Send,
{
    type Item = R;

    fn with_producer<CB: ProducerCallback<R>>(self, callback: CB) -> CB::Output {
        let TryFold { base, identity, fold_op } = self;
        let stop = StopFlag::default();
        base.with_producer(TryFoldCallback { callback, identity: &identity, fold_op: &fold_op, stop: &stop })
    }
}

struct TryFoldCallback<'f, CB, ID, F> {
    callback: CB,
    identity: &'f ID,
    fold_op: &'f F,
    stop: &'f StopFlag,
}

impl<'f, X, T, R, CB, ID, F> ProducerCallback<X> for TryFoldCallback<'f, CB, ID, F>
where
    CB: ProducerCallback<R>,
    ID: Fn() -> T + Sync,
    F: Fn(T, X) -> R + Sync,
    R: Fallible<Output = T>,
{
    type Output = CB::Output;

    fn callback<P: Producer<Item = X>>(self, base: P) -> CB::Output {
        self.callback.callback(TryFoldProducer {
            base,
            identity: self.identity,
            fold_op: self.fold_op,
            stop: self.stop,
        })
    }
}

struct TryFoldProducer<'f, P, ID, F> {
    base: P,
    identity: &'f ID,
    fold_op: &'f F,
    stop: &'f StopFlag,
}

impl<'f, P, ID, F, T, R> Producer for TryFoldProducer<'f, P, ID, F>
where
    P: Producer,
    ID: Fn() -> T + Sync,
    F: Fn(T, P::Item) -> R + Sync,
    R: Fallible<Output = T>,
{
    type Item = R;
    type IntoIter = iter::Once<R>;

    fn len(&self) -> usize {
        self.base.len()
    }
    fn split_at(self, index: usize) -> (Self, Self) {
        let (l, r) = self.base.split_at(index);
        (
            TryFoldProducer { base: l, identity: self.identity, fold_op: self.fold_op, stop: self.stop },
            TryFoldProducer { base: r, identity: self.identity, fold_op: self.fold_op, stop: self.stop },
        )
    }
    fn into_iter(self) -> Self::IntoIter {
        let mut acc = (self.identity)();
        let mut poll = self.stop.poller();
        for item in self.base.into_iter() {
            if poll.should_stop() {
                break;
            }
            match (self.fold_op)(acc, item).branch() {
                ControlFlow::Continue(next) => acc = next,
                ControlFlow::Break(residual) => {
                    self.stop.set();
                    return iter::once(R::from_residual(residual));
                }
            }
        }
        iter::once(R::from_output(acc))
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

/// Collects `Ok` values into `C`; returns the first observed error instead if any item fails.
pub(crate) fn collect_result<I, C, T, E>(par_iter: I) -> Result<C, E>
where
    I: IntoParallelIterator<Item = Result<T, E>>,
    C: FromParallelIterator<T>,
    T: Send,
    E: Send,
{
    let stop = CancelToken::new();
    let failure: Mutex<Option<E>> = Mutex::new(None);
    let collected =
        C::from_par_iter(Cancellable::new(par_iter.into_par_iter(), stop.clone()).filter_map(|item| match item {
            Ok(value) if !stop.is_cancelled() => Some(value),
            Ok(_) => None,
            Err(error) => {
                let mut slot = failure.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if slot.is_none() {
                    *slot = Some(error);
                }
                stop.cancel();
                None
            }
        }));
    match failure.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner) {
        Some(error) => Err(error),
        None => Ok(collected),
    }
}

/// Collects `Some` values into `C`; returns `None` if any item is `None`.
pub(crate) fn collect_option<I, C, T>(par_iter: I) -> Option<C>
where
    I: IntoParallelIterator<Item = Option<T>>,
    C: FromParallelIterator<T>,
    T: Send,
{
    collect_result(par_iter.into_par_iter().map(|item| item.ok_or(()))).ok()
}
