// File: simulta/crates/simulta-pipeline/src/operator.rs
use std::fmt;
use std::sync::Arc;

use crate::emitter::Emitter;

/// A stage body. May keep state across items and flush it in `finish`.
pub trait Operator<I, O>: Send + 'static {
    fn process(&mut self, item: I, out: &mut Emitter<O>);

    /// Called once after the input is exhausted (not after a stop or panic).
    fn finish(&mut self, _out: &mut Emitter<O>) {}
}

pub(crate) struct MapOp<F>(pub(crate) Arc<F>);

impl<I, O, F> Operator<I, O> for MapOp<F>
where
    F: Fn(I) -> O + Send + Sync + 'static,
{
    #[inline]
    fn process(&mut self, item: I, out: &mut Emitter<O>) {
        out.emit((self.0)(item));
    }
}

pub(crate) struct FnMutOp<F>(pub(crate) F);

impl<I, O, F> Operator<I, O> for FnMutOp<F>
where
    F: FnMut(I, &mut Emitter<O>) + Send + 'static,
{
    #[inline]
    fn process(&mut self, item: I, out: &mut Emitter<O>) {
        (self.0)(item, out);
    }
}

/// Closure operator with explicit state and an optional flush.
pub struct Stateful<S, F, G> {
    state: Option<S>,
    on_item: F,
    on_finish: Option<G>,
}

impl<S, F, G> fmt::Debug for Stateful<S, F, G> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Stateful").finish_non_exhaustive()
    }
}

impl<S, F, G> Stateful<S, F, G> {
    pub fn new(state: S, on_item: F, on_finish: G) -> Self {
        Stateful { state: Some(state), on_item, on_finish: Some(on_finish) }
    }
}

impl<I, O, S, F, G> Operator<I, O> for Stateful<S, F, G>
where
    S: Send + 'static,
    F: FnMut(&mut S, I, &mut Emitter<O>) + Send + 'static,
    G: FnOnce(S, &mut Emitter<O>) + Send + 'static,
{
    fn process(&mut self, item: I, out: &mut Emitter<O>) {
        if let Some(state) = self.state.as_mut() {
            (self.on_item)(state, item, out);
        }
    }

    fn finish(&mut self, out: &mut Emitter<O>) {
        if let (Some(on_finish), Some(state)) = (self.on_finish.take(), self.state.take()) {
            on_finish(state, out);
        }
    }
}

/// Groups items into vectors of `size`; flushes a partial batch at end of input.
#[derive(Debug)]
pub struct Batch<T> {
    size: usize,
    buf: Vec<T>,
}

impl<T> Batch<T> {
    pub fn new(size: usize) -> Self {
        let size = size.max(1);
        Batch { size, buf: Vec::with_capacity(size) }
    }
}

impl<T: Send + 'static> Operator<T, Vec<T>> for Batch<T> {
    fn process(&mut self, item: T, out: &mut Emitter<Vec<T>>) {
        self.buf.push(item);
        if self.buf.len() >= self.size {
            let full = std::mem::replace(&mut self.buf, Vec::with_capacity(self.size));
            out.emit(full);
        }
    }

    fn finish(&mut self, out: &mut Emitter<Vec<T>>) {
        if !self.buf.is_empty() {
            out.emit(std::mem::take(&mut self.buf));
        }
    }
}

/// Emits one item out of every `factor` (the first of each group).
#[derive(Debug)]
pub struct Downsample {
    factor: u64,
    seen: u64,
}

impl Downsample {
    pub fn new(factor: u64) -> Self {
        Downsample { factor: factor.max(1), seen: 0 }
    }
}

impl<T: Send + 'static> Operator<T, T> for Downsample {
    fn process(&mut self, item: T, out: &mut Emitter<T>) {
        if self.seen.is_multiple_of(self.factor) {
            out.emit(item);
        }
        self.seen = self.seen.wrapping_add(1);
    }
}
