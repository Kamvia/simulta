// File: simulta/crates/simulta-iter/src/producer.rs
use simulta_core::{current_num_threads, join_context};

/// A splittable source of items.
///
/// `len` counts base positions: exact for indexed producers, an upper bound used only
/// for split decisions otherwise.
pub trait Producer: Send + Sized {
    type Item;
    type IntoIter: Iterator<Item = Self::Item>;

    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn split_at(self, index: usize) -> (Self, Self);
    fn into_iter(self) -> Self::IntoIter;

    fn min_len(&self) -> usize {
        1
    }

    fn max_len(&self) -> usize {
        usize::MAX
    }

    /// Fixed leaf size requested by `with_deterministic`. When set, splitting depends only on
    /// length, so the reduction tree (and floating-point rounding) is identical on every run.
    fn fixed_basesize(&self) -> Option<usize> {
        None
    }

    /// Appends every item to `out`, in order. Producers that can do better than
    /// `Vec::extend` (filters, which can write without branching) override this.
    fn fill_vec(self, out: &mut Vec<Self::Item>) {
        out.extend(self.into_iter());
    }

    /// Appends `copy(item)` for every item to `out`, in order. Lets `copied()` reach a
    /// filter underneath it. `copy` must be a pure, panic-free projection (dereferencing a
    /// `&T` where `T: Copy`): it may also be applied to items a filter rejects.
    #[doc(hidden)]
    fn fill_vec_copied<U: Copy>(self, out: &mut Vec<U>, copy: impl Fn(Self::Item) -> U) {
        out.extend(self.into_iter().map(copy));
    }
}

/// Items handled per block by [`fill_filtered`]: bounds how far `out` is over-reserved.
const FILL_BLOCK: usize = 256;

/// Most bytes [`fill_filtered`] reserves up front from the input's upper bound, so a
/// selective filter over a huge leaf does not allocate for items it will reject.
const FILL_PRERESERVE_BYTES: usize = 256 << 10;

/// Appends `map(item)` for every item of `iter` that `keep` accepts, without a branch per
/// item: every item is written to spare capacity and the length only advances for kept ones.
/// With random predicates this avoids a branch misprediction per item, which otherwise costs
/// more than the filtering itself.
///
/// Requires that `T` has no drop glue, since rejected values are overwritten instead of
/// dropped; callers check `needs_drop` and fall back to `extend` otherwise.
pub(crate) fn fill_filtered<I, T, K, M>(mut iter: I, keep: K, map: M, out: &mut Vec<T>)
where
    I: Iterator,
    K: Fn(&I::Item) -> bool,
    M: Fn(I::Item) -> T,
{
    debug_assert!(!std::mem::needs_drop::<T>());
    // One allocation for typical leaves instead of a doubling series.
    let upper = iter.size_hint().1.unwrap_or(0);
    out.reserve(upper.min(FILL_PRERESERVE_BYTES / std::mem::size_of::<T>().max(1)));
    loop {
        out.reserve(FILL_BLOCK);
        let len = out.len();
        let spare = out.spare_capacity_mut();
        let mut kept = 0;
        let mut seen = 0;
        for item in iter.by_ref().take(FILL_BLOCK) {
            let accept = keep(&item);
            // SAFETY: `kept <= seen < FILL_BLOCK <= spare.len()`, since `take` yields at most
            // FILL_BLOCK items and `reserve` guaranteed that much spare capacity.
            unsafe { spare.get_unchecked_mut(kept) }.write(map(item));
            kept += usize::from(accept);
            seen += 1;
        }
        // SAFETY: the first `kept` spare slots were initialized above (each kept item was
        // written at the then-current `kept` index before it advanced), and `T` has no drop
        // glue, so slots overwritten by rejected items needed no drop.
        unsafe { out.set_len(len + kept) };
        if seen < FILL_BLOCK {
            return;
        }
    }
}

/// Receives the producer of an iterator chain. Lets adapters lend borrowed closures to
/// their producers without boxing.
pub trait ProducerCallback<T> {
    type Output;
    fn callback<P: Producer<Item = T>>(self, producer: P) -> Self::Output;
}

/// Sequential consumer of a leaf plus an associative combiner of leaf results.
pub trait Folder<T>: Sync {
    type Result: Send;
    fn consume<I: Iterator<Item = T>>(&self, iter: I) -> Self::Result;
    fn combine(&self, left: Self::Result, right: Self::Result) -> Self::Result;

    /// Consumes a whole leaf producer. Defaults to [`Folder::consume`] on its iterator;
    /// folders that can use producer-level fast paths (such as [`Producer::fill_vec`])
    /// override it.
    fn consume_producer<P: Producer<Item = T>>(&self, producer: P) -> Self::Result {
        self.consume(producer.into_iter())
    }
}

pub(crate) struct Drive<'a, F>(pub(crate) &'a F);

impl<T, F: Folder<T>> ProducerCallback<T> for Drive<'_, F> {
    type Output = F::Result;

    fn callback<P: Producer<Item = T>>(self, producer: P) -> F::Result {
        bridge(producer, self.0)
    }
}

/// Adaptive splitter: starts with one split per worker and re-splits work that was stolen,
/// so load imbalance is corrected where it actually occurs.
#[derive(Clone, Copy)]
struct Splitter {
    splits: usize,
    min: usize,
}

impl Splitter {
    fn new(len: usize, min: usize, max: usize) -> Self {
        let threads = current_num_threads();
        let min_splits = if max == usize::MAX || max == 0 { 0 } else { len / max };
        Splitter { splits: threads.max(min_splits), min: min.max(1) }
    }

    #[inline]
    fn try_split(&mut self, len: usize, migrated: bool) -> bool {
        if len / 2 < self.min {
            return false;
        }
        if migrated {
            // Allow the stolen branch to split further, but don't reset to num_threads —
            // that causes leaf explosion at high thread counts (24T HT on 12 cores).
            // A modest bump gives the thief enough splits for its neighbourhood without
            // over-fragmenting the work.
            self.splits = self.splits.max(4);
            true
        } else if self.splits > 0 {
            self.splits /= 2;
            true
        } else {
            false
        }
    }
}

/// Drives `producer` through `folder` in parallel.
pub fn bridge<P, F>(producer: P, folder: &F) -> F::Result
where
    P: Producer,
    F: Folder<P::Item>,
{
    if let Some(basesize) = producer.fixed_basesize() {
        return helper_fixed(producer, basesize.max(1), folder);
    }
    let splitter = Splitter::new(producer.len(), producer.min_len(), producer.max_len());
    helper(producer, splitter, false, folder)
}

fn helper_fixed<P, F>(producer: P, basesize: usize, folder: &F) -> F::Result
where
    P: Producer,
    F: Folder<P::Item>,
{
    let len = producer.len();
    if len > basesize {
        let (left, right) = producer.split_at(len / 2);
        let (a, b) =
            simulta_core::join(|| helper_fixed(left, basesize, folder), || helper_fixed(right, basesize, folder));
        folder.combine(a, b)
    } else {
        folder.consume_producer(producer)
    }
}

fn helper<P, F>(producer: P, mut splitter: Splitter, migrated: bool, folder: &F) -> F::Result
where
    P: Producer,
    F: Folder<P::Item>,
{
    let len = producer.len();
    // Re-read per level: adaptive producers (`with_leaf_time`) tighten their bounds once the
    // first leaves have been timed, and pending halves pick that up when they run.
    splitter.min = producer.min_len().max(1);
    let over_max = len > producer.max_len() && len / 2 >= splitter.min;
    if over_max || splitter.try_split(len, migrated) {
        let (left, right) = producer.split_at(len / 2);
        let (a, b) = join_context(
            |ctx| helper(left, splitter, ctx.migrated(), folder),
            |ctx| helper(right, splitter, ctx.migrated(), folder),
        );
        folder.combine(a, b)
    } else {
        folder.consume_producer(producer)
    }
}
