// File: simulta/crates/simulta-iter/src/stable.rs
//! Stable parallel merge sort.
//!
//! Leaves are sorted with the sequential stable sort from std, then merged pairwise in
//! parallel through a scratch buffer of `len` elements. Each level writes into the opposite
//! storage of the level below, so no level copies back. Merges themselves split in parallel
//! around a binary-searched pivot.
//!
//! Panic safety: if the comparator panics, every element is still present exactly once in
//! the input slice when the panic reaches the caller. Each step that moves elements from a
//! source region to a destination region holds a guard that completes the move on unwind.

use std::cmp::Ordering;
use std::mem::{self, MaybeUninit};
use std::ptr;

/// Below this length a slice is sorted sequentially.
const SEQUENTIAL_THRESHOLD: usize = if cfg!(miri) { 16 } else { 4096 };
/// Below this combined length a merge runs sequentially.
const MERGE_THRESHOLD: usize = if cfg!(miri) { 8 } else { 4096 };

/// Raw pointer that may cross threads. Only used for disjoint regions of a slice of `T: Send`
/// and its scratch buffer.
struct Raw<T>(*mut T);

impl<T> Clone for Raw<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Raw<T> {}

// SAFETY: every task touches disjoint index ranges, and `T: Send` is required at construction.
unsafe impl<T: Send> Send for Raw<T> {}
// SAFETY: as above; shared access never creates overlapping mutable borrows.
unsafe impl<T: Send> Sync for Raw<T> {}

impl<T> Raw<T> {
    #[inline]
    fn at(self, offset: usize) -> *mut T {
        // SAFETY: callers pass offsets within the allocation the pointer was derived from.
        unsafe { self.0.add(offset) }
    }
}

/// Copies `len` elements from `src` to `dest` when dropped.
struct CopyOnDrop<T> {
    src: *const T,
    dest: *mut T,
    len: usize,
}

impl<T> Drop for CopyOnDrop<T> {
    fn drop(&mut self) {
        // SAFETY: constructed only with non-overlapping regions of `len` valid elements.
        unsafe { ptr::copy_nonoverlapping(self.src, self.dest, self.len) };
    }
}

/// Stable parallel sort of `v` by `is_less`.
pub(crate) fn par_mergesort<T, F>(v: &mut [T], is_less: &F)
where
    T: Send,
    F: Fn(&T, &T) -> bool + Sync,
{
    let len = v.len();
    let threads = simulta_core::current_num_threads().max(1);
    if mem::size_of::<T>() == 0 || len <= SEQUENTIAL_THRESHOLD || threads == 1 {
        v.sort_by(|a, b| ordering(is_less, a, b));
        return;
    }
    // About four leaves per worker, never smaller than the sequential threshold.
    let leaf = (len / (threads * 4)).max(SEQUENTIAL_THRESHOLD);
    let mut buf: Vec<MaybeUninit<T>> = Vec::with_capacity(len);
    let v_raw = Raw(v.as_mut_ptr());
    let buf_raw = Raw(buf.as_mut_ptr().cast::<T>());
    // SAFETY: `v` and `buf` are disjoint allocations of at least `len` elements; `buf` holds
    // no initialized values the caller observes, and on return (or unwind) `v` holds a
    // permutation of its original elements.
    unsafe { recurse(v_raw, buf_raw, 0, len, false, leaf, is_less) };
    // `buf` is `MaybeUninit`; dropping it frees memory without dropping elements.
    drop(buf);
}

#[inline]
fn ordering<T, F: Fn(&T, &T) -> bool>(is_less: &F, a: &T, b: &T) -> Ordering {
    if is_less(a, b) {
        Ordering::Less
    } else if is_less(b, a) {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// Sorts `start..end`. On return or unwind, the sorted (or, after a panic, permuted) values
/// live in `buf` if `into_buf`, otherwise in `v`.
///
/// # Safety
/// `v` and `buf` must be disjoint and valid for `end` elements; the elements of `start..end`
/// must currently live in `v`'s region for leaves and in the child target for inner nodes.
unsafe fn recurse<T, F>(v: Raw<T>, buf: Raw<T>, start: usize, end: usize, into_buf: bool, leaf: usize, is_less: &F)
where
    T: Send,
    F: Fn(&T, &T) -> bool + Sync,
{
    let len = end - start;
    if len <= leaf {
        // SAFETY: `start..end` of `v` is initialized and exclusively owned by this task.
        let slice = unsafe { std::slice::from_raw_parts_mut(v.at(start), len) };
        if into_buf {
            // Runs after the sort, and also on unwind: std's sort leaves a permutation.
            let _copy = CopyOnDrop { src: v.at(start), dest: buf.at(start), len };
            slice.sort_by(|a, b| ordering(is_less, a, b));
        } else {
            slice.sort_by(|a, b| ordering(is_less, a, b));
        }
        return;
    }

    let mid = start + len / 2;
    // Children sort into the storage opposite to ours, which is where we merge from.
    let (src, dest) = if into_buf { (v, buf) } else { (buf, v) };
    // If a child panics, its region in `src` is still a permutation; move all of it to `dest`.
    let guard = CopyOnDrop { src: src.at(start), dest: dest.at(start), len };
    simulta_core::join(
        // SAFETY: the two halves are disjoint; preconditions are inherited.
        || unsafe { recurse(v, buf, start, mid, !into_buf, leaf, is_less) },
        // SAFETY: as above.
        || unsafe { recurse(v, buf, mid, end, !into_buf, leaf, is_less) },
    );
    mem::forget(guard);
    // SAFETY: both halves are sorted in `src`; `dest` region is free to overwrite.
    unsafe { par_merge(src.at(start), mid - start, src.at(mid), end - mid, Raw(dest.at(start)), is_less) };
}

/// Merges sorted runs `left[..left_len]` and `right[..right_len]` into `dest`, stably
/// (equal elements from `left` come first). On unwind, `dest` holds a permutation of both
/// runs.
///
/// # Safety
/// The runs must be initialized and disjoint from `dest`, which must have room for both.
unsafe fn par_merge<T, F>(left: *mut T, left_len: usize, right: *mut T, right_len: usize, dest: Raw<T>, is_less: &F)
where
    T: Send,
    F: Fn(&T, &T) -> bool + Sync,
{
    if left_len == 0 || right_len == 0 || left_len + right_len <= MERGE_THRESHOLD {
        // SAFETY: forwarded preconditions.
        unsafe { merge_seq(left, left_len, right, right_len, dest.0, is_less) };
        return;
    }

    // If a pivot search panics, move both runs to `dest` unmerged.
    let guard = MergeGuard {
        left,
        left_end: left.wrapping_add(left_len),
        right,
        right_end: right.wrapping_add(right_len),
        out: dest.0,
    };
    // SAFETY: runs are initialized for their lengths.
    let (left_split, right_split) = unsafe {
        let l = std::slice::from_raw_parts(left, left_len);
        let r = std::slice::from_raw_parts(right, right_len);
        if left_len >= right_len {
            let mid = left_len / 2;
            // Right elements strictly less than the pivot go before it.
            (mid, r.partition_point(|x| is_less(x, &l[mid])))
        } else {
            let mid = right_len / 2;
            // Left elements not greater than the pivot go before it.
            (l.partition_point(|x| !is_less(&r[mid], x)), mid)
        }
    };
    mem::forget(guard);

    let (left, right) = (Raw(left), Raw(right));
    let out_mid = left_split + right_split;
    simulta_core::join(
        // SAFETY: sub-runs and destination ranges are disjoint.
        || unsafe { par_merge(left.at(0), left_split, right.at(0), right_split, dest, is_less) },
        // SAFETY: as above.
        || unsafe {
            par_merge(
                left.at(left_split),
                left_len - left_split,
                right.at(right_split),
                right_len - right_split,
                Raw(dest.at(out_mid)),
                is_less,
            )
        },
    );
}

/// Moves whatever is left of both runs to `out` on drop.
struct MergeGuard<T> {
    left: *const T,
    left_end: *const T,
    right: *const T,
    right_end: *const T,
    out: *mut T,
}

impl<T> Drop for MergeGuard<T> {
    fn drop(&mut self) {
        // SAFETY: the remaining parts of both runs are initialized and `out` has room for
        // exactly their combined length.
        unsafe {
            let left_rest = self.left_end.offset_from(self.left) as usize;
            ptr::copy_nonoverlapping(self.left, self.out, left_rest);
            let right_rest = self.right_end.offset_from(self.right) as usize;
            ptr::copy_nonoverlapping(self.right, self.out.add(left_rest), right_rest);
        }
    }
}

/// Sequential stable merge.
///
/// # Safety
/// Same as [`par_merge`].
unsafe fn merge_seq<T, F>(left: *mut T, left_len: usize, right: *mut T, right_len: usize, out: *mut T, is_less: &F)
where
    F: Fn(&T, &T) -> bool,
{
    let mut state = MergeGuard {
        left,
        left_end: left.wrapping_add(left_len),
        right,
        right_end: right.wrapping_add(right_len),
        out,
    };
    while state.left < state.left_end && state.right < state.right_end {
        // SAFETY: both cursors point at initialized, not yet moved elements.
        let take_right = unsafe { is_less(&*state.right, &*state.left) };
        let src = if take_right { state.right } else { state.left };
        // SAFETY: `out` has room for every element not yet moved; cursors stay in bounds.
        unsafe {
            ptr::copy_nonoverlapping(src, state.out, 1);
            if take_right {
                state.right = state.right.add(1);
            } else {
                state.left = state.left.add(1);
            }
            state.out = state.out.add(1);
        }
    }
    // Dropping `state` moves the remaining tail of the non-empty run.
}

/// Sorts by a key computed once per element, in parallel, then permutes in place.
pub(crate) fn par_sort_by_cached_key<T, K, F>(v: &mut [T], key: F)
where
    T: Send,
    K: Ord + Send,
    F: Fn(&T) -> K + Sync,
{
    use crate::iter::{IndexedParallelIterator, ParallelIterator};
    use crate::sort::ParallelSliceMut;

    let len = v.len();
    if len < 2 {
        return;
    }
    let mut keyed: Vec<(K, usize)> =
        v.par_iter_slice_mut().enumerate().map(|(index, item)| (key(item), index)).collect();
    // Indices are unique, so an unstable sort on (key, index) is stable on key.
    keyed.par_sort_unstable();
    // Apply the permutation: position `i` receives the element originally at `keyed[i].1`.
    for i in 0..len {
        let mut index = keyed[i].1;
        while index < i {
            index = keyed[index].1;
        }
        keyed[i].1 = index;
        v.swap(i, index);
    }
}
