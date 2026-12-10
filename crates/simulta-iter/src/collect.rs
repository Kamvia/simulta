// File: simulta/crates/simulta-iter/src/collect.rs
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet, LinkedList, VecDeque};
use std::hash::{BuildHasher, Hash};

use crate::fallible::{collect_option, collect_result};
use crate::folders::CollectVecFolder;
use crate::iter::{IntoParallelIterator, ParallelIterator};

/// Construction from a parallel iterator. Order-preserving for ordered collections.
pub trait FromParallelIterator<T: Send>: Sized {
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = T>;
}

impl<T: Send> FromParallelIterator<T> for Vec<T> {
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = T>,
    {
        let mut list = par_iter.into_par_iter().drive(&CollectVecFolder);
        match list.len() {
            0 => Vec::new(),
            1 => list.pop_front().unwrap_or_default(),
            _ => concat(list),
        }
    }
}

/// Below this many bytes the leaf results are appended on the calling thread.
const PARALLEL_CONCAT_BYTES: usize = 256 << 10;

/// Raw output pointer shared by the copying jobs; each job writes a disjoint range.
struct OutPtr<T>(*mut T);

impl<T> Clone for OutPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for OutPtr<T> {}

// SAFETY: the pointer is only used to move `T` values (which are `Send`) into disjoint ranges
// of one allocation that outlives every job.
unsafe impl<T: Send> Send for OutPtr<T> {}
// SAFETY: as above; no two jobs touch the same element.
unsafe impl<T: Send> Sync for OutPtr<T> {}

/// Concatenates leaf results in order. Large results are copied in parallel: a serial copy of
/// tens of megabytes is otherwise the longest step of a collect on many cores, and copying on
/// the workers spreads the first touch of the output over their memory nodes.
fn concat<T: Send>(list: LinkedList<Vec<T>>) -> Vec<T> {
    let total: usize = list.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    if total.saturating_mul(std::mem::size_of::<T>()) < PARALLEL_CONCAT_BYTES || simulta_core::current_num_threads() < 2
    {
        for mut part in list {
            out.append(&mut part);
        }
        return out;
    }
    let mut parts: Vec<Vec<T>> = list.into_iter().collect();
    let mut offset = 0;
    let mut jobs: Vec<(&mut Vec<T>, usize)> = parts
        .iter_mut()
        .map(|part| {
            let start = offset;
            offset += part.len();
            (part, start)
        })
        .collect();
    copy_parts(&mut jobs, OutPtr(out.as_mut_ptr()));
    // SAFETY: `copy_parts` moved every element of every part into `out[0..total]`, each slot
    // exactly once, and emptied the parts so their elements are not dropped again.
    unsafe { out.set_len(total) };
    out
}

fn copy_parts<T: Send>(jobs: &mut [(&mut Vec<T>, usize)], out: OutPtr<T>) {
    match jobs {
        [] => {}
        [(part, offset)] => {
            let len = part.len();
            // SAFETY: `offset + len` is within the capacity of the output (offsets are prefix
            // sums of the part lengths, which add up to that capacity), ranges of different
            // parts are disjoint, and a part never aliases the output allocation. Setting the
            // part's length to zero hands ownership of the moved elements to the output.
            unsafe {
                std::ptr::copy_nonoverlapping(part.as_ptr(), out.0.add(*offset), len);
                part.set_len(0);
            }
        }
        _ => {
            let (left, right) = jobs.split_at_mut(jobs.len() / 2);
            simulta_core::join(|| copy_parts(left, out), || copy_parts(right, out));
        }
    }
}

impl<K, V, S> FromParallelIterator<(K, V)> for HashMap<K, V, S>
where
    K: Eq + Hash + Send,
    V: Send,
    S: BuildHasher + Default,
{
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = (K, V)>,
    {
        Vec::from_par_iter(par_iter).into_iter().collect()
    }
}

impl<T, S> FromParallelIterator<T> for HashSet<T, S>
where
    T: Eq + Hash + Send,
    S: BuildHasher + Default,
{
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = T>,
    {
        Vec::from_par_iter(par_iter).into_iter().collect()
    }
}

impl<K: Ord + Send, V: Send> FromParallelIterator<(K, V)> for BTreeMap<K, V> {
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = (K, V)>,
    {
        Vec::from_par_iter(par_iter).into_iter().collect()
    }
}

impl<T: Ord + Send> FromParallelIterator<T> for BTreeSet<T> {
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = T>,
    {
        Vec::from_par_iter(par_iter).into_iter().collect()
    }
}

impl FromParallelIterator<String> for String {
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = String>,
    {
        Vec::from_par_iter(par_iter).concat()
    }
}

impl FromParallelIterator<char> for String {
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = char>,
    {
        Vec::from_par_iter(par_iter).into_iter().collect()
    }
}

/// Stops all workers at the first `Err` and returns it; otherwise collects the `Ok` values.
impl<T: Send> FromParallelIterator<T> for VecDeque<T> {
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = T>,
    {
        Vec::from_par_iter(par_iter).into()
    }
}

impl<T: Send> FromParallelIterator<T> for LinkedList<T> {
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = T>,
    {
        Vec::from_par_iter(par_iter).into_iter().collect()
    }
}

impl<T: Ord + Send> FromParallelIterator<T> for BinaryHeap<T> {
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = T>,
    {
        Vec::from_par_iter(par_iter).into()
    }
}

impl<T: Send> FromParallelIterator<T> for Box<[T]> {
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = T>,
    {
        Vec::from_par_iter(par_iter).into_boxed_slice()
    }
}

impl<'a> FromParallelIterator<&'a str> for String {
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = &'a str>,
    {
        let mut out = String::new();
        crate::bridge::ParallelExtend::par_extend(&mut out, par_iter);
        out
    }
}

impl<'a> FromParallelIterator<&'a char> for String {
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = &'a char>,
    {
        let mut out = String::new();
        crate::bridge::ParallelExtend::par_extend(&mut out, par_iter);
        out
    }
}

impl<C, T, E> FromParallelIterator<Result<T, E>> for Result<C, E>
where
    C: FromParallelIterator<T>,
    T: Send,
    E: Send,
{
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = Result<T, E>>,
    {
        collect_result(par_iter)
    }
}

/// Stops all workers at the first `None`; otherwise collects the `Some` values.
impl<C, T> FromParallelIterator<Option<T>> for Option<C>
where
    C: FromParallelIterator<T>,
    T: Send,
{
    fn from_par_iter<I>(par_iter: I) -> Self
    where
        I: IntoParallelIterator<Item = Option<T>>,
    {
        collect_option(par_iter)
    }
}
