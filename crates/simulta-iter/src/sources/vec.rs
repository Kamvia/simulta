// File: simulta/crates/simulta-iter/src/sources/vec.rs
use std::mem;
use std::ptr;
use std::slice;

use crate::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use crate::producer::{Producer, ProducerCallback};

/// Owning parallel iterator over a `Vec<T>`.
#[derive(Debug)]
#[must_use = "parallel iterators are lazy"]
pub struct VecIntoIter<T> {
    vec: Vec<T>,
}

impl<T: Send> IntoParallelIterator for Vec<T> {
    type Iter = VecIntoIter<T>;
    type Item = T;

    fn into_par_iter(self) -> Self::Iter {
        VecIntoIter { vec: self }
    }
}

impl<T: Send> ParallelIterator for VecIntoIter<T> {
    type Item = T;

    fn with_producer<CB: ProducerCallback<T>>(mut self, callback: CB) -> CB::Output {
        let len = self.vec.len();
        // SAFETY: ownership of the elements moves to the producer; the Vec keeps only the
        // allocation (len 0), and every element is either read out or dropped in place
        // exactly once by DrainProducer/SliceDrain, including during unwinding.
        let output = unsafe {
            self.vec.set_len(0);
            let slice = slice::from_raw_parts_mut(self.vec.as_mut_ptr(), len);
            callback.callback(DrainProducer { slice })
        };
        drop(self.vec);
        output
    }
}

impl<T: Send> IndexedParallelIterator for VecIntoIter<T> {
    fn len(&self) -> usize {
        self.vec.len()
    }
}

/// Producer that owns the elements of a slice whose storage is managed elsewhere.
struct DrainProducer<'a, T> {
    slice: &'a mut [T],
}

impl<'a, T: Send> Producer for DrainProducer<'a, T> {
    type Item = T;
    type IntoIter = SliceDrain<'a, T>;

    fn len(&self) -> usize {
        self.slice.len()
    }
    fn split_at(mut self, index: usize) -> (Self, Self) {
        let slice = mem::take(&mut self.slice);
        let (l, r) = slice.split_at_mut(index);
        (DrainProducer { slice: l }, DrainProducer { slice: r })
    }
    fn into_iter(mut self) -> Self::IntoIter {
        let slice = mem::take(&mut self.slice);
        SliceDrain { iter: slice.iter_mut() }
    }
}

impl<T> Drop for DrainProducer<'_, T> {
    fn drop(&mut self) {
        let slice = mem::take(&mut self.slice);
        // SAFETY: the producer owns these elements and they have not been read out.
        unsafe { ptr::drop_in_place(slice) };
    }
}

struct SliceDrain<'a, T> {
    iter: slice::IterMut<'a, T>,
}

impl<T> Iterator for SliceDrain<'_, T> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<T> {
        // SAFETY: each element is yielded once and the iterator advances past it.
        self.iter.next().map(|p| unsafe { ptr::read(p) })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<T> ExactSizeIterator for SliceDrain<'_, T> {}

impl<T> Drop for SliceDrain<'_, T> {
    fn drop(&mut self) {
        let rest = mem::take(&mut self.iter).into_slice();
        // SAFETY: remaining elements were never read out.
        unsafe { ptr::drop_in_place(rest) };
    }
}
