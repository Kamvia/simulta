// File: simulta/crates/simulta-iter/src/sources/range.rs
use std::ops::Range;

use crate::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use crate::producer::{Producer, ProducerCallback};

/// Parallel iterator over an integer range.
#[derive(Debug, Clone)]
#[must_use = "parallel iterators are lazy"]
pub struct RangeIter<T> {
    range: Range<T>,
}

struct RangeProducer<T> {
    range: Range<T>,
}

macro_rules! range_impl {
    ($($t:ty => $u:ty),* $(,)?) => {$(
        impl IntoParallelIterator for Range<$t> {
            type Iter = RangeIter<$t>;
            type Item = $t;

            fn into_par_iter(self) -> Self::Iter {
                RangeIter { range: self }
            }
        }

        impl ParallelIterator for RangeIter<$t> {
            type Item = $t;

            fn with_producer<CB: ProducerCallback<$t>>(self, callback: CB) -> CB::Output {
                callback.callback(RangeProducer { range: self.range })
            }
        }

        impl IndexedParallelIterator for RangeIter<$t> {
            fn len(&self) -> usize {
                RangeProducer { range: self.range.clone() }.len()
            }
        }

        impl Producer for RangeProducer<$t> {
            type Item = $t;
            type IntoIter = Range<$t>;

            #[inline]
            fn len(&self) -> usize {
                if self.range.end > self.range.start {
                    let span = (self.range.end as $u).wrapping_sub(self.range.start as $u);
                    usize::try_from(span).unwrap_or(usize::MAX)
                } else {
                    0
                }
            }

            fn split_at(self, index: usize) -> (Self, Self) {
                let mid = (self.range.start as $u).wrapping_add(index as $u) as $t;
                (
                    RangeProducer { range: self.range.start..mid },
                    RangeProducer { range: mid..self.range.end },
                )
            }

            fn into_iter(self) -> Self::IntoIter {
                self.range
            }
        }
    )*};
}

range_impl! {
    u8 => u8, u16 => u16, u32 => u32, u64 => u64, usize => usize,
    i8 => u8, i16 => u16, i32 => u32, i64 => u64, isize => usize,
}
