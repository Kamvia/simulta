// File: simulta/crates/simulta-core/src/job.rs
use std::cell::UnsafeCell;

use crate::latch::Latch;
use crate::unwind::{self, Payload};

pub(crate) trait Job {
    /// # Safety
    /// `this` must point to a live instance of `Self` that has not been executed yet.
    unsafe fn execute(this: *const ());
}

/// Type-erased pointer to a job. The pointee must outlive execution.
///
/// `tag` is the isolation region the job belongs to (0 = none). A worker waiting inside an
/// isolated region only executes jobs carrying that region's tag.
pub(crate) struct JobRef {
    pointer: *const (),
    execute_fn: unsafe fn(*const ()),
    tag: u64,
}

// SAFETY: a JobRef is only created for jobs whose captured data is `Send`; the
// pointee is kept alive by its owner (stack frame waiting on a latch, or a leaked box).
unsafe impl Send for JobRef {}
// SAFETY: see above; JobRef itself is immutable.
unsafe impl Sync for JobRef {}

impl JobRef {
    /// # Safety
    /// The caller guarantees `data` stays valid until the job has executed.
    pub(crate) unsafe fn new<T: Job>(data: *const T) -> JobRef {
        JobRef { pointer: data.cast(), execute_fn: <T as Job>::execute, tag: 0 }
    }

    #[inline]
    pub(crate) fn with_tag(mut self, tag: u64) -> JobRef {
        self.tag = tag;
        self
    }

    #[inline]
    pub(crate) fn tag(&self) -> u64 {
        self.tag
    }

    #[inline]
    pub(crate) fn id(&self) -> *const () {
        self.pointer
    }

    /// # Safety
    /// Must be called at most once per job.
    #[inline]
    pub(crate) unsafe fn execute(self) {
        // SAFETY: forwarded contract.
        unsafe { (self.execute_fn)(self.pointer) }
    }
}

pub(crate) enum JobResult<T> {
    None,
    Ok(T),
    Panic(Payload),
}

/// Job allocated on the stack of a thread that waits on `latch` before the frame unwinds.
pub(crate) struct StackJob<L, F, R> {
    pub(crate) latch: L,
    func: UnsafeCell<Option<F>>,
    result: UnsafeCell<JobResult<R>>,
}

impl<L, F, R> StackJob<L, F, R>
where
    L: Latch,
    F: FnOnce(bool) -> R,
{
    pub(crate) fn new(func: F, latch: L) -> Self {
        StackJob { latch, func: UnsafeCell::new(Some(func)), result: UnsafeCell::new(JobResult::None) }
    }

    /// # Safety
    /// `self` must not move or be dropped until the latch is set or the job is run inline.
    pub(crate) unsafe fn as_job_ref(&self) -> JobRef {
        // SAFETY: forwarded contract.
        unsafe { JobRef::new(self) }
    }

    pub(crate) fn run_inline(self, migrated: bool) -> R {
        let func = self.func.into_inner().expect("stack job function already consumed");
        func(migrated)
    }

    pub(crate) fn into_result(self) -> R {
        match self.result.into_inner() {
            JobResult::Ok(value) => value,
            JobResult::Panic(payload) => unwind::resume_unwinding(payload),
            JobResult::None => unreachable!("stack job completed without a result"),
        }
    }
}

impl<L, F, R> Job for StackJob<L, F, R>
where
    L: Latch,
    F: FnOnce(bool) -> R,
{
    unsafe fn execute(this: *const ()) {
        // SAFETY: JobRef::new was called with a valid StackJob pointer.
        let this = unsafe { &*this.cast::<Self>() };
        // SAFETY: only the executing thread touches `func` and `result` until the latch is set.
        let func = unsafe { (*this.func.get()).take() }.expect("stack job executed twice");
        let result = match unwind::halt_unwinding(|| func(true)) {
            Ok(value) => JobResult::Ok(value),
            Err(payload) => JobResult::Panic(payload),
        };
        // SAFETY: see above; after `set` the owner may free `this`, so nothing touches it afterwards.
        unsafe {
            *this.result.get() = result;
            L::set(&this.latch);
        }
    }
}

/// Heap-allocated fire-and-forget job.
pub(crate) struct HeapJob<F> {
    func: F,
}

impl<F> HeapJob<F>
where
    F: FnOnce() + Send,
{
    pub(crate) fn new(func: F) -> Box<Self> {
        Box::new(HeapJob { func })
    }

    pub(crate) fn into_job_ref(self: Box<Self>) -> JobRef {
        // SAFETY: the box is leaked here and reclaimed exactly once in `execute`.
        unsafe { JobRef::new(Box::into_raw(self)) }
    }
}

impl<F> Job for HeapJob<F>
where
    F: FnOnce() + Send,
{
    unsafe fn execute(this: *const ()) {
        // SAFETY: pointer originates from Box::into_raw in `into_job_ref`.
        let this = unsafe { Box::from_raw(this.cast::<Self>().cast_mut()) };
        (this.func)();
    }
}
