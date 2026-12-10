// File: simulta/crates/simulta-core/src/budget.rs
//! Memory budgets: byte accounting with an optional hard limit, per arena.
//!
//! Operators reserve memory before they allocate it (hash tables, sort buffers, batches they
//! hold) and release it when they free it. A reservation that would exceed the limit is
//! refused, and the operator stops or spills, so one tenant's query cannot take memory from
//! another's. Accounting is explicit: operators reserve before they allocate.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

struct Inner {
    on_refusal: std::sync::OnceLock<crate::cancel::CancelToken>,
    /// Enclosing budget: every byte reserved here is reserved there too.
    parent: Option<MemoryBudget>,
    limit: Option<usize>,
    used: AtomicUsize,
    peak: AtomicUsize,
    refused: AtomicU64,
}

/// Shared byte budget. Cloning yields another handle to the same budget.
#[derive(Clone)]
pub struct MemoryBudget(Arc<Inner>);

impl fmt::Debug for MemoryBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemoryBudget")
            .field("limit", &self.0.limit)
            .field("used", &self.used())
            .field("peak", &self.peak())
            .finish()
    }
}

/// A reservation was refused: it would take the budget past its limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryExceeded {
    pub requested: usize,
    pub used: usize,
    pub limit: usize,
}

impl fmt::Display for MemoryExceeded {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "memory budget exceeded: requested {} bytes with {} of {} bytes in use",
            self.requested, self.used, self.limit
        )
    }
}

impl std::error::Error for MemoryExceeded {}

impl MemoryBudget {
    /// Budget that only counts.
    pub fn unlimited() -> Self {
        Self::new(None)
    }

    /// Budget refusing reservations past `bytes`.
    pub fn with_limit(bytes: usize) -> Self {
        Self::new(Some(bytes))
    }

    /// Budget nested in `parent`: reservations count against both and are refused if either
    /// limit would be passed. `limit` of `None` leaves only the parent's limit.
    pub fn child_of(parent: &MemoryBudget, limit: Option<usize>) -> Self {
        Self::with_parent(limit, Some(parent.clone()))
    }

    fn new(limit: Option<usize>) -> Self {
        Self::with_parent(limit, None)
    }

    fn with_parent(limit: Option<usize>, parent: Option<MemoryBudget>) -> Self {
        MemoryBudget(Arc::new(Inner {
            on_refusal: std::sync::OnceLock::new(),
            parent,
            limit,
            used: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            refused: AtomicU64::new(0),
        }))
    }

    pub fn limit(&self) -> Option<usize> {
        self.0.limit
    }

    /// Bytes currently reserved.
    pub fn used(&self) -> usize {
        self.0.used.load(Ordering::Relaxed)
    }

    /// Highest `used` observed.
    pub fn peak(&self) -> usize {
        self.0.peak.load(Ordering::Relaxed)
    }

    /// Reservations refused so far.
    pub fn refused(&self) -> u64 {
        self.0.refused.load(Ordering::Relaxed)
    }

    /// Bytes still available here and in every enclosing budget, `None` if all are unlimited.
    pub fn available(&self) -> Option<usize> {
        let own = self.0.limit.map(|l| l.saturating_sub(self.used()));
        match (own, self.0.parent.as_ref().and_then(MemoryBudget::available)) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// The enclosing budget, if this one was made with [`child_of`](Self::child_of).
    pub fn parent(&self) -> Option<&MemoryBudget> {
        self.0.parent.as_ref()
    }

    /// An empty reservation to grow later.
    pub fn reservation(&self) -> Reservation {
        Reservation { budget: self.clone(), size: 0 }
    }

    /// Reserves `bytes`.
    ///
    /// # Errors
    /// [`MemoryExceeded`] if that would pass the limit.
    pub fn try_reserve(&self, bytes: usize) -> Result<Reservation, MemoryExceeded> {
        self.try_acquire(bytes)?;
        Ok(Reservation { budget: self.clone(), size: bytes })
    }

    /// Adds `bytes` if that stays within the limit here and in every enclosing budget.
    ///
    /// # Errors
    /// [`MemoryExceeded`] if that would pass a limit; nothing is reserved then. A refusal by an
    /// enclosing budget is counted (and cancels on refusal) there and here.
    pub fn try_acquire(&self, bytes: usize) -> Result<(), MemoryExceeded> {
        self.try_acquire_local(bytes)?;
        if let Some(parent) = &self.0.parent
            && let Err(exceeded) = parent.try_acquire(bytes)
        {
            self.release_local(bytes);
            self.note_refusal();
            return Err(exceeded);
        }
        Ok(())
    }

    fn note_refusal(&self) {
        self.0.refused.fetch_add(1, Ordering::Relaxed);
        if let Some(token) = self.0.on_refusal.get() {
            token.cancel_with(crate::cancel::CancelReason::MemoryLimit);
        }
    }

    fn try_acquire_local(&self, bytes: usize) -> Result<(), MemoryExceeded> {
        let inner = &self.0;
        let mut used = inner.used.load(Ordering::Relaxed);
        loop {
            let next = used.saturating_add(bytes);
            if let Some(limit) = inner.limit
                && next > limit
            {
                self.note_refusal();
                return Err(MemoryExceeded { requested: bytes, used, limit });
            }
            match inner.used.compare_exchange_weak(used, next, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => {
                    inner.peak.fetch_max(next, Ordering::Relaxed);
                    return Ok(());
                }
                Err(actual) => used = actual,
            }
        }
    }

    /// Adds `bytes` even past the limit (memory already allocated that must be counted).
    pub fn force_acquire(&self, bytes: usize) {
        let next = self.0.used.fetch_add(bytes, Ordering::AcqRel).saturating_add(bytes);
        self.0.peak.fetch_max(next, Ordering::Relaxed);
        if let Some(parent) = &self.0.parent {
            parent.force_acquire(bytes);
        }
    }

    /// Returns `bytes` to the budget and every enclosing one.
    pub fn release(&self, bytes: usize) {
        self.release_local(bytes);
        if let Some(parent) = &self.0.parent {
            parent.release(bytes);
        }
    }

    fn release_local(&self, bytes: usize) {
        let mut used = self.0.used.load(Ordering::Relaxed);
        loop {
            let next = used.saturating_sub(bytes);
            match self.0.used.compare_exchange_weak(used, next, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return,
                Err(actual) => used = actual,
            }
        }
    }

    /// Cancels `token` with `MemoryLimit` on the first refused reservation (set once).
    pub fn cancel_on_refusal(&self, token: crate::cancel::CancelToken) {
        let _ = self.0.on_refusal.set(token);
    }

    /// True if both handles refer to the same budget.
    pub fn same_as(&self, other: &MemoryBudget) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Bytes held from a [`MemoryBudget`]; returned when dropped.
#[derive(Debug)]
pub struct Reservation {
    budget: MemoryBudget,
    size: usize,
}

impl Reservation {
    pub fn size(&self) -> usize {
        self.size
    }

    pub fn budget(&self) -> &MemoryBudget {
        &self.budget
    }

    /// # Errors
    /// [`MemoryExceeded`] if growing would pass the limit; the reservation is unchanged.
    pub fn try_grow(&mut self, bytes: usize) -> Result<(), MemoryExceeded> {
        self.budget.try_acquire(bytes)?;
        self.size += bytes;
        Ok(())
    }

    /// Grows past the limit if necessary.
    pub fn grow(&mut self, bytes: usize) {
        self.budget.force_acquire(bytes);
        self.size += bytes;
    }

    /// Returns up to `bytes`.
    pub fn shrink(&mut self, bytes: usize) {
        let bytes = bytes.min(self.size);
        self.budget.release(bytes);
        self.size -= bytes;
    }

    /// Grows or shrinks to exactly `bytes`.
    ///
    /// # Errors
    /// [`MemoryExceeded`] if growing would pass the limit; the reservation is unchanged.
    pub fn try_resize(&mut self, bytes: usize) -> Result<(), MemoryExceeded> {
        if bytes > self.size {
            self.try_grow(bytes - self.size)
        } else {
            self.shrink(self.size - bytes);
            Ok(())
        }
    }

    /// Returns everything; the reservation stays usable at size zero.
    pub fn free(&mut self) -> usize {
        let size = self.size;
        self.shrink(size);
        size
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.budget.release(self.size);
    }
}

/// Budget of the arena the current worker is running in, if any.
pub fn current_memory_budget() -> Option<MemoryBudget> {
    let current = crate::registry::WorkerThread::current();
    // SAFETY: a non-null pointer refers to the live WorkerThread of this OS thread.
    let worker = unsafe { current.as_ref() }?;
    // SAFETY: the worker is inside the region of this tag, so its arena is alive.
    let arena = unsafe { crate::arena::from_tag(worker.isolation()) }?;
    Some(arena.budget().clone())
}
