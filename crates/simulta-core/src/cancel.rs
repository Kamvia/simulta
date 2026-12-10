// File: simulta/crates/simulta-core/src/cancel.rs
//! Cooperative cancellation shared by everything working for one request (query-wide).
//!
//! A token is cancelled by a caller ([`CancelToken::cancel`]), by its deadline
//! ([`CancelToken::with_timeout`]), by an arena whose memory budget refused a reservation, or
//! by a parent token. Work observes it at well-defined points: before a scoped or spawned job
//! starts, between items of a parallel iterator, between batches of a kernel, between
//! pipeline items. Async code can await [`CancelToken::cancelled`].

use std::cmp::Ordering as CmpOrdering;
use std::collections::BinaryHeap;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, Weak};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

/// Why a token was cancelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CancelReason {
    /// [`CancelToken::cancel`] was called (a user cancelled the request).
    Requested,
    /// The token's deadline passed.
    Timeout,
    /// An arena with `cancel_on_memory_limit` refused a memory reservation.
    MemoryLimit,
    /// A failure elsewhere in the request.
    Failed,
}

impl CancelReason {
    fn code(self) -> u8 {
        match self {
            CancelReason::Requested => 1,
            CancelReason::Timeout => 2,
            CancelReason::MemoryLimit => 3,
            CancelReason::Failed => 4,
        }
    }

    fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            1 => CancelReason::Requested,
            2 => CancelReason::Timeout,
            3 => CancelReason::MemoryLimit,
            4 => CancelReason::Failed,
            _ => return None,
        })
    }
}

impl fmt::Display for CancelReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            CancelReason::Requested => "cancelled by request",
            CancelReason::Timeout => "deadline exceeded",
            CancelReason::MemoryLimit => "memory limit exceeded",
            CancelReason::Failed => "cancelled after a failure",
        })
    }
}

/// Error returned by work that stopped because its token was cancelled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancelled {
    pub reason: CancelReason,
}

impl fmt::Display for Cancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "cancelled: {}", self.reason)
    }
}

impl std::error::Error for Cancelled {}

struct Inner {
    /// 0 while live, otherwise the `CancelReason` code.
    state: AtomicU8,
    /// Nanoseconds since `epoch()` plus one; 0 for no deadline.
    deadline: AtomicU64,
    wakers: Mutex<Vec<Waker>>,
    children: Mutex<Vec<Weak<Inner>>>,
    /// Keeps the chain to the root alive: the parent holds only a weak reference to this
    /// token, so without this a dropped intermediate token would cut its descendants off
    /// from cancellation. Held only for ownership, never read.
    #[allow(dead_code)]
    parent: Option<Arc<Inner>>,
}

impl Default for Inner {
    fn default() -> Self {
        Inner {
            state: AtomicU8::new(0),
            deadline: AtomicU64::new(0),
            wakers: Mutex::new(Vec::new()),
            children: Mutex::new(Vec::new()),
            parent: None,
        }
    }
}

impl Inner {
    fn cancel(&self, reason: CancelReason) -> bool {
        if self.state.compare_exchange(0, reason.code(), Ordering::AcqRel, Ordering::Acquire).is_err() {
            return false;
        }
        let wakers = std::mem::take(&mut *self.wakers.lock().unwrap_or_else(PoisonError::into_inner));
        for waker in wakers {
            waker.wake();
        }
        let children = std::mem::take(&mut *self.children.lock().unwrap_or_else(PoisonError::into_inner));
        for child in children.iter().filter_map(Weak::upgrade) {
            child.cancel(reason);
        }
        true
    }

    fn reason(&self) -> Option<CancelReason> {
        CancelReason::from_code(self.state.load(Ordering::Acquire))
    }
}

fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

fn to_ticks(at: Instant) -> u64 {
    u64::try_from(at.saturating_duration_since(epoch()).as_nanos()).unwrap_or(u64::MAX - 1).saturating_add(1)
}

/// Cooperative cancellation flag shared between a request and its work. Cloning shares it.
#[derive(Clone, Default)]
pub struct CancelToken {
    inner: Arc<Inner>,
}

impl fmt::Debug for CancelToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CancelToken").field("reason", &self.reason()).field("deadline", &self.deadline()).finish()
    }
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    /// A token cancelled automatically `timeout` from now.
    pub fn with_timeout(timeout: Duration) -> Self {
        let token = Self::new();
        token.set_deadline(Instant::now() + timeout);
        token
    }

    /// A token cancelled together with this one (but not the other way round), for a part of
    /// a request that may also be cancelled on its own.
    pub fn child(&self) -> CancelToken {
        let child =
            CancelToken { inner: Arc::new(Inner { parent: Some(Arc::clone(&self.inner)), ..Inner::default() }) };
        if let Some(reason) = self.reason() {
            child.inner.cancel(reason);
            return child;
        }
        let mut children = self.inner.children.lock().unwrap_or_else(PoisonError::into_inner);
        children.retain(|w| w.strong_count() > 0);
        children.push(Arc::downgrade(&child.inner));
        drop(children);
        // Cancelled while registering: make sure the child sees it.
        if let Some(reason) = self.reason() {
            child.inner.cancel(reason);
        }
        if let Some(deadline) = self.deadline() {
            child.set_deadline(deadline);
        }
        child
    }

    /// Cancels with [`CancelReason::Requested`].
    pub fn cancel(&self) {
        self.cancel_with(CancelReason::Requested);
    }

    /// Cancels with `reason`; the first reason wins. Returns whether this call cancelled it.
    pub fn cancel_with(&self, reason: CancelReason) -> bool {
        self.inner.cancel(reason)
    }

    /// Cancels the token at `deadline` (an earlier existing deadline is kept). A timer thread
    /// fires it even if nobody checks, so awaiting tasks wake up.
    pub fn set_deadline(&self, deadline: Instant) {
        let ticks = to_ticks(deadline);
        let previous = self
            .inner
            .deadline
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| (cur == 0 || ticks < cur).then_some(ticks));
        if previous.is_ok() {
            timer().schedule(deadline, Arc::downgrade(&self.inner));
        }
    }

    pub fn deadline(&self) -> Option<Instant> {
        match self.inner.deadline.load(Ordering::Acquire) {
            0 => None,
            ticks => Some(epoch() + Duration::from_nanos(ticks - 1)),
        }
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        if self.inner.state.load(Ordering::Acquire) != 0 {
            return true;
        }
        let deadline = self.inner.deadline.load(Ordering::Relaxed);
        if deadline != 0 && to_ticks(Instant::now()) >= deadline {
            self.inner.cancel(CancelReason::Timeout);
            return true;
        }
        false
    }

    /// Why the token was cancelled, if it was.
    pub fn reason(&self) -> Option<CancelReason> {
        if self.is_cancelled() { self.inner.reason() } else { None }
    }

    /// `Err(Cancelled)` once cancelled; for `?` at check points.
    ///
    /// # Errors
    /// [`Cancelled`] with the reason, once the token is cancelled.
    #[inline]
    pub fn check(&self) -> Result<(), Cancelled> {
        if self.is_cancelled() {
            Err(Cancelled { reason: self.inner.reason().unwrap_or(CancelReason::Requested) })
        } else {
            Ok(())
        }
    }

    /// Resolves when the token is cancelled, with the reason. Works with any executor.
    pub fn cancelled(&self) -> CancelledFuture {
        CancelledFuture { token: self.clone() }
    }

    /// True if both handles refer to the same token.
    pub fn same_as(&self, other: &CancelToken) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

/// Future returned by [`CancelToken::cancelled`].
#[derive(Debug)]
pub struct CancelledFuture {
    token: CancelToken,
}

impl Future for CancelledFuture {
    type Output = CancelReason;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<CancelReason> {
        if let Some(reason) = self.token.reason() {
            return Poll::Ready(reason);
        }
        {
            let mut wakers = self.token.inner.wakers.lock().unwrap_or_else(PoisonError::into_inner);
            if !wakers.iter().any(|w| w.will_wake(cx.waker())) {
                wakers.push(cx.waker().clone());
            }
        }
        // Cancelled between the check and the registration: the waker list was already drained.
        match self.token.reason() {
            Some(reason) => Poll::Ready(reason),
            None => Poll::Pending,
        }
    }
}

struct Entry {
    at: Instant,
    token: Weak<Inner>,
}

impl PartialEq for Entry {
    fn eq(&self, other: &Self) -> bool {
        self.at == other.at
    }
}
impl Eq for Entry {}
impl PartialOrd for Entry {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}
impl Ord for Entry {
    // Earliest deadline first in a max-heap.
    fn cmp(&self, other: &Self) -> CmpOrdering {
        other.at.cmp(&self.at)
    }
}

/// One lazily started thread firing token deadlines.
struct Timer {
    heap: Mutex<BinaryHeap<Entry>>,
    changed: Condvar,
}

fn timer() -> &'static Timer {
    static TIMER: OnceLock<&'static Timer> = OnceLock::new();
    TIMER.get_or_init(|| {
        let timer: &'static Timer =
            Box::leak(Box::new(Timer { heap: Mutex::new(BinaryHeap::new()), changed: Condvar::new() }));
        // If the thread cannot start, deadlines still fire lazily in `is_cancelled`.
        let _ = std::thread::Builder::new().name("simulta-timer".into()).spawn(move || timer.run());
        timer
    })
}

impl Timer {
    fn schedule(&self, at: Instant, token: Weak<Inner>) {
        let mut heap = self.heap.lock().unwrap_or_else(PoisonError::into_inner);
        let earliest = heap.peek().is_none_or(|e| at < e.at);
        heap.push(Entry { at, token });
        drop(heap);
        if earliest {
            self.changed.notify_one();
        }
    }

    fn run(&self) {
        let mut heap = self.heap.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            let now = Instant::now();
            while heap.peek().is_some_and(|e| e.at <= now) {
                if let Some(entry) = heap.pop()
                    && let Some(inner) = entry.token.upgrade()
                {
                    let deadline = inner.deadline.load(Ordering::Acquire);
                    if deadline != 0 && to_ticks(now) >= deadline {
                        drop(heap);
                        inner.cancel(CancelReason::Timeout);
                        heap = self.heap.lock().unwrap_or_else(PoisonError::into_inner);
                    }
                }
            }
            heap = match heap.peek().map(|e| e.at) {
                Some(at) => {
                    let wait = at.saturating_duration_since(Instant::now());
                    self.changed.wait_timeout(heap, wait).unwrap_or_else(PoisonError::into_inner).0
                }
                None => self.changed.wait(heap).unwrap_or_else(PoisonError::into_inner),
            };
        }
    }
}
