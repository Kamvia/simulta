// File: simulta/crates/simulta-async/src/handle.rs
use std::any::Any;
use std::error::Error;
use std::fmt;
use std::future::Future;
use std::panic::{self, AssertUnwindSafe};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, Waker};

type Payload = Box<dyn Any + Send + 'static>;

enum Repr {
    Panic(Mutex<Option<Payload>>),
    Cancelled,
    Rejected(String),
}

/// Failure of an offloaded job.
pub struct JoinError {
    repr: Repr,
}

impl JoinError {
    pub(crate) fn panic(payload: Payload) -> Self {
        JoinError { repr: Repr::Panic(Mutex::new(Some(payload))) }
    }

    pub(crate) fn cancelled() -> Self {
        JoinError { repr: Repr::Cancelled }
    }

    pub(crate) fn rejected(reason: impl Into<String>) -> Self {
        JoinError { repr: Repr::Rejected(reason.into()) }
    }

    pub fn is_panic(&self) -> bool {
        matches!(self.repr, Repr::Panic(_))
    }

    pub fn is_cancelled(&self) -> bool {
        matches!(self.repr, Repr::Cancelled)
    }

    pub fn is_rejected(&self) -> bool {
        matches!(self.repr, Repr::Rejected(_))
    }

    /// Takes the panic payload, e.g. to resume unwinding with `std::panic::resume_unwind`.
    pub fn try_into_panic(self) -> Result<Payload, JoinError> {
        match self.repr {
            Repr::Panic(slot) => match slot.into_inner().unwrap_or_else(PoisonError::into_inner) {
                Some(payload) => Ok(payload),
                None => Err(JoinError::cancelled()),
            },
            repr => Err(JoinError { repr }),
        }
    }

    fn message(&self) -> String {
        match &self.repr {
            Repr::Panic(slot) => {
                let guard = slot.lock().unwrap_or_else(PoisonError::into_inner);
                match guard.as_ref() {
                    Some(payload) => format!("job panicked: {}", simulta_core::panic_message(payload.as_ref())),
                    None => "job panicked".to_owned(),
                }
            }
            Repr::Cancelled => "job was cancelled before it started".to_owned(),
            Repr::Rejected(reason) => format!("job was rejected: {reason}"),
        }
    }
}

impl fmt::Debug for JoinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JoinError").field("message", &self.message()).finish()
    }
}

impl fmt::Display for JoinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message())
    }
}

impl Error for JoinError {}

struct State<R> {
    outcome: Option<Result<R, JoinError>>,
    waker: Option<Waker>,
    finished: bool,
}

struct Shared<R> {
    state: Mutex<State<R>>,
    cancelled: AtomicBool,
}

impl<R> Shared<R> {
    fn complete(&self, outcome: Result<R, JoinError>) {
        let waker = {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if state.finished {
                return;
            }
            state.finished = true;
            state.outcome = Some(outcome);
            state.waker.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

pub(crate) fn pair<R>() -> (Completer<R>, ComputeHandle<R>) {
    let shared = Arc::new(Shared {
        state: Mutex::new(State { outcome: None, waker: None, finished: false }),
        cancelled: AtomicBool::new(false),
    });
    (Completer { shared: Arc::clone(&shared), done: false }, ComputeHandle { shared, cancel_on_drop: true })
}

/// Producer side of a handle; completes it exactly once (cancelled if dropped unused).
pub(crate) struct Completer<R> {
    shared: Arc<Shared<R>>,
    done: bool,
}

impl<R> Completer<R> {
    pub(crate) fn run<F: FnOnce() -> R>(mut self, func: F) {
        self.done = true;
        if self.shared.cancelled.load(Ordering::Acquire) {
            self.shared.complete(Err(JoinError::cancelled()));
            return;
        }
        let outcome = panic::catch_unwind(AssertUnwindSafe(func)).map_err(JoinError::panic);
        self.shared.complete(outcome);
    }

    pub(crate) fn reject(mut self, reason: &str) {
        self.done = true;
        self.shared.complete(Err(JoinError::rejected(reason)));
    }
}

impl<R> Drop for Completer<R> {
    fn drop(&mut self) {
        if !self.done {
            self.shared.complete(Err(JoinError::cancelled()));
        }
    }
}

/// Awaitable result of offloaded work.
#[must_use = "dropping the handle cancels the job if it has not started; call detach() to keep it"]
pub struct ComputeHandle<R> {
    shared: Arc<Shared<R>>,
    cancel_on_drop: bool,
}

impl<R> ComputeHandle<R> {
    /// Requests cancellation. Has no effect once the job started.
    pub fn abort(&self) {
        self.shared.cancelled.store(true, Ordering::Release);
    }

    pub fn is_finished(&self) -> bool {
        self.shared.state.lock().unwrap_or_else(PoisonError::into_inner).finished
    }

    /// Lets the job run to completion even though nobody awaits the result.
    pub fn detach(mut self) {
        self.cancel_on_drop = false;
    }

    /// Blocks the current thread (helping the pool when on a worker) until completion.
    pub fn wait(self) -> Result<R, JoinError> {
        crate::block_on(self)
    }
}

impl<R> Future for ComputeHandle<R> {
    type Output = Result<R, JoinError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = self.shared.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(outcome) = state.outcome.take() {
            return Poll::Ready(outcome);
        }
        if state.finished {
            return Poll::Ready(Err(JoinError::rejected("result already taken")));
        }
        match &state.waker {
            Some(existing) if existing.will_wake(cx.waker()) => {}
            _ => state.waker = Some(cx.waker().clone()),
        }
        Poll::Pending
    }
}

impl<R> Drop for ComputeHandle<R> {
    fn drop(&mut self) {
        if self.cancel_on_drop {
            self.shared.cancelled.store(true, Ordering::Release);
        }
    }
}

impl<R> fmt::Debug for ComputeHandle<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ComputeHandle").field("finished", &self.is_finished()).finish()
    }
}
