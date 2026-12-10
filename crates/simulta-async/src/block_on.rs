// File: simulta/crates/simulta-async/src/block_on.rs
use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};

use simulta_core::WorkerHandle;

struct WorkerSignal {
    ready: AtomicBool,
    worker: WorkerHandle,
}

impl Wake for WorkerSignal {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.ready.store(true, Ordering::SeqCst);
        self.worker.wake();
    }
}

struct ThreadSignal {
    ready: AtomicBool,
    thread: Thread,
}

impl Wake for ThreadSignal {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.ready.store(true, Ordering::SeqCst);
        self.thread.unpark();
    }
}

/// Drives `future` to completion on the current thread.
///
/// On a pool worker the thread keeps executing pool jobs while the future is pending, so
/// awaiting work queued on the same pool cannot deadlock it. Elsewhere the thread parks.
pub fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);

    if let Some(worker) = simulta_core::current_worker() {
        let signal = Arc::new(WorkerSignal { ready: AtomicBool::new(false), worker });
        let waker = Waker::from(Arc::clone(&signal));
        let mut cx = Context::from_waker(&waker);
        loop {
            signal.ready.store(false, Ordering::SeqCst);
            if let Poll::Ready(output) = future.as_mut().poll(&mut cx) {
                return output;
            }
            simulta_core::help_until(|| signal.ready.load(Ordering::SeqCst));
        }
    }

    let signal = Arc::new(ThreadSignal { ready: AtomicBool::new(false), thread: thread::current() });
    let waker = Waker::from(Arc::clone(&signal));
    let mut cx = Context::from_waker(&waker);
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut cx) {
            return output;
        }
        while !signal.ready.swap(false, Ordering::SeqCst) {
            thread::park();
        }
    }
}
