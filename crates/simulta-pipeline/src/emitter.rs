// File: simulta/crates/simulta-pipeline/src/emitter.rs
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use crossbeam_channel::{SendTimeoutError, Sender, TrySendError};

use crate::stats::{POLL, Shared, StageStats};

/// Output port of a stage. Blocks (with stop checks) when downstream is full.
pub struct Emitter<T> {
    tx: Sender<T>,
    stats: Arc<StageStats>,
    shared: Arc<Shared>,
    closed: bool,
    blocked_local_ns: u64,
}

impl<T> fmt::Debug for Emitter<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Emitter").field("stage", &self.stats.name).field("closed", &self.closed).finish()
    }
}

impl<T> Emitter<T> {
    pub(crate) fn new(tx: Sender<T>, stats: Arc<StageStats>, shared: Arc<Shared>) -> Self {
        Emitter { tx, stats, shared, closed: false, blocked_local_ns: 0 }
    }

    /// Sends `item` downstream. Returns false once downstream is gone or the pipeline stops;
    /// operators should then stop producing.
    pub fn emit(&mut self, item: T) -> bool {
        if self.closed {
            return false;
        }
        match self.tx.try_send(item) {
            Ok(()) => {
                self.stats.items_out.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(TrySendError::Disconnected(_)) => {
                self.closed = true;
                false
            }
            Err(TrySendError::Full(item)) => self.emit_blocking(item),
        }
    }

    #[cold]
    fn emit_blocking(&mut self, mut item: T) -> bool {
        let started = Instant::now();
        let sent = loop {
            if self.shared.stopped() {
                break false;
            }
            match self.tx.send_timeout(item, POLL) {
                Ok(()) => break true,
                Err(SendTimeoutError::Timeout(back)) => item = back,
                Err(SendTimeoutError::Disconnected(_)) => break false,
            }
        };
        let waited = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.blocked_local_ns = self.blocked_local_ns.saturating_add(waited);
        self.stats.blocked_ns.fetch_add(waited, Ordering::Relaxed);
        if sent {
            self.stats.items_out.fetch_add(1, Ordering::Relaxed);
        } else {
            self.closed = true;
        }
        sent
    }

    /// Stops the pipeline with [`crate::PipelineError::Checkpoint`].
    pub(crate) fn fail_checkpoint(&mut self, msg: String) {
        self.shared.fail(crate::PipelineError::Checkpoint(msg));
        self.closed = true;
    }

    #[inline]
    pub fn is_closed(&self) -> bool {
        self.closed || self.shared.stopped()
    }

    #[inline]
    pub(crate) fn blocked_ns(&self) -> u64 {
        self.blocked_local_ns
    }
}
