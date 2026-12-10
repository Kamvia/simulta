// File: simulta/crates/simulta-arrow/src/context.rs
//! Cancellation and profiling for one kernel invocation.
//!
//! Inside an arena, kernels check the request's cancel token before every morsel (returning
//! an `ArrowError::ExternalError` wrapping [`simulta_core::Cancelled`]) and record busy time,
//! CPU time and rows per morsel into the arena's profile under the kernel's name.

use std::sync::Arc;

use arrow_schema::ArrowError;
use simulta_core::{CancelToken, Profile, current_cancel_token, current_profile};

pub(crate) struct OpContext {
    name: &'static str,
    profile: Option<Arc<Profile>>,
    cancel: Option<CancelToken>,
}

impl OpContext {
    /// Context of the arena the calling worker runs in (empty outside arenas).
    pub(crate) fn current(name: &'static str) -> Self {
        OpContext { name, profile: current_profile(), cancel: current_cancel_token() }
    }

    pub(crate) fn check(&self) -> Result<(), ArrowError> {
        match &self.cancel {
            Some(token) => token.check().map_err(|c| ArrowError::ExternalError(Box::new(c))),
            None => Ok(()),
        }
    }

    /// Runs one unit of work after a cancellation check; records its time and `rows`.
    pub(crate) fn run<R>(&self, work: impl FnOnce() -> Result<(R, usize), ArrowError>) -> Result<R, ArrowError> {
        self.check()?;
        let timer = self.profile.as_ref().map(|p| p.start(self.name));
        let (result, rows) = work()?;
        if let Some(timer) = timer {
            timer.finish(rows as u64, 1);
        }
        Ok(result)
    }
}
