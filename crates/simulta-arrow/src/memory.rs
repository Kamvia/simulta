// File: simulta/crates/simulta-arrow/src/memory.rs
//! Reservations against the memory budget of the arena a kernel runs in.
//!
//! Kernels reserve their working memory (hash tables, encoded keys, sort buffers) before
//! building it. Inside an arena with a memory limit, a kernel that would exceed it fails with
//! [`ArrowError::MemoryError`] instead of growing; outside an arena nothing is limited.

use std::sync::{Mutex, PoisonError};

use arrow_schema::ArrowError;
use simulta_core::{MemoryBudget, Reservation, current_memory_budget};

/// Working-memory reservation of one kernel invocation; released on drop.
#[derive(Debug)]
pub(crate) struct Memory {
    reservation: Option<Mutex<Reservation>>,
    what: &'static str,
}

impl Memory {
    /// Reserves against `budget`, or the current arena's budget if `None`.
    pub(crate) fn new(budget: Option<MemoryBudget>, what: &'static str) -> Self {
        let budget = budget.or_else(current_memory_budget);
        Memory { reservation: budget.map(|b| Mutex::new(b.reservation())), what }
    }

    pub(crate) fn try_grow(&self, bytes: usize) -> Result<(), ArrowError> {
        let Some(reservation) = &self.reservation else {
            return Ok(());
        };
        reservation
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .try_grow(bytes)
            .map_err(|e| ArrowError::MemoryError(format!("{}: {e}", self.what)))
    }

    pub(crate) fn shrink(&self, bytes: usize) {
        if let Some(reservation) = &self.reservation {
            reservation.lock().unwrap_or_else(PoisonError::into_inner).shrink(bytes);
        }
    }

    pub(crate) fn size(&self) -> usize {
        self.reservation.as_ref().map_or(0, |r| r.lock().unwrap_or_else(PoisonError::into_inner).size())
    }
}
