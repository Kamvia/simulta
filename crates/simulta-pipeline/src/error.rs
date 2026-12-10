// File: simulta/crates/simulta-pipeline/src/error.rs
use std::error::Error;
use std::fmt;
use std::io;

/// Pipeline failure.
#[derive(Debug)]
pub enum PipelineError {
    /// A stage panicked; the pipeline was stopped.
    StagePanicked { stage: String, message: String },
    /// A stage thread could not be created.
    Spawn { stage: String, source: io::Error },
    /// The pipeline definition is invalid.
    InvalidConfig(String),
    /// A checkpoint could not be saved, committed or restored.
    Checkpoint(String),
    /// The request token was cancelled; `report` holds the metrics up to the stop.
    Cancelled { reason: simulta_core::CancelReason, report: crate::PipelineReport },
}

impl fmt::Display for PipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PipelineError::StagePanicked { stage, message } => write!(f, "stage '{stage}' panicked: {message}"),
            PipelineError::Spawn { stage, source } => write!(f, "failed to start stage '{stage}': {source}"),
            PipelineError::InvalidConfig(msg) => write!(f, "invalid pipeline: {msg}"),
            PipelineError::Checkpoint(msg) => write!(f, "checkpoint failed: {msg}"),
            PipelineError::Cancelled { reason, .. } => write!(f, "pipeline cancelled: {reason}"),
        }
    }
}

impl Error for PipelineError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            PipelineError::Spawn { source, .. } => Some(source),
            _ => None,
        }
    }
}
