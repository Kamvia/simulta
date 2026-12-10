// File: simulta/crates/simulta-arrow/src/schema.rs
use arrow_array::RecordBatch;
use arrow_schema::{ArrowError, SchemaRef};

/// Schema shared by all batches; `None` if there are no batches.
pub(crate) fn check_same_schema(batches: &[RecordBatch]) -> Result<Option<SchemaRef>, ArrowError> {
    let Some(first) = batches.first() else {
        return Ok(None);
    };
    let schema = first.schema();
    if batches.iter().any(|b| b.schema() != schema) {
        return Err(ArrowError::SchemaError("all input batches must share one schema".into()));
    }
    Ok(Some(schema))
}

pub(crate) fn check_columns(schema: &SchemaRef, columns: &[usize], what: &str) -> Result<(), ArrowError> {
    if let Some(&bad) = columns.iter().find(|&&c| c >= schema.fields().len()) {
        return Err(ArrowError::InvalidArgumentError(format!(
            "{what} column {bad} out of range for {} columns",
            schema.fields().len()
        )));
    }
    Ok(())
}
