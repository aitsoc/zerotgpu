#[derive(Debug, thiserror::Error)]
pub enum QuotaError {
    #[error("daily quota exceeded")]
    Daily,
    #[error("GPU duration must be a positive finite number")]
    InvalidDuration,
    #[error("persistent quota storage failed: {0}")]
    Storage(String),
}
