use compressllm_core::KernelError;
use compressllm_store::StoreError;
use thiserror::Error;

/// Errors returned by the async `compressllm-runtime` engine, providers, scopes, and forensic replay.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum RuntimeError {
    #[error("kernel error: {0}")]
    Core(#[from] KernelError),

    #[error("store error: {0}")]
    Store(#[from] StoreError),

    #[error("compaction error: {0}")]
    CompactionFailed(String),

    #[error("cross-session promotion denied: {0}")]
    PromotionDenied(String),

    #[error("invalid tool call arguments: {0}")]
    InvalidToolCall(String),

    #[error("forensic audit replay mismatch on turn {turn_seq}: {reason}")]
    AuditReplayMismatch { turn_seq: u64, reason: String },

    #[error("provider error: {0}")]
    Provider(String),
}
