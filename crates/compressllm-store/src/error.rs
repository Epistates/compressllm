use compressllm_core::{BlobId, KernelError, RedactionReason};
use thiserror::Error;

/// Errors returned by `compressllm-store` persistence, crypto-shredding, CAS, GC, and query backends.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum StoreError {
    #[error("object not found: {0}")]
    NotFound(String),

    #[error("blob {blob_id} was crypto-shredded / redacted ({reason:?})")]
    Redacted {
        blob_id: BlobId,
        reason: RedactionReason,
    },

    #[error("branch/root is under LegalHold and cannot be mutated or swept: {0}")]
    LegalHoldProtected(String),

    #[error("cryptographic error: {0}")]
    CryptoError(String),

    #[error("invalid query regex: {0}")]
    InvalidRegex(#[from] regex::Error),

    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("serialization error: {0}")]
    Serialization(String),

    #[error("kernel error: {0}")]
    Core(#[from] KernelError),

    #[error("database schema version {found} is newer than this build supports ({supported})")]
    SchemaTooNew { found: i64, supported: i64 },

    #[error("concurrency/task join error: {0}")]
    Concurrency(String),
}
