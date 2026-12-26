use thiserror::Error;

/// Errors returned by the pure synchronous `compressllm-core` kernel.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum KernelError {
    #[error("stale commit head or conflicting operation id")]
    StaleHead,

    #[error("verification was launched on a different branch or workspace revision")]
    StaleVerification,

    #[error("workspace history contains a redacted or missing batch")]
    HistoryGap,

    #[error("invalid source span: {0}")]
    InvalidSpan(String),

    #[error("dangling or unknown handle: {0}")]
    DanglingHandle(String),

    #[error("lineage conservation violation: {0}")]
    LineageViolation(String),

    #[error("authority non-interference violation: {0}")]
    AuthorityViolation(String),

    #[error("system/history channel isolation violation: {0}")]
    ChannelIsolationViolation(String),

    #[error("sensitivity egress violation: data is {actual}, stage permits at most {allowed}")]
    SensitivityEgressViolation { actual: String, allowed: String },

    #[error("token budget exceeded: required {required}, effective limit {limit}")]
    BudgetExceeded { required: u64, limit: u64 },

    #[error("compaction generation depth exceeded for {level}: generation {generation}")]
    GenerationDepthExceeded { level: String, generation: u8 },

    #[error("canonical wire decode error: {0}")]
    WireDecodeError(String),

    #[error("invalid optimistic rebase lineage: {0}")]
    InvalidRebaseLineage(String),

    #[error("invariant violation: {0}")]
    InvariantViolation(String),

    #[error("unknown blob: {0}")]
    UnknownBlob(String),

    #[error("unknown branch: {0}")]
    UnknownBranch(String),

    #[error("branch cannot be dropped: {0}")]
    BranchNotDroppable(String),

    #[error("invalid session config: {0}")]
    InvalidConfig(String),
}
