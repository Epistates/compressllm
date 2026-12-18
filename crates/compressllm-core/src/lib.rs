#![forbid(unsafe_code)]

//! Pure synchronous Sans-I/O kernel for **CompressLLM vNext**.
//!
//! Zero network I/O, zero filesystem I/O, zero async runtimes — compiled deterministically
//! on native and `wasm32-unknown-unknown` targets.
//!
//! The crate root re-exports the types a host needs to drive a session. Everything else stays
//! public under its module (`compressllm_core::overlay`, `compressllm_core::sum_tree`, ...).

pub mod algebra;
pub mod align;
pub mod assembler;
#[cfg(feature = "bpe")]
pub mod bpe;
pub mod clock;
pub mod ecc;
pub mod error;
pub mod fold;
pub mod kernel;
pub mod message;
pub mod overlay;
pub mod piece;
pub mod segment;
pub mod sum_tree;
pub mod token;
pub mod types;
pub mod wire;

pub use algebra::{AuthorityTier, EntityId, SensitivityTier, StalenessState};
pub use assembler::{AssembledPrompt, ProviderCacheProfile};
#[cfg(feature = "bpe")]
pub use bpe::{TiktokenEncoding, TiktokenEstimator};
pub use clock::{Clock, ManualClock, MonotonicClock, SystemClock};
pub use error::KernelError;
pub use fold::{
    Checkpoint, PINNED_HEADING, PinnedRender, TailPolicy, WORK_HEADING, clip_chars, keep_ends,
    plan_cut, render_pinned,
};
pub use kernel::{
    AuditEvent, BranchState, CompactionDraft, CompactionFailure, CompactionJob, ConstraintInput,
    DroppedBranch, Effect, EventReport, KernelEvent, KernelOutput, KernelSnapshot,
    OverflowObservation, RecallPage, SessionConfig, SessionKernel, StoredBlob, TurnInput,
};
pub use token::{
    DefaultHeuristicEstimator, EstimatorChoice, MAX_MULTIPLIER_BPS, MIN_MULTIPLIER_BPS,
    ProviderUsage, TokenBudget, TokenCalibrator, TokenCalibrators, TokenEstimate, TokenEstimator,
    content_upper_bound,
};
pub use types::{
    AtomId, BlobId, BlobKind, BranchId, ConstraintId, DataFormat, HandleId, JobId, LsmLevel,
    PieceId, RedactionReason, RetentionPolicy, RootHash, SourceSpan, TurnRole,
};
pub use wire::TenantKey;
