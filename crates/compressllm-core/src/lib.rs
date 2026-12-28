#![forbid(unsafe_code)]

//! Pure synchronous Sans-I/O kernel for **CompressLLM**.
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
pub mod diff;
pub mod ecc;
pub mod error;
pub mod evidence;
pub mod fold;
pub mod handoff;
pub mod kernel;
pub mod message;
pub mod overlay;
pub mod packing;
pub mod piece;
pub mod ranking;
pub mod scheduler;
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
pub use handoff::compact_handoff;
pub use kernel::{
    AmendmentRequest, AmendmentView, AnchorMatch, AuditEvent, BranchState, Commit, CommitHead,
    CommitKind, CompactionDraft, CompactionFailure, CompactionJob, ConditionDraft,
    ConditionRequest, ConstraintInput, CorrectionOffer, CorrectionTarget, CorrectionTicket,
    DecisionGuard, DecisionRequest, DecisionVerdict, DecisionView, DeltaStop, DraftLink,
    DroppedBranch, EditBatch, Effect, EventReport, EvidenceView, FieldCondition, FieldTest,
    FileEdit, HistoryEntry, InlineNote, KernelEvent, KernelOutput, KernelSnapshot, NoteEdit,
    NoteOffer, NoteRef, NoteUpdate, ObservationField, OverflowObservation, PriorEvidence,
    RecallPage, Recovery, RecoveryOffer, RecoveryTicket, RuleSelector, SessionConfig,
    SessionKernel, StoredBlob, ToolObservation, TurnInput, Verification, ViewOptions, WorkItem,
    WorkKind, WorkStatus, WorkUpdate, WorkspaceDelta, WorkspaceRevision, PrefixPolicy,
};
pub use scheduler::{PrefixCacheScheduler, RollDecision};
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
