#![forbid(unsafe_code)]

//! Structure-aware segmenters (tree-sitter Rust/Python/TypeScript, log/ANSI, JSON/YAML/CSV/tables),
//! secret/PII scrubber, forward-only unified diff, Smart Page-1 ToC, `Tier0Deterministic`,
//! BYOC/ML compactors, risk-triggered Semantic ECC stages, prefetch routers, isolated classifiers,
//! and optional `connectllm` multi-provider callers, SAP JSON recovery, and rerank prefetching.
//!
//! The crate root re-exports what a host wires into a session. The rest (the other segmenters,
//! the diff, ECC stage, classifier and router implementations, request builders) is public under
//! its module.

pub mod checkpoint;
pub mod classifier;
#[cfg(feature = "connectllm")]
pub mod connectllm_adapter;
pub mod ecc_stages;
pub mod lookup;
pub mod ml_compactor;
pub mod prefetch;
pub mod scrub;
pub mod segmenters;
pub mod tier0;
pub mod toc;
pub mod traits;

pub use checkpoint::{
    CandidateKind, CheckpointCandidates, CheckpointSelection, FOLD_CONTROLLER_RECEIPT_VERSION,
    FallbackReason, FoldControllerReceipt, FoldEvidence, MAX_RECEIPT_RECORDS,
    REASONING_TRACE_REWRITE_PROMPT, REWRITE_PROMPT, ReceiptEntry, ReceiptKey, RewriteOutcome,
    RewriteVerdict, SelectionReason, Tier0Evidence, ToolEvent, ToolOutcomeKind, WorkNotes,
    decode_receipt_work_key, encode_receipt_work_key, select_checkpoint_candidate, verify_rewrite,
    verify_rewrite_with_errors,
};
#[cfg(feature = "connectllm")]
pub use connectllm_adapter::{
    ConnectLlmCaller, ConnectLlmEmbedder, ConnectLlmRerankPrefetchRouter, ConnectLlmRouting,
    build_provider_client, pii_policy_for_sensitivity,
};
pub use ecc_stages::{
    CheckTriangle, LocalTriangleEccStage, TriangleAuditPlan, sample_check_triangles,
};
pub use lookup::{LookupCompactor, LookupLimits};
pub use ml_compactor::{
    ChainedCompactorStage, CompactionProfile, PromptCompactorStage, Tier0CompactorStage,
    hybrid_handoff,
};
pub use scrub::{PatternSet, ScrubMode, ScrubOutcome, SecretPiiScrubber};
pub use segmenters::CompositeSegmenter;
pub use tier0::{PreparedIngest, Tier0Deterministic};
pub use traits::{
    ArchivedCandidate, CompactorStage, ConstraintClassification, ConstraintClassifier,
    EmbedderStage, LlmCaller, PrefetchDecision, PrefetchRouter, VerifierStage,
};
