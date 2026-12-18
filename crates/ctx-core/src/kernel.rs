use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::algebra::{
    AuthorityTier, EntityId, Provenanced, SensitivityTier, SpanMap, SpanMapping, StalenessState,
    StateClock, TrustMask, VersionVector,
};
use crate::align::{SpanAligner, TaggedAtom};
use crate::assembler::{
    AssembledPrompt, EphemeralTailEntry, LsmPromptAssembler, ProviderCacheProfile,
    fit_text_to_tokens,
};
use crate::ecc::{DeterministicEcc, EccGateDecision, EccSyndrome, apply_ecc_kernel_gate};
use crate::error::KernelError;
use crate::overlay::{CausalEdge, CausalOverlay, ConstraintRegister, IsolatedSupersedingInput};
use crate::piece::{CompactedPiece, ConstraintPiece, Piece, VerbatimPiece, VerifiedParityNote};
use crate::segment::{DefaultLogicalSegmenter, LogicalAtom, Segmenter};
use crate::sum_tree::{SumTree, TokenIndex};
use crate::token::{TokenBudget, TokenCalibrator, TokenEstimator};
use crate::types::{
    BlobId, BlobKind, BranchId, ConstraintId, HandleEntry, HandleId, HandleTable, JobId, LsmLevel,
    PieceId, RedactionReason, RetentionPolicy, RootHash, SourceSpan, TurnRole,
};
use crate::wire::{
    CanonicalEncode, CanonicalEncoder, TenantKey, WIRE_VERSION_V1, hash_blob, hash_root,
};

/// Lossy-decodes at most `max_chars` characters from the front of `bytes` without copying the rest.
fn utf8_preview(bytes: &[u8], max_chars: usize) -> String {
    // Four bytes is the longest UTF-8 character, so this window always holds `max_chars` of them.
    let window = &bytes[..bytes.len().min(max_chars.saturating_mul(4))];
    String::from_utf8_lossy(window)
        .chars()
        .take(max_chars)
        .collect()
}

/// Serializes payload bytes as a hex string: half the size of a JSON number array.
mod hex_bytes {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&hex::encode(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        let text = String::deserialize(d)?;
        hex::decode(text).map_err(serde::de::Error::custom)
    }
}

/// `value * bps / 10_000` without overflow, for any `u64` value and any `bps`.
fn scale_bps(value: u64, bps: u64) -> u64 {
    u64::try_from(u128::from(value) * u128::from(bps) / 10_000).unwrap_or(u64::MAX)
}

fn default_l0_tool_mask_min_tokens() -> u32 {
    128
}

/// Configuration policy knobs governing compaction, KV-caching, DLP egress, and circuit breaking.
///
/// Build one with [`SessionConfig::new`] and set fields; new knobs may be added without a break.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SessionConfig {
    pub tenant: TenantKey,
    pub session_tag: String,
    pub budget: TokenBudget,
    pub l0_soft_watermark_bps: u64,
    pub l0_hard_cap_bps: u64,
    pub drain_fraction_bps: u64,
    pub max_l1_blocks: usize,
    pub max_l2_episodes: usize,
    pub max_blob_bytes: usize,
    pub externalize_above_tokens: u32,
    #[serde(default)]
    pub l0_tool_mask_after_turns: Option<u64>,
    #[serde(default = "default_l0_tool_mask_min_tokens")]
    pub l0_tool_mask_min_tokens: u32,
    pub compactor_stage_max_sensitivity: SensitivityTier,
    pub verifier_stage_max_sensitivity: SensitivityTier,
    pub circuit_breaker_threshold: u32,
    pub tail_ttl_turns: u64,
    pub retention: RetentionPolicy,
    pub cache_profile: ProviderCacheProfile,
    pub tool_schema_hash: [u8; 32],
}

impl SessionConfig {
    /// Builds a config with default policy knobs for `tenant`. There is deliberately no default
    /// tenant: the tenant key roots every hash and encryption key, so the host must supply one.
    pub fn new(tenant: TenantKey) -> Self {
        Self {
            tenant,
            session_tag: "default-session".into(),
            budget: TokenBudget::default(),
            l0_soft_watermark_bps: 6_000,
            l0_hard_cap_bps: 9_000,
            drain_fraction_bps: 8_000, // Deep drain hysteresis (~80%)
            max_l1_blocks: 4,
            max_l2_episodes: 8,
            max_blob_bytes: 2 * 1024 * 1024,
            externalize_above_tokens: 4_000,
            l0_tool_mask_after_turns: None,
            l0_tool_mask_min_tokens: default_l0_tool_mask_min_tokens(),
            compactor_stage_max_sensitivity: SensitivityTier::Internal,
            verifier_stage_max_sensitivity: SensitivityTier::Internal,
            circuit_breaker_threshold: 3,
            tail_ttl_turns: 1,
            retention: RetentionPolicy::Ephemeral,
            cache_profile: ProviderCacheProfile::Anthropic,
            tool_schema_hash: [0u8; 32],
        }
    }

    /// Sets the session tag.
    #[must_use]
    pub fn with_session_tag(mut self, tag: impl Into<String>) -> Self {
        self.session_tag = tag.into();
        self
    }

    /// Sets the token budget.
    #[must_use]
    pub fn with_budget(mut self, budget: TokenBudget) -> Self {
        self.budget = budget;
        self
    }

    /// Sets the provider cache profile the prompt is laid out for.
    #[must_use]
    pub fn with_cache_profile(mut self, profile: ProviderCacheProfile) -> Self {
        self.cache_profile = profile;
        self
    }

    /// Sets the retention policy for stored blobs.
    #[must_use]
    pub fn with_retention(mut self, retention: RetentionPolicy) -> Self {
        self.retention = retention;
        self
    }

    /// Rejects values that would make the kernel's budget arithmetic meaningless or overflow.
    pub fn validate(&self) -> Result<(), KernelError> {
        fn bad(msg: &str) -> Result<(), KernelError> {
            Err(KernelError::InvalidConfig(msg.to_owned()))
        }
        let b = &self.budget;
        if b.max_tokens == 0 {
            return bad("budget.max_tokens must be greater than zero");
        }
        if b.max_tokens > MAX_CONFIG_TOKENS {
            return bad("budget.max_tokens is above the supported maximum");
        }
        if b.safety_margin_tokens > MAX_CONFIG_TOKENS {
            return bad("budget.safety_margin_tokens is above the supported maximum");
        }
        if b.safety_margin_bps > 10_000 {
            return bad("budget.safety_margin_bps must be at most 10000");
        }
        if b.page_token_limit == 0 {
            return bad("budget.page_token_limit must be greater than zero");
        }
        for (name, v) in [
            ("l0_soft_watermark_bps", self.l0_soft_watermark_bps),
            ("l0_hard_cap_bps", self.l0_hard_cap_bps),
            ("drain_fraction_bps", self.drain_fraction_bps),
        ] {
            if v == 0 || v > 10_000 {
                return Err(KernelError::InvalidConfig(format!(
                    "{name} must be between 1 and 10000"
                )));
            }
        }
        if self.l0_soft_watermark_bps > self.l0_hard_cap_bps {
            return bad("l0_soft_watermark_bps must not exceed l0_hard_cap_bps");
        }
        if self.max_blob_bytes == 0 {
            return bad("max_blob_bytes must be greater than zero");
        }
        Ok(())
    }
}

/// Largest token count accepted in a config. Keeps all budget products far from `u64` overflow.
pub const MAX_CONFIG_TOKENS: u64 = 1 << 40;

#[cfg(test)]
impl Default for SessionConfig {
    fn default() -> Self {
        Self::new(TenantKey::from_bytes([0x5a; 32]))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StoredBlob {
    pub id: BlobId,
    pub kind: BlobKind,
    pub bytes: Vec<u8>,
    pub sensitivity: SensitivityTier,
    pub authority: AuthorityTier,
    pub ingested_turn: u64,
    pub atoms: Vec<LogicalAtom>,
    #[serde(default)]
    pub original_byte_len: usize,
    #[serde(default)]
    pub payload_evicted: bool,
    #[serde(default)]
    pub preview: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionJob {
    pub job_id: JobId,
    pub branch_id: BranchId,
    pub target_level: LsmLevel,
    pub generation: u8,
    pub covered_piece_ids: Vec<PieceId>,
    pub turn_range: Range<u64>,
    pub timestamp_range: (u64, u64),
    pub tagged_atoms: Vec<TaggedAtom>,
    pub deps: VersionVector,
    pub entities: SmallVec<[EntityId; 4]>,
    pub trust_mask: TrustMask,
    pub max_sensitivity: SensitivityTier,
    pub budget_tokens: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionDraft {
    pub text: String,
    pub fact_slot_updates: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum CompactionFailure {
    Timeout,
    RateLimited,
    SafetyRefusal,
    ProviderError(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct InFlightCompaction {
    pub job: CompactionJob,
    pub coalesced_pending: bool,
    pub emergency_stub_piece_id: Option<PieceId>,
}

/// Sans-I/O asynchronous effects emitted by `SessionKernel` for `ctx-runtime` or a BYOC host to run.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Effect {
    RunCompactionJob(Box<CompactionJob>),
    RunEccCheck {
        job_id: JobId,
        branch_id: BranchId,
        candidate_piece_id: PieceId,
        raw_atoms: Vec<LogicalAtom>,
        candidate_text: String,
        max_sensitivity: SensitivityTier,
    },
    RunConstraintClassifier {
        branch_id: BranchId,
        turn_seq: u64,
        isolated_input: IsolatedSupersedingInput,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum AuditEvent {
    TurnIngested {
        branch_id: BranchId,
        turn_seq: u64,
        blob_id: BlobId,
    },
    EgressBlocked {
        branch_id: BranchId,
        data_sensitivity: SensitivityTier,
        stage_limit: SensitivityTier,
        fallback: String,
    },
    Tier0EmergencyRoll {
        branch_id: BranchId,
        piece_id: PieceId,
    },
    Tier0FallbackCompaction {
        branch_id: BranchId,
        reason: String,
    },
    OptimisticRebaseCommitted {
        branch_id: BranchId,
        job_id: JobId,
        upgraded_emergency: bool,
    },
    StaleCompactionDiscarded {
        branch_id: BranchId,
        job_id: JobId,
    },
    CircuitBreakerTripped {
        consecutive_failures: u32,
    },
    EccRejectedToTier0 {
        branch_id: BranchId,
        piece_id: PieceId,
        reason: String,
    },
    BlobRedacted {
        blob_id: BlobId,
        reason: RedactionReason,
    },
    BranchMerged {
        source: BranchId,
        target: BranchId,
    },
    BranchDropped {
        branch_id: BranchId,
        /// How many blobs only this branch referenced and the kernel let go of.
        released_blobs: usize,
    },
    ContextOverflowRecovered {
        branch_id: BranchId,
        previous_effective_limit: u64,
        new_effective_limit: u64,
        reported_limit_tokens: Option<u64>,
        reported_requested_tokens: Option<u64>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RecallPage {
    pub target_handle: Option<HandleId>,
    pub page: u32,
    pub total_pages: u32,
    pub toc: Option<String>,
    pub staleness_banner: Option<String>,
    pub content: String,
    pub calibrated_tokens: u64,
}

/// What a typed event method hands back: the work the host must run and the audit trail.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct EventReport {
    pub effects: Vec<Effect>,
    pub audit_events: Vec<AuditEvent>,
}

impl EventReport {
    fn into_output(self) -> KernelOutput {
        KernelOutput {
            effects: self.effects,
            audit_events: self.audit_events,
            recall_result: None,
        }
    }
}

impl From<KernelOutput> for EventReport {
    fn from(out: KernelOutput) -> Self {
        Self {
            effects: out.effects,
            audit_events: out.audit_events,
        }
    }
}

/// What [`SessionKernel::drop_branch`] hands back.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DroppedBranch {
    pub branch_id: BranchId,
    /// Blobs that only the dropped branch referenced. The kernel no longer holds them, so the
    /// next snapshot does not list them and the store's GC can sweep them.
    pub released_blobs: Vec<BlobId>,
    pub audit_events: Vec<AuditEvent>,
}

impl DroppedBranch {
    fn into_output(self) -> KernelOutput {
        KernelOutput {
            audit_events: self.audit_events,
            ..KernelOutput::empty()
        }
    }
}

/// One turn to ingest. Build it with [`TurnInput::new`] and the `with_*` methods.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TurnInput {
    pub branch_id: BranchId,
    pub role: TurnRole,
    pub authority: AuthorityTier,
    pub sensitivity: SensitivityTier,
    pub kind: BlobKind,
    pub bytes: Vec<u8>,
    pub entities: SmallVec<[EntityId; 4]>,
    pub timestamp_ns: u64,
}

impl TurnInput {
    /// A turn on `branch_id`. Authority defaults to the role's usual tier and sensitivity to
    /// `Internal`; set them with the `with_*` methods.
    pub fn new(
        branch_id: BranchId,
        role: TurnRole,
        kind: BlobKind,
        bytes: Vec<u8>,
        timestamp_ns: u64,
    ) -> Self {
        let authority = match role {
            TurnRole::User => AuthorityTier::User,
            TurnRole::Assistant => AuthorityTier::Assistant,
            TurnRole::System => AuthorityTier::System,
            TurnRole::Tool => AuthorityTier::ToolOutput,
        };
        Self {
            branch_id,
            role,
            authority,
            sensitivity: SensitivityTier::Internal,
            kind,
            bytes,
            entities: SmallVec::new(),
            timestamp_ns,
        }
    }

    #[must_use]
    pub fn with_authority(mut self, authority: AuthorityTier) -> Self {
        self.authority = authority;
        self
    }

    #[must_use]
    pub fn with_sensitivity(mut self, sensitivity: SensitivityTier) -> Self {
        self.sensitivity = sensitivity;
        self
    }

    #[must_use]
    pub fn with_entities(mut self, entities: SmallVec<[EntityId; 4]>) -> Self {
        self.entities = entities;
        self
    }
}

/// A constraint to pin. Build it with [`ConstraintInput::new`] and the `with_*` methods.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ConstraintInput {
    pub branch_id: BranchId,
    pub authority: AuthorityTier,
    pub sensitivity: SensitivityTier,
    pub text: String,
    pub supersede_id: Option<ConstraintId>,
    pub timestamp_ns: u64,
}

impl ConstraintInput {
    /// A constraint pinned with `authority`, at `Internal` sensitivity, superseding nothing.
    pub fn new(
        branch_id: BranchId,
        authority: AuthorityTier,
        text: impl Into<String>,
        timestamp_ns: u64,
    ) -> Self {
        Self {
            branch_id,
            authority,
            sensitivity: SensitivityTier::Internal,
            text: text.into(),
            supersede_id: None,
            timestamp_ns,
        }
    }

    #[must_use]
    pub fn with_sensitivity(mut self, sensitivity: SensitivityTier) -> Self {
        self.sensitivity = sensitivity;
        self
    }

    #[must_use]
    pub fn superseding(mut self, id: ConstraintId) -> Self {
        self.supersede_id = Some(id);
        self
    }
}

/// What a provider said about a context overflow, for [`SessionKernel::recover_context_overflow`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct OverflowObservation {
    pub estimated_tokens: u64,
    pub reported_requested_tokens: Option<u64>,
    pub reported_limit_tokens: Option<u64>,
    pub reserve_output_tokens: u64,
}

impl OverflowObservation {
    /// An overflow where the provider gave no numbers.
    pub fn new(estimated_tokens: u64, reserve_output_tokens: u64) -> Self {
        Self {
            estimated_tokens,
            reported_requested_tokens: None,
            reported_limit_tokens: None,
            reserve_output_tokens,
        }
    }

    #[must_use]
    pub fn with_reported(mut self, requested: Option<u64>, limit: Option<u64>) -> Self {
        self.reported_requested_tokens = requested;
        self.reported_limit_tokens = limit;
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct KernelOutput {
    pub effects: Vec<Effect>,
    pub audit_events: Vec<AuditEvent>,
    pub recall_result: Option<RecallPage>,
}

impl KernelOutput {
    fn empty() -> Self {
        Self {
            effects: Vec::new(),
            audit_events: Vec::new(),
            recall_result: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum KernelEvent {
    IngestTurn {
        branch_id: BranchId,
        role: TurnRole,
        authority: AuthorityTier,
        sensitivity: SensitivityTier,
        kind: BlobKind,
        #[serde(with = "hex_bytes")]
        bytes: Vec<u8>,
        entities: SmallVec<[EntityId; 4]>,
        timestamp_ns: u64,
    },
    ObserveEntity {
        branch_id: BranchId,
        entity: EntityId,
    },
    PinConstraint {
        branch_id: BranchId,
        authority: AuthorityTier,
        sensitivity: SensitivityTier,
        text: String,
        supersede_id: Option<ConstraintId>,
        timestamp_ns: u64,
    },
    UntrustedConstraintAttempt {
        branch_id: BranchId,
        authority: AuthorityTier,
        target_id: ConstraintId,
    },
    CompleteCompaction {
        job_id: JobId,
        result: Result<CompactionDraft, CompactionFailure>,
    },
    CompleteEcc {
        branch_id: BranchId,
        candidate_piece_id: PieceId,
        syndrome: Result<EccSyndrome, CompactionFailure>,
    },
    Recall {
        branch_id: BranchId,
        target_handle: Option<HandleId>,
        query: Option<String>,
        page: u32,
    },
    ForkBranch {
        source_branch: BranchId,
        new_branch_id: Option<BranchId>,
    },
    MergeBranch {
        source_branch: BranchId,
        target_branch: BranchId,
    },
    DropBranch {
        branch_id: BranchId,
    },
    RedactBlob {
        blob_id: BlobId,
        reason: RedactionReason,
    },
    ObserveProviderUsage {
        estimated_tokens: u64,
        actual_tokens: u64,
    },
    AttachEphemeralTail {
        branch_id: BranchId,
        text: String,
    },
    MaskStaleToolOutputs {
        branch_id: BranchId,
    },
    RecoverContextOverflow {
        branch_id: BranchId,
        estimated_tokens: u64,
        reported_requested_tokens: Option<u64>,
        reported_limit_tokens: Option<u64>,
        reserve_output_tokens: u64,
    },
}

/// One branch of the session: its four LSM trees, constraints, overlay and handle table.
///
/// A host reads it through the accessors; the kernel is the only writer, so the invariants that
/// tie the trees, the handle table and the overlay together cannot be broken from outside.
#[derive(Clone, Debug)]
pub struct BranchState {
    id: BranchId,
    branch_prefix: Option<u16>,
    l3: SumTree,
    l2: SumTree,
    l1: SumTree,
    l0: SumTree,
    constraints: ConstraintRegister,
    overlay: CausalOverlay,
    clock: StateClock,
    handles: HandleTable,
    latest_resource_snapshot: BTreeMap<String, (PieceId, BlobId, HandleId)>,
    active_tail: Vec<EphemeralTailEntry>,
    ingested_order: Vec<BlobId>,
    in_flight_compaction: Option<InFlightCompaction>,
    turn_seq: u64,
}

impl BranchState {
    /// The branch id.
    pub fn id(&self) -> BranchId {
        self.id
    }

    /// The wire prefix of a forked branch; `None` for the main branch.
    pub fn branch_prefix(&self) -> Option<u16> {
        self.branch_prefix
    }

    /// The L3 (oldest, most compressed) tree.
    pub fn l3(&self) -> &SumTree {
        &self.l3
    }

    /// The L2 episode tree.
    pub fn l2(&self) -> &SumTree {
        &self.l2
    }

    /// The L1 block tree.
    pub fn l1(&self) -> &SumTree {
        &self.l1
    }

    /// The L0 (verbatim, newest) tree.
    pub fn l0(&self) -> &SumTree {
        &self.l0
    }

    /// The pinned constraints and their history.
    pub fn constraints(&self) -> &ConstraintRegister {
        &self.constraints
    }

    /// The causal overlay (fact ledger, entity dossiers, edges).
    pub fn overlay(&self) -> &CausalOverlay {
        &self.overlay
    }

    /// The branch's state clock.
    pub fn clock(&self) -> &StateClock {
        &self.clock
    }

    /// Recall handles minted on this branch.
    pub fn handles(&self) -> &HandleTable {
        &self.handles
    }

    /// The newest piece, blob and handle per resource key.
    pub fn latest_resource_snapshot(&self) -> &BTreeMap<String, (PieceId, BlobId, HandleId)> {
        &self.latest_resource_snapshot
    }

    /// Ephemeral tail entries that will render on the next turn.
    pub fn active_tail(&self) -> &[EphemeralTailEntry] {
        &self.active_tail
    }

    /// Blob ids in ingest order.
    pub fn ingested_order(&self) -> &[BlobId] {
        &self.ingested_order
    }

    /// The compaction job currently out with the host, if any.
    pub fn in_flight_compaction(&self) -> Option<&InFlightCompaction> {
        self.in_flight_compaction.as_ref()
    }

    /// The number of turns ingested on this branch.
    pub fn turn_seq(&self) -> u64 {
        self.turn_seq
    }

    fn new(id: BranchId, tenant: TenantKey) -> Self {
        let branch_prefix = if id == BranchId::MAIN {
            None
        } else {
            Some(u16::try_from(id.0).unwrap_or(u16::MAX))
        };
        Self {
            id,
            branch_prefix,
            l3: SumTree::new(tenant.clone()),
            l2: SumTree::new(tenant.clone()),
            l1: SumTree::new(tenant.clone()),
            l0: SumTree::new(tenant),
            constraints: ConstraintRegister::new(),
            overlay: CausalOverlay::new(),
            clock: StateClock::new(),
            handles: HandleTable::new(),
            latest_resource_snapshot: BTreeMap::new(),
            active_tail: Vec::new(),
            ingested_order: Vec::new(),
            in_flight_compaction: None,
            turn_seq: 0,
        }
    }

    /// Every blob this branch can still read: its trees, constraints, handles, overlay and
    /// ingest order.
    fn referenced_blobs(&self) -> BTreeSet<BlobId> {
        let mut out: BTreeSet<BlobId> = self.ingested_order.iter().copied().collect();
        for tree in [&self.l3, &self.l2, &self.l1, &self.l0] {
            for piece in tree.iter() {
                out.extend(piece.all_source_spans().iter().map(|s| s.blob_id));
            }
        }
        for c in self
            .constraints
            .active_constraints()
            .chain(self.constraints.history())
        {
            out.insert(c.span.blob_id);
        }
        for (_, entry) in self.handles.iter() {
            out.extend(entry.sources.iter().map(|s| s.blob_id));
        }
        out.extend(self.latest_resource_snapshot.values().map(|(_, b, _)| *b));
        for spans in self.overlay.derived_from.values() {
            out.extend(spans.iter().map(|s| s.blob_id));
        }
        for edge in &self.overlay.edges {
            if let CausalEdge::DerivedFrom { raw_spans, .. } = edge {
                out.extend(raw_spans.iter().map(|s| s.blob_id));
            }
        }
        if let Some(inf) = &self.in_flight_compaction {
            out.extend(inf.job.tagged_atoms.iter().map(|a| a.atom.span.blob_id));
        }
        out
    }

    pub fn canonical_root_hash(&self, tenant: &TenantKey) -> RootHash {
        let mut enc = CanonicalEncoder::with_version_v1();
        self.id.encode_canonical(&mut enc);
        self.l3.root_hash().encode_canonical(&mut enc);
        self.l2.root_hash().encode_canonical(&mut enc);
        self.l1.root_hash().encode_canonical(&mut enc);
        self.l0.root_hash().encode_canonical(&mut enc);
        let active_cids = self.constraints.active_ids();
        enc.write_slice(&active_cids);
        hash_root(tenant, &enc.finish())
    }
}

/// JSON-safe snapshot of a single branch for persistent restart hydration (`ctx-store`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchSnapshot {
    pub id: BranchId,
    pub branch_prefix: Option<u16>,
    pub l3_pieces: Vec<Piece>,
    pub l2_pieces: Vec<Piece>,
    pub l1_pieces: Vec<Piece>,
    pub l0_pieces: Vec<Piece>,
    pub active_constraints: Vec<ConstraintPiece>,
    pub constraint_history: Vec<ConstraintPiece>,
    pub constraint_next_id: u64,
    pub causal_edges: Vec<CausalEdge>,
    pub clock: Vec<(EntityId, u64)>,
    pub handle_entries: Vec<HandleEntry>,
    pub handle_next_seq: Vec<(Option<u16>, u32)>,
    pub latest_resource_snapshot: Vec<(String, (PieceId, BlobId, HandleId))>,
    pub active_tail: Vec<EphemeralTailEntry>,
    pub ingested_order: Vec<BlobId>,
    pub turn_seq: u64,
    /// A compaction job handed out but not yet completed. Kept so a replayed
    /// `CompleteCompaction` finds its job after a restore.
    #[serde(default)]
    pub in_flight_compaction: Option<InFlightCompaction>,
}

/// JSON-safe deterministic snapshot of `SessionKernel` state across persistent restarts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelSnapshot {
    pub wire_version: u16,
    pub config: SessionConfig,
    pub blobs: Vec<StoredBlob>,
    pub redacted_blobs: BTreeSet<BlobId>,
    pub branches: Vec<BranchSnapshot>,
    pub calibrator: TokenCalibrator,
    pub consecutive_ml_failures: u32,
    pub circuit_breaker_open: bool,
    pub next_job_id: u64,
    pub next_branch_id: u64,
}

/// Pure synchronous Sans-I/O kernel implementing the full CompressLLM vNext state machine.
pub struct SessionKernel {
    config: SessionConfig,
    blobs: BTreeMap<BlobId, StoredBlob>,
    redacted_blobs: BTreeSet<BlobId>,
    branches: BTreeMap<BranchId, BranchState>,
    calibrator: TokenCalibrator,
    token_index: TokenIndex,
    segmenter: DefaultLogicalSegmenter,
    aligner: SpanAligner,
    consecutive_ml_failures: u32,
    circuit_breaker_open: bool,
    /// When `Some`, every state-changing event handled by `step` is queued here for the host.
    event_log: Option<Vec<KernelEvent>>,
    next_job_id: u64,
    next_branch_id: u64,
}

impl SessionKernel {
    /// Creates a kernel after validating `config`.
    pub fn new(config: SessionConfig) -> Result<Self, KernelError> {
        config.validate()?;
        let mut branches = BTreeMap::new();
        branches.insert(
            BranchId::MAIN,
            BranchState::new(BranchId::MAIN, config.tenant.clone()),
        );
        Ok(Self {
            config,
            blobs: BTreeMap::new(),
            redacted_blobs: BTreeSet::new(),
            branches,
            calibrator: TokenCalibrator::new(),
            token_index: TokenIndex::new(),
            segmenter: DefaultLogicalSegmenter,
            aligner: SpanAligner::default(),
            consecutive_ml_failures: 0,
            circuit_breaker_open: false,
            event_log: None,
            next_job_id: 1,
            next_branch_id: 1,
        })
    }

    /// The session configuration (the token budget can shrink after a context overflow).
    pub fn config(&self) -> &SessionConfig {
        &self.config
    }

    /// The tenant key every hash and encryption key derives from.
    pub fn tenant(&self) -> &TenantKey {
        &self.config.tenant
    }

    /// All stored blobs by id.
    pub fn blobs(&self) -> &BTreeMap<BlobId, StoredBlob> {
        &self.blobs
    }

    /// One stored blob, if the kernel has seen it.
    pub fn blob(&self, id: &BlobId) -> Option<&StoredBlob> {
        self.blobs.get(id)
    }

    /// Blobs whose bytes were redacted.
    pub fn redacted_blobs(&self) -> &BTreeSet<BlobId> {
        &self.redacted_blobs
    }

    /// All branches by id.
    pub fn branches(&self) -> &BTreeMap<BranchId, BranchState> {
        &self.branches
    }

    /// Records a causal edge on a branch without going through an event.
    ///
    /// For importing facts that were learned outside the session. The edge is not written to the
    /// event log, so a resume from snapshot plus log does not replay it.
    pub fn record_causal_edge(
        &mut self,
        branch_id: BranchId,
        edge: CausalEdge,
    ) -> Result<(), KernelError> {
        let b = self
            .branches
            .get_mut(&branch_id)
            .ok_or_else(|| KernelError::UnknownBranch(format!("{branch_id:?}")))?;
        b.overlay.record_edge(edge);
        Ok(())
    }

    /// Compaction jobs that were handed to the host and have not completed. After a restore, the
    /// host must run these again (or let a replayed completion settle them).
    pub fn in_flight_jobs(&self) -> Vec<CompactionJob> {
        self.branches
            .values()
            .filter_map(|b| b.in_flight_compaction.as_ref().map(|c| c.job.clone()))
            .collect()
    }

    /// The provider-usage token calibrator.
    pub fn calibrator(&self) -> &TokenCalibrator {
        &self.calibrator
    }

    /// True once repeated ML compaction failures have tripped the circuit breaker.
    pub fn circuit_breaker_open(&self) -> bool {
        self.circuit_breaker_open
    }

    /// Consecutive ML compaction failures since the last success.
    pub fn consecutive_ml_failures(&self) -> u32 {
        self.consecutive_ml_failures
    }

    pub fn branch(&self, id: BranchId) -> Result<&BranchState, KernelError> {
        self.branches
            .get(&id)
            .ok_or_else(|| KernelError::UnknownBranch(format!("{id:?}")))
    }

    pub fn canonical_root_hash(&self, branch_id: BranchId) -> Result<RootHash, KernelError> {
        Ok(self
            .branch(branch_id)?
            .canonical_root_hash(&self.config.tenant))
    }

    fn hot_blob_ids(&self) -> BTreeSet<BlobId> {
        let mut hot = BTreeSet::new();
        for b in self.branches.values() {
            for piece in b.l0.iter() {
                for span in piece.all_source_spans() {
                    hot.insert(span.blob_id);
                }
            }
            for c in b.constraints.active_constraints() {
                hot.insert(c.span.blob_id);
            }
            if let Some(ref inf) = b.in_flight_compaction {
                for atom in &inf.job.tagged_atoms {
                    hot.insert(atom.atom.span.blob_id);
                }
            }
        }
        hot
    }

    /// Evicts cold blob payloads & atom vectors from memory once persisted externally in `BlobStore`,
    /// keeping metadata (`id`, `kind`, `sensitivity`, `authority`, `original_byte_len`) and hot `L0` blobs.
    pub fn evict_cold_blob_payloads(&mut self, _branch_id: BranchId) -> usize {
        let hot = self.hot_blob_ids();
        let mut evicted = 0usize;
        for (blob_id, blob) in &mut self.blobs {
            if hot.contains(blob_id) || blob.payload_evicted {
                continue;
            }
            blob.bytes.clear();
            blob.bytes.shrink_to_fit();
            blob.atoms.clear();
            blob.atoms.shrink_to_fit();
            blob.payload_evicted = true;
            evicted += 1;
        }
        evicted
    }

    /// Returns evicted non-redacted `BlobId`s needed to materialize `handle_id`.
    pub fn evicted_blobs_for_handle(
        &self,
        branch_id: BranchId,
        handle_id: HandleId,
    ) -> Result<Vec<BlobId>, KernelError> {
        let b = self.branch(branch_id)?;
        let entry = b
            .handles
            .get(&handle_id)
            .ok_or_else(|| KernelError::DanglingHandle(format!("{handle_id}")))?;
        let mut seen = BTreeSet::new();
        let mut missing = Vec::new();
        for src in &entry.sources {
            if self.redacted_blobs.contains(&src.blob_id) {
                continue;
            }
            if let Some(blob) = self.blobs.get(&src.blob_id) {
                if blob.payload_evicted && seen.insert(src.blob_id) {
                    missing.push(src.blob_id);
                }
            }
        }
        Ok(missing)
    }

    /// Re-hydrates an evicted cold blob payload fetched lazily from `BlobStore` and re-segments its atoms.
    pub fn hydrate_blob_payload(
        &mut self,
        blob_id: BlobId,
        bytes: Vec<u8>,
        estimator: &dyn TokenEstimator,
    ) -> Result<(), KernelError> {
        let (kind, page_limit) = {
            let blob = self
                .blobs
                .get(&blob_id)
                .ok_or_else(|| KernelError::UnknownBlob(format!("{blob_id}")))?;
            (blob.kind.clone(), self.config.budget.page_token_limit)
        };
        let atoms = self
            .segmenter
            .segment(blob_id, &kind, &bytes, page_limit, estimator);
        let blob = self
            .blobs
            .get_mut(&blob_id)
            .ok_or_else(|| KernelError::UnknownBlob(format!("{blob_id}")))?;
        blob.original_byte_len = bytes.len();
        blob.bytes = bytes;
        blob.atoms = atoms;
        blob.payload_evicted = false;
        Ok(())
    }

    /// Total raw payload bytes currently held in memory across `self.blobs`.
    pub fn in_memory_blob_bytes(&self) -> usize {
        self.blobs.values().map(|b| b.bytes.len()).sum()
    }

    /// Exports a portable JSON-serializable `KernelSnapshot`.
    /// When `strip_cold_payloads` is true, cold blob byte buffers/atoms are omitted from the snapshot
    /// (`payload_evicted = true`) because they live encrypted in `BlobStore`.
    pub fn to_snapshot(&self, strip_cold_payloads: bool) -> KernelSnapshot {
        let hot = self.hot_blob_ids();
        let blobs = self
            .blobs
            .values()
            .map(|b| {
                if strip_cold_payloads && !hot.contains(&b.id) && !b.payload_evicted {
                    StoredBlob {
                        id: b.id,
                        kind: b.kind.clone(),
                        bytes: Vec::new(),
                        sensitivity: b.sensitivity,
                        authority: b.authority,
                        ingested_turn: b.ingested_turn,
                        atoms: Vec::new(),
                        original_byte_len: b.original_byte_len.max(b.bytes.len()),
                        payload_evicted: true,
                        preview: b.preview.clone(),
                    }
                } else {
                    b.clone()
                }
            })
            .collect();

        let branches = self
            .branches
            .values()
            .map(|b| {
                let (active_constraints, constraint_history, constraint_next_id) =
                    b.constraints.to_snapshot();
                let (handle_entries, handle_next_seq) = b.handles.to_snapshot();
                BranchSnapshot {
                    id: b.id,
                    branch_prefix: b.branch_prefix,
                    l3_pieces: b.l3.to_vec(),
                    l2_pieces: b.l2.to_vec(),
                    l1_pieces: b.l1.to_vec(),
                    l0_pieces: b.l0.to_vec(),
                    active_constraints,
                    constraint_history,
                    constraint_next_id,
                    causal_edges: b.overlay.edges.clone(),
                    clock: b.clock.0.iter().map(|(k, &v)| (k.clone(), v)).collect(),
                    handle_entries,
                    handle_next_seq,
                    latest_resource_snapshot: b
                        .latest_resource_snapshot
                        .iter()
                        .map(|(k, v)| (k.clone(), *v))
                        .collect(),
                    active_tail: b.active_tail.clone(),
                    ingested_order: b.ingested_order.clone(),
                    turn_seq: b.turn_seq,
                    in_flight_compaction: b.in_flight_compaction.clone(),
                }
            })
            .collect();

        KernelSnapshot {
            wire_version: WIRE_VERSION_V1,
            config: self.config.clone(),
            blobs,
            redacted_blobs: self.redacted_blobs.clone(),
            branches,
            calibrator: self.calibrator.clone(),
            consecutive_ml_failures: self.consecutive_ml_failures,
            circuit_breaker_open: self.circuit_breaker_open,
            next_job_id: self.next_job_id,
            next_branch_id: self.next_branch_id,
        }
    }

    /// Restores a `SessionKernel` deterministically from a validated `KernelSnapshot`.
    pub fn from_snapshot(snap: KernelSnapshot) -> Result<Self, KernelError> {
        if snap.wire_version != WIRE_VERSION_V1 {
            return Err(KernelError::WireDecodeError(format!(
                "unsupported snapshot wire_version {}",
                snap.wire_version
            )));
        }
        snap.config.validate()?;
        let tenant = snap.config.tenant.clone();
        let blobs: BTreeMap<BlobId, StoredBlob> =
            snap.blobs.into_iter().map(|b| (b.id, b)).collect();
        let mut branches = BTreeMap::new();
        for bs in snap.branches {
            let state = BranchState {
                id: bs.id,
                branch_prefix: bs.branch_prefix,
                l3: SumTree::from_pieces(tenant.clone(), bs.l3_pieces),
                l2: SumTree::from_pieces(tenant.clone(), bs.l2_pieces),
                l1: SumTree::from_pieces(tenant.clone(), bs.l1_pieces),
                l0: SumTree::from_pieces(tenant.clone(), bs.l0_pieces),
                constraints: ConstraintRegister::from_snapshot(
                    bs.active_constraints,
                    bs.constraint_history,
                    bs.constraint_next_id,
                ),
                overlay: CausalOverlay::from_edges(bs.causal_edges),
                clock: StateClock(bs.clock.into_iter().collect()),
                handles: HandleTable::from_snapshot(bs.handle_entries, bs.handle_next_seq),
                latest_resource_snapshot: bs.latest_resource_snapshot.into_iter().collect(),
                active_tail: bs.active_tail,
                ingested_order: bs.ingested_order,
                in_flight_compaction: bs.in_flight_compaction,
                turn_seq: bs.turn_seq,
            };
            branches.insert(state.id, state);
        }
        branches
            .entry(BranchId::MAIN)
            .or_insert_with(|| BranchState::new(BranchId::MAIN, tenant));
        Ok(Self {
            config: snap.config,
            blobs,
            redacted_blobs: snap.redacted_blobs,
            branches,
            calibrator: snap.calibrator,
            token_index: TokenIndex::new(),
            segmenter: DefaultLogicalSegmenter,
            aligner: SpanAligner::default(),
            consecutive_ml_failures: snap.consecutive_ml_failures,
            circuit_breaker_open: snap.circuit_breaker_open,
            event_log: None,
            next_job_id: snap.next_job_id,
            next_branch_id: snap.next_branch_id,
        })
    }

    pub fn assemble(
        &self,
        branch_id: BranchId,
        estimator: &dyn TokenEstimator,
    ) -> Result<AssembledPrompt, KernelError> {
        let b = self.branch(branch_id)?;
        LsmPromptAssembler::assemble(
            &self.config.tenant,
            &self.config.session_tag,
            &b.constraints,
            &b.l3,
            &b.l2,
            &b.l1,
            &b.l0,
            &b.active_tail,
            &b.overlay,
            &self.redacted_blobs,
            self.config.tool_schema_hash,
            &self.config.budget,
            estimator,
            &self.calibrator,
        )
    }

    /// Reconstructs the exact raw ingested byte stream in order while proving Merkle reachability (`I1`).
    pub fn reconstruct_raw(&self, branch_id: BranchId) -> Result<Vec<u8>, KernelError> {
        let b = self.branch(branch_id)?;
        let mut reachable_blobs = BTreeSet::new();
        for c in b.constraints.active_constraints() {
            reachable_blobs.insert(c.span.blob_id);
        }
        for c in b.constraints.history() {
            reachable_blobs.insert(c.span.blob_id);
        }
        for tree in [&b.l3, &b.l2, &b.l1, &b.l0] {
            for piece in tree.iter() {
                for span in piece.all_source_spans() {
                    reachable_blobs.insert(span.blob_id);
                }
            }
        }

        let mut out = Vec::new();
        for blob_id in &b.ingested_order {
            if self.redacted_blobs.contains(blob_id) {
                continue;
            }
            if !reachable_blobs.contains(blob_id) {
                return Err(KernelError::InvariantViolation(format!(
                    "blob {blob_id} is unreachable from committed Merkle trees"
                )));
            }
            let blob = self
                .blobs
                .get(blob_id)
                .ok_or_else(|| KernelError::UnknownBlob(format!("{blob_id}")))?;
            if blob.payload_evicted {
                return Err(KernelError::UnknownBlob(format!(
                    "blob {blob_id} payload evicted from RAM; hydrate via BlobStore"
                )));
            }
            out.extend_from_slice(&blob.bytes);
        }
        Ok(out)
    }

    /// Returns evicted non-redacted `BlobId`s across all ingested turns in `branch_id`.
    pub fn evicted_blobs_for_branch(
        &self,
        branch_id: BranchId,
    ) -> Result<Vec<BlobId>, KernelError> {
        let b = self.branch(branch_id)?;
        let mut seen = BTreeSet::new();
        let mut missing = Vec::new();
        for blob_id in &b.ingested_order {
            if self.redacted_blobs.contains(blob_id) {
                continue;
            }
            if let Some(blob) = self.blobs.get(blob_id) {
                if blob.payload_evicted && seen.insert(*blob_id) {
                    missing.push(*blob_id);
                }
            }
        }
        Ok(missing)
    }

    /// Starts queueing every state-changing event for [`SessionKernel::drain_event_log`].
    ///
    /// A host persists the drained events as an append-only log; replaying them through `step`, in
    /// order, on top of the snapshot they follow rebuilds the same state. Events that failed are
    /// queued too, because a failed step can still have changed state before it errored.
    pub fn enable_event_log(&mut self) {
        self.event_log.get_or_insert_with(Vec::new);
    }

    /// Takes the queued events, oldest first. Empty if the log is not enabled.
    pub fn drain_event_log(&mut self) -> Vec<KernelEvent> {
        self.event_log
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// Replays logged events onto this kernel. Per-event errors are ignored: the original run saw
    /// the same errors and the same partial effects.
    pub fn replay_events(
        &mut self,
        events: impl IntoIterator<Item = KernelEvent>,
        estimator: &dyn TokenEstimator,
    ) {
        for ev in events {
            let _ = self.step(ev, estimator);
        }
    }

    fn log_event(&mut self, make: impl FnOnce() -> KernelEvent) {
        if let Some(log) = self.event_log.as_mut() {
            log.push(make());
        }
    }

    /// Applies one event. This is the replay and event-sourcing path: it dispatches to the typed
    /// method for the event, so both paths run the same code and write the same event log.
    pub fn step(
        &mut self,
        event: KernelEvent,
        estimator: &dyn TokenEstimator,
    ) -> Result<KernelOutput, KernelError> {
        match event {
            KernelEvent::IngestTurn {
                branch_id,
                role,
                authority,
                sensitivity,
                kind,
                bytes,
                entities,
                timestamp_ns,
            } => self
                .ingest_turn(
                    TurnInput {
                        branch_id,
                        role,
                        authority,
                        sensitivity,
                        kind,
                        bytes,
                        entities,
                        timestamp_ns,
                    },
                    estimator,
                )
                .map(EventReport::into_output),
            KernelEvent::ObserveEntity { branch_id, entity } => self
                .observe_entity(branch_id, entity)
                .map(|()| KernelOutput::empty()),
            KernelEvent::PinConstraint {
                branch_id,
                authority,
                sensitivity,
                text,
                supersede_id,
                timestamp_ns,
            } => self
                .pin_constraint(
                    ConstraintInput {
                        branch_id,
                        authority,
                        sensitivity,
                        text,
                        supersede_id,
                        timestamp_ns,
                    },
                    estimator,
                )
                .map(EventReport::into_output),
            KernelEvent::UntrustedConstraintAttempt {
                branch_id,
                authority,
                target_id,
            } => self
                .untrusted_constraint_attempt(branch_id, authority, target_id)
                .map(|()| KernelOutput::empty()),
            KernelEvent::CompleteCompaction { job_id, result } => self
                .complete_compaction(job_id, result, estimator)
                .map(EventReport::into_output),
            KernelEvent::CompleteEcc {
                branch_id,
                candidate_piece_id,
                syndrome,
            } => self
                .complete_ecc(branch_id, candidate_piece_id, syndrome, estimator)
                .map(EventReport::into_output),
            KernelEvent::Recall {
                branch_id,
                target_handle,
                query,
                page,
            } => self
                .recall(branch_id, target_handle, query, page, estimator)
                .map(|page| KernelOutput {
                    recall_result: Some(page),
                    ..KernelOutput::empty()
                }),
            KernelEvent::ForkBranch {
                source_branch,
                new_branch_id,
            } => self
                .fork_branch(source_branch, new_branch_id)
                .map(|_| KernelOutput::empty()),
            KernelEvent::MergeBranch {
                source_branch,
                target_branch,
            } => self
                .merge_branch(source_branch, target_branch)
                .map(EventReport::into_output),
            KernelEvent::DropBranch { branch_id } => {
                self.drop_branch(branch_id).map(DroppedBranch::into_output)
            }
            KernelEvent::RedactBlob { blob_id, reason } => self
                .redact_blob(blob_id, reason)
                .map(EventReport::into_output),
            KernelEvent::ObserveProviderUsage {
                estimated_tokens,
                actual_tokens,
            } => {
                self.observe_provider_usage(estimated_tokens, actual_tokens);
                Ok(KernelOutput::empty())
            }
            KernelEvent::AttachEphemeralTail { branch_id, text } => self
                .attach_ephemeral_tail(branch_id, text)
                .map(|()| KernelOutput::empty()),
            KernelEvent::MaskStaleToolOutputs { branch_id } => self
                .mask_stale_tool_outputs(branch_id, estimator)
                .map(|_| KernelOutput::empty()),
            KernelEvent::RecoverContextOverflow {
                branch_id,
                estimated_tokens,
                reported_requested_tokens,
                reported_limit_tokens,
                reserve_output_tokens,
            } => self
                .recover_context_overflow(
                    branch_id,
                    OverflowObservation {
                        estimated_tokens,
                        reported_requested_tokens,
                        reported_limit_tokens,
                        reserve_output_tokens,
                    },
                    estimator,
                )
                .map(EventReport::into_output),
        }
    }

    /// Ingests one turn: segments it, stores the blob, and may schedule a compaction.
    pub fn ingest_turn(
        &mut self,
        turn: TurnInput,
        estimator: &dyn TokenEstimator,
    ) -> Result<EventReport, KernelError> {
        self.log_event(|| KernelEvent::IngestTurn {
            branch_id: turn.branch_id,
            role: turn.role,
            authority: turn.authority,
            sensitivity: turn.sensitivity,
            kind: turn.kind.clone(),
            bytes: turn.bytes.clone(),
            entities: turn.entities.clone(),
            timestamp_ns: turn.timestamp_ns,
        });
        let TurnInput {
            branch_id,
            role,
            authority,
            sensitivity,
            kind,
            bytes,
            entities,
            timestamp_ns,
        } = turn;
        self.handle_ingest(
            branch_id,
            role,
            authority,
            sensitivity,
            kind,
            bytes,
            entities,
            timestamp_ns,
            estimator,
        )
        .map(EventReport::from)
    }

    /// Bumps the state clock for an entity seen on a branch.
    pub fn observe_entity(
        &mut self,
        branch_id: BranchId,
        entity: EntityId,
    ) -> Result<(), KernelError> {
        self.log_event(|| KernelEvent::ObserveEntity {
            branch_id,
            entity: entity.clone(),
        });
        let b = self
            .branches
            .get_mut(&branch_id)
            .ok_or_else(|| KernelError::UnknownBranch(format!("{branch_id:?}")))?;
        b.clock.bump(entity);
        Ok(())
    }

    /// Pins a constraint into the always-kept region. Only high-integrity authorities may pin.
    pub fn pin_constraint(
        &mut self,
        constraint: ConstraintInput,
        estimator: &dyn TokenEstimator,
    ) -> Result<EventReport, KernelError> {
        self.log_event(|| KernelEvent::PinConstraint {
            branch_id: constraint.branch_id,
            authority: constraint.authority,
            sensitivity: constraint.sensitivity,
            text: constraint.text.clone(),
            supersede_id: constraint.supersede_id,
            timestamp_ns: constraint.timestamp_ns,
        });
        let ConstraintInput {
            branch_id,
            authority,
            sensitivity,
            text,
            supersede_id,
            timestamp_ns,
        } = constraint;
        self.handle_pin_constraint(
            branch_id,
            authority,
            sensitivity,
            text,
            supersede_id,
            timestamp_ns,
            estimator,
        )
        .map(EventReport::from)
    }

    /// Records an attempt by a low-authority source to remove a constraint. Refused with an error
    /// unless `authority` is allowed to remove it.
    pub fn untrusted_constraint_attempt(
        &mut self,
        branch_id: BranchId,
        authority: AuthorityTier,
        target_id: ConstraintId,
    ) -> Result<(), KernelError> {
        self.log_event(|| KernelEvent::UntrustedConstraintAttempt {
            branch_id,
            authority,
            target_id,
        });
        let b = self
            .branches
            .get_mut(&branch_id)
            .ok_or_else(|| KernelError::UnknownBranch(format!("{branch_id:?}")))?;
        b.constraints.remove_by_authority(target_id, authority)?;
        Ok(())
    }

    /// Settles a compaction job the host ran, with the draft or the failure.
    pub fn complete_compaction(
        &mut self,
        job_id: JobId,
        result: Result<CompactionDraft, CompactionFailure>,
        estimator: &dyn TokenEstimator,
    ) -> Result<EventReport, KernelError> {
        self.log_event(|| KernelEvent::CompleteCompaction {
            job_id,
            result: result.clone(),
        });
        self.handle_complete_compaction(job_id, result, estimator)
            .map(EventReport::from)
    }

    /// Settles an ECC check the host ran on a candidate piece.
    pub fn complete_ecc(
        &mut self,
        branch_id: BranchId,
        candidate_piece_id: PieceId,
        syndrome: Result<EccSyndrome, CompactionFailure>,
        estimator: &dyn TokenEstimator,
    ) -> Result<EventReport, KernelError> {
        self.log_event(|| KernelEvent::CompleteEcc {
            branch_id,
            candidate_piece_id,
            syndrome: syndrome.clone(),
        });
        self.handle_complete_ecc(branch_id, candidate_piece_id, syndrome, estimator)
            .map(EventReport::from)
    }

    /// Reads one page of recalled content. Read-only, so it is not written to the event log.
    pub fn recall(
        &self,
        branch_id: BranchId,
        target_handle: Option<HandleId>,
        query: Option<String>,
        page: u32,
        estimator: &dyn TokenEstimator,
    ) -> Result<RecallPage, KernelError> {
        self.handle_recall(branch_id, target_handle, query, page, estimator)?
            .recall_result
            .ok_or_else(|| KernelError::InvariantViolation("recall produced no page".into()))
    }

    /// Forks a branch and returns the new branch's id. With `None` the kernel allocates the id.
    pub fn fork_branch(
        &mut self,
        source_branch: BranchId,
        new_branch_id: Option<BranchId>,
    ) -> Result<BranchId, KernelError> {
        self.log_event(|| KernelEvent::ForkBranch {
            source_branch,
            new_branch_id,
        });
        self.handle_fork_branch(source_branch, new_branch_id)
    }

    /// Merges one branch into another.
    pub fn merge_branch(
        &mut self,
        source_branch: BranchId,
        target_branch: BranchId,
    ) -> Result<EventReport, KernelError> {
        self.log_event(|| KernelEvent::MergeBranch {
            source_branch,
            target_branch,
        });
        self.handle_merge_branch(source_branch, target_branch)
            .map(EventReport::from)
    }

    /// Deletes a branch and lets go of the blobs only it referenced.
    ///
    /// Refused with [`KernelError::BranchNotDroppable`] for the main branch and for a branch with
    /// a compaction in flight (let the job finish, or complete it, first). Branches forked from
    /// this one stay valid: a fork copies the persistent trees, so it shares structure but does
    /// not point back at its parent. Blobs that any surviving branch still references stay;
    /// redaction marks are kept. The event is logged, so replay reproduces the drop.
    pub fn drop_branch(&mut self, branch_id: BranchId) -> Result<DroppedBranch, KernelError> {
        self.log_event(|| KernelEvent::DropBranch { branch_id });
        self.handle_drop_branch(branch_id)
    }

    /// Crypto-shreds a blob's bytes from kernel memory and marks it redacted.
    pub fn redact_blob(
        &mut self,
        blob_id: BlobId,
        reason: RedactionReason,
    ) -> Result<EventReport, KernelError> {
        self.log_event(|| KernelEvent::RedactBlob {
            blob_id,
            reason: reason.clone(),
        });
        self.handle_redact(blob_id, reason).map(EventReport::from)
    }

    /// Feeds one provider usage reading (our estimate and the provider's count) to the calibrator.
    pub fn observe_provider_usage(&mut self, estimated_tokens: u64, actual_tokens: u64) {
        self.log_event(|| KernelEvent::ObserveProviderUsage {
            estimated_tokens,
            actual_tokens,
        });
        self.calibrator
            .observe_provider_usage(estimated_tokens, actual_tokens);
    }

    /// Adds a note that renders on the next turn and then expires.
    pub fn attach_ephemeral_tail(
        &mut self,
        branch_id: BranchId,
        text: String,
    ) -> Result<(), KernelError> {
        self.log_event(|| KernelEvent::AttachEphemeralTail {
            branch_id,
            text: text.clone(),
        });
        let remaining_ttl = self.config.tail_ttl_turns.max(1);
        let b = self
            .branches
            .get_mut(&branch_id)
            .ok_or_else(|| KernelError::UnknownBranch(format!("{branch_id:?}")))?;
        b.active_tail.push(EphemeralTailEntry {
            text,
            remaining_ttl,
        });
        Ok(())
    }

    /// Masks stale tool outputs in L0 with recall stubs. Returns how many blobs were masked.
    pub fn mask_stale_tool_outputs(
        &mut self,
        branch_id: BranchId,
        estimator: &dyn TokenEstimator,
    ) -> Result<usize, KernelError> {
        self.log_event(|| KernelEvent::MaskStaleToolOutputs { branch_id });
        self.mask_stale_l0_tool_outputs(branch_id, estimator)
    }

    /// Recovers from a provider's context-overflow refusal: tightens the budget and the
    /// calibrator, and rolls L0.
    pub fn recover_context_overflow(
        &mut self,
        branch_id: BranchId,
        overflow: OverflowObservation,
        estimator: &dyn TokenEstimator,
    ) -> Result<EventReport, KernelError> {
        self.log_event(|| KernelEvent::RecoverContextOverflow {
            branch_id,
            estimated_tokens: overflow.estimated_tokens,
            reported_requested_tokens: overflow.reported_requested_tokens,
            reported_limit_tokens: overflow.reported_limit_tokens,
            reserve_output_tokens: overflow.reserve_output_tokens,
        });
        self.handle_recover_context_overflow(
            branch_id,
            overflow.estimated_tokens,
            overflow.reported_requested_tokens,
            overflow.reported_limit_tokens,
            overflow.reserve_output_tokens,
            estimator,
        )
        .map(EventReport::from)
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_ingest(
        &mut self,
        branch_id: BranchId,
        role: TurnRole,
        authority: AuthorityTier,
        sensitivity: SensitivityTier,
        mut kind: BlobKind,
        bytes: Vec<u8>,
        mut entities: SmallVec<[EntityId; 4]>,
        timestamp_ns: u64,
        estimator: &dyn TokenEstimator,
    ) -> Result<KernelOutput, KernelError> {
        if !self.branches.contains_key(&branch_id) {
            return Err(KernelError::UnknownBranch(format!("{branch_id:?}")));
        }

        // Guardrail: auto-tag non-UTF-8 payloads as Binary.
        if !matches!(kind, BlobKind::Binary { .. } | BlobKind::Redacted { .. })
            && std::str::from_utf8(&bytes).is_err()
        {
            kind = BlobKind::Binary {
                mime: "application/octet-stream".into(),
                byte_len: bytes.len() as u64,
                preview_hex: hex::encode(&bytes[..bytes.len().min(16)]),
            };
        }

        let caller_supplied_entities = !entities.is_empty();
        if !caller_supplied_entities {
            if let Ok(text_utf8) = std::str::from_utf8(&bytes) {
                entities = extract_deterministic_entities(text_utf8, &kind);
            }
        } else if let BlobKind::CodeSnapshot { ref uri, .. } = kind {
            let ent = EntityId::Resource(uri.clone());
            if !entities.contains(&ent) {
                entities.push(ent);
            }
        }

        let kind_bytes = kind.to_canonical_bytes();
        let blob_id = hash_blob(&self.config.tenant, &kind_bytes, &bytes);
        let page_limit = self.config.budget.page_token_limit;

        let turn_seq = {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            b.turn_seq = b.turn_seq.saturating_add(1);
            // Strip expired ephemeral tail items from prior turn (I4/I6).
            b.active_tail.retain_mut(|entry| {
                if entry.remaining_ttl <= 1 {
                    false
                } else {
                    entry.remaining_ttl -= 1;
                    true
                }
            });
            b.turn_seq
        };

        // A repeated blob reuses its segmentation unless its payload was evicted from memory.
        let atoms = match self.blobs.get(&blob_id) {
            Some(b) if !b.payload_evicted => b.atoms.clone(),
            _ => self
                .segmenter
                .segment(blob_id, &kind, &bytes, page_limit, estimator),
        };
        let byte_len = bytes.len();
        let preview_str = utf8_preview(&bytes, 160);

        let line_count = atoms
            .last()
            .map(|a| a.span.line_range.end)
            .unwrap_or(2)
            .max(1);
        let full_span = SourceSpan::new(blob_id, 0..(byte_len as u64), 1..line_count, None)?;

        let mut output = KernelOutput::empty();
        output.audit_events.push(AuditEvent::TurnIngested {
            branch_id,
            turn_seq,
            blob_id,
        });

        // Record ingested order for lossless I1 reconstruction.
        {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            b.ingested_order.push(blob_id);
        }

        // System-authority system instructions go directly to High-Integrity Track (L-Pin).
        if role == TurnRole::System && authority == AuthorityTier::System {
            let text = String::from_utf8_lossy(&bytes).into_owned();
            let b = self.branches.get_mut(&branch_id).expect("checked");
            let cid = b.constraints.alloc_id();
            let c = ConstraintPiece::new(
                &self.config.tenant,
                cid,
                text,
                authority,
                TrustMask::from_tier(authority),
                sensitivity,
                full_span,
                turn_seq,
                timestamp_ns,
            )?;
            b.constraints.register(c)?;
            self.record_blob(
                blob_id,
                kind,
                bytes,
                atoms,
                preview_str,
                sensitivity,
                authority,
                turn_seq,
            );
            return Ok(output);
        }

        // Isolated constraint extraction effect for verbatim User turns only (`I3`).
        if role == TurnRole::User && authority == AuthorityTier::User {
            if let Ok(text_utf8) = std::str::from_utf8(&bytes) {
                let b = self.branches.get(&branch_id).expect("checked");
                let isolated_input = b
                    .constraints
                    .isolated_superseding_input(text_utf8, authority)?;
                output.effects.push(Effect::RunConstraintClassifier {
                    branch_id,
                    turn_seq,
                    isolated_input,
                });
            }
        }

        // Mint immutable branch-monotonic handle for recallability.
        let raw_tokens = u32::try_from(
            atoms
                .iter()
                .map(|a| estimator.estimate(&a.text).estimated)
                .sum::<u64>()
                .max(1),
        )
        .unwrap_or(u32::MAX);

        let branch_prefix = self.branches[&branch_id].branch_prefix;
        let handle = {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            b.handles.mint(
                branch_prefix,
                smallvec::smallvec![full_span.clone()],
                kind.clone(),
                raw_tokens,
                sensitivity,
                turn_seq,
            )?
        };

        // Determine bounded prompt_text (binary guardrail, forward-only dedup, pre-L0 externalizer).
        let mut prev_superseded: Option<(PieceId, EntityId)> = None;
        let prompt_text = if matches!(kind, BlobKind::Binary { .. })
            || bytes.len() > self.config.max_blob_bytes
        {
            let rendered = handle.format_rendered(raw_tokens, page_limit, kind.short_glyph());
            format!(
                "[Large/binary payload externalized ({} bytes) {rendered}]",
                bytes.len()
            )
        } else {
            let text_utf8 = std::str::from_utf8(&bytes).unwrap_or("[binary]");
            if let BlobKind::CodeSnapshot { ref uri, .. } = kind {
                let b = self.branches.get(&branch_id).expect("checked");
                if let Some((prev_pid, prev_bid, prev_handle)) = b.latest_resource_snapshot.get(uri)
                {
                    prev_superseded = Some((*prev_pid, EntityId::Resource(uri.clone())));
                    let prev_bytes = self
                        .blobs
                        .get(prev_bid)
                        .map(|sb| String::from_utf8_lossy(&sb.bytes).into_owned())
                        .unwrap_or_default();
                    let diff_summary = compact_forward_line_diff(&prev_bytes, text_utf8);
                    let rendered =
                        handle.format_rendered(raw_tokens, page_limit, kind.short_glyph());
                    format!(
                        "[Updated snapshot {uri} (forward diff vs {prev_handle}) {rendered}]\n{diff_summary}"
                    )
                } else if estimator.estimate(text_utf8).estimated
                    > u64::from(self.config.externalize_above_tokens)
                {
                    externalize_stub(text_utf8, &atoms, handle, raw_tokens, page_limit, &kind)
                } else {
                    text_utf8.to_owned()
                }
            } else if estimator.estimate(text_utf8).estimated
                > u64::from(self.config.externalize_above_tokens)
            {
                externalize_stub(text_utf8, &atoms, handle, raw_tokens, page_limit, &kind)
            } else {
                text_utf8.to_owned()
            }
        };

        let piece = VerbatimPiece::new(
            &self.config.tenant,
            turn_seq,
            timestamp_ns,
            role,
            authority,
            sensitivity,
            full_span,
            kind.clone(),
            Some(handle),
            entities.clone(),
            prompt_text,
        );
        let new_pid = piece.id;
        self.record_blob(
            blob_id,
            kind.clone(),
            bytes,
            atoms,
            preview_str,
            sensitivity,
            authority,
            turn_seq,
        );

        {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            b.l0 = b.l0.push_back(Piece::Verbatim(piece));

            // Record entity touches and bump StateClock cleanly without touching historical L0/L1/L2 prefixes.
            let mut matched_historical = false;
            for ent in &entities {
                b.clock.bump(ent.clone());
                if !b.overlay.entity_timeline(ent).is_empty() {
                    matched_historical = true;
                }
                b.overlay.record_edge(CausalEdge::TouchesEntity {
                    piece: new_pid,
                    entity: ent.clone(),
                    turn_seq,
                });
            }

            if let Some((old_pid, ent)) = prev_superseded {
                b.overlay.record_edge(CausalEdge::Supersedes {
                    old: old_pid,
                    new: new_pid,
                    entity: Some(ent),
                    reason: "forward-only snapshot update".into(),
                });
            }

            if let BlobKind::CodeSnapshot { uri, .. } = &kind {
                b.latest_resource_snapshot
                    .insert(uri.clone(), (new_pid, blob_id, handle));
            }

            if caller_supplied_entities && matched_historical {
                if let Some(first_ent) = entities.first() {
                    let timeline = b.overlay.entity_timeline(first_ent);
                    if timeline.len() > 1 {
                        b.active_tail.push(EphemeralTailEntry {
                            text: format!(
                                "[hint: {} has {} earlier entries; inspect via recall if needed]",
                                first_ent.label(),
                                timeline.len() - 1
                            ),
                            remaining_ttl: 1,
                        });
                    }
                }
            }
        }

        // Check two-watermark L0 -> L1 roll ladder!
        self.evaluate_roll_watermarks(branch_id, estimator, &mut output)?;
        Ok(output)
    }

    /// Stores a blob, or merges a repeat into the existing entry.
    ///
    /// A repeat keeps the highest sensitivity and the lowest authority seen for the content, so
    /// later reads of the blob never see a weaker DLP tier than any ingest of it carried. If the
    /// payload had been evicted from memory, the fresh bytes and atoms restore it.
    #[allow(clippy::too_many_arguments)]
    fn record_blob(
        &mut self,
        blob_id: BlobId,
        kind: BlobKind,
        bytes: Vec<u8>,
        atoms: Vec<LogicalAtom>,
        preview: String,
        sensitivity: SensitivityTier,
        authority: AuthorityTier,
        turn_seq: u64,
    ) {
        match self.blobs.entry(blob_id) {
            std::collections::btree_map::Entry::Vacant(v) => {
                v.insert(StoredBlob {
                    id: blob_id,
                    kind,
                    original_byte_len: bytes.len(),
                    bytes,
                    sensitivity,
                    authority,
                    ingested_turn: turn_seq,
                    atoms,
                    payload_evicted: false,
                    preview,
                });
            }
            std::collections::btree_map::Entry::Occupied(mut o) => {
                let b = o.get_mut();
                b.sensitivity = b.sensitivity.max(sensitivity);
                b.authority = b.authority.min(authority);
                if b.payload_evicted {
                    b.original_byte_len = bytes.len();
                    b.bytes = bytes;
                    b.atoms = atoms;
                    b.payload_evicted = false;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_pin_constraint(
        &mut self,
        branch_id: BranchId,
        authority: AuthorityTier,
        sensitivity: SensitivityTier,
        text: String,
        supersede_id: Option<ConstraintId>,
        timestamp_ns: u64,
        estimator: &dyn TokenEstimator,
    ) -> Result<KernelOutput, KernelError> {
        if !authority.is_high_integrity() {
            return Err(KernelError::AuthorityViolation(format!(
                "{authority:?} cannot pin rules into L-Pin"
            )));
        }

        let bytes = text.as_bytes().to_vec();
        let kind = BlobKind::TurnText;
        let blob_id = hash_blob(&self.config.tenant, &kind.to_canonical_bytes(), &bytes);
        let turn_seq = {
            let b = self
                .branches
                .get_mut(&branch_id)
                .ok_or_else(|| KernelError::UnknownBranch(format!("{branch_id:?}")))?;
            b.turn_seq = b.turn_seq.saturating_add(1);
            b.ingested_order.push(blob_id);
            b.turn_seq
        };

        let atoms = self.segmenter.segment(
            blob_id,
            &kind,
            &bytes,
            self.config.budget.page_token_limit,
            estimator,
        );
        let preview_str: String = String::from_utf8_lossy(&bytes).chars().take(160).collect();
        self.blobs.entry(blob_id).or_insert_with(|| StoredBlob {
            id: blob_id,
            kind,
            bytes: bytes.clone(),
            sensitivity,
            authority,
            ingested_turn: turn_seq,
            atoms,
            original_byte_len: bytes.len(),
            payload_evicted: false,
            preview: preview_str,
        });

        let span = SourceSpan::new(blob_id, 0..(bytes.len() as u64), 1..2, None)?;
        let b = self.branches.get_mut(&branch_id).expect("checked");
        let cid = b.constraints.alloc_id();
        let piece = ConstraintPiece::new(
            &self.config.tenant,
            cid,
            text,
            authority,
            TrustMask::from_tier(authority),
            sensitivity,
            span,
            turn_seq,
            timestamp_ns,
        )?;
        match supersede_id {
            Some(old_id) => {
                b.constraints.supersede(old_id, piece, authority)?;
            }
            None => {
                b.constraints.register(piece)?;
            }
        }
        Ok(KernelOutput::empty())
    }

    fn evaluate_roll_watermarks(
        &mut self,
        branch_id: BranchId,
        estimator: &dyn TokenEstimator,
        output: &mut KernelOutput,
    ) -> Result<(), KernelError> {
        let eff_limit = self.config.budget.effective_limit(&self.calibrator);
        let l0_budget = scale_bps(eff_limit, 5_500).max(eff_limit.min(128)).max(16);
        let soft_cap = scale_bps(l0_budget, self.config.l0_soft_watermark_bps).max(16);
        let hard_cap = scale_bps(l0_budget, self.config.l0_hard_cap_bps).max(soft_cap);

        let (l0_tokens, l0_len, has_in_flight) = {
            let b = self.branches.get(&branch_id).expect("checked");
            let est = b.l0.total_tokens(estimator, &mut self.token_index);
            (
                self.calibrator.calibrate(est.estimated),
                b.l0.len(),
                b.in_flight_compaction.is_some(),
            )
        };

        if l0_len == 0 {
            return Ok(());
        }

        let drain_count = scale_bps(l0_len as u64, self.config.drain_fraction_bps)
            .clamp(1, if l0_len > 1 { (l0_len - 1) as u64 } else { 1 })
            as usize;

        if l0_tokens >= hard_cap {
            // Emergency synchronous Tier 0 roll guarantees Liveness (`I8`) & Token Bounds (`I5`).
            // Only reuse an existing in-flight compaction if it has not already claimed an emergency
            // stub and matches `drain_count`; otherwise build a fresh upgrade job for `stub_id` so
            // no emergency Tier-0 stub is left orphaned without an LLM upgrade.
            let in_flight_matches_drain = self
                .branches
                .get(&branch_id)
                .expect("checked")
                .in_flight_compaction
                .as_ref()
                .is_some_and(|c| {
                    c.emergency_stub_piece_id.is_none()
                        && c.job.covered_piece_ids.len() == drain_count
                });
            let new_job = if !in_flight_matches_drain {
                Some(self.build_compaction_job(branch_id, drain_count, estimator)?)
            } else {
                None
            };
            let stub_id = match &new_job {
                Some(job) => self.execute_tier0_l0_roll_from_job(
                    branch_id,
                    job,
                    drain_count,
                    true,
                    estimator,
                )?,
                None => self.execute_tier0_l0_roll(branch_id, drain_count, true, estimator)?,
            };
            output.audit_events.push(AuditEvent::Tier0EmergencyRoll {
                branch_id,
                piece_id: stub_id,
            });
            if let Some(job) = new_job {
                if !self.circuit_breaker_open
                    && job
                        .max_sensitivity
                        .can_egress_to(self.config.compactor_stage_max_sensitivity)
                {
                    let b = self.branches.get_mut(&branch_id).expect("checked");
                    b.in_flight_compaction = Some(InFlightCompaction {
                        job: job.clone(),
                        coalesced_pending: false,
                        emergency_stub_piece_id: Some(stub_id),
                    });
                    output.effects.push(Effect::RunCompactionJob(Box::new(job)));
                } else {
                    let b = self.branches.get_mut(&branch_id).expect("checked");
                    b.in_flight_compaction = None;
                }
            } else {
                let b = self.branches.get_mut(&branch_id).expect("checked");
                if let Some(in_flight) = &mut b.in_flight_compaction {
                    in_flight.emergency_stub_piece_id = Some(stub_id);
                }
            }
            self.cascade_l1_l2_l3(branch_id, estimator)?;
            return Ok(());
        }

        if l0_tokens >= soft_cap {
            if has_in_flight {
                let b = self.branches.get_mut(&branch_id).expect("checked");
                if let Some(in_flight) = &mut b.in_flight_compaction {
                    in_flight.coalesced_pending = true;
                }
                return Ok(());
            }

            let job = self.build_compaction_job(branch_id, drain_count, estimator)?;
            if self.circuit_breaker_open {
                let _ = self.execute_tier0_l0_roll(branch_id, drain_count, false, estimator)?;
                output
                    .audit_events
                    .push(AuditEvent::Tier0FallbackCompaction {
                        branch_id,
                        reason: "circuit breaker open".into(),
                    });
                self.cascade_l1_l2_l3(branch_id, estimator)?;
                return Ok(());
            }

            if !job
                .max_sensitivity
                .can_egress_to(self.config.compactor_stage_max_sensitivity)
            {
                output.audit_events.push(AuditEvent::EgressBlocked {
                    branch_id,
                    data_sensitivity: job.max_sensitivity,
                    stage_limit: self.config.compactor_stage_max_sensitivity,
                    fallback: "Tier0Deterministic".into(),
                });
                let _ = self.execute_tier0_l0_roll(branch_id, drain_count, false, estimator)?;
                self.cascade_l1_l2_l3(branch_id, estimator)?;
                return Ok(());
            }

            let b = self.branches.get_mut(&branch_id).expect("checked");
            b.in_flight_compaction = Some(InFlightCompaction {
                job: job.clone(),
                coalesced_pending: false,
                emergency_stub_piece_id: None,
            });
            output.effects.push(Effect::RunCompactionJob(Box::new(job)));
        }

        Ok(())
    }

    fn build_compaction_job(
        &mut self,
        branch_id: BranchId,
        drain_count: usize,
        estimator: &dyn TokenEstimator,
    ) -> Result<CompactionJob, KernelError> {
        let b = self.branch(branch_id)?;
        let pieces = b.l0.to_vec();
        let slice = &pieces[..drain_count.min(pieces.len())];

        let mut covered_piece_ids = Vec::with_capacity(slice.len());
        let mut tagged_atoms = Vec::new();
        let mut deps = VersionVector::new();
        let mut entities: SmallVec<[EntityId; 4]> = SmallVec::new();
        let mut trust_mask = TrustMask::EMPTY;
        let mut max_sensitivity = SensitivityTier::Public;
        let mut turn_start = u64::MAX;
        let mut turn_end = 0u64;
        let mut min_ts = u64::MAX;
        let mut max_ts = 0u64;
        let mut next_tag = 1u32;

        for piece in slice {
            covered_piece_ids.push(piece.id());
            let tr = piece.turn_range();
            turn_start = turn_start.min(tr.start);
            turn_end = turn_end.max(tr.end);
            let (ts0, ts1) = piece.time_range();
            min_ts = min_ts.min(ts0);
            max_ts = max_ts.max(ts1);
            trust_mask = trust_mask.union(piece.trust_mask());
            max_sensitivity = max_sensitivity.join(piece.sensitivity());
            for e in piece.entities() {
                if !entities.contains(e) && entities.len() < 8 {
                    entities.push(e.clone());
                }
                deps.insert_max(e.clone(), b.clock.get(e));
            }

            for span in piece.all_source_spans() {
                if let Some(blob) = self.blobs.get(&span.blob_id) {
                    for atom in &blob.atoms {
                        let raw_tokens =
                            u32::try_from(estimator.estimate(&atom.text).estimated.max(1))
                                .unwrap_or(u32::MAX);
                        tagged_atoms.push(TaggedAtom {
                            tag_index: next_tag,
                            atom: atom.clone(),
                            raw_tokens,
                            kind: blob.kind.clone(),
                            entities: piece.entities().iter().cloned().collect(),
                            deps: deps.clone(),
                        });
                        next_tag = next_tag.saturating_add(1);
                    }
                }
            }
        }

        let job_id = JobId(self.next_job_id);
        self.next_job_id = self.next_job_id.saturating_add(1);

        Ok(CompactionJob {
            job_id,
            branch_id,
            target_level: LsmLevel::L1,
            generation: 1,
            covered_piece_ids,
            turn_range: turn_start..turn_end,
            timestamp_range: (min_ts, max_ts),
            tagged_atoms,
            deps,
            entities,
            trust_mask,
            max_sensitivity,
            budget_tokens: self.config.budget.page_token_limit as u64,
        })
    }

    /// Pure deterministic Tier 0 extractive compaction (`0` LLM cost, guaranteed lossless spans).
    fn execute_tier0_l0_roll(
        &mut self,
        branch_id: BranchId,
        drain_count: usize,
        is_emergency: bool,
        estimator: &dyn TokenEstimator,
    ) -> Result<PieceId, KernelError> {
        let job = self.build_compaction_job(branch_id, drain_count, estimator)?;
        self.execute_tier0_l0_roll_from_job(branch_id, &job, drain_count, is_emergency, estimator)
    }

    fn execute_tier0_l0_roll_from_job(
        &mut self,
        branch_id: BranchId,
        job: &CompactionJob,
        drain_count: usize,
        is_emergency: bool,
        estimator: &dyn TokenEstimator,
    ) -> Result<PieceId, KernelError> {
        let compacted = self.build_tier0_piece_from_job(job, is_emergency)?;
        let pid = compacted.id;

        {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            let (_, remaining_l0) = b.l0.split_at(drain_count);
            b.l0 = remaining_l0;
            b.overlay.record_edge(CausalEdge::DerivedFrom {
                compacted: pid,
                raw_spans: compacted.span_map.all_sources(),
            });
            b.l1 = b.l1.push_back(Piece::Compacted(compacted));
        }
        self.mask_stale_l0_tool_outputs(branch_id, estimator)?;
        Ok(pid)
    }

    fn build_tier0_piece_from_job(
        &mut self,
        job: &CompactionJob,
        is_emergency: bool,
    ) -> Result<CompactedPiece, KernelError> {
        let b = self.branches.get_mut(&job.branch_id).expect("checked");
        let page_limit = self.config.budget.page_token_limit;

        let mut sources: SmallVec<[SourceSpan; 2]> = SmallVec::new();
        let mut raw_tokens = 0u32;
        let mut priority_parts = Vec::new();
        let mut general_parts = Vec::new();
        for ta in &job.tagged_atoms {
            sources.push(ta.atom.span.clone());
            raw_tokens = raw_tokens.saturating_add(ta.raw_tokens);
            for line in ta.atom.text.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let is_high_signal = trimmed.contains("FAILED")
                    || trimmed.contains("PANIC")
                    || trimmed.contains("error[")
                    || trimmed.contains("Error:")
                    || trimmed.contains("exit=")
                    || trimmed.contains("exit code")
                    || trimmed.contains("[Session ");
                let snippet: String = trimmed.chars().take(120).collect();
                if is_high_signal && priority_parts.len() < 4 {
                    if !priority_parts.contains(&snippet) {
                        priority_parts.push(snippet);
                    }
                } else if general_parts.len() < 8 && !general_parts.contains(&snippet) {
                    general_parts.push(snippet);
                }
                break;
            }
        }
        let mut summary_parts = priority_parts;
        for part in general_parts {
            if summary_parts.len() >= 8 {
                break;
            }
            if !summary_parts.contains(&part) {
                summary_parts.push(part);
            }
        }
        let handle = b.handles.mint(
            b.branch_prefix,
            sources.clone(),
            BlobKind::TurnText,
            raw_tokens.max(1),
            job.max_sensitivity,
            job.turn_range.end.saturating_sub(1),
        )?;
        let rendered_handle = handle.format_rendered(raw_tokens, page_limit, None);
        let headline = if summary_parts.is_empty() {
            format!(
                "Turns {}..{} archived {rendered_handle}",
                job.turn_range.start, job.turn_range.end
            )
        } else {
            format!(
                "Turns {}..{}: {} {rendered_handle}",
                job.turn_range.start,
                job.turn_range.end,
                summary_parts.join(" | ")
            )
        };
        let span_map = SpanMap::new(vec![SpanMapping {
            local_range: 0..(u32::try_from(headline.len()).unwrap_or(u32::MAX)),
            handle,
            sources,
            raw_total_tokens: raw_tokens.max(1),
            confidence: crate::algebra::ProvenanceConfidence::ExactCitation,
        }])?;

        CompactedPiece::new(
            &self.config.tenant,
            LsmLevel::L1,
            0, // Tier 0 deterministic has generation 0
            job.turn_range.clone(),
            job.timestamp_range,
            headline,
            span_map,
            SmallVec::from_slice(&job.covered_piece_ids),
            job.deps.clone(),
            job.entities.clone(),
            job.trust_mask,
            job.max_sensitivity,
            Vec::new(),
            is_emergency,
        )
    }

    fn handle_complete_compaction(
        &mut self,
        job_id: JobId,
        result: Result<CompactionDraft, CompactionFailure>,
        estimator: &dyn TokenEstimator,
    ) -> Result<KernelOutput, KernelError> {
        let Some((branch_id, in_flight)) = self.take_matching_in_flight(job_id) else {
            // Diverged or superseded branch: discard cleanly!
            let mut out = KernelOutput::empty();
            out.audit_events.push(AuditEvent::StaleCompactionDiscarded {
                branch_id: BranchId::MAIN,
                job_id,
            });
            return Ok(out);
        };

        let mut output = KernelOutput::empty();
        let job = in_flight.job;

        let draft = match result {
            Ok(d) => {
                self.consecutive_ml_failures = 0;
                d
            }
            Err(fail) => {
                self.consecutive_ml_failures = self.consecutive_ml_failures.saturating_add(1);
                if self.consecutive_ml_failures >= self.config.circuit_breaker_threshold {
                    self.circuit_breaker_open = true;
                    output.audit_events.push(AuditEvent::CircuitBreakerTripped {
                        consecutive_failures: self.consecutive_ml_failures,
                    });
                }
                if in_flight.emergency_stub_piece_id.is_none() {
                    // Check if prefix still matches current L0 before applying Tier 0 fallback.
                    if self.l0_prefix_matches(branch_id, &job.covered_piece_ids) {
                        let _ = self.execute_tier0_l0_roll(
                            branch_id,
                            job.covered_piece_ids.len(),
                            false,
                            estimator,
                        )?;
                        output
                            .audit_events
                            .push(AuditEvent::Tier0FallbackCompaction {
                                branch_id,
                                reason: format!("compactor failure: {fail:?}"),
                            });
                    }
                }
                self.cascade_l1_l2_l3(branch_id, estimator)?;
                return Ok(output);
            }
        };

        // Validate lineage match for Optimistic Rebase!
        let upgrade_target_idx = if let Some(stub_id) = in_flight.emergency_stub_piece_id {
            let b = self.branch(branch_id)?;
            b.l1.iter().position(|p| p.id() == stub_id)
        } else {
            None
        };

        let normal_prefix_ok = upgrade_target_idx.is_none()
            && self.l0_prefix_matches(branch_id, &job.covered_piece_ids);

        if !normal_prefix_ok && upgrade_target_idx.is_none() {
            output
                .audit_events
                .push(AuditEvent::StaleCompactionDiscarded { branch_id, job_id });
            return Ok(output);
        }

        // Step 1: Honest 3-step SpanAligner
        let (branch_prefix, active_constraints_snapshot, page_limit) = {
            let b = self.branch(branch_id)?;
            (
                b.branch_prefix,
                b.constraints
                    .active_constraints()
                    .cloned()
                    .collect::<Vec<_>>(),
                self.config.budget.page_token_limit,
            )
        };

        let align_res = {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            self.aligner.align(
                &draft.text,
                &job.tagged_atoms,
                branch_prefix,
                &mut b.handles,
                job.max_sensitivity,
                job.turn_range.end.saturating_sub(1),
                page_limit,
            )
        };

        let aligned = match align_res {
            Ok(a) => a,
            Err(reason) => {
                // Empty/invalid ML output degrades safely to Tier 0!
                let piece = self.build_tier0_piece_from_job(&job, false)?;
                self.commit_l1_piece(
                    branch_id,
                    piece,
                    upgrade_target_idx,
                    job.covered_piece_ids.len(),
                    estimator,
                )?;
                output
                    .audit_events
                    .push(AuditEvent::Tier0FallbackCompaction {
                        branch_id,
                        reason: format!("aligner fallback: {reason}"),
                    });
                self.cascade_l1_l2_l3(branch_id, estimator)?;
                return Ok(output);
            }
        };

        // Ensure EVERY source span in `job.tagged_atoms` stays covered in `SpanMap` (guaranteeing I1 across L1->L2->L3).
        let final_span_map = self.ensure_full_span_coverage(
            branch_id,
            aligned.span_map,
            &job.tagged_atoms,
            job.max_sensitivity,
            job.turn_range.end.saturating_sub(1),
        )?;

        // Check `Provenanced::combine` conservation laws!
        let input_provs: Vec<Provenanced<()>> = job
            .tagged_atoms
            .iter()
            .map(|ta| {
                let mut sm_sources = SmallVec::new();
                sm_sources.push(ta.atom.span.clone());
                let sm = SpanMap::new(vec![SpanMapping {
                    local_range: 0..1,
                    handle: HandleId::main(ta.tag_index),
                    sources: sm_sources,
                    raw_total_tokens: ta.raw_tokens.max(1),
                    confidence: crate::algebra::ProvenanceConfidence::ExactCitation,
                }])
                .expect("valid input spanmap");
                Provenanced::pure((), sm, ta.deps.clone(), job.trust_mask, job.max_sensitivity)
            })
            .collect();
        let input_refs: Vec<&Provenanced<()>> = input_provs.iter().collect();
        let combined = Provenanced::combine(&input_refs, aligned.text.clone(), final_span_map)?;

        // Always-on <1ms DeterministicEcc + Rust Kernel Gate.
        let raw_atoms: Vec<LogicalAtom> =
            job.tagged_atoms.iter().map(|ta| ta.atom.clone()).collect();
        let det_syndrome =
            DeterministicEcc::verify(&raw_atoms, &combined.value, &active_constraints_snapshot);
        let gate = apply_ecc_kernel_gate(&raw_atoms, &det_syndrome, &active_constraints_snapshot);
        let is_accepted = matches!(gate, EccGateDecision::Accepted { .. });
        let grounded_fact_updates: Vec<(String, String)> = if is_accepted {
            draft
                .fact_slot_updates
                .iter()
                .filter(|(slot, val)| {
                    if let Some(rest) = slot.strip_prefix("entity:") {
                        let Some((subj, _attr)) = rest.split_once('|') else {
                            return false;
                        };
                        is_entity_fact_grounded_in_atoms(subj, val, &raw_atoms)
                    } else {
                        true
                    }
                })
                .cloned()
                .collect()
        } else {
            Vec::new()
        };

        let piece = match gate {
            EccGateDecision::RejectedToTier0 { reason } => {
                let fallback = self.build_tier0_piece_from_job(&job, false)?;
                output.audit_events.push(AuditEvent::EccRejectedToTier0 {
                    branch_id,
                    piece_id: fallback.id,
                    reason,
                });
                fallback
            }
            EccGateDecision::Accepted { verified_parity } => {
                // Apply grounded FactSlot updates from Tier 1 structured delta.
                let mut deps = combined.deps.clone();
                let mut entities = job.entities.clone();
                let b = self.branches.get_mut(&branch_id).expect("checked");
                for (slot, _val) in &grounded_fact_updates {
                    let ent = EntityId::FactSlot(slot.clone());
                    let v = b.clock.bump(ent.clone());
                    deps.insert_max(ent.clone(), v);
                    if !entities.contains(&ent) && entities.len() < 8 {
                        entities.push(ent);
                    }
                }

                CompactedPiece::new(
                    &self.config.tenant,
                    LsmLevel::L1,
                    1,
                    job.turn_range.clone(),
                    job.timestamp_range,
                    combined.value,
                    combined.spans,
                    SmallVec::from_slice(&job.covered_piece_ids),
                    deps,
                    entities,
                    combined.trust_mask,
                    combined.sensitivity,
                    verified_parity,
                    false,
                )?
            }
        };

        let pid = piece.id;
        let committed_text: String = if is_accepted {
            piece.text.to_string()
        } else {
            String::new()
        };
        let upgraded = upgrade_target_idx.is_some();
        self.commit_l1_piece(
            branch_id,
            piece,
            upgrade_target_idx,
            job.covered_piece_ids.len(),
            estimator,
        )?;

        if is_accepted {
            let turn_seq = job.turn_range.end.saturating_sub(1);
            let job_speakers = collect_speakers_from_atoms(&raw_atoms);
            let b = self.branches.get_mut(&branch_id).expect("checked");
            for (slot, val) in &grounded_fact_updates {
                if !slot.trim().is_empty() && !val.trim().is_empty() {
                    b.overlay.record_edge(CausalEdge::FactUpdated {
                        slot: slot.clone(),
                        value: val.clone(),
                        piece: pid,
                        turn_seq,
                    });
                }
            }
            for raw_line in committed_text.lines() {
                let clean_line = raw_line.trim().trim_start_matches(['-', '*']).trim();
                if clean_line.is_empty() {
                    continue;
                }
                for raw_clause in clean_line.split([';']) {
                    for clause in raw_clause.split(". ") {
                        let clause = clause.trim();
                        if clause.is_empty() {
                            continue;
                        }
                        let subject = extract_clause_subject_entity(clause);
                        for ent in extract_salient_proper_nouns(clause).into_iter().take(3) {
                            let ent_low = ent.to_ascii_lowercase();
                            if job_speakers.contains(&ent_low)
                                && subject
                                    .as_deref()
                                    .is_some_and(|s| !s.eq_ignore_ascii_case(&ent))
                            {
                                continue;
                            }
                            b.overlay
                                .record_edge(CausalEdge::EntityObservationRecorded {
                                    entity: ent,
                                    text: clause.to_owned(),
                                    piece: pid,
                                    turn_seq,
                                });
                        }
                    }
                }
            }
        }

        output
            .audit_events
            .push(AuditEvent::OptimisticRebaseCommitted {
                branch_id,
                job_id,
                upgraded_emergency: upgraded,
            });

        // Risk-triggered async SmallLlmEcc (gated by SensitivityTier!).
        if DeterministicEcc::should_trigger_llm_ecc(&raw_atoms, aligned.has_epoch_fallback) {
            if job
                .max_sensitivity
                .can_egress_to(self.config.verifier_stage_max_sensitivity)
            {
                let ecc_job_id = JobId(self.next_job_id);
                self.next_job_id = self.next_job_id.saturating_add(1);
                let b = self.branch(branch_id)?;
                let candidate_text =
                    b.l1.to_vec()
                        .into_iter()
                        .find(|p| p.id() == pid)
                        .map(|p| p.render_text())
                        .unwrap_or_default();
                output.effects.push(Effect::RunEccCheck {
                    job_id: ecc_job_id,
                    branch_id,
                    candidate_piece_id: pid,
                    raw_atoms,
                    candidate_text,
                    max_sensitivity: job.max_sensitivity,
                });
            } else {
                output.audit_events.push(AuditEvent::EgressBlocked {
                    branch_id,
                    data_sensitivity: job.max_sensitivity,
                    stage_limit: self.config.verifier_stage_max_sensitivity,
                    fallback: "DeterministicEccOnly".into(),
                });
            }
        }

        self.cascade_l1_l2_l3(branch_id, estimator)?;

        if in_flight.coalesced_pending {
            self.evaluate_roll_watermarks(branch_id, estimator, &mut output)?;
        }

        Ok(output)
    }

    fn ensure_full_span_coverage(
        &mut self,
        branch_id: BranchId,
        mut span_map: SpanMap,
        atoms: &[TaggedAtom],
        sensitivity: SensitivityTier,
        created_turn: u64,
    ) -> Result<SpanMap, KernelError> {
        let covered: Vec<SourceSpan> = span_map.all_sources();
        let mut uncovered: SmallVec<[SourceSpan; 2]> = SmallVec::new();
        let mut uncovered_tokens = 0u32;

        for ta in atoms {
            if !covered
                .iter()
                .any(|c| ta.atom.span.is_subspan_of(c) || c == &ta.atom.span)
            {
                uncovered.push(ta.atom.span.clone());
                uncovered_tokens = uncovered_tokens.saturating_add(ta.raw_tokens.max(1));
            }
        }

        if !uncovered.is_empty() {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            let handle = b.handles.mint(
                b.branch_prefix,
                uncovered.clone(),
                BlobKind::TurnText,
                uncovered_tokens.max(1),
                sensitivity,
                created_turn,
            )?;
            let end_pos = span_map
                .entries
                .last()
                .map(|e| e.local_range.end)
                .unwrap_or(0);
            span_map.entries.push(SpanMapping {
                local_range: end_pos..end_pos,
                handle,
                sources: uncovered,
                raw_total_tokens: uncovered_tokens.max(1),
                confidence: crate::algebra::ProvenanceConfidence::EpochFallback,
            });
        }
        Ok(span_map)
    }

    fn commit_l1_piece(
        &mut self,
        branch_id: BranchId,
        piece: CompactedPiece,
        upgrade_target_idx: Option<usize>,
        l0_prefix_count: usize,
        estimator: &dyn TokenEstimator,
    ) -> Result<(), KernelError> {
        let pid = piece.id;
        let spans = piece.span_map.all_sources();
        {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            b.overlay.record_edge(CausalEdge::DerivedFrom {
                compacted: pid,
                raw_spans: spans,
            });

            if let Some(idx) = upgrade_target_idx {
                let (left, right) = b.l1.split_at(idx);
                let (_, after) = right.split_at(1);
                b.l1 = left.push_back(Piece::Compacted(piece)).concat(&after);
            } else {
                let (_, remaining_l0) = b.l0.split_at(l0_prefix_count);
                b.l0 = remaining_l0;
                b.l1 = b.l1.push_back(Piece::Compacted(piece));
            }
        }
        if upgrade_target_idx.is_none() {
            self.mask_stale_l0_tool_outputs(branch_id, estimator)?;
        }
        Ok(())
    }

    fn mask_stale_l0_tool_outputs(
        &mut self,
        branch_id: BranchId,
        estimator: &dyn TokenEstimator,
    ) -> Result<usize, KernelError> {
        let Some(after_turns) = self.config.l0_tool_mask_after_turns else {
            return Ok(0);
        };
        let min_tok = u64::from(self.config.l0_tool_mask_min_tokens.max(16));
        let page_limit = self.config.budget.page_token_limit;
        let tenant = self.config.tenant.clone();

        let (current_turn, l0_pieces) = {
            let b = self.branch(branch_id)?;
            (b.turn_seq, b.l0.to_vec())
        };

        let mut masked_count = 0usize;
        let mut updated = Vec::with_capacity(l0_pieces.len());
        {
            let b = self.branch(branch_id)?;
            for piece in l0_pieces {
                let next_piece = match piece {
                    Piece::Verbatim(v)
                        if (v.role == TurnRole::Tool
                            || matches!(
                                v.kind,
                                BlobKind::ToolPair { .. } | BlobKind::LogOutput
                            ))
                            && v.turn_seq.saturating_add(after_turns) <= current_turn
                            && !v.prompt_text.starts_with("[ToolOutput masked ")
                            && estimator.estimate(&v.prompt_text).estimated >= min_tok =>
                    {
                        let rendered_handle = v
                            .handle
                            .map(|h| {
                                let raw_tokens = b
                                    .handles
                                    .get(&h)
                                    .map(|e| e.raw_total_tokens)
                                    .unwrap_or(min_tok as u32);
                                h.format_rendered(raw_tokens, page_limit, v.kind.short_glyph())
                            })
                            .unwrap_or_else(|| "[#0]".to_owned());
                        let first_line: String = v
                            .prompt_text
                            .lines()
                            .map(str::trim)
                            .find(|l| !l.is_empty())
                            .unwrap_or("tool output archived")
                            .chars()
                            .take(120)
                            .collect();
                        let masked_text =
                            format!("[ToolOutput masked {rendered_handle}: {first_line}]");
                        masked_count += 1;
                        Piece::Verbatim(VerbatimPiece::new(
                            &tenant,
                            v.turn_seq,
                            v.timestamp_ns,
                            v.role,
                            v.trust,
                            v.sensitivity,
                            v.span,
                            v.kind,
                            v.handle,
                            v.entities,
                            masked_text,
                        ))
                    }
                    other => other,
                };
                updated.push(next_piece);
            }
        }

        if masked_count > 0 {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            b.l0 = SumTree::from_pieces(tenant, updated);
        }
        Ok(masked_count)
    }

    /// Consolidates `L1 -> L2` (strictly append-only, `generation <= 2`) and demotes oldest `L2 -> L3` (`generation == 0` extractive).
    fn cascade_l1_l2_l3(
        &mut self,
        branch_id: BranchId,
        estimator: &dyn TokenEstimator,
    ) -> Result<(), KernelError> {
        let l2_token_cap = u64::from(self.config.budget.page_token_limit).max(256);

        // 1. L1 -> L2 when L1 exceeds cap
        loop {
            let (l1_len, pieces, tail_stub_id) = {
                let b = self.branch(branch_id)?;
                (
                    b.l1.len(),
                    b.l1.to_vec(),
                    b.in_flight_compaction
                        .as_ref()
                        .and_then(|c| c.emergency_stub_piece_id),
                )
            };
            if l1_len <= self.config.max_l1_blocks {
                break;
            }
            let mut consolidate_cnt = (l1_len / 2).max(2).min(l1_len);
            // Leave an active emergency stub in L1 when possible so its async ML upgrade can land in-place.
            if tail_stub_id.is_some_and(|sid| pieces.last().is_some_and(|p| p.id() == sid))
                && consolidate_cnt >= l1_len
                && l1_len >= 3
            {
                consolidate_cnt = l1_len - 1;
            }
            let slice = &pieces[..consolidate_cnt];

            let mut parents: SmallVec<[PieceId; 4]> = SmallVec::new();
            let mut mappings = Vec::new();
            let mut deps = VersionVector::new();
            let mut entities: SmallVec<[EntityId; 4]> = SmallVec::new();
            let mut trust_mask = TrustMask::EMPTY;
            let mut max_sens = SensitivityTier::Public;
            let mut parity_notes: Vec<VerifiedParityNote> = Vec::new();
            let mut max_in_gen = 0u8;
            let mut turn_start = u64::MAX;
            let mut turn_end = 0u64;
            let mut ts0 = u64::MAX;
            let mut ts1 = 0u64;
            let mut lines = Vec::new();
            let mut seen_lines = BTreeSet::new();
            let mut used_tokens = 0u64;

            for p in slice {
                parents.push(p.id());
                let tr = p.turn_range();
                turn_start = turn_start.min(tr.start);
                turn_end = turn_end.max(tr.end);
                let (p0, p1) = p.time_range();
                ts0 = ts0.min(p0);
                ts1 = ts1.max(p1);
                trust_mask = trust_mask.union(p.trust_mask());
                max_sens = max_sens.join(p.sensitivity());
                for e in p.entities() {
                    if !entities.contains(e) && entities.len() < 8 {
                        entities.push(e.clone());
                    }
                }
                if let Piece::Compacted(cp) = p {
                    deps = deps.join(&cp.deps);
                    max_in_gen = max_in_gen.max(cp.generation);
                    parity_notes.extend(cp.ecc_parity.iter().cloned());
                    for raw_line in cp.text.lines() {
                        let summary_line = raw_line.trim();
                        if summary_line.is_empty() {
                            continue;
                        }
                        if lines.len() >= 12 {
                            break;
                        }
                        let line_tok = self
                            .calibrator
                            .calibrate(estimator.estimate(summary_line).estimated)
                            .max(1);
                        if !lines.is_empty() && used_tokens.saturating_add(line_tok) > l2_token_cap
                        {
                            continue;
                        }
                        if seen_lines.insert(summary_line.to_owned()) {
                            lines.push(summary_line.to_owned());
                            used_tokens = used_tokens.saturating_add(line_tok);
                        }
                    }
                    mappings.extend(cp.span_map.entries.clone());
                }
            }

            let text = if lines.is_empty() {
                format!("Episode turns {turn_start}..{turn_end}")
            } else {
                lines.join("\n")
            };
            let generation = if max_in_gen == 0 {
                0
            } else {
                max_in_gen.saturating_add(1).min(2)
            };
            let span_map = SpanMap::new(mappings)?;
            let ep = CompactedPiece::new(
                &self.config.tenant,
                LsmLevel::L2,
                generation,
                turn_start..turn_end,
                (ts0, ts1),
                text,
                span_map,
                parents,
                deps,
                entities,
                trust_mask,
                max_sens,
                parity_notes,
                false,
            )?;

            let b = self.branches.get_mut(&branch_id).expect("checked");
            let (_, rem_l1) = b.l1.split_at(consolidate_cnt);
            b.l1 = rem_l1;
            b.l2 = b.l2.push_back(Piece::Compacted(ep));
        }

        // 2. L2 -> L3 demotion: strictly ZERO-LLM extractive manifest (`generation = 0`)
        loop {
            let l2_len = self.branch(branch_id)?.l2.len();
            if l2_len <= self.config.max_l2_episodes {
                break;
            }
            let oldest = self
                .branch(branch_id)?
                .l2
                .get(0)
                .cloned()
                .ok_or_else(|| KernelError::InvariantViolation("missing L2[0]".into()))?;
            let Piece::Compacted(ep) = oldest else {
                return Err(KernelError::InvariantViolation(
                    "L2 leaf must be CompactedPiece".into(),
                ));
            };

            let first_handle = ep
                .span_map
                .entries
                .first()
                .map(|m| {
                    m.handle.format_rendered(
                        m.raw_total_tokens,
                        self.config.budget.page_token_limit,
                        None,
                    )
                })
                .unwrap_or_else(|| "[#0]".into());
            let ent_list = if ep.entities.is_empty() {
                "general".into()
            } else {
                ep.entities
                    .iter()
                    .take(3)
                    .map(EntityId::label)
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let joined_headline = ep
                .text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .take(2)
                .collect::<Vec<_>>()
                .join(" ; ");
            let headline: String = if joined_headline.is_empty() {
                "archived episode".into()
            } else {
                joined_headline.chars().take(220).collect()
            };
            let manifest_line = format!(
                "{first_handle} Turns {}..{} | {ent_list} | {headline}",
                ep.turn_range.start, ep.turn_range.end
            );

            let manifest = CompactedPiece::new(
                &self.config.tenant,
                LsmLevel::L3,
                0, // Strictly zero-LLM extractive!
                ep.turn_range,
                ep.timestamp_range,
                manifest_line,
                ep.span_map,
                SmallVec::from_slice(&[ep.id]),
                ep.deps,
                ep.entities,
                ep.trust_mask,
                ep.sensitivity,
                ep.ecc_parity,
                false,
            )?;

            let b = self.branches.get_mut(&branch_id).expect("checked");
            let (_, rem_l2) = b.l2.split_at(1);
            b.l2 = rem_l2;
            b.l3 = b.l3.push_back(Piece::Compacted(manifest));
        }

        Ok(())
    }

    fn handle_complete_ecc(
        &mut self,
        branch_id: BranchId,
        candidate_piece_id: PieceId,
        syndrome: Result<EccSyndrome, CompactionFailure>,
        _estimator: &dyn TokenEstimator,
    ) -> Result<KernelOutput, KernelError> {
        let Ok(syn) = syndrome else {
            return Ok(KernelOutput::empty());
        };
        let b = self.branch(branch_id)?;
        let l1_pieces = b.l1.to_vec();
        let Some((idx, Piece::Compacted(cp))) = l1_pieces
            .iter()
            .enumerate()
            .find(|(_, p)| p.id() == candidate_piece_id)
        else {
            return Ok(KernelOutput::empty());
        };

        let mut raw_atoms = Vec::new();
        for span in cp.span_map.all_sources() {
            if let Some(blob) = self.blobs.get(&span.blob_id) {
                raw_atoms.extend(blob.atoms.iter().cloned());
            }
        }
        let active_constraints: Vec<_> = b.constraints.active_constraints().cloned().collect();
        let mut out = KernelOutput::empty();

        match apply_ecc_kernel_gate(&raw_atoms, &syn, &active_constraints) {
            EccGateDecision::RejectedToTier0 { reason } => {
                let fallback_text = format!(
                    "Turns {}..{} archived cleanly [ECC fallback: {reason}]",
                    cp.turn_range.start, cp.turn_range.end
                );
                let replacement = CompactedPiece::new(
                    &self.config.tenant,
                    cp.level,
                    0,
                    cp.turn_range.clone(),
                    cp.timestamp_range,
                    fallback_text,
                    cp.span_map.clone(),
                    cp.parents.clone(),
                    cp.deps.clone(),
                    cp.entities.clone(),
                    cp.trust_mask,
                    cp.sensitivity,
                    Vec::new(),
                    false,
                )?;
                let new_id = replacement.id;
                let b_mut = self.branches.get_mut(&branch_id).expect("checked");
                let (left, right) = b_mut.l1.split_at(idx);
                let (_, after) = right.split_at(1);
                b_mut.l1 = left.push_back(Piece::Compacted(replacement)).concat(&after);
                out.audit_events.push(AuditEvent::EccRejectedToTier0 {
                    branch_id,
                    piece_id: new_id,
                    reason,
                });
            }
            EccGateDecision::Accepted { verified_parity } => {
                if !verified_parity.is_empty() {
                    let mut merged_parity = cp.ecc_parity.clone();
                    for note in verified_parity {
                        if !merged_parity.iter().any(|p| p.literal == note.literal) {
                            merged_parity.push(note);
                        }
                    }
                    let updated = CompactedPiece::new(
                        &self.config.tenant,
                        cp.level,
                        cp.generation,
                        cp.turn_range.clone(),
                        cp.timestamp_range,
                        cp.text.clone(),
                        cp.span_map.clone(),
                        cp.parents.clone(),
                        cp.deps.clone(),
                        cp.entities.clone(),
                        cp.trust_mask,
                        cp.sensitivity,
                        merged_parity,
                        cp.is_tier0_emergency,
                    )?;
                    let b_mut = self.branches.get_mut(&branch_id).expect("checked");
                    let (left, right) = b_mut.l1.split_at(idx);
                    let (_, after) = right.split_at(1);
                    b_mut.l1 = left.push_back(Piece::Compacted(updated)).concat(&after);
                }
            }
        }

        Ok(out)
    }

    fn handle_recall(
        &self,
        branch_id: BranchId,
        target_handle: Option<HandleId>,
        query: Option<String>,
        page: u32,
        estimator: &dyn TokenEstimator,
    ) -> Result<KernelOutput, KernelError> {
        let b = self.branch(branch_id)?;
        let page = page.max(1);
        let page_limit = u64::from(self.config.budget.page_token_limit.max(64));
        let mut out = KernelOutput::empty();

        if let Some(handle_id) = target_handle {
            let entry = b
                .handles
                .get(&handle_id)
                .ok_or_else(|| KernelError::DanglingHandle(format!("{handle_id}")))?;

            for src in &entry.sources {
                if self.redacted_blobs.contains(&src.blob_id) {
                    let banner = "[REDACTED]".to_owned();
                    let toks = estimator.estimate(&banner).estimated;
                    out.recall_result = Some(RecallPage {
                        target_handle: Some(handle_id),
                        page: 1,
                        total_pages: 1,
                        toc: None,
                        staleness_banner: Some(banner.clone()),
                        content: banner,
                        calibrated_tokens: toks,
                    });
                    return Ok(out);
                }
            }

            let mut staleness_banner = None;
            if let BlobKind::CodeSnapshot {
                ref uri,
                live_resource: true,
            } = entry.kind
            {
                let ent = EntityId::Resource(uri.clone());
                let timeline = b.overlay.entity_timeline(&ent);
                if timeline.len() > 1 {
                    let last_turn = timeline.last().map(|(t, _)| *t).unwrap_or(0);
                    if last_turn > entry.created_turn {
                        staleness_banner = Some(format!(
                            "[HISTORICAL SNAPSHOT — STALE: {uri} modified after turn {}; read live file or diff]",
                            entry.created_turn
                        ));
                    }
                }
            }

            // Gather raw atoms across entry.sources (filtering by query if provided).
            let mut matched_atoms = Vec::new();
            for src in &entry.sources {
                if let Some(blob) = self.blobs.get(&src.blob_id) {
                    for atom in &blob.atoms {
                        if atom.span.is_subspan_of(src) || src.is_subspan_of(&atom.span) {
                            if let Some(ref q) = query {
                                if !atom
                                    .text
                                    .to_ascii_lowercase()
                                    .contains(&q.to_ascii_lowercase())
                                {
                                    continue;
                                }
                            }
                            matched_atoms.push(atom.clone());
                        }
                    }
                }
            }

            // Paginate deterministically within `page_limit`!
            let pages = paginate_atoms(
                &matched_atoms,
                staleness_banner.as_deref(),
                page_limit,
                estimator,
                &self.calibrator,
            );
            let total_pages = u32::try_from(pages.len()).unwrap_or(u32::MAX).max(1);
            let idx = ((page - 1) as usize).min(pages.len().saturating_sub(1));
            let content = pages.get(idx).cloned().unwrap_or_default();
            let toc = if page == 1 && total_pages > 1 {
                Some(build_toc(&matched_atoms, page_limit, estimator))
            } else {
                None
            };
            let full_content = match (&staleness_banner, &toc) {
                (Some(ban), Some(t)) => format!("{ban}\n{t}\n{content}"),
                (Some(ban), None) => format!("{ban}\n{content}"),
                (None, Some(t)) => format!("{t}\n{content}"),
                (None, None) => content,
            };
            let fitted = fit_text_to_tokens(&full_content, page_limit, estimator, &self.calibrator);
            let toks = self
                .calibrator
                .calibrate(estimator.estimate(&fitted).estimated);
            out.recall_result = Some(RecallPage {
                target_handle: Some(handle_id),
                page,
                total_pages,
                toc,
                staleness_banner,
                content: fitted,
                calibrated_tokens: toks,
            });
            return Ok(out);
        }

        // Branch-wide deterministic global query (`ctx_query` semantics): exact counts + bounded excerpt.
        let needle = query.unwrap_or_default().to_ascii_lowercase();
        let mut match_count = 0usize;
        let mut excerpts = Vec::new();
        for blob_id in &b.ingested_order {
            if self.redacted_blobs.contains(blob_id) {
                continue;
            }
            if let Some(blob) = self.blobs.get(blob_id) {
                for atom in &blob.atoms {
                    if needle.is_empty() || atom.text.to_ascii_lowercase().contains(&needle) {
                        match_count += 1;
                        if excerpts.len() < 8 {
                            let snippet: String = atom.text.chars().take(120).collect();
                            excerpts.push(format!("[turn {}] {}", blob.ingested_turn, snippet));
                        }
                    }
                }
            }
        }
        let body = format!(
            "Exact matches for {:?}: {}\n{}",
            needle,
            match_count,
            excerpts.join("\n")
        );
        let fitted = fit_text_to_tokens(&body, page_limit, estimator, &self.calibrator);
        let toks = self
            .calibrator
            .calibrate(estimator.estimate(&fitted).estimated);
        out.recall_result = Some(RecallPage {
            target_handle: None,
            page: 1,
            total_pages: 1,
            toc: None,
            staleness_banner: None,
            content: fitted,
            calibrated_tokens: toks,
        });
        Ok(out)
    }

    fn handle_fork_branch(
        &mut self,
        source_branch: BranchId,
        new_branch_id: Option<BranchId>,
    ) -> Result<BranchId, KernelError> {
        let src = self.branch(source_branch)?.clone();
        let new_id = match new_branch_id {
            Some(id) => id,
            None => {
                let id = BranchId(self.next_branch_id);
                self.next_branch_id = self.next_branch_id.saturating_add(1);
                id
            }
        };
        let parent_root = src.canonical_root_hash(&self.config.tenant);
        let mut forked = src;
        forked.id = new_id;
        forked.branch_prefix = if new_id == BranchId::MAIN {
            None
        } else {
            Some(u16::try_from(new_id.0).unwrap_or(u16::MAX))
        };
        forked.in_flight_compaction = None;
        forked.overlay.record_edge(CausalEdge::BranchedFrom {
            child_branch: new_id,
            parent_root,
        });
        self.branches.insert(new_id, forked);
        Ok(new_id)
    }

    fn handle_drop_branch(&mut self, branch_id: BranchId) -> Result<DroppedBranch, KernelError> {
        if branch_id == BranchId::MAIN {
            return Err(KernelError::BranchNotDroppable(
                "the main branch is the session's own".into(),
            ));
        }
        let branch = self.branch(branch_id)?;
        if branch.in_flight_compaction.is_some() {
            return Err(KernelError::BranchNotDroppable(format!(
                "{branch_id:?} has a compaction in flight"
            )));
        }
        let candidates = branch.referenced_blobs();
        self.branches.remove(&branch_id);
        let mut still_referenced = BTreeSet::new();
        for b in self.branches.values() {
            still_referenced.extend(b.referenced_blobs());
        }
        let released_blobs: Vec<BlobId> = candidates
            .into_iter()
            .filter(|id| !still_referenced.contains(id))
            .collect();
        for id in &released_blobs {
            self.blobs.remove(id);
        }
        Ok(DroppedBranch {
            branch_id,
            audit_events: vec![AuditEvent::BranchDropped {
                branch_id,
                released_blobs: released_blobs.len(),
            }],
            released_blobs,
        })
    }

    /// Merges `source_branch` clock/overlay/new tail pieces into `target_branch`.
    /// Deterministically advances `StateClock` so stale summaries on `target_branch` evaluate to `PartiallyStale`.
    fn handle_merge_branch(
        &mut self,
        source_branch: BranchId,
        target_branch: BranchId,
    ) -> Result<KernelOutput, KernelError> {
        let src = self.branch(source_branch)?.clone();
        let dst = self
            .branches
            .get_mut(&target_branch)
            .ok_or_else(|| KernelError::UnknownBranch(format!("{target_branch:?}")))?;

        // CRDT merge of StateClock + CausalOverlay + disjoint Handles!
        dst.clock.merge(&src.clock);
        dst.overlay.merge(&src.overlay);
        dst.handles.merge_disjoint(&src.handles);

        // Collect all blobs currently reachable in target's committed Merkle trees.
        let mut dst_reachable_blobs = BTreeSet::new();
        for c in dst.constraints.active_constraints() {
            dst_reachable_blobs.insert(c.span.blob_id);
        }
        for c in dst.constraints.history() {
            dst_reachable_blobs.insert(c.span.blob_id);
        }
        for tree in [&dst.l3, &dst.l2, &dst.l1, &dst.l0] {
            for piece in tree.iter() {
                for span in piece.all_source_spans() {
                    dst_reachable_blobs.insert(span.blob_id);
                }
            }
        }

        // Bring over any piece from `src` (across L3, L2, L1, L0) covering blobs not yet reachable on `dst`.
        let mut merge_tier = |src_tree: &SumTree, dst_tree: &mut SumTree| {
            let existing_pids: BTreeSet<PieceId> = dst_tree.iter().map(|p| p.id()).collect();
            for piece in src_tree.to_vec() {
                let introduces_new_blob = piece
                    .all_source_spans()
                    .iter()
                    .any(|s| !dst_reachable_blobs.contains(&s.blob_id));
                if !existing_pids.contains(&piece.id()) && introduces_new_blob {
                    for span in piece.all_source_spans() {
                        dst_reachable_blobs.insert(span.blob_id);
                    }
                    *dst_tree = dst_tree.push_back(piece);
                }
            }
        };
        merge_tier(&src.l3, &mut dst.l3);
        merge_tier(&src.l2, &mut dst.l2);
        merge_tier(&src.l1, &mut dst.l1);
        merge_tier(&src.l0, &mut dst.l0);

        let mut existing_blobs: BTreeSet<BlobId> = dst.ingested_order.iter().copied().collect();
        for bid in src.ingested_order {
            if existing_blobs.insert(bid) {
                dst.ingested_order.push(bid);
            }
        }

        let mut out = KernelOutput::empty();
        out.audit_events.push(AuditEvent::BranchMerged {
            source: source_branch,
            target: target_branch,
        });
        Ok(out)
    }

    fn handle_redact(
        &mut self,
        blob_id: BlobId,
        reason: RedactionReason,
    ) -> Result<KernelOutput, KernelError> {
        let original_len = self
            .blobs
            .get(&blob_id)
            .map(|b| b.bytes.len().max(b.original_byte_len) as u64)
            .unwrap_or(0);
        if let Some(blob) = self.blobs.get_mut(&blob_id) {
            blob.bytes.clear();
            blob.kind = BlobKind::Redacted {
                original_len,
                reason: reason.clone(),
            };
            blob.atoms.clear();
            blob.preview.clear();
            blob.payload_evicted = true;
        }
        self.redacted_blobs.insert(blob_id);

        let mut out = KernelOutput::empty();
        out.audit_events
            .push(AuditEvent::BlobRedacted { blob_id, reason });
        Ok(out)
    }

    fn handle_recover_context_overflow(
        &mut self,
        branch_id: BranchId,
        estimated_tokens: u64,
        reported_requested_tokens: Option<u64>,
        reported_limit_tokens: Option<u64>,
        reserve_output_tokens: u64,
        estimator: &dyn TokenEstimator,
    ) -> Result<KernelOutput, KernelError> {
        let _ = self.branch(branch_id)?;
        let prev_effective = self.config.budget.effective_limit(&self.calibrator);

        if let Some(limit) = reported_limit_tokens.filter(|&l| l > 0) {
            let new_max = limit.saturating_sub(reserve_output_tokens).max(512);
            if new_max < self.config.budget.max_tokens {
                self.config.budget.max_tokens = new_max;
                self.config.budget.safety_margin_tokens =
                    self.config.budget.safety_margin_tokens.min(new_max / 4);
            }
        }

        if let Some(actual) = reported_requested_tokens.filter(|&a| a > 0) {
            if estimated_tokens > 0 && actual > estimated_tokens {
                let scaled_actual = actual
                    .saturating_mul(self.calibrator.multiplier_bps.max(10_000))
                    .div_ceil(10_000);
                self.calibrator
                    .observe_overflow(estimated_tokens, scaled_actual);
            }
        }

        if self.config.budget.effective_limit(&self.calibrator) >= prev_effective {
            if self.calibrator.multiplier_bps < 40_000 {
                let target_bps = self
                    .calibrator
                    .multiplier_bps
                    .saturating_mul(3)
                    .div_ceil(2)
                    .clamp(15_000, 40_000);
                self.calibrator.observe_overflow(10_000, target_bps);
            }
            if self.config.budget.effective_limit(&self.calibrator) >= prev_effective {
                let shrunk = scale_bps(self.config.budget.max_tokens, 7_000).max(512);
                if shrunk < self.config.budget.max_tokens {
                    self.config.budget.max_tokens = shrunk;
                    self.config.budget.safety_margin_tokens =
                        self.config.budget.safety_margin_tokens.min(shrunk / 4);
                }
            }
        }

        let new_effective = self.config.budget.effective_limit(&self.calibrator);
        let mut output = KernelOutput::empty();
        output
            .audit_events
            .push(AuditEvent::ContextOverflowRecovered {
                branch_id,
                previous_effective_limit: prev_effective,
                new_effective_limit: new_effective,
                reported_limit_tokens,
                reported_requested_tokens,
            });
        self.evaluate_roll_watermarks(branch_id, estimator, &mut output)?;
        Ok(output)
    }

    pub fn eval_piece_staleness(
        &self,
        branch_id: BranchId,
        piece: &Piece,
    ) -> Result<StalenessState, KernelError> {
        let b = self.branch(branch_id)?;
        Ok(b.overlay
            .eval_staleness(piece, &b.clock, &self.redacted_blobs))
    }

    fn take_matching_in_flight(&mut self, job_id: JobId) -> Option<(BranchId, InFlightCompaction)> {
        let found_branch = self
            .branches
            .iter()
            .find(|(_, b)| {
                b.in_flight_compaction
                    .as_ref()
                    .is_some_and(|inf| inf.job.job_id == job_id)
            })
            .map(|(&id, _)| id)?;
        let inf = self
            .branches
            .get_mut(&found_branch)?
            .in_flight_compaction
            .take()?;
        Some((found_branch, inf))
    }

    fn l0_prefix_matches(&self, branch_id: BranchId, expected_ids: &[PieceId]) -> bool {
        let Ok(b) = self.branch(branch_id) else {
            return false;
        };
        if b.l0.len() < expected_ids.len() {
            return false;
        }
        let actual = b.l0.to_vec();
        actual
            .iter()
            .take(expected_ids.len())
            .map(Piece::id)
            .eq(expected_ids.iter().copied())
    }
}

/// Pure zero-LLM proper-noun extractor for entity dossiers and bipartite entity-turn indexing.
pub fn extract_salient_proper_nouns(text: &str) -> Vec<String> {
    fn is_non_entity_cap(lower: &str) -> bool {
        matches!(
            lower,
            "the"
                | "this"
                | "that"
                | "these"
                | "those"
                | "what"
                | "when"
                | "where"
                | "which"
                | "who"
                | "whom"
                | "why"
                | "how"
                | "would"
                | "could"
                | "should"
                | "does"
                | "did"
                | "has"
                | "have"
                | "had"
                | "are"
                | "was"
                | "were"
                | "monday"
                | "tuesday"
                | "wednesday"
                | "thursday"
                | "friday"
                | "saturday"
                | "sunday"
                | "january"
                | "february"
                | "march"
                | "april"
                | "may"
                | "june"
                | "july"
                | "august"
                | "september"
                | "october"
                | "november"
                | "december"
                | "session"
                | "user"
                | "assistant"
                | "system"
                | "turn"
                | "turns"
                | "note"
                | "fact"
                | "entity"
                | "based"
                | "yes"
                | "no"
                | "hey"
                | "thanks"
                | "yeah"
                | "wow"
                | "really"
                | "also"
                | "still"
                | "just"
                | "very"
                | "great"
                | "good"
                | "actually"
                | "please"
                | "remember"
                | "checking"
                | "currently"
                | "earlier"
                | "mentioned"
                | "likely"
                | "from"
                | "with"
                | "for"
                | "and"
                | "but"
                | "not"
                | "none"
                | "speaker"
        )
    }

    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for raw_tok in text.split_whitespace() {
        let stripped = raw_tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
        let base = stripped
            .strip_suffix("'s")
            .or_else(|| stripped.strip_suffix("’s"))
            .unwrap_or(stripped);
        if base.chars().count() < 3 {
            continue;
        }
        let first = base.chars().next();
        if !first.is_some_and(|c| c.is_uppercase()) {
            continue;
        }
        if !base.chars().any(|c| c.is_lowercase()) && base.chars().count() > 6 {
            continue;
        }
        let lower = base.to_ascii_lowercase();
        if is_non_entity_cap(&lower) {
            continue;
        }
        if seen.insert(lower) {
            out.push(base.to_owned());
        }
    }
    out
}

fn contains_whole_word_ci(haystack_lower: &str, needle_lower: &str) -> bool {
    if needle_lower.is_empty() {
        return false;
    }
    let hb = haystack_lower.as_bytes();
    let mut from = 0usize;
    while let Some(rel) = haystack_lower[from..].find(needle_lower) {
        let start = from + rel;
        let end = start + needle_lower.len();
        let left_ok = start == 0 || !hb[start - 1].is_ascii_alphanumeric();
        let right_ok = end == hb.len() || !hb[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        from = start + 1;
    }
    false
}

fn strip_leading_brackets_and_bullets(mut s: &str) -> &str {
    loop {
        s = s
            .trim_start()
            .trim_start_matches(['-', '*', ' '])
            .trim_start();
        if let Some(rest) = s.strip_prefix('[') {
            if let Some(end) = rest.find(']') {
                s = &rest[end + 1..];
                continue;
            }
        }
        return s;
    }
}

fn extract_speaker_prefix(line: &str) -> Option<String> {
    let rest = strip_leading_brackets_and_bullets(line);
    let colon_idx = rest
        .char_indices()
        .take(48)
        .find(|(_, c)| *c == ':')
        .map(|(idx, _)| idx)?;
    let prefix = rest[..colon_idx].trim();
    if prefix.is_empty() || prefix.contains("//") {
        return None;
    }
    let words: Vec<&str> = prefix.split_whitespace().collect();
    if words.is_empty() || words.len() > 3 {
        return None;
    }
    if extract_salient_proper_nouns(words[0]).is_empty() {
        return None;
    }
    Some(prefix.to_owned())
}

fn collect_speakers_from_atoms(raw_atoms: &[LogicalAtom]) -> BTreeSet<String> {
    let mut speakers = BTreeSet::new();
    for atom in raw_atoms {
        for line in atom.text.lines() {
            if let Some(spk) = extract_speaker_prefix(line) {
                speakers.insert(spk.to_ascii_lowercase());
            }
        }
    }
    speakers
}

fn extract_clause_subject_entity(clause: &str) -> Option<String> {
    if let Some(spk) = extract_speaker_prefix(clause) {
        return Some(spk);
    }
    let rest = strip_leading_brackets_and_bullets(clause);
    let head: String = rest.chars().take(48).collect();
    extract_salient_proper_nouns(&head).into_iter().next()
}

fn is_entity_fact_grounded_in_atoms(subject: &str, value: &str, raw_atoms: &[LogicalAtom]) -> bool {
    const STOP: &[&str] = &[
        "the", "and", "for", "with", "from", "into", "that", "this", "her", "his", "their", "she",
        "him", "they", "was", "were", "are", "has", "had", "have", "will", "did", "can", "not",
        "about", "single",
    ];
    let subj_trimmed = subject.trim();
    if subj_trimmed.is_empty() || value.trim().is_empty() {
        return false;
    }
    let mut val_tokens: Vec<String> = value
        .split(|c: char| !c.is_alphanumeric())
        .map(|t| t.to_ascii_lowercase())
        .filter(|t| {
            (t.chars().count() >= 3 || t.chars().any(|c| c.is_ascii_digit()))
                && !STOP.contains(&t.as_str())
        })
        .collect();
    if val_tokens.is_empty() {
        let fallback = value.trim().to_ascii_lowercase();
        if !fallback.is_empty() {
            val_tokens.push(fallback);
        }
    }
    if val_tokens.is_empty() {
        return false;
    }

    let line_matches_value = |line_lower: &str| -> bool {
        val_tokens.iter().any(|tok| {
            if line_lower.contains(tok.as_str()) {
                return true;
            }
            if tok.chars().count() >= 6 {
                let stem5: String = tok.chars().take(5).collect();
                return line_lower.contains(stem5.as_str());
            }
            false
        })
    };

    let subj_lower = subj_trimmed.to_ascii_lowercase();
    let generic_subj = matches!(subj_lower.as_str(), "user" | "assistant" | "speaker");

    for atom in raw_atoms {
        let atom_lower = atom.text.to_ascii_lowercase();
        if !generic_subj && !contains_whole_word_ci(&atom_lower, &subj_lower) {
            continue;
        }
        for line in atom.text.lines() {
            let line_lower = line.to_ascii_lowercase();
            if !line_matches_value(&line_lower) {
                continue;
            }
            if let Some(spk) = extract_speaker_prefix(line) {
                if !spk.eq_ignore_ascii_case(subj_trimmed) && !generic_subj {
                    let after_colon = line
                        .split_once(':')
                        .map(|(_, after)| after.to_ascii_lowercase())
                        .unwrap_or_default();
                    if !contains_whole_word_ci(&after_colon, &subj_lower) {
                        continue;
                    }
                }
            }
            return true;
        }
    }
    false
}

fn push_unique_entity(
    out: &mut SmallVec<[EntityId; 4]>,
    first_resource: &mut Option<String>,
    ent: EntityId,
) {
    if first_resource.is_none() {
        if let EntityId::Resource(ref r) = ent {
            *first_resource = Some(r.clone());
        }
    }
    if out.len() < 4 && !out.contains(&ent) {
        out.push(ent);
    }
}

/// Pure zero-LLM deterministic extractor populating resource paths and symbol definitions for `entity_timeline_index`.
pub fn extract_deterministic_entities(text: &str, kind: &BlobKind) -> SmallVec<[EntityId; 4]> {
    const EXTENSIONS: [&str; 17] = [
        ".rs", ".ts", ".tsx", ".js", ".py", ".go", ".sql", ".toml", ".yaml", ".yml", ".json",
        ".md", ".sh", ".c", ".h", ".cpp", ".java",
    ];
    let mut out: SmallVec<[EntityId; 4]> = SmallVec::new();
    let mut first_resource: Option<String> = None;

    if let BlobKind::CodeSnapshot { uri, .. } = kind {
        if !uri.trim().is_empty() {
            push_unique_entity(
                &mut out,
                &mut first_resource,
                EntityId::Resource(uri.clone()),
            );
        }
    }

    for raw_tok in text.split_whitespace() {
        if out.len() >= 4 {
            break;
        }
        let clean = raw_tok.trim_matches(|c: char| {
            matches!(
                c,
                '"' | '\'' | '`' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | ',' | ';' | ':'
            )
        });
        if clean.contains('/') && EXTENSIONS.iter().any(|ext| clean.ends_with(ext)) {
            push_unique_entity(
                &mut out,
                &mut first_resource,
                EntityId::Resource(clean.to_owned()),
            );
        }
    }

    for line in text.lines() {
        if out.len() >= 4 {
            break;
        }
        let trimmed = line.trim();
        for kw in ["fn ", "struct ", "enum ", "trait ", "class ", "def "] {
            let Some(pos) = trimmed.find(kw) else {
                continue;
            };
            let rest = trimmed[pos + kw.len()..].trim_start();
            let ident: String = rest
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if ident.len() >= 3 {
                let resource = first_resource.clone().unwrap_or_default();
                push_unique_entity(
                    &mut out,
                    &mut first_resource,
                    EntityId::Symbol {
                        resource,
                        symbol: ident,
                    },
                );
            }
        }
    }

    out
}

fn compact_forward_line_diff(old: &str, new: &str) -> String {
    let old_lines: BTreeSet<&str> = old.lines().collect();
    let new_lines: BTreeSet<&str> = new.lines().collect();
    let added: Vec<&&str> = new_lines.difference(&old_lines).take(12).collect();
    let removed: Vec<&&str> = old_lines.difference(&new_lines).take(12).collect();
    let mut out = String::new();
    for line in removed {
        out.push_str("- ");
        out.push_str(line);
        out.push('\n');
    }
    for line in added {
        out.push_str("+ ");
        out.push_str(line);
        out.push('\n');
    }
    if out.is_empty() {
        "(no line changes)".into()
    } else {
        out
    }
}

fn externalize_stub(
    text: &str,
    atoms: &[LogicalAtom],
    handle: HandleId,
    raw_tokens: u32,
    page_limit: u32,
    kind: &BlobKind,
) -> String {
    let rendered_handle = handle.format_rendered(raw_tokens, page_limit, kind.short_glyph());
    let head: String = text.chars().take(200).collect();
    let labels: Vec<&str> = atoms
        .iter()
        .filter_map(|a| a.label.as_deref())
        .take(5)
        .collect();
    if labels.is_empty() {
        format!("[Externalized large output {rendered_handle}]\n{head}...")
    } else {
        format!(
            "[Externalized large output {rendered_handle} | sections: {}]\n{head}...",
            labels.join(", ")
        )
    }
}

fn paginate_atoms(
    atoms: &[LogicalAtom],
    banner: Option<&str>,
    page_limit: u64,
    estimator: &dyn TokenEstimator,
    calibrator: &TokenCalibrator,
) -> Vec<String> {
    if atoms.is_empty() {
        return vec![String::new()];
    }
    let reserve = banner
        .map(|b| calibrator.calibrate(estimator.estimate(b).estimated) + 48)
        .unwrap_or(48)
        .min(page_limit / 2);
    let content_limit = page_limit.saturating_sub(reserve).max(16);

    let mut pages = Vec::new();
    let mut cur = String::new();
    for atom in atoms {
        let atom_fitted = fit_text_to_tokens(&atom.text, content_limit, estimator, calibrator);
        let candidate = if cur.is_empty() {
            atom_fitted.clone()
        } else {
            format!("{cur}\n{atom_fitted}")
        };
        if calibrator.calibrate(estimator.estimate(&candidate).estimated) <= content_limit {
            cur = candidate;
        } else {
            if !cur.is_empty() {
                pages.push(cur);
            }
            cur = atom_fitted;
        }
    }
    if !cur.is_empty() {
        pages.push(cur);
    }
    pages
}

fn build_toc(atoms: &[LogicalAtom], _page_limit: u64, _estimator: &dyn TokenEstimator) -> String {
    let headings: Vec<String> = atoms
        .iter()
        .enumerate()
        .filter_map(|(i, a)| a.label.as_ref().map(|l| format!("atom {}: {l}", i + 1)))
        .take(6)
        .collect();
    if headings.is_empty() {
        format!("[ToC: {} logical atoms]", atoms.len())
    } else {
        format!("[ToC: {}]", headings.join(" | "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::token::DefaultHeuristicEstimator;

    #[test]
    fn hard_cap_emergency_roll_schedules_upgrade_and_commits_optimistic_rebase() {
        let cfg = SessionConfig {
            budget: TokenBudget::new(400)
                .with_safety_margin(40, 500)
                .with_page_token_limit(96),
            l0_soft_watermark_bps: 7_500,
            l0_hard_cap_bps: 9_800,
            drain_fraction_bps: 8_500,
            ..Default::default()
        };
        let mut kernel = SessionKernel::new(cfg).unwrap();
        let est = DefaultHeuristicEstimator;

        // First moderate turn stays below soft_cap.
        let out1 = kernel
            .step(
                KernelEvent::IngestTurn {
                    branch_id: BranchId::MAIN,
                    role: TurnRole::User,
                    authority: AuthorityTier::User,
                    sensitivity: SensitivityTier::Internal,
                    kind: BlobKind::TurnText,
                    bytes: b"Small setup turn with $5 coupon.".to_vec(),
                    entities: SmallVec::new(),
                    timestamp_ns: 1_000,
                },
                &est,
            )
            .unwrap();
        assert!(
            !out1
                .effects
                .iter()
                .any(|e| matches!(e, Effect::RunCompactionJob(_)))
        );

        // Second larger turn leaps straight over hard_cap (>98% of l0_budget).
        let big =
            "Long assistant explanation mentioning Target store and Cartwheel app. ".repeat(18);
        let out2 = kernel
            .step(
                KernelEvent::IngestTurn {
                    branch_id: BranchId::MAIN,
                    role: TurnRole::Assistant,
                    authority: AuthorityTier::User,
                    sensitivity: SensitivityTier::Internal,
                    kind: BlobKind::TurnText,
                    bytes: big.into_bytes(),
                    entities: SmallVec::new(),
                    timestamp_ns: 2_000,
                },
                &est,
            )
            .unwrap();

        assert!(
            out2.audit_events
                .iter()
                .any(|e| matches!(e, AuditEvent::Tier0EmergencyRoll { .. }))
        );
        let job = out2
            .effects
            .iter()
            .find_map(|eff| match eff {
                Effect::RunCompactionJob(j) => Some(j.clone()),
                _ => None,
            })
            .expect("hard_cap roll should still schedule ML upgrade job");

        let complete = kernel
            .step(
                KernelEvent::CompleteCompaction {
                    job_id: job.job_id,
                    result: Ok(CompactionDraft {
                        text: "- Redeemed $5 coupon at Target [1]\n- Cartwheel app mentioned [2]"
                            .into(),
                        fact_slot_updates: vec![],
                    }),
                },
                &est,
            )
            .unwrap();
        assert!(complete.audit_events.iter().any(|e| matches!(
            e,
            AuditEvent::OptimisticRebaseCommitted {
                upgraded_emergency: true,
                ..
            }
        )));
        let l1 = kernel.branch(BranchId::MAIN).unwrap().l1.to_vec();
        let combined: String = l1.iter().map(Piece::render_text).collect();
        assert!(combined.contains("Target"), "l1={combined}");
    }

    #[test]
    fn l1_to_l2_cascade_preserves_multiline_observations() {
        let cfg = SessionConfig {
            max_l1_blocks: 2,
            max_l2_episodes: 4,
            budget: TokenBudget::new(500)
                .with_safety_margin(40, 500)
                .with_page_token_limit(120),
            l0_soft_watermark_bps: 4_000,
            l0_hard_cap_bps: 9_000,
            drain_fraction_bps: 8_000,
            ..Default::default()
        };
        let mut kernel = SessionKernel::new(cfg).unwrap();
        let est = DefaultHeuristicEstimator;

        for idx in 1..=14u64 {
            let text = format!(
                "Session turn {idx}: detail alpha_{idx} and second line beta_{idx} plus third fact gamma_{idx}. {}",
                "padding words for roll trigger ".repeat(6)
            );
            let out = kernel
                .step(
                    KernelEvent::IngestTurn {
                        branch_id: BranchId::MAIN,
                        role: TurnRole::User,
                        authority: AuthorityTier::User,
                        sensitivity: SensitivityTier::Internal,
                        kind: BlobKind::TurnText,
                        bytes: text.into_bytes(),
                        entities: SmallVec::new(),
                        timestamp_ns: idx * 1_000,
                    },
                    &est,
                )
                .unwrap();
            for eff in out.effects {
                if let Effect::RunCompactionJob(job) = eff {
                    kernel
                        .step(
                            KernelEvent::CompleteCompaction {
                                job_id: job.job_id,
                                result: Ok(CompactionDraft {
                                    text: format!(
                                        "- Line one fact_{idx} [1]\n- Line two detail_preserved_{idx} [1]"
                                    ),
                                    fact_slot_updates: vec![],
                                }),
                            },
                            &est,
                        )
                        .unwrap();
                }
            }
        }

        let b = kernel.branch(BranchId::MAIN).unwrap();
        assert!(!b.l2.is_empty(), "expected L1 -> L2 consolidation");
        let l2_text: String =
            b.l2.to_vec()
                .into_iter()
                .map(|p| p.render_text())
                .collect::<Vec<_>>()
                .join("\n");
        assert!(
            l2_text.contains("detail_preserved_"),
            "expected multi-line L1 observations to survive L1->L2 cascade, got: {l2_text}"
        );
    }

    #[test]
    fn fact_slot_updates_populate_and_supersede_causal_overlay_ledger() {
        let cfg = SessionConfig {
            budget: TokenBudget::new(400)
                .with_safety_margin(40, 500)
                .with_page_token_limit(96),
            l0_soft_watermark_bps: 3_500,
            l0_hard_cap_bps: 9_500,
            drain_fraction_bps: 8_000,
            ..Default::default()
        };
        let mut kernel = SessionKernel::new(cfg).unwrap();
        let est = DefaultHeuristicEstimator;

        let script = [
            (
                "I live in Austin right now and use Vim as my primary editor. ".repeat(3),
                Some(("user_city", "Austin")),
            ),
            (
                "Update: I just moved from Austin to Seattle yesterday and started a new team. "
                    .repeat(3),
                Some(("user_city", "Seattle")),
            ),
            (
                "Wrapping up move checklist and unboxing monitors at the new apartment. ".repeat(3),
                None,
            ),
        ];

        let mut completed_slots = 0usize;
        for (idx, (msg, slot_update)) in script.iter().enumerate() {
            let out = kernel
                .step(
                    KernelEvent::IngestTurn {
                        branch_id: BranchId::MAIN,
                        role: TurnRole::User,
                        authority: AuthorityTier::User,
                        sensitivity: SensitivityTier::Internal,
                        kind: BlobKind::TurnText,
                        bytes: msg.as_bytes().to_vec(),
                        entities: SmallVec::new(),
                        timestamp_ns: (idx as u64 + 1) * 1_000,
                    },
                    &est,
                )
                .unwrap();
            for eff in out.effects {
                if let Effect::RunCompactionJob(job) = eff {
                    let updates = match completed_slots {
                        0 => vec![("user_city".into(), "Austin".into())],
                        1 => vec![("user_city".into(), "Seattle".into())],
                        _ => slot_update
                            .map(|(k, v)| vec![(k.to_owned(), v.to_owned())])
                            .unwrap_or_default(),
                    };
                    completed_slots += 1;
                    kernel
                        .step(
                            KernelEvent::CompleteCompaction {
                                job_id: job.job_id,
                                result: Ok(CompactionDraft {
                                    text: format!("- Fact observation batch {completed_slots} [1]"),
                                    fact_slot_updates: updates,
                                }),
                            },
                            &est,
                        )
                        .unwrap();
                }
            }
        }
        assert!(
            completed_slots >= 2,
            "expected >=2 completed compaction jobs"
        );

        let snap = kernel.to_snapshot(true);
        let restored = SessionKernel::from_snapshot(snap).unwrap();
        let overlay = &restored.branch(BranchId::MAIN).unwrap().overlay;
        let active = overlay.active_facts();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].0, "user_city");
        assert_eq!(active[0].1.value, "Seattle");

        let history = overlay.fact_history("user_city");
        assert_eq!(history.len(), 2);
        assert_eq!(history[0].value, "Austin");
        assert!(history[0].superseded_by.is_some());
        assert_eq!(history[1].value, "Seattle");
        assert!(history[1].superseded_by.is_none());
    }

    #[test]
    fn hard_cap_emergency_roll_replaces_mismatched_in_flight_and_schedules_upgrade() {
        let cfg = SessionConfig {
            budget: TokenBudget::new(180)
                .with_safety_margin(10, 0)
                .with_page_token_limit(96),
            l0_soft_watermark_bps: 4_000,
            l0_hard_cap_bps: 9_000,
            drain_fraction_bps: 7_500,
            ..Default::default()
        };
        let mut kernel = SessionKernel::new(cfg).unwrap();
        let est = DefaultHeuristicEstimator;

        // First trigger a normal soft-watermark compaction covering 1 turn while keeping it in flight.
        let mut first_soft_job = None;
        for idx in 1..=2 {
            let payload =
                format!("Turn {idx}: setup note with enough words to advance watermark. ")
                    .repeat(2);
            let out = kernel
                .step(
                    KernelEvent::IngestTurn {
                        branch_id: BranchId::MAIN,
                        role: TurnRole::User,
                        authority: AuthorityTier::User,
                        sensitivity: SensitivityTier::Internal,
                        kind: BlobKind::TurnText,
                        bytes: payload.into_bytes(),
                        entities: SmallVec::new(),
                        timestamp_ns: idx * 10,
                    },
                    &est,
                )
                .unwrap();
            for eff in out.effects {
                if let Effect::RunCompactionJob(job) = eff {
                    first_soft_job = Some(job);
                }
            }
            if first_soft_job.is_some() {
                break;
            }
        }
        let stale_job = first_soft_job.expect("expected initial soft-watermark job");
        let initial_covered = stale_job.covered_piece_ids.len();

        // Add large turns while `stale_job` stays unresolved so hard_cap fires with a larger drain_count.
        let mut upgrade_job = None;
        for idx in 10..=15 {
            let huge = format!("Bulk turn {idx}: detailed table and status payload. ").repeat(6);
            let out = kernel
                .step(
                    KernelEvent::IngestTurn {
                        branch_id: BranchId::MAIN,
                        role: TurnRole::User,
                        authority: AuthorityTier::User,
                        sensitivity: SensitivityTier::Internal,
                        kind: BlobKind::TurnText,
                        bytes: huge.into_bytes(),
                        entities: SmallVec::new(),
                        timestamp_ns: idx * 10,
                    },
                    &est,
                )
                .unwrap();
            for eff in out.effects {
                if let Effect::RunCompactionJob(job) = eff {
                    upgrade_job = Some(job);
                }
            }
            if upgrade_job.is_some() {
                break;
            }
        }
        let upgrade_job =
            upgrade_job.expect("expected new upgrade job when hard_cap mismatched in_flight");
        assert_ne!(upgrade_job.job_id, stale_job.job_id);
        assert!(upgrade_job.covered_piece_ids.len() >= initial_covered);

        // Old soft job arrives late -> discarded cleanly without corrupting L1.
        let stale_out = kernel
            .step(
                KernelEvent::CompleteCompaction {
                    job_id: stale_job.job_id,
                    result: Ok(CompactionDraft {
                        text: "- stale [1]".into(),
                        fact_slot_updates: Vec::new(),
                    }),
                },
                &est,
            )
            .unwrap();
        assert!(
            stale_out
                .audit_events
                .iter()
                .any(|e| matches!(e, AuditEvent::StaleCompactionDiscarded { .. }))
        );

        // Upgrade job arrives -> cleanly upgrades the emergency stub.
        let upgrade_out = kernel
            .step(
                KernelEvent::CompleteCompaction {
                    job_id: upgrade_job.job_id,
                    result: Ok(CompactionDraft {
                        text: "- Upgraded full shift schedule preserved [1]".into(),
                        fact_slot_updates: Vec::new(),
                    }),
                },
                &est,
            )
            .unwrap();
        assert!(upgrade_out.audit_events.iter().any(|e| matches!(
            e,
            AuditEvent::OptimisticRebaseCommitted {
                upgraded_emergency: true,
                ..
            }
        )));
    }

    #[test]
    fn batched_l0_tool_output_masking_preserves_i4_between_rolls_and_lossless_recall() {
        let cfg = SessionConfig {
            budget: TokenBudget::new(2_000)
                .with_safety_margin(64, 0)
                .with_page_token_limit(256),
            l0_tool_mask_after_turns: Some(2),
            l0_tool_mask_min_tokens: 20,
            ..Default::default()
        };
        let mut kernel = SessionKernel::new(cfg).unwrap();
        let est = DefaultHeuristicEstimator;

        let raw_tool_payload = format!(
            "TOOL_HEADER_OK\n{}\nEND_TOOL_PAYLOAD_MARKER_77",
            "diagnostic verbose line entry with unique payload ".repeat(12)
        );
        kernel
            .step(
                KernelEvent::IngestTurn {
                    branch_id: BranchId::MAIN,
                    role: TurnRole::Tool,
                    authority: AuthorityTier::ToolOutput,
                    sensitivity: SensitivityTier::Internal,
                    kind: BlobKind::ToolPair {
                        tool_name: "cargo_test".into(),
                    },
                    bytes: raw_tool_payload.clone().into_bytes(),
                    entities: SmallVec::new(),
                    timestamp_ns: 100,
                },
                &est,
            )
            .unwrap();

        let p1 = kernel.assemble(BranchId::MAIN, &est).unwrap();
        let before_l0_len = p1.history_l0.len();
        let before_prefix = p1.history_l0[0].text.clone();

        // Advance two turns without rolling -> L0 piece stays unmasked (I4 prefix stability between rolls).
        for idx in 2..=3u64 {
            kernel
                .step(
                    KernelEvent::IngestTurn {
                        branch_id: BranchId::MAIN,
                        role: TurnRole::User,
                        authority: AuthorityTier::User,
                        sensitivity: SensitivityTier::Internal,
                        kind: BlobKind::TurnText,
                        bytes: format!("Short follow-up turn {idx}").into_bytes(),
                        entities: SmallVec::new(),
                        timestamp_ns: idx * 100,
                    },
                    &est,
                )
                .unwrap();
        }
        let p_between = kernel.assemble(BranchId::MAIN, &est).unwrap();
        assert_eq!(p_between.history_l0[0].text, before_prefix);
        assert!(p_between.history_l0.len() >= before_l0_len + 2);

        // Add a fresh recent tool output at turn 4 (within window -> should NOT be masked).
        let recent_tool = format!(
            "RECENT_TOOL_OK\n{}",
            "fresh recent tool output stays verbatim ".repeat(8)
        );
        kernel
            .step(
                KernelEvent::IngestTurn {
                    branch_id: BranchId::MAIN,
                    role: TurnRole::Tool,
                    authority: AuthorityTier::ToolOutput,
                    sensitivity: SensitivityTier::Internal,
                    kind: BlobKind::ToolPair {
                        tool_name: "read_file".into(),
                    },
                    bytes: recent_tool.clone().into_bytes(),
                    entities: SmallVec::new(),
                    timestamp_ns: 400,
                },
                &est,
            )
            .unwrap();

        kernel
            .step(
                KernelEvent::MaskStaleToolOutputs {
                    branch_id: BranchId::MAIN,
                },
                &est,
            )
            .unwrap();

        let p_masked = kernel.assemble(BranchId::MAIN, &est).unwrap();
        assert!(
            p_masked.history_l0[0]
                .text
                .starts_with("[ToolOutput masked ")
        );
        assert!(p_masked.history_l0[0].text.contains("TOOL_HEADER_OK"));
        assert!(
            p_masked
                .history_l0
                .last()
                .unwrap()
                .text
                .contains("RECENT_TOOL_OK")
        );

        // Raw bytes remain 100% lossless in store & kernel (I1 + I6).
        let reconstructed =
            String::from_utf8(kernel.reconstruct_raw(BranchId::MAIN).unwrap()).unwrap();
        assert!(reconstructed.contains("END_TOOL_PAYLOAD_MARKER_77"));
        let handle = match &kernel.branch(BranchId::MAIN).unwrap().l0.to_vec()[0] {
            Piece::Verbatim(v) => v.handle.unwrap(),
            Piece::Compacted(_) | Piece::PinnedConstraint(_) => panic!("expected Verbatim piece"),
        };
        let recall = kernel
            .step(
                KernelEvent::Recall {
                    branch_id: BranchId::MAIN,
                    target_handle: Some(handle),
                    query: None,
                    page: 1,
                },
                &est,
            )
            .unwrap()
            .recall_result
            .unwrap();
        assert!(recall.content.contains("TOOL_HEADER_OK"));
    }

    #[test]
    fn deterministic_entity_extraction_populates_timeline_without_tail_spam() {
        let mut kernel = SessionKernel::new(SessionConfig::default()).unwrap();
        let est = DefaultHeuristicEstimator;
        for turn in 1..=2u64 {
            let msg = format!(
                "Turn {turn}: edited crates/ctx-core/src/kernel.rs and fn evaluate_roll_watermarks."
            );
            kernel
                .step(
                    KernelEvent::IngestTurn {
                        branch_id: BranchId::MAIN,
                        role: TurnRole::User,
                        authority: AuthorityTier::User,
                        sensitivity: SensitivityTier::Internal,
                        kind: BlobKind::TurnText,
                        bytes: msg.into_bytes(),
                        entities: SmallVec::new(),
                        timestamp_ns: turn * 100,
                    },
                    &est,
                )
                .unwrap();
        }
        let b = kernel.branch(BranchId::MAIN).unwrap();
        assert_eq!(
            b.overlay
                .entity_timeline(&EntityId::Resource("crates/ctx-core/src/kernel.rs".into()))
                .len(),
            2
        );
        assert_eq!(
            b.overlay
                .entity_timeline(&EntityId::Symbol {
                    resource: "crates/ctx-core/src/kernel.rs".into(),
                    symbol: "evaluate_roll_watermarks".into(),
                })
                .len(),
            2
        );
        assert!(
            b.active_tail.is_empty(),
            "auto-extracted entities must not spam active_tail"
        );
    }

    #[test]
    fn accepted_l1_compaction_indexes_entity_facts_and_observations_into_dossier() {
        let cfg = SessionConfig {
            max_l1_blocks: 1,
            max_l2_episodes: 1,
            budget: TokenBudget::new(400)
                .with_safety_margin(20, 500)
                .with_page_token_limit(96),
            l0_soft_watermark_bps: 4_000,
            l0_hard_cap_bps: 9_800,
            drain_fraction_bps: 7_500,
            ..Default::default()
        };
        let mut kernel = SessionKernel::new(cfg).unwrap();
        let est = DefaultHeuristicEstimator;

        let mut job = None;
        for turn in 1..=3u64 {
            let txt = format!(
                "Caroline mentioned moving from her home country and getting a necklace from Sweden (turn {turn}). {}",
                "extra context detail ".repeat(8)
            );
            let out = kernel
                .step(
                    KernelEvent::IngestTurn {
                        branch_id: BranchId::MAIN,
                        role: TurnRole::User,
                        authority: AuthorityTier::User,
                        sensitivity: SensitivityTier::Internal,
                        kind: BlobKind::TurnText,
                        bytes: txt.into_bytes(),
                        entities: SmallVec::new(),
                        timestamp_ns: turn * 100,
                    },
                    &est,
                )
                .unwrap();
            for eff in out.effects {
                if let Effect::RunCompactionJob(j) = eff {
                    job = Some(j);
                }
            }
            if job.is_some() {
                break;
            }
        }
        let j = job.expect("expected soft compaction job");
        kernel
            .step(
                KernelEvent::CompleteCompaction {
                    job_id: j.job_id,
                    result: Ok(CompactionDraft {
                        text: "- [2023-06-27] Caroline received a Sweden necklace from grandma [1]"
                            .into(),
                        fact_slot_updates: vec![(
                            "entity:Caroline|home_country".into(),
                            "Sweden".into(),
                        )],
                    }),
                },
                &est,
            )
            .unwrap();

        let overlay = &kernel.branch(BranchId::MAIN).unwrap().overlay;
        let c_dossier = overlay.entity_dossier("caroline", 8);
        assert!(c_dossier.iter().any(|l| l.contains("home_country: Sweden")));
        let s_dossier = overlay.entity_dossier("sweden", 8);
        assert!(
            s_dossier
                .iter()
                .any(|l| l.contains("Caroline received a Sweden necklace"))
        );
    }

    #[test]
    fn entity_fact_grounding_gate_drops_hallucinated_and_cross_speaker_facts() {
        let atom = LogicalAtom {
            atom_id: crate::AtomId(1),
            span: SourceSpan {
                blob_id: crate::BlobId([1u8; 32]),
                byte_range: 0..90,
                line_range: 1..3,
                atom_id: Some(crate::AtomId(1)),
            },
            text: "[D1:1] Caroline: I moved from Sweden 4 years ago.\n[D1:2] Melanie: I love camping and painting."
                .into(),
            label: None,
        };
        assert!(is_entity_fact_grounded_in_atoms(
            "Caroline",
            "Sweden",
            std::slice::from_ref(&atom)
        ));
        assert!(!is_entity_fact_grounded_in_atoms(
            "Melanie",
            "Sweden",
            std::slice::from_ref(&atom)
        ));
        assert!(!is_entity_fact_grounded_in_atoms(
            "Caroline",
            "London, UK",
            std::slice::from_ref(&atom)
        ));
    }

    #[test]
    fn clause_subject_scoping_does_not_leak_observations_to_listener() {
        let cfg = SessionConfig {
            tenant: TenantKey::from_bytes([13u8; 32]),
            session_tag: "clause-scope".into(),
            budget: TokenBudget::new(240)
                .with_safety_margin(10, 500)
                .with_page_token_limit(64),
            l0_soft_watermark_bps: 5_000,
            ..Default::default()
        };
        let mut kernel = SessionKernel::new(cfg).unwrap();
        let est = DefaultHeuristicEstimator;

        let mut job = None;
        for (idx, txt) in [
            "Caroline: I moved from Sweden 4 years ago. ".repeat(3),
            "Melanie: I went camping in Oregon last week. ".repeat(3),
            "Caroline: Looking forward to next summer. ".repeat(3),
        ]
        .iter()
        .enumerate()
        {
            let out = kernel
                .step(
                    KernelEvent::IngestTurn {
                        branch_id: BranchId::MAIN,
                        role: TurnRole::User,
                        authority: AuthorityTier::User,
                        sensitivity: SensitivityTier::Internal,
                        kind: BlobKind::TurnText,
                        bytes: txt.as_bytes().to_vec(),
                        entities: SmallVec::new(),
                        timestamp_ns: (idx as u64 + 1) * 100,
                    },
                    &est,
                )
                .unwrap();
            for eff in out.effects {
                if let Effect::RunCompactionJob(j) = eff {
                    job = Some(j);
                }
            }
            if idx >= 1 && job.is_some() {
                break;
            }
        }
        let j = job.expect("expected soft compaction job");
        kernel
            .step(
                KernelEvent::CompleteCompaction {
                    job_id: j.job_id,
                    result: Ok(CompactionDraft {
                        text: "- Caroline: Moved from Sweden 4 years ago; Melanie asked Caroline about camping [1]".into(),
                        fact_slot_updates: vec![
                            ("entity:Melanie|home_country".into(), "Sweden".into()),
                            ("entity:Caroline|home_country".into(), "Sweden".into()),
                            ("entity:Caroline|work_location".into(), "London, UK".into()),
                        ],
                    }),
                },
                &est,
            )
            .unwrap();

        let overlay = &kernel.branch(BranchId::MAIN).unwrap().overlay;
        let caroline_dossier = overlay.entity_dossier("Caroline", 12).join("\n");
        let melanie_dossier = overlay.entity_dossier("Melanie", 12).join("\n");
        assert!(caroline_dossier.contains("home_country: Sweden"));
        assert!(!caroline_dossier.contains("London, UK"));
        assert!(
            !melanie_dossier.contains("Sweden"),
            "bleed onto Melanie:\n{melanie_dossier}"
        );
    }

    #[test]
    fn recover_context_overflow_tightens_budget_calibrator_and_rolls_l0() {
        let cfg = SessionConfig {
            tenant: TenantKey::from_bytes([14u8; 32]),
            session_tag: "overflow-recover".into(),
            budget: TokenBudget::new(16_000)
                .with_safety_margin(512, 500)
                .with_page_token_limit(256),
            ..Default::default()
        };
        let mut kernel = SessionKernel::new(cfg).unwrap();
        let est = DefaultHeuristicEstimator;

        for idx in 0..6u64 {
            let txt = format!(
                "Turn {idx}: debugging checkpoint compaction and verifying WAL state for module alpha_{idx} across multiple subsystems. "
            )
            .repeat(8);
            kernel
                .step(
                    KernelEvent::IngestTurn {
                        branch_id: BranchId::MAIN,
                        role: TurnRole::User,
                        authority: AuthorityTier::User,
                        sensitivity: SensitivityTier::Internal,
                        kind: BlobKind::TurnText,
                        bytes: txt.into_bytes(),
                        entities: SmallVec::new(),
                        timestamp_ns: (idx + 1) * 100,
                    },
                    &est,
                )
                .unwrap();
        }

        let prev_effective = kernel.config.budget.effective_limit(&kernel.calibrator);
        let out = kernel
            .step(
                KernelEvent::RecoverContextOverflow {
                    branch_id: BranchId::MAIN,
                    estimated_tokens: 1_000,
                    reported_requested_tokens: Some(1_600),
                    reported_limit_tokens: Some(1_500),
                    reserve_output_tokens: 256,
                },
                &est,
            )
            .unwrap();

        assert_eq!(kernel.config.budget.max_tokens, 1_500 - 256);
        assert!(kernel.calibrator.multiplier_bps > 10_000);
        let new_effective = kernel.config.budget.effective_limit(&kernel.calibrator);
        assert!(new_effective < prev_effective);

        let recovered_ev = out.audit_events.iter().find_map(|ev| match ev {
            AuditEvent::ContextOverflowRecovered {
                previous_effective_limit,
                new_effective_limit,
                reported_limit_tokens,
                reported_requested_tokens,
                ..
            } => Some((
                *previous_effective_limit,
                *new_effective_limit,
                *reported_limit_tokens,
                *reported_requested_tokens,
            )),
            _ => None,
        });
        assert_eq!(
            recovered_ev,
            Some((prev_effective, new_effective, Some(1_500), Some(1_600)))
        );

        let assembled = kernel.assemble(BranchId::MAIN, &est).unwrap();
        assert!(assembled.total_calibrated_tokens <= new_effective);
    }

    #[test]
    fn recover_context_overflow_without_reported_numbers_still_shrinks_effective_limit() {
        let mut cfg = SessionConfig {
            tenant: TenantKey::from_bytes([15u8; 32]),
            session_tag: "overflow-blind".into(),
            budget: TokenBudget::new(8_000)
                .with_safety_margin(256, 500)
                .with_page_token_limit(256),
            ..Default::default()
        };
        cfg.budget.max_tokens = 8_000;
        let mut kernel = SessionKernel::new(cfg).unwrap();
        kernel.calibrator.multiplier_bps = 40_000;
        kernel.calibrator.observations = 2;
        let est = DefaultHeuristicEstimator;

        let eff0 = kernel.config.budget.effective_limit(&kernel.calibrator);
        kernel
            .step(
                KernelEvent::RecoverContextOverflow {
                    branch_id: BranchId::MAIN,
                    estimated_tokens: 500,
                    reported_requested_tokens: None,
                    reported_limit_tokens: None,
                    reserve_output_tokens: 256,
                },
                &est,
            )
            .unwrap();
        let eff1 = kernel.config.budget.effective_limit(&kernel.calibrator);
        assert!(eff1 < eff0, "expected {eff1} < {eff0}");

        kernel
            .step(
                KernelEvent::RecoverContextOverflow {
                    branch_id: BranchId::MAIN,
                    estimated_tokens: 500,
                    reported_requested_tokens: None,
                    reported_limit_tokens: None,
                    reserve_output_tokens: 256,
                },
                &est,
            )
            .unwrap();
        let eff2 = kernel.config.budget.effective_limit(&kernel.calibrator);
        assert!(eff2 < eff1, "expected {eff2} < {eff1}");
    }

    fn ingest(
        kernel: &mut SessionKernel,
        sensitivity: SensitivityTier,
        authority: AuthorityTier,
        text: &str,
    ) {
        kernel
            .step(
                KernelEvent::IngestTurn {
                    branch_id: BranchId::MAIN,
                    role: TurnRole::Assistant,
                    authority,
                    sensitivity,
                    kind: BlobKind::TurnText,
                    bytes: text.as_bytes().to_vec(),
                    entities: SmallVec::new(),
                    timestamp_ns: 1,
                },
                &DefaultHeuristicEstimator,
            )
            .unwrap();
    }

    #[test]
    fn config_validation_rejects_values_that_would_overflow_or_stall() {
        let ok = SessionConfig::default();
        assert!(ok.validate().is_ok());

        let mut c = ok.clone();
        c.budget.max_tokens = 0;
        assert!(SessionKernel::new(c).is_err());

        let mut c = ok.clone();
        c.budget.max_tokens = u64::MAX;
        assert!(SessionKernel::new(c).is_err());

        let mut c = ok.clone();
        c.l0_hard_cap_bps = 20_000;
        assert!(SessionKernel::new(c).is_err());

        let mut c = ok.clone();
        c.l0_soft_watermark_bps = 9_500;
        c.l0_hard_cap_bps = 9_000;
        assert!(SessionKernel::new(c).is_err());

        let mut c = ok;
        c.budget.page_token_limit = 0;
        assert!(SessionKernel::new(c).is_err());
    }

    #[test]
    fn budget_math_does_not_overflow_at_the_largest_accepted_config() {
        let mut cfg = SessionConfig::default();
        cfg.budget.max_tokens = MAX_CONFIG_TOKENS;
        cfg.budget.safety_margin_tokens = 0;
        let mut kernel = SessionKernel::new(cfg).unwrap();
        ingest(
            &mut kernel,
            SensitivityTier::Internal,
            AuthorityTier::User,
            "hello",
        );
        assert_eq!(scale_bps(u64::MAX, 10_000), u64::MAX);
        assert_eq!(
            scale_bps(u64::MAX, 5_500),
            (u64::MAX as u128 * 5_500 / 10_000) as u64
        );
    }

    #[test]
    fn restoring_a_snapshot_with_an_invalid_config_is_refused() {
        let kernel = SessionKernel::new(SessionConfig::default()).unwrap();
        let mut snap = kernel.to_snapshot(true);
        snap.config.budget.max_tokens = 0;
        assert!(SessionKernel::from_snapshot(snap).is_err());
    }

    #[test]
    fn repeat_ingest_keeps_the_highest_sensitivity_and_lowest_authority() {
        let mut kernel = SessionKernel::new(SessionConfig::default()).unwrap();
        ingest(
            &mut kernel,
            SensitivityTier::Public,
            AuthorityTier::User,
            "the same bytes",
        );
        ingest(
            &mut kernel,
            SensitivityTier::Restricted,
            AuthorityTier::ToolOutput,
            "the same bytes",
        );
        ingest(
            &mut kernel,
            SensitivityTier::Internal,
            AuthorityTier::System,
            "the same bytes",
        );
        assert_eq!(kernel.blobs().len(), 1);
        let blob = kernel.blobs().values().next().unwrap();
        assert_eq!(blob.sensitivity, SensitivityTier::Restricted);
        assert_eq!(blob.authority, AuthorityTier::ToolOutput);
    }

    #[test]
    fn repeat_ingest_of_an_evicted_blob_restores_its_payload_and_atoms() {
        let mut kernel = SessionKernel::new(SessionConfig::default()).unwrap();
        ingest(
            &mut kernel,
            SensitivityTier::Internal,
            AuthorityTier::User,
            "payload that will be evicted",
        );
        // Force eviction of the only blob, as the runtime does for cold blobs.
        for blob in kernel.blobs.values_mut() {
            blob.bytes.clear();
            blob.atoms.clear();
            blob.payload_evicted = true;
        }
        ingest(
            &mut kernel,
            SensitivityTier::Internal,
            AuthorityTier::User,
            "payload that will be evicted",
        );
        let blob = kernel.blobs().values().next().unwrap();
        assert!(!blob.payload_evicted);
        assert_eq!(blob.bytes, b"payload that will be evicted");
        assert!(!blob.atoms.is_empty());
    }

    #[test]
    fn utf8_preview_takes_characters_without_decoding_the_whole_blob() {
        let big = "é".repeat(100_000);
        let p = utf8_preview(big.as_bytes(), 160);
        assert_eq!(p.chars().count(), 160);
        assert_eq!(utf8_preview(b"short", 160), "short");
    }

    #[test]
    fn snapshot_plus_event_log_replay_rebuilds_the_same_state() {
        let cfg = SessionConfig {
            budget: TokenBudget::new(600)
                .with_safety_margin(30, 500)
                .with_page_token_limit(64),
            ..Default::default()
        };
        let est = DefaultHeuristicEstimator;
        let mut live = SessionKernel::new(cfg).unwrap();
        live.enable_event_log();

        let turn = |i: usize| KernelEvent::IngestTurn {
            branch_id: BranchId::MAIN,
            role: if i % 2 == 0 {
                TurnRole::User
            } else {
                TurnRole::Assistant
            },
            authority: if i % 2 == 0 {
                AuthorityTier::User
            } else {
                AuthorityTier::Assistant
            },
            sensitivity: SensitivityTier::Internal,
            kind: BlobKind::TurnText,
            bytes: format!(
                "turn {i}: Alice reviewed the budget for project Atlas and filed ticket {i}. {}",
                "detail ".repeat(i % 7 + 3)
            )
            .into_bytes(),
            entities: SmallVec::new(),
            timestamp_ns: i as u64 * 10,
        };
        for i in 0..6 {
            live.step(turn(i), &est).unwrap();
        }
        // Cut a snapshot mid-session, possibly with a compaction job in flight.
        let cut = live.to_snapshot(true);
        let _ = live.drain_event_log();
        let json = serde_json::to_vec(&cut).unwrap();

        for i in 6..40 {
            live.step(turn(i), &est).unwrap();
            if i == 20 {
                live.step(
                    KernelEvent::ForkBranch {
                        source_branch: BranchId::MAIN,
                        new_branch_id: None,
                    },
                    &est,
                )
                .unwrap();
            }
            if i == 30 {
                live.step(
                    KernelEvent::ObserveProviderUsage {
                        estimated_tokens: 100,
                        actual_tokens: 140,
                    },
                    &est,
                )
                .unwrap();
            }
        }
        let events = live.drain_event_log();
        assert!(events.len() >= 34);

        // Events survive a JSON round trip, as the runtime stores them.
        let events: Vec<KernelEvent> = events
            .iter()
            .map(|e| serde_json::from_slice(&serde_json::to_vec(e).unwrap()).unwrap())
            .collect();
        let restored_snap: KernelSnapshot = serde_json::from_slice(&json).unwrap();
        let mut rebuilt = SessionKernel::from_snapshot(restored_snap).unwrap();
        rebuilt.replay_events(events, &est);

        assert_eq!(rebuilt.to_snapshot(false), live.to_snapshot(false));
    }

    #[test]
    fn typed_methods_write_the_same_event_log_that_step_replays() {
        let est = DefaultHeuristicEstimator;
        let mut typed = SessionKernel::new(SessionConfig::default()).unwrap();
        typed.enable_event_log();

        for i in 0..4u64 {
            let turn = TurnInput::new(
                BranchId::MAIN,
                TurnRole::User,
                BlobKind::TurnText,
                format!("turn {i} about project Atlas").into_bytes(),
                i * 10,
            );
            typed.ingest_turn(turn, &est).unwrap();
        }
        typed
            .pin_constraint(
                ConstraintInput::new(BranchId::MAIN, AuthorityTier::System, "never delete", 99),
                &est,
            )
            .unwrap();
        typed
            .attach_ephemeral_tail(BranchId::MAIN, "note".into())
            .unwrap();
        let fork = typed.fork_branch(BranchId::MAIN, None).unwrap();
        assert_ne!(fork, BranchId::MAIN);
        assert!(typed.branch(fork).is_ok(), "fork returns the new id");
        typed.merge_branch(fork, BranchId::MAIN).unwrap();
        let page = typed
            .recall(BranchId::MAIN, None, Some("Atlas".into()), 1, &est)
            .unwrap();
        assert!(page.total_pages >= 1);
        assert!(
            typed
                .untrusted_constraint_attempt(
                    BranchId::MAIN,
                    AuthorityTier::ToolOutput,
                    ConstraintId(0),
                )
                .is_err()
        );

        let mut replayed = SessionKernel::new(SessionConfig::default()).unwrap();
        replayed.replay_events(typed.drain_event_log(), &est);
        assert_eq!(
            typed.canonical_root_hash(BranchId::MAIN).unwrap(),
            replayed.canonical_root_hash(BranchId::MAIN).unwrap()
        );
        assert_eq!(typed.branches().len(), replayed.branches().len());
    }
    fn user_turn(branch: BranchId, text: &str, ts: u64) -> TurnInput {
        TurnInput::new(
            branch,
            TurnRole::User,
            BlobKind::TurnText,
            text.as_bytes().to_vec(),
            ts,
        )
    }

    #[test]
    fn dropping_a_branch_replays_and_snapshots_without_it() {
        let est = DefaultHeuristicEstimator;
        let mut live = SessionKernel::new(SessionConfig::default()).unwrap();
        live.ingest_turn(
            user_turn(BranchId::MAIN, "shared opening about Atlas", 1),
            &est,
        )
        .unwrap();
        let base = live.to_snapshot(false);
        live.enable_event_log();

        let doomed = live.fork_branch(BranchId::MAIN, None).unwrap();
        let keeper = live.fork_branch(BranchId::MAIN, None).unwrap();
        live.ingest_turn(
            user_turn(doomed, "only the doomed branch saw this", 2),
            &est,
        )
        .unwrap();
        live.ingest_turn(user_turn(keeper, "the keeper's own turn", 3), &est)
            .unwrap();
        let shared_blob = live.branch(BranchId::MAIN).unwrap().ingested_order()[0];
        let doomed_blob = *live
            .branch(doomed)
            .unwrap()
            .ingested_order()
            .last()
            .unwrap();
        let keeper_blob = *live
            .branch(keeper)
            .unwrap()
            .ingested_order()
            .last()
            .unwrap();

        let dropped = live.drop_branch(doomed).unwrap();
        assert_eq!(dropped.branch_id, doomed);
        assert_eq!(dropped.released_blobs, vec![doomed_blob]);
        assert!(dropped.audit_events.iter().any(|e| matches!(
            e,
            AuditEvent::BranchDropped { branch_id, released_blobs: 1 } if *branch_id == doomed
        )));
        assert!(live.branch(doomed).is_err());
        assert!(
            live.blob(&doomed_blob).is_none(),
            "only-dropped blob is released"
        );
        assert!(live.blob(&shared_blob).is_some(), "shared blob stays");
        assert!(live.blob(&keeper_blob).is_some());
        assert!(
            live.assemble(keeper, &est).is_ok(),
            "a sibling fork stays valid"
        );
        assert!(live.drop_branch(doomed).is_err(), "already gone");

        // A snapshot after the drop lacks the branch and the blob, and a resume does not bring
        // either back.
        let snap = live.to_snapshot(false);
        assert!(snap.branches.iter().all(|b| b.id != doomed));
        assert!(snap.blobs.iter().all(|b| b.id != doomed_blob));
        let json = serde_json::to_vec(&snap).unwrap();
        let resumed = SessionKernel::from_snapshot(serde_json::from_slice(&json).unwrap()).unwrap();
        assert!(resumed.branch(doomed).is_err());
        assert!(resumed.blob(&doomed_blob).is_none());

        // Replaying the log (through JSON, as stored) onto the earlier snapshot reproduces it.
        let events: Vec<KernelEvent> = live
            .drain_event_log()
            .iter()
            .map(|e| serde_json::from_slice(&serde_json::to_vec(e).unwrap()).unwrap())
            .collect();
        assert!(events.contains(&KernelEvent::DropBranch { branch_id: doomed }));
        let mut rebuilt = SessionKernel::from_snapshot(base).unwrap();
        rebuilt.replay_events(events, &est);
        assert_eq!(rebuilt.to_snapshot(false), live.to_snapshot(false));
        assert!(rebuilt.branch(doomed).is_err());
    }

    #[test]
    fn a_fork_of_a_dropped_branch_keeps_everything_it_copied() {
        let est = DefaultHeuristicEstimator;
        let mut kernel = SessionKernel::new(SessionConfig::default()).unwrap();
        let parent = kernel.fork_branch(BranchId::MAIN, None).unwrap();
        kernel
            .ingest_turn(
                user_turn(parent, "parent turn that the child inherits", 1),
                &est,
            )
            .unwrap();
        let inherited = kernel.branch(parent).unwrap().ingested_order()[0];
        let child = kernel.fork_branch(parent, None).unwrap();

        let dropped = kernel.drop_branch(parent).unwrap();
        assert!(
            dropped.released_blobs.is_empty(),
            "the child still references the blob"
        );
        assert!(kernel.blob(&inherited).is_some());
        assert_eq!(
            kernel.reconstruct_raw(child).unwrap(),
            b"parent turn that the child inherits"
        );
        kernel
            .ingest_turn(user_turn(child, "and it keeps working", 2), &est)
            .unwrap();
        assert!(kernel.assemble(child, &est).is_ok());
    }

    #[test]
    fn the_main_branch_and_a_branch_with_a_job_in_flight_cannot_be_dropped() {
        let est = DefaultHeuristicEstimator;
        let cfg = SessionConfig {
            budget: TokenBudget::new(500)
                .with_safety_margin(40, 500)
                .with_page_token_limit(120),
            l0_soft_watermark_bps: 4_000,
            l0_hard_cap_bps: 9_000,
            drain_fraction_bps: 8_000,
            ..Default::default()
        };
        let mut kernel = SessionKernel::new(cfg).unwrap();
        assert!(matches!(
            kernel.drop_branch(BranchId::MAIN),
            Err(KernelError::BranchNotDroppable(_))
        ));
        assert!(matches!(
            kernel.drop_branch(BranchId(77)),
            Err(KernelError::UnknownBranch(_))
        ));

        let fork = kernel.fork_branch(BranchId::MAIN, None).unwrap();
        for idx in 1..=30u64 {
            let text = format!("turn {idx} {}", "padding words for roll trigger ".repeat(6));
            kernel
                .ingest_turn(user_turn(fork, &text, idx), &est)
                .unwrap();
            if kernel
                .branch(fork)
                .unwrap()
                .in_flight_compaction()
                .is_some()
            {
                break;
            }
        }
        assert!(
            kernel
                .branch(fork)
                .unwrap()
                .in_flight_compaction()
                .is_some(),
            "the fork should have a compaction in flight"
        );
        assert!(matches!(
            kernel.drop_branch(fork),
            Err(KernelError::BranchNotDroppable(_))
        ));
        assert!(
            kernel.branch(fork).is_ok(),
            "a refused drop changes nothing"
        );
    }
}
