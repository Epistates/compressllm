use super::*;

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
    pub original_byte_len: usize,
    pub payload_evicted: bool,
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
    // Keep verification handles out of the compactor's numbered evidence.
    pub(super) verification_handles: Vec<HandleId>,
    /// Older evidence is read-only context, outside the local citation namespace.
    pub prior: Vec<PriorEvidence>,
    pub deps: VersionVector,
    pub entities: SmallVec<EntityId, 4>,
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

/// Sans-I/O asynchronous effects emitted by `SessionKernel` for `compressllm-runtime` or a BYOC host to run.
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
    StaleVerification {
        branch_id: BranchId,
        source: HandleId,
    },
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
    /// The turn is archived but its verdict was rejected.
    pub fn stale_verification(&self) -> bool {
        self.audit_events
            .iter()
            .any(|a| matches!(a, AuditEvent::StaleVerification { .. }))
    }

    pub(super) fn into_output(self) -> KernelOutput {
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
    pub(super) fn into_output(self) -> KernelOutput {
        KernelOutput {
            audit_events: self.audit_events,
            ..KernelOutput::empty()
        }
    }
}

/// One turn to ingest. Build it with [`TurnInput::new`] and the `with_*` methods.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TurnInput {
    pub branch_id: BranchId,
    pub role: TurnRole,
    pub authority: AuthorityTier,
    pub sensitivity: SensitivityTier,
    pub kind: BlobKind,
    #[serde(with = "hex_bytes")]
    pub bytes: Vec<u8>,
    pub entities: SmallVec<EntityId, 4>,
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
    pub fn with_entities(mut self, entities: SmallVec<EntityId, 4>) -> Self {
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
    pub(super) fn empty() -> Self {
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
    CommitEdits(EditBatch),
    RecoverNote(Recovery),
    FlagCorrections {
        branch_id: BranchId,
        ticket: CorrectionTicket,
        flagged: Vec<u16>,
    },
    Curate {
        branch_id: BranchId,
        update: NoteUpdate,
    },
    RecordWork {
        branch_id: BranchId,
        update: WorkUpdate,
    },
    IngestVerification {
        turn: Box<TurnInput>,
        check: Verification,
    },
    IngestTurn {
        branch_id: BranchId,
        role: TurnRole,
        authority: AuthorityTier,
        sensitivity: SensitivityTier,
        kind: BlobKind,
        #[serde(with = "hex_bytes")]
        bytes: Vec<u8>,
        entities: SmallVec<EntityId, 4>,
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
    pub(super) workspace: Workspace,
    pub(super) history: history::History,
    pub(super) notes: LivingSummary,
    // Derived at admission and restore. Search never walks the archive.
    pub(super) note_terms: BTreeMap<String, BTreeSet<String>>,
    pub(super) work: WorkState,
    pub(super) id: BranchId,
    pub(super) l3: SumTree,
    pub(super) l2: SumTree,
    pub(super) l1: SumTree,
    pub(super) l0: SumTree,
    pub(super) constraints: ConstraintRegister,
    pub(super) overlay: CausalOverlay,
    pub(super) clock: StateClock,
    pub(super) handles: HandleTable,
    pub(super) latest_resource_snapshot: BTreeMap<String, (PieceId, BlobId, HandleId)>,
    pub(super) active_tail: Vec<EphemeralTailEntry>,
    pub(super) ingested_order: Vec<BlobId>,
    pub(super) in_flight_compaction: Option<InFlightCompaction>,
    pub(super) turn_seq: u64,
}

impl BranchState {
    /// The branch id.
    pub fn id(&self) -> BranchId {
        self.id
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

    /// Turn and pin payloads in causal order, including repeated occurrences.
    /// Use [`SessionKernel::commits_since`] for identities and branch edges.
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

    pub(super) fn new(id: BranchId, tenant: TenantKey) -> Self {
        Self {
            id,
            workspace: Workspace::default(),
            history: history::History::default(),
            notes: LivingSummary::default(),
            note_terms: BTreeMap::new(),
            work: WorkState::default(),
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
    pub(super) fn referenced_blobs(&self) -> BTreeSet<BlobId> {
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
        let mut enc = CanonicalEncoder::with_version();
        self.id.encode_canonical(&mut enc);
        enc.write_option(&self.workspace.root);
        enc.write_bool(self.workspace.blocked);
        self.l3.root_hash().encode_canonical(&mut enc);
        self.l2.root_hash().encode_canonical(&mut enc);
        self.l1.root_hash().encode_canonical(&mut enc);
        self.l0.root_hash().encode_canonical(&mut enc);
        let active_cids = self.constraints.active_ids();
        enc.write_slice(&active_cids);
        self.work.commit_root(&mut enc, &self.clock);
        self.notes.commit_root(&mut enc, self);
        self.history.commit_root(&mut enc, &self.clock);
        hash_root(tenant, &enc.finish())
    }
}

/// JSON-safe snapshot of a single branch for persistent restart hydration (`compressllm-store`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchSnapshot {
    pub history: Vec<HistoryEntry>,
    pub notes: LivingSummary,
    pub work: WorkState,
    pub id: BranchId,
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
    pub latest_resource_snapshot: Vec<(String, (PieceId, BlobId, HandleId))>,
    pub active_tail: Vec<EphemeralTailEntry>,
    pub commit_root: Option<RootHash>,
    pub turn_seq: u64,
    /// A compaction job handed out but not yet completed. Kept so a replayed
    /// `CompleteCompaction` finds its job after a restore.
    pub in_flight_compaction: Option<InFlightCompaction>,
}

/// JSON-safe deterministic snapshot of `SessionKernel` state across persistent restarts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelSnapshot {
    pub journal: JournalSnapshot,
    pub snapshot_version: u16,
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


/// Host-supplied comparison of two versions of one assistant draft.
/// The handles belong to the selected branch and are ordered by creation.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DraftLink {
    #[serde(with = "notes::rendered")]
    pub earlier: HandleId,
    #[serde(with = "notes::rendered")]
    pub later: HandleId,
}

/// Read-only context selection. No options change the branch or its roll boundaries.
#[derive(Clone, Copy, Debug, Default)]
pub struct ViewOptions<'a> {
    pub focus: Option<&'a str>,
    pub ranking: Option<(&'a str, &'a crate::ranking::EvidenceRanker)>,
    pub draft_link: Option<DraftLink>,
}

