use std::sync::Arc;
use std::sync::atomic::Ordering;

use compressllm_compactors::{
    ArchivedCandidate, CompactionProfile, CompactorStage, CompositeSegmenter, ConstraintClassifier,
    EmbedderStage, FoldControllerReceipt, PrefetchDecision, PrefetchRouter, Tier0CompactorStage,
    Tier0Deterministic, ToolEvent, ToolOutcomeKind, VerifierStage, WorkNotes,
    classifier::DeterministicConstraintClassifier, ecc_stages::DeterministicEccStage,
    prefetch::DeterministicGraphRouter,
};
use compressllm_core::{
    AssembledPrompt, AuditEvent, AuthorityTier, BlobId, BlobKind, BranchId, Clock,
    CompactionFailure, ConstraintInput, DroppedBranch, Effect, EntityId, HandleId, MonotonicClock,
    OverflowObservation, PrefixCacheScheduler, RedactionReason, RollDecision, RootHash,
    SensitivityTier, SessionConfig, SessionKernel, SourceSpan, TenantKey, TokenEstimator,
    TurnInput, TurnRole, ViewOptions, WorkKind, WorkUpdate,
    algebra::VersionVector,
    align::TaggedAtom,
    diff::{UnifiedDiffResult, unified_line_diff},
    ecc::{DeterministicEcc, EccVerdict, FactoredEccReport},
    evidence,
    piece::ConstraintPiece,
};
use compressllm_store::{
    BlobStore, CtxQueryRequest, FtsIndex, GcStats, QueryMatch, QueryMode, RefStore,
    crypto::tenant_namespace, sqlite::build_query_excerpt, sqlite::fuse_rrf_lists,
    sqlite::fuse_rrf_matches,
};
use smallvec::SmallVec;
use tokio::sync::Mutex;
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

use crate::audit::{
    AuditLog, MetricsSnapshot, RuntimeMetrics, TurnAuditRecord, compute_assembled_hash,
};
use crate::error::RuntimeError;
use crate::persist::{self, Persist};
use crate::personas::{PersonaPreset, RuntimeConfig, RuntimePolicy};
use crate::providers::{KvCacheSimulator, ProviderWireOutput, render_for_profile};
use crate::scope::{PromotedFact, Scope, ScopeStore};
use crate::surface::{CtxReadArgs, CtxSearchArgs, RecallArgs, tool_definitions};
use compressllm_core::ranking::EvidenceRanker;

#[derive(Clone, Debug)]
pub struct RenderedTurn {
    model: String,
    pub turn_seq: u64,
    pub assembled: AssembledPrompt,
    pub wire: ProviderWireOutput,
    pub audit: TurnAuditRecord,
}

/// Opt-in cost policy for two views of one session. Prices are relative to
/// full-price input and requests includes the current request.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct CachePolicy {
    pub compact_tokens: u64,
    pub cached_price_bps: u16,
    pub requests: u16,
}

/// Verified outcome of folding a child subtrajectory branch back into its parent branch's `L0`
/// without mutating any existing parent prefix block.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SubtrajectoryFoldResult {
    pub child_branch: BranchId,
    pub parent_handle: HandleId,
    pub receipt: FoldControllerReceipt,
    pub ecc_report: FactoredEccReport,
    pub summary_text: String,
    pub verified: bool,
    pub parent_prefix_unchanged: bool,
}

/// Result of a bounded, sensitivity-filtered out-of-window map pass over archived branch atoms.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CtxMapResult {
    pub scanned_atoms: usize,
    pub matched_atoms: usize,
    pub blocked_by_sensitivity: usize,
    pub matches: Vec<String>,
    pub truncated: bool,
}

// Keep a single bounded window. A branch or model switch starts cold.
#[derive(Default)]
struct ConfirmedCache {
    scope: Option<(BranchId, String)>,
    simulator: KvCacheSimulator,
}

impl ConfirmedCache {
    fn matches(&self, branch: BranchId, model: &str) -> bool {
        self.scope
            .as_ref()
            .is_some_and(|(b, m)| *b == branch && m == model)
    }
}

pub struct ContextSessionBuilder<S> {
    store: Arc<S>,
    config: SessionConfig,
    policy: RuntimePolicy,
    compactor: Option<Arc<dyn CompactorStage>>,
    verifier: Option<Arc<dyn VerifierStage>>,
    prefetch_router: Option<Arc<dyn PrefetchRouter>>,
    classifier: Option<Arc<dyn ConstraintClassifier>>,
    embedder: Option<Arc<dyn EmbedderStage>>,
    estimator: Option<Arc<dyn TokenEstimator>>,
    scopes: Option<ScopeStore>,
    clock: Option<Arc<dyn Clock>>,
    ranker: Option<EvidenceRanker>,
    cache_policy: Option<CachePolicy>,
    prefix_scheduler: Option<PrefixCacheScheduler>,
    compaction_profile: Option<CompactionProfile>,
}

impl<S: BlobStore + RefStore + FtsIndex + 'static> ContextSessionBuilder<S> {
    pub fn new(store: Arc<S>, config: SessionConfig, policy: RuntimePolicy) -> Self {
        Self {
            store,
            config,
            policy,
            compactor: None,
            verifier: None,
            prefetch_router: None,
            classifier: None,
            embedder: None,
            estimator: None,
            scopes: None,
            clock: None,
            ranker: None,
            cache_policy: None,
            prefix_scheduler: None,
            compaction_profile: None,
        }
    }

    pub fn from_persona(
        store: Arc<S>,
        preset: PersonaPreset,
        tenant: TenantKey,
        session_tag: impl Into<String>,
    ) -> Self {
        let (config, policy) = RuntimeConfig::from_persona(preset, tenant, session_tag);
        Self::new(store, config, policy)
    }

    pub fn with_ranker(mut self, ranker: EvidenceRanker) -> Self {
        self.ranker = Some(ranker);
        self
    }

    pub fn with_cache_policy(mut self, policy: CachePolicy) -> Self {
        self.cache_policy = Some(policy);
        self
    }

    /// Configures the potential-filtered prefix cache scheduler used by
    /// [`ContextSession::evaluate_roll_decision`].
    pub fn with_prefix_scheduler(mut self, scheduler: PrefixCacheScheduler) -> Self {
        self.prefix_scheduler = Some(scheduler);
        self
    }

    /// Configures the domain [`CompactionProfile`] associated with this session.
    pub fn with_compaction_profile(mut self, profile: CompactionProfile) -> Self {
        self.compaction_profile = Some(profile);
        self
    }

    pub fn with_compactor(mut self, compactor: Arc<dyn CompactorStage>) -> Self {
        self.compactor = Some(compactor);
        self
    }

    pub fn with_verifier(mut self, verifier: Arc<dyn VerifierStage>) -> Self {
        self.verifier = Some(verifier);
        self
    }

    pub fn with_prefetch_router(mut self, router: Arc<dyn PrefetchRouter>) -> Self {
        self.prefetch_router = Some(router);
        self
    }

    pub fn with_classifier(mut self, classifier: Arc<dyn ConstraintClassifier>) -> Self {
        self.classifier = Some(classifier);
        self
    }

    pub fn with_embedder(mut self, embedder: Arc<dyn EmbedderStage>) -> Self {
        self.embedder = Some(embedder);
        self
    }

    pub fn with_estimator(mut self, estimator: Arc<dyn TokenEstimator>) -> Self {
        self.estimator = Some(estimator);
        self
    }

    /// Supplies the clock used for blob timestamps, retention expiry and GC grace. Defaults to
    /// the system clock, made strictly increasing.
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    pub fn with_scope_store(mut self, scopes: ScopeStore) -> Self {
        self.scopes = Some(scopes);
        self
    }

    pub fn token_budget(&self) -> &compressllm_core::TokenBudget {
        &self.config.budget
    }

    pub fn with_token_budget(mut self, budget: compressllm_core::TokenBudget) -> Self {
        self.config.budget = budget;
        self
    }

    /// Validates the config and assembles the session. Nothing is read from the store yet.
    pub fn build(self) -> Result<ContextSession<S>, RuntimeError> {
        self.build_with_anchor(BranchId::MAIN)
    }

    fn build_with_anchor(self, anchor: BranchId) -> Result<ContextSession<S>, RuntimeError> {
        self.policy.validate()?;
        if self.cache_policy.is_some_and(|p| {
            p.cached_price_bps > 10_000 || p.requests == 0 || p.compact_tokens == 0
        }) {
            return Err(compressllm_core::KernelError::InvalidConfig(
                "invalid cache policy".into(),
            )
            .into());
        }
        let estimator = match self.estimator {
            Some(e) => e,
            None => self.policy.estimator.build()?,
        };
        let tier0 =
            Tier0Deterministic::new(self.policy.scrub_mode, self.config.externalize_above_tokens);
        let default_router: Arc<dyn PrefetchRouter> = if self.policy.auto_prefetch {
            Arc::new(DeterministicGraphRouter::mode0_auto_mount())
        } else {
            Arc::new(DeterministicGraphRouter::default())
        };

        let session_tag = self.config.session_tag.clone();
        let mut kernel = SessionKernel::new(self.config)?;
        kernel.enable_event_log();
        let clock = self
            .clock
            .unwrap_or_else(|| Arc::new(MonotonicClock::system()));
        let persist = Arc::new(Persist::new(
            clock,
            anchor,
            &session_tag,
            self.policy.persistence.clone(),
        ));
        Ok(ContextSession {
            store: self.store,
            ranker: self.ranker,
            cache_policy: self.cache_policy,
            prefix_scheduler: Arc::new(Mutex::new(self.prefix_scheduler.unwrap_or_default())),
            compaction_profile: self.compaction_profile.unwrap_or_default(),
            cache: Mutex::default(),
            persist,
            kernel: Arc::new(Mutex::new(kernel)),
            audit_log: Arc::new(Mutex::new(AuditLog::new())),
            metrics: RuntimeMetrics::new(),
            scopes: self.scopes.unwrap_or_default(),
            policy: self.policy,
            tier0,
            compactor: self
                .compactor
                .unwrap_or_else(|| Arc::new(Tier0CompactorStage::default())),
            verifier: self
                .verifier
                .unwrap_or_else(|| Arc::new(DeterministicEccStage)),
            prefetch_router: self.prefetch_router.unwrap_or(default_router),
            classifier: self
                .classifier
                .unwrap_or_else(|| Arc::new(DeterministicConstraintClassifier)),
            embedder: self.embedder,
            estimator,
            bg_tasks: Arc::new(Mutex::new(Vec::new())),
            recent_audit_events: Arc::new(Mutex::new(Vec::new())),
        })
    }

    /// Hydrates an existing session (branch topology, snapshots, scopes, and audit log) from `store`
    /// if a checkpoint exists for `branch_id`, or creates a fresh session cleanly.
    pub async fn open_or_create(
        self,
        branch_id: BranchId,
    ) -> Result<ContextSession<S>, RuntimeError> {
        let session = self.build_with_anchor(branch_id)?;
        let (tenant, session_tag) = {
            let k = session.kernel.lock().await;
            (k.config().tenant.clone(), k.config().session_tag.clone())
        };

        if let Some(scope_bytes) = session.store.get_state_kv(&tenant, "scopes:v1").await?
            && let Ok(facts) = serde_json::from_slice::<Vec<PromotedFact>>(&scope_bytes)
        {
            session.scopes.import_facts(&tenant, facts)?;
        }

        let audit_key = format!("audit:{session_tag}");
        if let Some(audit_bytes) = session.store.get_state_kv(&tenant, &audit_key).await?
            && let Ok(records) = serde_json::from_slice::<Vec<TurnAuditRecord>>(&audit_bytes)
        {
            let mut log = session.audit_log.lock().await;
            log.import_records(records);
        }

        if let Some(resumed) = persist::resume(
            &*session.store,
            &tenant,
            session.persist.stream,
            session.estimator.as_ref(),
        )
        .await?
        {
            let mut restored = resumed.kernel;
            {
                let mut log = session.audit_log.lock().await;
                log.import_records(resumed.audit);
            }
            if !resumed.scopes.is_empty() {
                session.scopes.import_facts(&tenant, resumed.scopes)?;
            }
            // Pull back the payloads of blobs the live prompt still cites.
            for bid in restored.missing_hot_blobs() {
                let raw = session.store.get_blob(&tenant, bid).await?;
                restored.hydrate_blob_payload(bid, raw.to_vec(), session.estimator.as_ref())?;
            }
            // Audit records of a branch that was dropped after they were written do not come back.
            session
                .audit_log
                .lock()
                .await
                .retain_branches(|b| restored.branches().contains_key(&b));
            restored.enable_event_log();
            let jobs = restored.in_flight_jobs();
            *session.kernel.lock().await = restored;
            {
                let mut io = session.persist.io.lock().await;
                io.head = Some(resumed.head);
                io.last_seq = resumed.last_seq;
                io.max_seen_seq = resumed.max_seen_seq;
                io.ingests_since_snapshot = resumed.replayed_ingests;
                io.last_snapshot_bytes = resumed.snapshot_bytes;
                io.log_bytes_since_snapshot = resumed.replayed_log_bytes;
            }
            // Jobs that were running when the process stopped have no worker any more.
            for job in jobs {
                session.dispatch_compaction_job(job).await;
            }
            if resumed.log_truncated {
                // Replace a damaged log tail with a clean snapshot straight away.
                session.snapshot_now().await?;
            }
        }

        Ok(session)
    }
}

/// Asynchronous runtime driver wrapping `SessionKernel`, `compressllm-store`, BYOC compactors/ECC,
/// explicit cross-session scopes, provider KV-cache renderers, and forensic replay.
pub struct ContextSession<S> {
    pub store: Arc<S>,
    ranker: Option<EvidenceRanker>,
    cache_policy: Option<CachePolicy>,
    prefix_scheduler: Arc<Mutex<PrefixCacheScheduler>>,
    compaction_profile: CompactionProfile,
    cache: Mutex<ConfirmedCache>,
    persist: Arc<Persist>,
    pub kernel: Arc<Mutex<SessionKernel>>,
    pub audit_log: Arc<Mutex<AuditLog>>,
    pub metrics: Arc<RuntimeMetrics>,
    pub scopes: ScopeStore,
    pub policy: RuntimePolicy,
    pub tier0: Tier0Deterministic,
    pub compactor: Arc<dyn CompactorStage>,
    pub verifier: Arc<dyn VerifierStage>,
    pub prefetch_router: Arc<dyn PrefetchRouter>,
    pub classifier: Arc<dyn ConstraintClassifier>,
    pub embedder: Option<Arc<dyn EmbedderStage>>,
    pub estimator: Arc<dyn TokenEstimator>,
    bg_tasks: Arc<Mutex<Vec<JoinHandle<()>>>>,
    recent_audit_events: Arc<Mutex<Vec<AuditEvent>>>,
}

impl<S: BlobStore + RefStore + FtsIndex + 'static> ContextSession<S> {
    /// Ingests a turn stamped with the session clock. Use [`Self::ingest_turn`] to supply the
    /// timestamp yourself (replays, imports).
    #[allow(clippy::too_many_arguments)]
    pub async fn ingest_turn_now(
        &self,
        branch_id: BranchId,
        role: TurnRole,
        authority: AuthorityTier,
        sensitivity: SensitivityTier,
        kind: BlobKind,
        bytes: Vec<u8>,
        entities: SmallVec<EntityId, 4>,
    ) -> Result<(), RuntimeError> {
        self.ingest_turn(
            branch_id,
            role,
            authority,
            sensitivity,
            kind,
            bytes,
            entities,
            self.now_ns(),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn ingest_turn(
        &self,
        branch_id: BranchId,
        role: TurnRole,
        authority: AuthorityTier,
        sensitivity: SensitivityTier,
        kind: BlobKind,
        bytes: Vec<u8>,
        entities: SmallVec<EntityId, 4>,
        timestamp_ns: u64,
    ) -> Result<(), RuntimeError> {
        let input = TurnInput::new(branch_id, role, kind, bytes, timestamp_ns)
            .with_authority(authority)
            .with_sensitivity(sensitivity)
            .with_entities(entities);
        self.ingest_input(input, None).await.map(|_| ())
    }

    /// A separate retrieval budget, excluding any surrounding provider prompt.
    pub async fn search_history(
        &self,
        branch: BranchId,
        query: &str,
        max_tokens: u64,
    ) -> Result<compressllm_core::EvidenceView, RuntimeError> {
        Ok(self.kernel.lock().await.search_history(
            branch,
            query,
            max_tokens,
            self.estimator.as_ref(),
        )?)
    }

    /// Independent review of complete user turns omitted from the working view.
    pub async fn recovery_offer(
        &self,
        branch: BranchId,
        query: &str,
        max_tokens: u64,
    ) -> Result<compressllm_core::RecoveryOffer, RuntimeError> {
        Ok(self.kernel.lock().await.recovery_offer(
            branch,
            query,
            max_tokens,
            self.estimator.as_ref(),
        )?)
    }

    /// Publish one host-reviewed repair against the original branch revision.
    pub async fn recover_note(
        &self,
        repair: compressllm_core::Recovery,
    ) -> Result<(), RuntimeError> {
        let _gate = self.persist.lock_branch(repair.ticket.branch).await;
        self.kernel.lock().await.recover_note(repair)?;
        self.persist_checkpoint().await?;
        Ok(())
    }

    /// Read the entire decision packet under one kernel lock.
    pub async fn decision_evidence(
        &self,
        branch: BranchId,
        request: &compressllm_core::DecisionRequest,
        max_tokens: u64,
    ) -> Result<compressllm_core::DecisionView, RuntimeError> {
        Ok(self.kernel.lock().await.decision_evidence(
            branch,
            request,
            max_tokens,
            self.estimator.as_ref(),
        )?)
    }

    /// Reopen the original turns for host-authorized review under one kernel lock.
    pub async fn review_decision(
        &self,
        branch: BranchId,
        request: &compressllm_core::DecisionRequest,
        evidence: compressllm_core::HandleId,
        max_tokens: u64,
    ) -> Result<compressllm_core::DecisionView, RuntimeError> {
        Ok(self.kernel.lock().await.review_decision(
            branch,
            request,
            evidence,
            max_tokens,
            self.estimator.as_ref(),
        )?)
    }

    /// Derive a reviewable draft from the original user rule. No policy is installed.
    pub async fn extract_conditions(
        &self,
        branch: BranchId,
        request: &compressllm_core::ConditionRequest,
        proposal: Option<&[compressllm_core::FieldCondition]>,
    ) -> Result<compressllm_core::ConditionDraft, RuntimeError> {
        Ok(self
            .kernel
            .lock()
            .await
            .extract_conditions(branch, request, proposal)?)
    }

    /// Check host conditions against the original sources under one kernel lock.
    pub async fn verify_decision(
        &self,
        branch: BranchId,
        request: &compressllm_core::DecisionRequest,
        guard: &compressllm_core::DecisionGuard,
    ) -> Result<compressllm_core::DecisionVerdict, RuntimeError> {
        Ok(self
            .kernel
            .lock()
            .await
            .verify_decision(branch, request, guard)?)
    }

    /// Numbered source excerpts after the normal ingestion scrubber.
    pub async fn note_offer(
        &self,
        branch: BranchId,
    ) -> Result<compressllm_core::NoteOffer, RuntimeError> {
        Ok(self.kernel.lock().await.note_offer(branch)?)
    }

    pub async fn note_index(
        &self,
        branch: BranchId,
    ) -> Result<Vec<compressllm_core::NoteRef>, RuntimeError> {
        Ok(self.kernel.lock().await.note_index(branch)?)
    }

    /// Read the held rule, its amendments and prerequisites for host review.
    pub async fn amendment_evidence(
        &self,
        branch: BranchId,
        request: &compressllm_core::AmendmentRequest,
        max_tokens: u64,
    ) -> Result<compressllm_core::AmendmentView, RuntimeError> {
        Ok(self.kernel.lock().await.amendment_evidence(
            branch,
            request,
            max_tokens,
            self.estimator.as_ref(),
        )?)
    }

    /// Gather visible prior user excerpts for the latest user turn.
    pub async fn correction_offer(
        &self,
        branch: BranchId,
    ) -> Result<compressllm_core::CorrectionOffer, RuntimeError> {
        Ok(self.kernel.lock().await.correction_offer(branch)?)
    }

    /// Validate the original offer and persist any resulting holds before returning.
    pub async fn flag_corrections(
        &self,
        branch: BranchId,
        ticket: compressllm_core::CorrectionTicket,
        flagged: Vec<u16>,
    ) -> Result<(), RuntimeError> {
        let _gate = self.persist.lock_branch(branch).await;
        let changed = !flagged.is_empty();
        self.kernel
            .lock()
            .await
            .flag_corrections(branch, ticket, flagged)?;
        if changed {
            self.persist_checkpoint().await?;
        }
        Ok(())
    }

    /// Bind untrusted links to the host's offer before ingesting the agent reply.
    pub async fn curate_inline(
        &self,
        branch: BranchId,
        offer: &compressllm_core::NoteOffer,
        links: Vec<compressllm_core::InlineNote>,
    ) -> Result<(), RuntimeError> {
        let _gate = self.persist.lock_branch(branch).await;
        self.kernel.lock().await.curate_inline(
            branch,
            offer.source,
            offer.revision,
            links,
            self.estimator.as_ref(),
        )?;
        self.persist_checkpoint().await?;
        Ok(())
    }

    /// Capture before dispatching a tool that supplies a decision or verification.
    pub async fn workspace_revision(
        &self,
        branch: BranchId,
    ) -> Result<compressllm_core::WorkspaceRevision, RuntimeError> {
        Ok(self
            .kernel
            .lock()
            .await
            .branch(branch)?
            .workspace_revision())
    }

    /// Read the expected parent before executing a host tool.
    pub async fn commit_head(
        &self,
        branch: BranchId,
    ) -> Result<compressllm_core::CommitHead, RuntimeError> {
        Ok(self.kernel.lock().await.branch(branch)?.commit_head())
    }

    /// Locate a proposed nonempty literal before dispatching an external edit.
    pub async fn check_anchor(
        &self,
        expected: compressllm_core::CommitHead,
        path: &str,
        old: &str,
    ) -> Result<compressllm_core::AnchorMatch, RuntimeError> {
        Ok(self.kernel.lock().await.check_anchor(expected, path, old)?)
    }

    /// Read complete first-parent edit batches using this session's estimator.
    pub async fn workspace_delta(
        &self,
        branch: BranchId,
        after: u64,
        max_tokens: u64,
    ) -> Result<compressllm_core::WorkspaceDelta, RuntimeError> {
        Ok(self.kernel.lock().await.workspace_delta(
            branch,
            after,
            max_tokens,
            self.estimator.as_ref(),
        )?)
    }

    /// Commit a trusted receipt in the same durable stream as turns. Inputs
    /// must already be scrubbed. On I/O failure retry the identical batch.
    pub async fn commit_edits(
        &self,
        batch: compressllm_core::EditBatch,
    ) -> Result<compressllm_core::CommitHead, RuntimeError> {
        let _gate = self.persist.lock_branch(batch.expected.branch).await;
        let head = self.kernel.lock().await.commit_edits(batch)?;
        self.persist_checkpoint().await?;
        Ok(head)
    }

    /// Commit a host note update before ingesting the next turn.
    pub async fn curate(
        &self,
        branch: BranchId,
        update: compressllm_core::NoteUpdate,
    ) -> Result<(), RuntimeError> {
        let _gate = self.persist.lock_branch(branch).await;
        self.kernel
            .lock()
            .await
            .curate(branch, update, self.estimator.as_ref())?;
        self.persist_checkpoint().await?;
        Ok(())
    }

    /// Ingest a turn and attach host-supplied state under the same branch lock.
    /// A stale verification returns StaleVerification after retaining the turn as history.
    pub async fn ingest_work(
        &self,
        input: TurnInput,
        key: String,
        kind: WorkKind,
        depends_on: Vec<EntityId>,
    ) -> Result<HandleId, RuntimeError> {
        WorkUpdate::validate(&key, &kind, depends_on.len())?;
        if input.role == TurnRole::System {
            return Err(compressllm_core::KernelError::InvalidConfig(
                "use pin_constraint for system instructions".into(),
            )
            .into());
        }
        self.ingest_input(input, Some((key, kind, depends_on)))
            .await?
            .ok_or_else(|| {
                compressllm_core::KernelError::InvalidSpan("turn has no handle".into()).into()
            })
    }

    async fn ingest_input(
        &self,
        input: TurnInput,
        work: Option<(String, WorkKind, Vec<EntityId>)>,
    ) -> Result<Option<HandleId>, RuntimeError> {
        let branch_id = input.branch_id;
        // One ingest at a time per branch: the turn this ingest is indexed under must be the turn
        // the kernel assigns, so nothing else may ingest on the branch in between.
        let branch_gate = self.persist.lock_branch(branch_id).await;
        let (tenant, page_limit, next_turn_est) = {
            let k = self.kernel.lock().await;
            let b = k.branch(branch_id)?;
            if matches!(work, Some((_, WorkKind::Verification { .. }, _))) {
                k.validate_verification_source(&input)?;
            }
            (
                k.config().tenant.clone(),
                k.config().budget.page_token_limit,
                b.turn_seq().saturating_add(1),
            )
        };

        let TurnInput {
            role,
            authority,
            sensitivity,
            kind,
            bytes,
            entities,
            timestamp_ns,
            ..
        } = input;
        let scrub = self.tier0.scrubber.scan_and_apply(&bytes, sensitivity);
        let stored_bytes = scrub.bytes;
        let eff_sensitivity = scrub.effective_sensitivity;

        // Persist encrypted blob & index atoms cleanly OUTSIDE kernel lock
        let blob_id = self
            .store
            .put_blob(&tenant, &kind, &stored_bytes, self.persist.clock.now_ns())
            .await?;
        let atoms = self.tier0.segment(
            blob_id,
            &kind,
            &stored_bytes,
            page_limit,
            self.estimator.as_ref(),
        );
        self.store
            .index_atoms(&tenant, branch_id, next_turn_est, blob_id, &atoms)
            .await?;

        if self.policy.auto_embed_on_ingest
            && let Some(emb) = &self.embedder
            && eff_sensitivity.can_egress_to(emb.max_allowed_sensitivity())
            && !atoms.is_empty()
        {
            let texts: Vec<String> = atoms.iter().map(|a| a.text.clone()).collect();
            match emb.embed_documents(&texts).await {
                Ok(vecs) if vecs.len() == atoms.len() => {
                    let pairs: Vec<(compressllm_core::AtomId, Vec<f32>)> = atoms
                        .iter()
                        .zip(vecs)
                        .map(|(a, v)| (a.atom_id, v))
                        .collect();
                    if let Err(e) = self
                        .store
                        .index_atom_embeddings(&tenant, branch_id, next_turn_est, blob_id, &pairs)
                        .await
                    {
                        warn!(error = %e, "non-fatal embedding persistence failure");
                    }
                }
                Ok(vecs) => {
                    warn!(
                        expected = atoms.len(),
                        got = vecs.len(),
                        "embedder returned unexpected vector count; keeping I8 liveness"
                    );
                }
                Err(e) => {
                    warn!(error = ?e, "non-fatal embedder outage during ingest; keeping I8 liveness");
                }
            }
        }

        let (effects, audit_events, classifier_sensitivity, handle) = {
            let mut k = self.kernel.lock().await;
            let turn = TurnInput::new(branch_id, role, kind, stored_bytes, timestamp_ns)
                .with_authority(authority)
                .with_sensitivity(eff_sensitivity)
                .with_entities(entities);
            let (out, work, stale) = match work {
                Some((key, WorkKind::Verification { revision, passed }, depends_on)) => {
                    let check = compressllm_core::Verification {
                        key,
                        revision,
                        passed,
                        depends_on,
                    };
                    let out = k.ingest_verification(turn, check, self.estimator.as_ref())?;
                    let stale = out.stale_verification();
                    (out, None, stale)
                }
                other => (k.ingest_turn(turn, self.estimator.as_ref())?, other, false),
            };
            // Compute the label under the same lock as the isolated input. Rules can
            // change while persistence and other branch operations are in progress.
            let classifier_sensitivity =
                if role == TurnRole::User && authority == AuthorityTier::User {
                    k.branch(branch_id)?
                        .constraints()
                        .active_constraints()
                        .filter(|c| !k.redacted_blobs().contains(&c.span.blob_id))
                        .fold(eff_sensitivity, |tier, c| tier.join(c.sensitivity))
                } else {
                    eff_sensitivity
                };
            let handle = k.branch(branch_id)?.latest_handle();
            // Even a rejected annotation has an ingested source. Persist that
            // turn and process its effects before returning the annotation error.
            let annotation = if stale {
                Err(compressllm_core::KernelError::StaleVerification)
            } else if let (Some((key, kind, depends_on)), Some(source)) = (work, handle) {
                k.record_work(
                    branch_id,
                    WorkUpdate {
                        key,
                        source,
                        kind,
                        depends_on,
                    },
                )
            } else {
                Ok(())
            };
            (
                out.effects,
                out.audit_events,
                classifier_sensitivity,
                annotation.map(|()| handle),
            )
        };

        self.record_audit_events(&audit_events).await;
        self.persist_checkpoint().await?;
        drop(branch_gate);

        for eff in effects {
            match eff {
                Effect::RunConstraintClassifier {
                    branch_id,
                    isolated_input,
                    ..
                } => {
                    let stage_limit = self.classifier.max_allowed_sensitivity();
                    let classifier: &dyn ConstraintClassifier =
                        if classifier_sensitivity.can_egress_to(stage_limit) {
                            self.classifier.as_ref()
                        } else {
                            self.record_audit_events(&[AuditEvent::EgressBlocked {
                                branch_id,
                                data_sensitivity: classifier_sensitivity,
                                stage_limit,
                                fallback: "DeterministicConstraintClassifier".into(),
                            }])
                            .await;
                            &DeterministicConstraintClassifier
                        };
                    if let Ok(class) = classifier.classify(&isolated_input).await
                        && let Some(rule_text) = class.new_rule
                        && !rule_text.trim().is_empty()
                        && isolated_input
                            .new_user_turn_verbatim
                            .contains(rule_text.trim())
                        && class.supersedes.is_none_or(|id| {
                            isolated_input
                                .active_constraints
                                .iter()
                                .any(|(cid, _, tier)| *cid == id && *tier == AuthorityTier::User)
                        })
                    {
                        {
                            let mut k = self.kernel.lock().await;
                            let mut rule = ConstraintInput::new(
                                branch_id,
                                AuthorityTier::User,
                                rule_text,
                                timestamp_ns,
                            )
                            .with_sensitivity(eff_sensitivity);
                            rule.supersede_id = class.supersedes;
                            k.pin_constraint(rule, self.estimator.as_ref())?;
                        }
                        self.persist_checkpoint().await?;
                    }
                }
                Effect::RunCompactionJob(job) => {
                    self.dispatch_compaction_job(*job).await;
                }
                Effect::RunEccCheck { .. } => {}
                _ => {}
            }
        }

        Ok(handle?)
    }

    async fn dispatch_compaction_job(&self, job: compressllm_core::CompactionJob) {
        let run = Self::execute_compaction_job(
            job,
            Arc::clone(&self.store),
            Arc::clone(&self.kernel),
            Arc::clone(&self.audit_log),
            self.scopes.clone(),
            Arc::clone(&self.persist),
            Arc::clone(&self.metrics),
            Arc::clone(&self.recent_audit_events),
            Arc::clone(&self.compactor),
            Arc::clone(&self.verifier),
            Arc::clone(&self.estimator),
            self.policy.enable_llm_ecc,
        );
        if self.policy.sync_compaction {
            run.await;
        } else {
            let mut tasks = self.bg_tasks.lock().await;
            tasks.retain(|task| !task.is_finished());
            tasks.push(tokio::spawn(run));
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_compaction_job(
        job: compressllm_core::CompactionJob,
        store: Arc<S>,
        kernel: Arc<Mutex<SessionKernel>>,
        audit_log: Arc<Mutex<AuditLog>>,
        scopes: ScopeStore,
        persist: Arc<Persist>,
        metrics: Arc<RuntimeMetrics>,
        recent_audit: Arc<Mutex<Vec<AuditEvent>>>,
        compactor: Arc<dyn CompactorStage>,
        verifier: Arc<dyn VerifierStage>,
        estimator: Arc<dyn TokenEstimator>,
        enable_llm_ecc: bool,
    ) {
        // Completing a soft roll can schedule the next one if turns arrived in
        // the meantime. Drain that work here instead of stranding an in-flight job.
        let mut pending = Some(job);
        while let Some(job) = pending.take() {
            let draft_res = if !job.prior.is_empty()
                && !kernel
                    .lock()
                    .await
                    .prior_is_current(&job, estimator.as_ref())
            {
                Err(CompactionFailure::SafetyRefusal)
            } else if job
                .max_sensitivity
                .can_egress_to(compactor.max_allowed_sensitivity())
            {
                compactor.compact(&job).await
            } else {
                warn!(
                    sensitivity = %job.max_sensitivity,
                    stage_limit = %compactor.max_allowed_sensitivity(),
                    "blocking external compaction egress by SensitivityTier"
                );
                Err(CompactionFailure::SafetyRefusal)
            };

            let (effects, audits, active_constraints) = {
                let mut k = kernel.lock().await;
                let Ok(out) = k.complete_compaction(job.job_id, draft_res, estimator.as_ref())
                else {
                    return;
                };
                let stage_limit = verifier
                    .max_allowed_sensitivity()
                    .min(k.config().verifier_stage_max_sensitivity);
                let constraints: Vec<ConstraintPiece> = k
                    .branch(job.branch_id)
                    .map(|b| {
                        b.constraints()
                            .active_constraints()
                            .filter(|c| {
                                c.sensitivity.can_egress_to(stage_limit)
                                    && !k.redacted_blobs().contains(&c.span.blob_id)
                            })
                            .cloned()
                            .collect()
                    })
                    .unwrap_or_default();
                (out.effects, out.audit_events, constraints)
            };

            for ev in &audits {
                metrics.record_audit_event(ev);
            }
            {
                let mut r = recent_audit.lock().await;
                r.extend(audits);
            }

            for eff in effects {
                if let Effect::RunCompactionJob(next) = eff {
                    pending = Some(*next);
                    continue;
                }
                if let Effect::RunEccCheck {
                    branch_id,
                    candidate_piece_id,
                    raw_atoms,
                    candidate_text,
                    max_sensitivity,
                    ..
                } = eff
                {
                    if !enable_llm_ecc
                        || !max_sensitivity.can_egress_to(verifier.max_allowed_sensitivity())
                    {
                        continue;
                    }
                    let syn = verifier
                        .verify(&raw_atoms, &candidate_text, &active_constraints)
                        .await;
                    let ecc_audits = {
                        let mut k = kernel.lock().await;
                        let Ok(out) =
                            k.complete_ecc(branch_id, candidate_piece_id, syn, estimator.as_ref())
                        else {
                            continue;
                        };
                        out.audit_events
                    };
                    for ev in &ecc_audits {
                        metrics.record_audit_event(ev);
                    }
                    let mut r = recent_audit.lock().await;
                    r.extend(ecc_audits);
                }
            }

            {
                let mut k = kernel.lock().await;
                let _ = k.evict_cold_blob_payloads();
            }
            if let Err(error) =
                persist::persist(&*store, &kernel, &audit_log, &scopes, &persist, false).await
            {
                warn!(%error, "compaction checkpoint could not be written");
            }
        }
    }

    /// Writes what changed since the last call: new events go to the append-only log, and a full
    /// snapshot is written when one is due (turn cadence, compaction, redaction). Returns the root
    /// hash of the current snapshot.
    pub async fn persist_checkpoint(&self) -> Result<RootHash, RuntimeError> {
        persist::persist(
            &*self.store,
            &self.kernel,
            &self.audit_log,
            &self.scopes,
            &self.persist,
            false,
        )
        .await
    }

    /// Writes a full snapshot now, whatever the cadence, and drops the log records it covers.
    /// What persistence has written during this session: snapshot and log byte totals.
    pub async fn persist_stats(&self) -> crate::persist::PersistStats {
        self.persist.io.lock().await.stats
    }

    pub async fn snapshot_now(&self) -> Result<RootHash, RuntimeError> {
        persist::persist(
            &*self.store,
            &self.kernel,
            &self.audit_log,
            &self.scopes,
            &self.persist,
            true,
        )
        .await
    }

    /// Waits for background compactions, then writes a final snapshot. Call before dropping a
    /// session that should resume without replaying the log.
    pub async fn shutdown(&self) -> Result<RootHash, RuntimeError> {
        self.flush_background_tasks().await;
        self.snapshot_now().await
    }

    /// Snapshots, then sweeps the store: expired heads go, and so does everything unreachable
    /// from a live head that is older than the grace period. Also runs on a schedule.
    pub async fn run_gc(&self) -> Result<GcStats, RuntimeError> {
        persist::run_gc(
            &*self.store,
            &self.kernel,
            &self.audit_log,
            &self.scopes,
            &self.persist,
        )
        .await
    }

    /// The session clock: real time (strictly increasing) unless the host injected its own. Use it
    /// to stamp turns when the host has no timestamp of its own.
    pub fn now_ns(&self) -> u64 {
        self.persist.clock.now_ns()
    }

    /// Deletes a branch for good: the kernel forgets it (and the blobs only it referenced), its
    /// search, embedding and entity rows leave the store, and so do its audit records.
    ///
    /// The drop is written to the event log like any other event, so a resume replays it. The
    /// store sweeps the released blobs on its next GC after the next snapshot, once the grace
    /// period has passed ([`Self::run_gc`] snapshots first). Refused (as a kernel error) for the
    /// main branch and for a branch with a compaction in flight. If clearing the store's index
    /// rows fails the branch is still gone; the failure is logged and the rows linger until the
    /// store is rebuilt.
    pub async fn drop_branch(&self, branch_id: BranchId) -> Result<DroppedBranch, RuntimeError> {
        // No ingest may be mid-way on the branch while it goes.
        let gate = self.persist.lock_branch(branch_id).await;
        let (dropped, tenant) = {
            let mut k = self.kernel.lock().await;
            let tenant = k.tenant().clone();
            (k.drop_branch(branch_id)?, tenant)
        };
        drop(gate);
        self.persist.forget_branch(branch_id);
        self.audit_log.lock().await.forget_branch(branch_id);
        self.record_audit_events(&dropped.audit_events).await;
        if let Err(e) = self.store.purge_branch_index(&tenant, branch_id).await {
            warn!(error = %e, branch = branch_id.0, "could not clear a dropped branch's index rows");
        }
        Ok(dropped)
    }

    /// Evicts cold blob byte buffers and atoms from `SessionKernel` memory (keeping encrypted blobs in `store`).
    pub async fn evict_cold_blobs(&self) -> usize {
        let mut k = self.kernel.lock().await;
        k.evict_cold_blob_payloads()
    }

    /// Reconstructs raw ingested bytes for `branch_id` losslessly, hydrating any evicted cold blobs from `store`.
    pub async fn reconstruct_raw(&self, branch_id: BranchId) -> Result<Vec<u8>, RuntimeError> {
        let (tenant, missing) = {
            let k = self.kernel.lock().await;
            (
                k.config().tenant.clone(),
                k.evicted_blobs_for_branch(branch_id)?,
            )
        };
        for blob_id in missing {
            let raw = self.store.get_blob(&tenant, blob_id).await?;
            let mut k = self.kernel.lock().await;
            k.hydrate_blob_payload(blob_id, raw.to_vec(), self.estimator.as_ref())?;
        }
        let k = self.kernel.lock().await;
        Ok(k.reconstruct_raw(branch_id)?)
    }

    async fn ensure_handle_hydrated(
        &self,
        branch_id: BranchId,
        handle: HandleId,
    ) -> Result<(), RuntimeError> {
        let (tenant, missing) = {
            let k = self.kernel.lock().await;
            (
                k.config().tenant.clone(),
                k.evicted_blobs_for_handle(branch_id, handle)?,
            )
        };
        for blob_id in missing {
            let raw = self.store.get_blob(&tenant, blob_id).await?;
            let mut k = self.kernel.lock().await;
            k.hydrate_blob_payload(blob_id, raw.to_vec(), self.estimator.as_ref())?;
        }
        Ok(())
    }

    async fn record_audit_events(&self, events: &[AuditEvent]) {
        for ev in events {
            self.metrics.record_audit_event(ev);
        }
        let mut guard = self.recent_audit_events.lock().await;
        guard.extend(events.iter().cloned());
    }

    pub async fn flush_background_tasks(&self) {
        let tasks: Vec<JoinHandle<()>> = {
            let mut guard = self.bg_tasks.lock().await;
            std::mem::take(&mut *guard)
        };
        for t in tasks {
            let _ = t.await;
        }
    }

    pub async fn pin_constraint(
        &self,
        branch_id: BranchId,
        authority: AuthorityTier,
        sensitivity: SensitivityTier,
        text: impl Into<String>,
        supersede_id: Option<compressllm_core::ConstraintId>,
        timestamp_ns: u64,
    ) -> Result<(), RuntimeError> {
        {
            let mut k = self.kernel.lock().await;
            let mut constraint = ConstraintInput::new(branch_id, authority, text, timestamp_ns)
                .with_sensitivity(sensitivity);
            constraint.supersede_id = supersede_id;
            k.pin_constraint(constraint, self.estimator.as_ref())?;
        }
        self.persist_checkpoint().await?;
        Ok(())
    }

    pub async fn observe_entity(
        &self,
        branch_id: BranchId,
        entity: EntityId,
    ) -> Result<(), RuntimeError> {
        self.kernel.lock().await.observe_entity(branch_id, entity)?;
        self.persist_checkpoint().await?;
        Ok(())
    }

    pub async fn observe_provider_usage(
        &self,
        estimated_tokens: u64,
        actual_tokens: u64,
    ) -> Result<(), RuntimeError> {
        let mut k = self.kernel.lock().await;
        k.observe_provider_usage(estimated_tokens, actual_tokens);
        Ok(())
    }

    /// Tightens `TokenBudget` / `TokenCalibrator` and triggers compaction recovery after a
    /// provider rejects a prompt for context-window overflow.
    pub async fn recover_from_context_overflow(
        &self,
        branch_id: BranchId,
        estimated_tokens: u64,
        reported_requested_tokens: Option<u64>,
        reported_limit_tokens: Option<u64>,
        reserve_output_tokens: u64,
    ) -> Result<(), RuntimeError> {
        let (effects, audit_events) = {
            let mut k = self.kernel.lock().await;
            let out = k.recover_context_overflow(
                branch_id,
                OverflowObservation::new(estimated_tokens, reserve_output_tokens)
                    .with_reported(reported_requested_tokens, reported_limit_tokens),
                self.estimator.as_ref(),
            )?;
            (out.effects, out.audit_events)
        };
        self.record_audit_events(&audit_events).await;
        self.persist_checkpoint().await?;
        for eff in effects {
            if let Effect::RunCompactionJob(job) = eff {
                self.dispatch_compaction_job(*job).await;
            }
        }
        Ok(())
    }

    /// Masks stale `L0` tool/log outputs older than `l0_tool_mask_after_turns` in-place.
    pub async fn mask_stale_l0_tool_outputs(
        &self,
        branch_id: BranchId,
    ) -> Result<(), RuntimeError> {
        let mut k = self.kernel.lock().await;
        k.mask_stale_tool_outputs(branch_id, self.estimator.as_ref())?;
        Ok(())
    }

    pub async fn active_facts(
        &self,
        branch_id: BranchId,
    ) -> Result<Vec<(String, String, u64)>, RuntimeError> {
        let k = self.kernel.lock().await;
        let b = k.branch(branch_id)?;
        Ok(b.overlay()
            .active_facts()
            .into_iter()
            .map(|(slot, entry)| (slot.to_owned(), entry.value.clone(), entry.turn_seq))
            .collect())
    }

    /// Formats up to `max_facts` active `FactLedger` entries (with superseded history) as a `[Tracked State Updates]` section.
    pub async fn format_active_facts_block(
        &self,
        branch_id: BranchId,
        max_facts: usize,
    ) -> Option<String> {
        if max_facts == 0 {
            return None;
        }
        type ActiveFactRow = (String, String, u64, Option<(String, u64)>);
        let rows: Vec<ActiveFactRow> = {
            let k = self.kernel.lock().await;
            let b = k.branch(branch_id).ok()?;
            b.overlay()
                .active_facts_with_previous()
                .into_iter()
                .take(max_facts)
                .map(|(slot, entry, prev)| {
                    (
                        slot.to_owned(),
                        entry.value.clone(),
                        entry.turn_seq,
                        prev.map(|p| (p.value.clone(), p.turn_seq)),
                    )
                })
                .collect()
        };
        if rows.is_empty() {
            return None;
        }
        let mut lines = Vec::with_capacity(rows.len() + 1);
        lines.push("[Tracked State Updates]".to_owned());
        for (slot, val, turn_seq, prev) in rows {
            match prev {
                Some((prev_val, prev_turn)) => lines.push(format!(
                    "- {slot}: {val} (turn {turn_seq}) [superseded: {prev_val} (turn {prev_turn})]"
                )),
                None => lines.push(format!("- {slot}: {val} (turn {turn_seq})")),
            }
        }
        Some(lines.join("\n"))
    }

    /// Formats compact structured dossiers for entities mentioned in `query`
    /// using accumulated `EntityFactEntry` and `EntityObservation` records.
    pub async fn format_entity_dossier_for_query(
        &self,
        branch_id: BranchId,
        query: &str,
        max_entries_per_entity: usize,
    ) -> Option<String> {
        if max_entries_per_entity == 0 {
            return None;
        }
        let dossiers: Vec<(String, Vec<String>)> = {
            let k = self.kernel.lock().await;
            let b = k.branch(branch_id).ok()?;
            let candidates = collect_query_dossier_entities(b.overlay(), query);
            let mut out = Vec::new();
            for cand in candidates.into_iter().take(4) {
                let lines = b.overlay().entity_dossier(&cand, max_entries_per_entity);
                if !lines.is_empty() {
                    out.push((cand, lines));
                }
            }
            out
        };
        if dossiers.is_empty() {
            return None;
        }
        let mut sections = Vec::with_capacity(dossiers.len() + 2);
        sections.push("[Entity Dossiers]".to_owned());
        for (entity, lines) in dossiers {
            sections.push(format!("{entity}:"));
            sections.extend(lines);
        }
        Some(sections.join("\n"))
    }

    /// A read-only context view. Unlike provider assembly, this does not run
    /// prefetch, mutate the tail, or record a billable turn.
    pub async fn compile(
        &self,
        branch_id: BranchId,
        budget: &compressllm_core::TokenBudget,
        options: ViewOptions<'_>,
    ) -> Result<AssembledPrompt, RuntimeError> {
        Ok(self
            .kernel
            .lock()
            .await
            .compile(branch_id, budget, self.estimator.as_ref(), options)?)
    }

    /// Like compile, with one optional store read for an already visible
    /// assistant excerpt. Rechecks eligibility after I/O. Leaves cold
    /// sources evicted and never runs a model or mutates conversation state.
    pub async fn compile_with_recall(
        &self,
        branch: BranchId,
        budget: &compressllm_core::TokenBudget,
        options: ViewOptions<'_>,
    ) -> Result<AssembledPrompt, RuntimeError> {
        let (tenant, id) = {
            let k = self.kernel.lock().await;
            let (view, request) =
                k.compile_with_recall(branch, budget, self.estimator.as_ref(), options, None)?;
            let Some(id) = request else { return Ok(view) };
            (k.tenant().clone(), id)
        };
        let raw = self.store.get_blob(&tenant, id).await?;
        let k = self.kernel.lock().await;
        Ok(k.compile_with_recall(
            branch,
            budget,
            self.estimator.as_ref(),
            options,
            Some((id, &raw)),
        )?
        .0)
    }

    pub async fn assemble_for_provider(
        &self,
        branch_id: BranchId,
        active_query: Option<&str>,
    ) -> Result<RenderedTurn, RuntimeError> {
        self.assemble_for_model(branch_id, active_query, "").await
    }

    /// Call once after a successful provider response. Previews, token counts,
    /// overflows and abandoned requests must never warm the prediction.
    pub async fn confirm_provider_turn(&self, turn: &RenderedTurn) {
        if self.cache_policy.is_none() {
            return;
        }
        let branch = turn.audit.branch_id;
        let model = turn.model.as_str();
        let mut cache = self.cache.lock().await;
        if !cache.matches(branch, model) {
            *cache = ConfirmedCache {
                scope: Some((branch, model.into())),
                simulator: KvCacheSimulator::new(),
            };
        }
        cache.simulator.observe_turn(&turn.wire);
    }

    /// Bind cache predictions and subsequent confirmation to this model.
    /// Use a distinct identifier for each provider and model combination.
    pub async fn assemble_for_model(
        &self,
        branch_id: BranchId,
        active_query: Option<&str>,
        model: &str,
    ) -> Result<RenderedTurn, RuntimeError> {
        // 1. Read-time Prefetch Routing (strictly placed into Post-Turn Ephemeral Tail)
        if let Some(q) = active_query
            && !q.trim().is_empty()
        {
            let (tenant, page_limit) = {
                let k = self.kernel.lock().await;
                (
                    k.config().tenant.clone(),
                    k.config().budget.page_token_limit,
                )
            };
            let fts_res = self
                .store
                .ctx_query(
                    &tenant,
                    &CtxQueryRequest {
                        branch_id,
                        mode: QueryMode::Bm25 { text: q.to_owned() },
                        max_samples: 6,
                        page_token_limit: page_limit,
                    },
                )
                .await
                .ok();

            let fused_samples = if let Some(emb) = &self.embedder {
                let mut dense_hits = Vec::new();
                if let Ok(q_vec) = emb.embed_query(q).await
                    && let Ok(hits) = self
                        .store
                        .vector_query(&tenant, branch_id, &q_vec, Some(q), 6)
                        .await
                {
                    dense_hits = hits;
                }
                let sparse = fts_res.map(|r| r.samples).unwrap_or_default();
                let combined = fuse_rrf_matches(&sparse, &dense_hits, 6);
                if combined.is_empty() {
                    None
                } else {
                    Some(combined)
                }
            } else {
                fts_res.map(|r| r.samples)
            };

            let (candidates, fact_tail_notes) = {
                let k = self.kernel.lock().await;
                let b = k.branch(branch_id)?;
                let hot_l0_blobs: std::collections::BTreeSet<BlobId> = b
                    .l0()
                    .iter()
                    .filter_map(|p| match p {
                        compressllm_core::piece::Piece::Verbatim(v) => Some(v.span.blob_id),
                        _ => None,
                    })
                    .collect();

                let mut blob_to_handle: std::collections::BTreeMap<BlobId, (HandleId, u32)> =
                    std::collections::BTreeMap::new();
                // Verification handles are available by explicit recall only.
                // Both the search path and recency fallback use this filter.
                let eligible = || {
                    b.handles().iter().filter(|(_, entry)| {
                        entry
                            .sensitivity
                            .can_egress_to(self.prefetch_router.max_allowed_sensitivity())
                            && entry.sources.iter().all(|s| {
                                !s.verification && !k.redacted_blobs().contains(&s.blob_id)
                            })
                            && entry
                                .sources
                                .iter()
                                .any(|s| !hot_l0_blobs.contains(&s.blob_id))
                    })
                };
                for (&h, entry) in eligible() {
                    for s in &entry.sources {
                        blob_to_handle
                            .entry(s.blob_id)
                            .or_insert((h, entry.raw_total_tokens));
                    }
                }

                let mut cands = Vec::new();
                let mut seen_handles = std::collections::BTreeSet::new();
                if let Some(samples) = fused_samples {
                    for m in samples {
                        if hot_l0_blobs.contains(&m.blob_id) {
                            continue;
                        }
                        if let Some(&(h, raw_tokens)) = blob_to_handle.get(&m.blob_id)
                            && seen_handles.insert(h)
                        {
                            cands.push(ArchivedCandidate {
                                handle: h,
                                excerpt: m.excerpt,
                                entities: Vec::new(),
                                score_bps: m.score_bps.max(3_500),
                                raw_tokens,
                            });
                            if cands.len() >= 5 {
                                break;
                            }
                        }
                    }
                }

                if cands.is_empty() {
                    cands = eligible()
                        .rev()
                        .take(5)
                        .map(|(h, entry)| {
                            let excerpt = entry
                                .sources
                                .first()
                                .and_then(|s| k.blobs().get(&s.blob_id))
                                .map(|sb| {
                                    if sb.bytes.is_empty() {
                                        sb.preview.clone()
                                    } else {
                                        String::from_utf8_lossy(&sb.bytes)
                                            .chars()
                                            .take(120)
                                            .collect()
                                    }
                                })
                                .unwrap_or_default();
                            ArchivedCandidate {
                                handle: *h,
                                excerpt,
                                entities: Vec::new(),
                                score_bps: 3_000,
                                raw_tokens: entry.raw_total_tokens,
                            }
                        })
                        .collect();
                }

                let q_keywords: Vec<String> = q
                    .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
                    .map(|t| t.to_ascii_lowercase())
                    .filter(|t| t.len() >= 3)
                    .collect();
                let active_facts = b.overlay().active_facts_with_previous();
                let show_all_facts = active_facts.len() <= 6;
                let mut fact_notes = Vec::new();
                for (slot, entry, prev) in active_facts {
                    let val_lower = entry.value.to_ascii_lowercase();
                    let prev_lower = prev.map(|p| p.value.to_ascii_lowercase());
                    let relevant = show_all_facts
                        || q_keywords.iter().any(|kw| {
                            slot.contains(kw.as_str())
                                || val_lower.contains(kw.as_str())
                                || prev_lower
                                    .as_deref()
                                    .is_some_and(|pv| pv.contains(kw.as_str()))
                        });
                    if relevant {
                        let note = match prev {
                            Some(p) => {
                                format!("[active_fact: {slot}={} (was: {})]", entry.value, p.value)
                            }
                            None => format!("[active_fact: {slot}={}]", entry.value),
                        };
                        fact_notes.push(note);
                        if fact_notes.len() >= 6 {
                            break;
                        }
                    }
                }

                let dossier_entities = collect_query_dossier_entities(b.overlay(), q);
                let mut dossier_count = 0usize;
                for ent in dossier_entities {
                    for line in b.overlay().entity_dossier(&ent, 4) {
                        fact_notes.push(format!("[entity_dossier: {ent}: {line}]"));
                        dossier_count += 1;
                        if dossier_count >= 8 {
                            break;
                        }
                    }
                    if dossier_count >= 8 {
                        break;
                    }
                }

                (cands, fact_notes)
            };

            if let Ok(decision) = self.prefetch_router.route(q, &candidates).await {
                match decision {
                    PrefetchDecision::None => {}
                    PrefetchDecision::Hints(hints) => {
                        let mut k = self.kernel.lock().await;
                        for h in hints {
                            if k.branch(branch_id)
                                .is_ok_and(|b| !b.active_tail().iter().any(|e| e.text == h))
                            {
                                k.attach_ephemeral_tail(branch_id, h)?;
                            }
                        }
                    }
                    PrefetchDecision::Mount {
                        handle,
                        page,
                        max_tokens,
                    } if candidates.iter().any(|c| c.handle == handle) => {
                        let _ = self.ensure_handle_hydrated(branch_id, handle).await;
                        let mut k = self.kernel.lock().await;
                        if let Ok(rp) =
                            k.recall(branch_id, Some(handle), None, page, self.estimator.as_ref())
                        {
                            let trimmed = compressllm_core::assembler::fit_text_to_tokens(
                                &rp.content,
                                u64::from(max_tokens),
                                self.estimator.as_ref(),
                                k.calibrator(),
                            );
                            let text = format!("[prefetch {handle}: {trimmed}]");
                            if k.branch(branch_id)
                                .is_ok_and(|b| !b.active_tail().iter().any(|e| e.text == text))
                            {
                                k.attach_ephemeral_tail(branch_id, text)?;
                            }
                        }
                    }
                    // A decision this version does not know carries no prefetch.
                    _ => {}
                }
            }

            if !fact_tail_notes.is_empty() {
                let mut k = self.kernel.lock().await;
                for note in fact_tail_notes {
                    if k.branch(branch_id)
                        .is_ok_and(|b| !b.active_tail().iter().any(|e| e.text == note))
                    {
                        k.attach_ephemeral_tail(branch_id, note)?;
                    }
                }
            }
        }

        // 2. Deterministic assembly + provider rendering
        let ((mut assembled, alternative), turn_seq, root_hash, profile, tenant, recent_events) = {
            let k = self.kernel.lock().await;
            let assembled = k.provider_views(
                branch_id,
                self.estimator.as_ref(),
                ViewOptions {
                    ranking: active_query.zip(self.ranker.as_ref()),
                    ..Default::default()
                },
                self.cache_policy.map(|p| p.compact_tokens),
            )?;
            let b = k.branch(branch_id)?;
            let turn_seq = b.turn_seq();
            let root_hash = k.canonical_root_hash(branch_id)?;
            let mut r = self.recent_audit_events.lock().await;
            let evs = std::mem::take(&mut *r);
            (
                assembled,
                turn_seq,
                root_hash,
                k.config().cache_profile,
                k.config().tenant.clone(),
                evs,
            )
        };

        let tools = tool_definitions(self.policy.surface_mode);
        let mut wire = render_for_profile(profile, &assembled, &tools)?;
        if let (Some(policy), Some(small)) = (self.cache_policy, alternative)
            && let Ok(candidate) = render_for_profile(profile, &small, &tools)
        {
            let cache = self.cache.lock().await;
            let cold = KvCacheSimulator::new();
            let sim = if cache.matches(branch_id, model) {
                &cache.simulator
            } else {
                &cold
            };
            if sim.prefer_compact(&wire, &candidate, policy.cached_price_bps, policy.requests) {
                assembled = small;
                wire = candidate;
            }
        }
        let policy_bytes = serde_json::to_vec(&(&self.policy, self.cache_policy, self.ranker))
            .map_err(|e| RuntimeError::Provider(format!("cannot encode runtime policy: {e}")))?;
        let policy_hash = *blake3::hash(&policy_bytes).as_bytes();
        let assembled_hash = compute_assembled_hash(&tenant, &assembled);

        let rec = TurnAuditRecord {
            turn_seq,
            branch_id,
            root_hash,
            policy_hash,
            prefix_hash: assembled.prefix_hash,
            assembled_hash,
            tool_schema_hash: assembled.tool_schema_hash,
            estimated_tokens: assembled.total_calibrated_tokens,
            cache_hit_tokens: 0,
            audit_events: recent_events,
        };

        {
            let mut log = self.audit_log.lock().await;
            log.record(rec.clone());
        }
        self.persist_checkpoint().await?;
        self.metrics.assemble_count.fetch_add(1, Ordering::Relaxed);
        self.metrics
            .total_prompt_tokens
            .fetch_add(assembled.total_calibrated_tokens, Ordering::Relaxed);

        debug!(
            turn_seq,
            branch = branch_id.0,
            tokens = assembled.total_calibrated_tokens,
            "assembled prompt for provider"
        );

        Ok(RenderedTurn {
            model: model.to_owned(),
            turn_seq,
            assembled,
            wire,
            audit: rec,
        })
    }

    pub async fn execute_recall(
        &self,
        branch_id: BranchId,
        args: RecallArgs,
    ) -> Result<String, RuntimeError> {
        self.metrics.recall_calls.fetch_add(1, Ordering::Relaxed);
        let target = args.target.trim();

        if let Some((left_s, right_s)) = target.split_once("..") {
            let h1 = HandleId::parse_rendered(left_s)
                .ok_or_else(|| RuntimeError::InvalidToolCall(format!("invalid handle {left_s}")))?;
            let h2 = HandleId::parse_rendered(right_s).ok_or_else(|| {
                RuntimeError::InvalidToolCall(format!("invalid handle {right_s}"))
            })?;
            self.ensure_handle_hydrated(branch_id, h1).await?;
            self.ensure_handle_hydrated(branch_id, h2).await?;
            let k = self.kernel.lock().await;
            let p1 = k.handle_text(branch_id, h1)?;
            let p2 = k.handle_text(branch_id, h2)?;
            return Ok(match unified_line_diff(&p1, &p2, 32) {
                UnifiedDiffResult::Unchanged => format!("No differences between {h1} and {h2}."),
                UnifiedDiffResult::Changed { diff_text, .. } => {
                    format!("Diff {h1}..{h2}:\n{diff_text}")
                }
            });
        }

        if let Some(ent_name) = target.strip_prefix("entity:") {
            let k = self.kernel.lock().await;
            let b = k.branch(branch_id)?;
            let timeline = b
                .overlay()
                .entity_timeline(&EntityId::Resource(ent_name.to_owned()));
            let lines: Vec<String> = timeline
                .iter()
                .map(|(t, pid)| format!("turn {t}: piece {pid}"))
                .collect();
            return Ok(if lines.is_empty() {
                format!("No recorded history for entity:{ent_name}")
            } else {
                lines.join("\n")
            });
        }

        if let Some(h) = HandleId::parse_rendered(target) {
            self.ensure_handle_hydrated(branch_id, h).await?;
            let k = self.kernel.lock().await;
            let page = k.recall(
                branch_id,
                Some(h),
                args.query,
                args.page.unwrap_or(1),
                self.estimator.as_ref(),
            )?;
            return Ok(page.content);
        }

        let k = self.kernel.lock().await;
        let page = k.recall(
            branch_id,
            None,
            args.query.or_else(|| Some(target.to_owned())),
            args.page.unwrap_or(1),
            self.estimator.as_ref(),
        )?;
        Ok(page.content)
    }

    pub async fn execute_ctx_read(
        &self,
        branch_id: BranchId,
        args: CtxReadArgs,
    ) -> Result<String, RuntimeError> {
        self.execute_recall(
            branch_id,
            RecallArgs {
                target: args.ref_id,
                query: args.query,
                page: args.page,
            },
        )
        .await
    }

    pub async fn execute_ctx_search(
        &self,
        branch_id: BranchId,
        args: CtxSearchArgs,
    ) -> Result<String, RuntimeError> {
        self.execute_ctx_search_with_limit(branch_id, args, 8).await
    }

    /// Batch-indexes dense vector embeddings for any atoms on `branch_id` that do not yet
    /// have stored embeddings (used cleanly after high-throughput ingest runs).
    pub async fn index_pending_embeddings(
        &self,
        branch_id: BranchId,
        batch_size: usize,
    ) -> Result<usize, RuntimeError> {
        let Some(emb) = &self.embedder else {
            return Ok(0);
        };
        let tenant = self.kernel.lock().await.tenant().clone();
        let batch_cap = batch_size.clamp(1, 64);
        let mut total_indexed = 0usize;

        loop {
            let pending = self
                .store
                .list_unindexed_embedding_atoms(&tenant, branch_id, batch_cap)
                .await?;
            if pending.is_empty() {
                break;
            }

            let allowed: Vec<(u64, BlobId, compressllm_core::AtomId, String)> = {
                let k = self.kernel.lock().await;
                pending
                    .into_iter()
                    .filter(|(_, bid, _, _)| {
                        !k.redacted_blobs().contains(bid)
                            && k.blobs().get(bid).is_some_and(|b| {
                                b.sensitivity.can_egress_to(emb.max_allowed_sensitivity())
                            })
                    })
                    .collect()
            };
            if allowed.is_empty() {
                break;
            }

            let texts: Vec<String> = allowed.iter().map(|(_, _, _, t)| t.clone()).collect();
            let vecs = match emb.embed_documents(&texts).await {
                Ok(v) if v.len() == allowed.len() => v,
                Ok(v) => {
                    warn!(
                        expected = allowed.len(),
                        got = v.len(),
                        "batch embedder returned mismatched vector count"
                    );
                    break;
                }
                Err(e) => {
                    warn!(error = ?e, "batch embedder failed; keeping I8 liveness");
                    break;
                }
            };

            type PendingBlobVectors = std::collections::BTreeMap<
                (u64, BlobId),
                Vec<(compressllm_core::AtomId, Vec<f32>)>,
            >;
            let mut by_blob: PendingBlobVectors = std::collections::BTreeMap::new();
            for ((turn_seq, blob_id, atom_id, _), vec) in allowed.into_iter().zip(vecs) {
                total_indexed += 1;
                by_blob
                    .entry((turn_seq, blob_id))
                    .or_default()
                    .push((atom_id, vec));
            }
            for ((turn_seq, blob_id), pairs) in by_blob {
                self.store
                    .index_atom_embeddings(&tenant, branch_id, turn_seq, blob_id, &pairs)
                    .await?;
            }
        }

        Ok(total_indexed)
    }

    pub async fn execute_ctx_search_with_limit(
        &self,
        branch_id: BranchId,
        args: CtxSearchArgs,
        max_samples: usize,
    ) -> Result<String, RuntimeError> {
        self.execute_ctx_search_with_context(branch_id, args, max_samples, 0)
            .await
    }

    pub async fn execute_ctx_search_with_context(
        &self,
        branch_id: BranchId,
        args: CtxSearchArgs,
        max_samples: usize,
        neighbor_radius: u64,
    ) -> Result<String, RuntimeError> {
        self.metrics.recall_calls.fetch_add(1, Ordering::Relaxed);
        let (tenant, page_limit) = {
            let k = self.kernel.lock().await;
            (
                k.config().tenant.clone(),
                k.config().budget.page_token_limit,
            )
        };
        let clamped_samples = max_samples.clamp(1, 32);

        if let Some(scope @ (Scope::Project(_) | Scope::User(_))) = args.scope {
            let facts = self.scopes.query_scope(&tenant, &scope, &args.query)?;
            if args.count_only.unwrap_or(false) {
                return Ok(format!("Exact promoted matches: {}", facts.len()));
            }
            let formatted: Vec<String> = facts
                .into_iter()
                .take(clamped_samples)
                .map(|f| format!("[scope:{:?} | {}] {}", f.scope, f.source_session, f.text))
                .collect();
            return Ok(if formatted.is_empty() {
                "No promoted facts matched query.".into()
            } else {
                formatted.join("\n")
            });
        }

        let res = self
            .store
            .ctx_query(
                &tenant,
                &CtxQueryRequest {
                    branch_id,
                    mode: QueryMode::Bm25 {
                        text: args.query.clone(),
                    },
                    max_samples: clamped_samples,
                    page_token_limit: page_limit,
                },
            )
            .await?;

        if args.count_only.unwrap_or(false) {
            return Ok(format!(
                "Exact matches for {:?}: {}",
                args.query, res.total_matches
            ));
        }

        let mut samples: Vec<QueryMatch> = res.samples;
        let mut total_matches = res.total_matches;
        let mut matched_blobs = res.matched_blobs;

        let mut aux_lists: Vec<Vec<QueryMatch>> = Vec::new();
        for sub_q in extract_recall_subqueries(&args.query) {
            if let Ok(sub_res) = self
                .store
                .ctx_query(
                    &tenant,
                    &CtxQueryRequest {
                        branch_id,
                        mode: QueryMode::Bm25 { text: sub_q },
                        max_samples: clamped_samples,
                        page_token_limit: page_limit,
                    },
                )
                .await
                && !sub_res.samples.is_empty()
            {
                total_matches = total_matches.max(sub_res.total_matches);
                aux_lists.push(sub_res.samples);
            }
        }

        if let Some(emb) = &self.embedder
            && let Ok(q_vec) = emb.embed_query(&args.query).await
            && let Ok(dense_hits) = self
                .store
                .vector_query(
                    &tenant,
                    branch_id,
                    &q_vec,
                    Some(&args.query),
                    clamped_samples,
                )
                .await
            && !dense_hits.is_empty()
        {
            aux_lists.push(dense_hits);
        }

        if !aux_lists.is_empty() {
            let mut list_refs: Vec<&[QueryMatch]> = Vec::with_capacity(1 + aux_lists.len());
            list_refs.push(&samples);
            for l in &aux_lists {
                list_refs.push(l);
            }
            let fused = fuse_rrf_lists(&list_refs, clamped_samples);
            if !fused.is_empty() {
                samples = fused;
                total_matches = total_matches.max(samples.len());
                let blob_set: std::collections::BTreeSet<BlobId> =
                    samples.iter().map(|s| s.blob_id).collect();
                matched_blobs = matched_blobs.max(blob_set.len());
            }
        }

        if samples.is_empty() {
            return Ok(format!("Exact matches for {:?}: 0", args.query));
        }

        // Hydrate same-turn sibling atoms so multi-atom turns (e.g. intro atom + table atom)
        // reconstruct full Markdown tables or sections before query-aware excerpting.
        hydrate_sample_turns(
            self.store.as_ref(),
            &tenant,
            branch_id,
            &args.query,
            &mut samples,
        )
        .await;

        // Stage A: Deterministic 2-Hop Bridge Recall + Embedded Bipartite Entity-Turn PPR.
        let (seed_entities, dossier_lines) = {
            let k = self.kernel.lock().await;
            if let Ok(b) = k.branch(branch_id) {
                let entities = collect_query_dossier_entities(b.overlay(), &args.query);
                let mut lines = Vec::new();
                for ent in &entities {
                    lines.extend(b.overlay().entity_dossier(ent, 12));
                    if lines.len() >= 16 {
                        lines.truncate(16);
                        break;
                    }
                }
                (entities, lines)
            } else {
                (
                    compressllm_core::kernel::extract_salient_proper_nouns(&args.query),
                    Vec::new(),
                )
            }
        };

        let mut hop1_top_turns = Vec::new();
        for s in &samples {
            if !hop1_top_turns.contains(&s.turn_seq) {
                hop1_top_turns.push(s.turn_seq);
                if hop1_top_turns.len() >= 3 {
                    break;
                }
            }
        }

        let mut seed_turns = Vec::new();
        for s in &samples {
            if !seed_turns.contains(&s.turn_seq) {
                seed_turns.push(s.turn_seq);
                if seed_turns.len() >= 4 {
                    break;
                }
            }
        }

        let (hop2_queries, ppr_entities) =
            extract_hop2_bridge_queries(&args.query, &samples, &seed_entities, &dossier_lines);
        let mut hop2_lists: Vec<Vec<QueryMatch>> = Vec::new();
        for bridge_q in hop2_queries {
            if let Ok(sub_res) = self
                .store
                .ctx_query(
                    &tenant,
                    &CtxQueryRequest {
                        branch_id,
                        mode: QueryMode::Bm25 { text: bridge_q },
                        max_samples: clamped_samples,
                        page_token_limit: page_limit,
                    },
                )
                .await
                && !sub_res.samples.is_empty()
            {
                total_matches = total_matches.max(sub_res.total_matches);
                hop2_lists.push(sub_res.samples);
            }
        }

        if let Ok(ppr_hits) = self
            .store
            .ppr_related_turns(
                &tenant,
                branch_id,
                &seed_turns,
                &ppr_entities,
                Some(&args.query),
                clamped_samples,
            )
            .await
            && !ppr_hits.is_empty()
        {
            hop2_lists.push(ppr_hits);
        }

        if !hop2_lists.is_empty() {
            let mut list_refs: Vec<&[QueryMatch]> = Vec::with_capacity(1 + hop2_lists.len());
            list_refs.push(&samples);
            for l in &hop2_lists {
                list_refs.push(l);
            }
            let mut fused = fuse_rrf_lists(&list_refs, clamped_samples);
            if !fused.is_empty() {
                let reserve: usize = if clamped_samples >= 4 {
                    2
                } else if clamped_samples >= 2 {
                    1
                } else {
                    0
                };
                if reserve > 0 {
                    let hop1_turns: std::collections::BTreeSet<u64> =
                        samples.iter().map(|m| m.turn_seq).collect();
                    let already_promoted = fused
                        .iter()
                        .filter(|m| !hop1_turns.contains(&m.turn_seq))
                        .count();
                    let needed = reserve.saturating_sub(already_promoted);
                    if needed > 0 {
                        let mut seen_turns: std::collections::BTreeSet<u64> =
                            fused.iter().map(|m| m.turn_seq).collect();
                        let mut novel = Vec::new();
                        for list in &hop2_lists {
                            if let Some(m) = list.iter().find(|m| !seen_turns.contains(&m.turn_seq))
                            {
                                seen_turns.insert(m.turn_seq);
                                novel.push(m.clone());
                                if novel.len() >= needed {
                                    break;
                                }
                            }
                        }
                        if !novel.is_empty() {
                            // Evict lowest-ranked Hop-1-only tail items first so already-promoted
                            // Hop-2 discoveries in `fused` are never overwritten.
                            let mut evict_remaining =
                                (fused.len() + novel.len()).saturating_sub(clamped_samples);
                            let mut idx = fused.len();
                            while evict_remaining > 0 && idx > 1 {
                                idx -= 1;
                                if hop1_turns.contains(&fused[idx].turn_seq) {
                                    fused.remove(idx);
                                    evict_remaining -= 1;
                                }
                            }
                            while evict_remaining > 0 && fused.len() > 1 {
                                fused.pop();
                                evict_remaining -= 1;
                            }
                            fused.extend(novel);
                            fused.truncate(clamped_samples);
                        }
                    }
                }
                samples = fused;
                total_matches = total_matches.max(samples.len());
                let blob_set: std::collections::BTreeSet<BlobId> =
                    samples.iter().map(|s| s.blob_id).collect();
                matched_blobs = matched_blobs.max(blob_set.len());
                hydrate_sample_turns(
                    self.store.as_ref(),
                    &tenant,
                    branch_id,
                    &args.query,
                    &mut samples,
                )
                .await;
            }
        }

        let mut neighbor_entries: Vec<(u64, String)> = Vec::new();
        if neighbor_radius > 0 {
            let existing_turns: std::collections::BTreeSet<u64> =
                samples.iter().map(|s| s.turn_seq).collect();
            let mut top_turns = Vec::new();
            for t in hop1_top_turns
                .into_iter()
                .chain(samples.iter().map(|s| s.turn_seq))
            {
                if !top_turns.contains(&t) {
                    top_turns.push(t);
                    if top_turns.len() >= 6 {
                        break;
                    }
                }
            }
            let mut neighbor_turn_seqs = Vec::new();
            for t in top_turns {
                for r in 1..=neighbor_radius {
                    let prev = t.saturating_sub(r);
                    if prev > 0
                        && !existing_turns.contains(&prev)
                        && !neighbor_turn_seqs.contains(&prev)
                    {
                        neighbor_turn_seqs.push(prev);
                    }
                    let next = t.saturating_add(r);
                    if next > 0
                        && !existing_turns.contains(&next)
                        && !neighbor_turn_seqs.contains(&next)
                    {
                        neighbor_turn_seqs.push(next);
                    }
                }
            }
            if !neighbor_turn_seqs.is_empty() {
                let raw_neighbors = self
                    .store
                    .get_turn_atoms(&tenant, branch_id, &neighbor_turn_seqs)
                    .await?;
                let mut per_turn: std::collections::BTreeMap<u64, String> =
                    std::collections::BTreeMap::new();
                for m in raw_neighbors {
                    let entry = per_turn.entry(m.turn_seq).or_default();
                    let snippet = m.excerpt.trim();
                    if !snippet.is_empty() {
                        if !entry.is_empty() {
                            entry.push_str(" ... ");
                        }
                        entry.push_str(snippet);
                    }
                }
                for (turn_seq, text) in per_turn {
                    let compact = build_query_excerpt(&text, Some(&args.query), 220);
                    if !compact.trim().is_empty() {
                        neighbor_entries.push((turn_seq, compact));
                    }
                }
            }
        }

        // Entry tuple: (turn_seq, is_neighbor, atom_id, excerpt)
        let mut combined: Vec<(u64, bool, u64, String)> = samples
            .into_iter()
            .map(|s| (s.turn_seq, false, s.atom_id.0, s.excerpt))
            .collect();
        for (turn_seq, excerpt) in neighbor_entries {
            combined.push((turn_seq, true, 0, excerpt));
        }
        combined
            .sort_by_key(|(turn_seq, is_neighbor, atom_id, _)| (*turn_seq, *is_neighbor, *atom_id));

        let mut lines = vec![format!(
            "Exact matches: {} (across {} blobs)",
            total_matches, matched_blobs
        )];
        for (turn_seq, is_neighbor, _, excerpt) in combined {
            if is_neighbor {
                lines.push(format!("[turn {turn_seq} (ctx)] {excerpt}"));
            } else {
                lines.push(format!("[turn {turn_seq}] {excerpt}"));
            }
        }
        Ok(lines.join("\n"))
    }

    /// Explicitly promotes a verified handle into `Project` or `User` cross-session memory.
    pub async fn promote_handle(
        &self,
        branch_id: BranchId,
        handle: HandleId,
        target_scope: Scope,
        caller_authority: AuthorityTier,
        reason: impl Into<String>,
        promoted_at_ns: u64,
    ) -> Result<PromotedFact, RuntimeError> {
        self.ensure_handle_hydrated(branch_id, handle).await?;
        let (tenant, session_tag, text, source_auth, sensitivity, span) = {
            let k = self.kernel.lock().await;
            let b = k.branch(branch_id)?;
            let entry = b.handles().get(&handle).ok_or_else(|| {
                compressllm_core::KernelError::DanglingHandle(format!("{handle}"))
            })?;
            let span: SourceSpan = entry.sources.first().cloned().ok_or_else(|| {
                compressllm_core::KernelError::InvalidSpan("empty handle sources".into())
            })?;
            let blob = k.blobs().get(&span.blob_id).ok_or_else(|| {
                compressllm_core::KernelError::UnknownBlob(format!("{}", span.blob_id))
            })?;
            let text = String::from_utf8_lossy(&blob.bytes).into_owned();
            (
                k.config().tenant.clone(),
                k.config().session_tag.clone(),
                text,
                blob.authority,
                entry.sensitivity,
                span,
            )
        };

        info!(
            handle = %handle,
            scope = ?target_scope,
            "promoting handle across session scope"
        );

        let fact = self.scopes.promote(
            &tenant,
            target_scope,
            text,
            caller_authority,
            source_auth,
            sensitivity,
            span,
            session_tag,
            reason,
            promoted_at_ns,
            false,
        )?;
        self.persist_checkpoint().await?;
        Ok(fact)
    }

    pub async fn redact_blob(
        &self,
        blob_id: BlobId,
        reason: RedactionReason,
    ) -> Result<(), RuntimeError> {
        let tenant = {
            let mut k = self.kernel.lock().await;
            k.redact_blob(blob_id, reason.clone())?;
            k.config().tenant.clone()
        };
        let _ns = tenant_namespace(&tenant);
        self.store.redact_blob(&tenant, blob_id, reason).await?;
        self.persist_checkpoint().await?;
        Ok(())
    }

    pub async fn metrics_snapshot(&self) -> MetricsSnapshot {
        self.metrics.snapshot()
    }

    pub async fn verify_forensic_replay(
        &self,
        branch_id: BranchId,
        turn_seq: u64,
        assembled: &AssembledPrompt,
    ) -> Result<(), RuntimeError> {
        let tenant = self.kernel.lock().await.tenant().clone();
        let log = self.audit_log.lock().await;
        log.verify_replay(&tenant, branch_id, turn_seq, assembled)
    }

    pub fn composite_segmenter(&self) -> CompositeSegmenter {
        CompositeSegmenter::new()
    }

    /// Returns the [`CompactionProfile`] configured for this session.
    pub fn compaction_profile(&self) -> &CompactionProfile {
        &self.compaction_profile
    }

    /// Evaluates whether to keep the cached prefix, defer dynamic state to the ephemeral tail, or
    /// authorize a prefix-breaking compaction roll using the session's [`PrefixCacheScheduler`].
    pub async fn evaluate_roll_decision(
        &self,
        prefix_tokens: u64,
        mutation_offset_tokens: u64,
        expected_saved_tokens: u64,
        drift_tokens: u64,
        hard_cap_hit: bool,
    ) -> RollDecision {
        self.prefix_scheduler.lock().await.evaluate(
            prefix_tokens,
            mutation_offset_tokens,
            expected_saved_tokens,
            drift_tokens,
            hard_cap_hit,
        )
    }

    /// Forks `parent_branch` into a new child branch (or explicit `new_branch_id`).
    pub async fn fork_branch(
        &self,
        parent_branch: BranchId,
        new_branch_id: Option<BranchId>,
    ) -> Result<BranchId, RuntimeError> {
        let mut k = self.kernel.lock().await;
        Ok(k.fork_branch(parent_branch, new_branch_id)?)
    }

    /// Folds a completed child subtrajectory branch (`child_branch`) back into `parent_branch`
    /// as a single verified `L0` summary turn while leaving `child_branch` intact and losslessly
    /// recallable and preserving all existing parent prefix blocks under `StrictAppendOnly`.
    ///
    /// Host-supplied `tool_events` and any `prior_receipt` are carried inside a
    /// [`FoldControllerReceipt`] outside editable prose and verified via
    /// [`DeterministicEcc::verify_factored_entities`]. If a supplied `candidate_summary` drops or
    /// polarity-flips any unresolved failure or denial, this falls back to the deterministic
    /// Tier-0 summary with per-line receipt entries so zero failures are dropped.
    #[allow(clippy::too_many_arguments)]
    pub async fn fold_subtrajectory(
        &self,
        parent_branch: BranchId,
        child_branch: BranchId,
        tool_events: &[ToolEvent],
        prior_receipt: Option<&FoldControllerReceipt>,
        candidate_summary: Option<&str>,
        budget_tokens: u64,
    ) -> Result<SubtrajectoryFoldResult, RuntimeError> {
        if child_branch == parent_branch {
            return Err(compressllm_core::KernelError::InvalidConfig(
                "child_branch must differ from parent_branch".into(),
            )
            .into());
        }

        let (tenant, page_limit, parent_before, new_blob_ids, missing_blobs, redacted) = {
            let mut k = self.kernel.lock().await;
            if !k.branches().contains_key(&child_branch) {
                k.fork_branch(parent_branch, Some(child_branch))?;
            }
            let parent_before = k.assemble(parent_branch, self.estimator.as_ref())?;
            let parent_blob_set: std::collections::BTreeSet<BlobId> = k
                .branch(parent_branch)?
                .ingested_order()
                .iter()
                .copied()
                .collect();
            let child_order: Vec<BlobId> = k.branch(child_branch)?.ingested_order().to_vec();
            let new_blob_ids: Vec<BlobId> = child_order
                .into_iter()
                .filter(|id| !parent_blob_set.contains(id))
                .collect();
            let redacted = k.redacted_blobs().clone();
            let missing_blobs: Vec<BlobId> = new_blob_ids
                .iter()
                .copied()
                .filter(|id| {
                    !redacted.contains(id) && k.blob(id).is_some_and(|b| b.payload_evicted)
                })
                .collect();
            (
                k.config().tenant.clone(),
                k.config().budget.page_token_limit,
                parent_before,
                new_blob_ids,
                missing_blobs,
                redacted,
            )
        };

        // Hydrate any evicted cold child blobs outside the kernel lock.
        for blob_id in missing_blobs {
            let raw = self.store.get_blob(&tenant, blob_id).await?;
            let mut k = self.kernel.lock().await;
            k.hydrate_blob_payload(blob_id, raw.to_vec(), self.estimator.as_ref())?;
        }

        let mut tagged_atoms: Vec<TaggedAtom> = Vec::new();
        let mut eff_sensitivity = SensitivityTier::Public;
        let mut next_tag = 1u32;
        let mut has_child_data = false;

        {
            let k = self.kernel.lock().await;
            for blob_id in &new_blob_ids {
                if redacted.contains(blob_id) {
                    continue;
                }
                let Some(blob) = k.blob(blob_id) else {
                    continue;
                };
                has_child_data = true;
                eff_sensitivity = eff_sensitivity.join(blob.sensitivity);

                let atoms = if !blob.atoms.is_empty() {
                    blob.atoms.clone()
                } else {
                    self.tier0.segment(
                        *blob_id,
                        &blob.kind,
                        &blob.bytes,
                        page_limit,
                        self.estimator.as_ref(),
                    )
                };
                for atom in atoms {
                    let raw_tokens = self
                        .estimator
                        .estimate(&atom.text)
                        .estimated
                        .min(u64::from(u32::MAX)) as u32;
                    tagged_atoms.push(TaggedAtom {
                        tag_index: next_tag,
                        authority: blob.authority,
                        atom,
                        raw_tokens,
                        kind: blob.kind.clone(),
                        entities: SmallVec::new(),
                        deps: VersionVector::new(),
                    });
                    next_tag = next_tag.saturating_add(1);
                }
            }
        }
        if !has_child_data {
            eff_sensitivity = SensitivityTier::Internal;
        }

        // Build host-authoritative receipt outside editable prose.
        let mut notes = WorkNotes::new();
        if let Some(prior) = prior_receipt {
            notes.with_prior_receipt(prior);
        }
        for ev in tool_events {
            notes.push_event(ev.clone());
        }
        let receipt = notes.export_receipt();
        let entity_states = receipt.to_entity_states();

        let eff_budget = budget_tokens.max(128);
        let deterministic_evidence = if tagged_atoms.is_empty() {
            String::new()
        } else {
            evidence::summarize(&tagged_atoms, true, eff_budget, self.estimator.as_ref())
        };

        let header = format!("[Subtrajectory fold child_branch={}]", child_branch.0);
        let receipt_lines = format_receipt_lines(&receipt);
        let build_deterministic = || {
            let mut parts = vec![header.clone()];
            if !deterministic_evidence.trim().is_empty() {
                parts.push(deterministic_evidence.trim().to_owned());
            }
            if !receipt_lines.is_empty() {
                parts.push(receipt_lines.join("\n"));
            }
            parts.join("\n")
        };

        let mut summary_text = match candidate_summary.map(str::trim).filter(|s| !s.is_empty()) {
            Some(cand) => {
                let initial = DeterministicEcc::verify_factored_entities(&entity_states, cand);
                if initial.status == EccVerdict::Accept && initial.unverified_indices.is_empty() {
                    format!("{header}\n{cand}")
                } else {
                    build_deterministic()
                }
            }
            None => build_deterministic(),
        };

        let mut ecc_report =
            DeterministicEcc::verify_factored_entities(&entity_states, &summary_text);
        if ecc_report.status != EccVerdict::Accept || !ecc_report.unverified_indices.is_empty() {
            let mut minimal = vec![header];
            minimal.extend(receipt_lines);
            summary_text = minimal.join("\n");
            ecc_report = DeterministicEcc::verify_factored_entities(&entity_states, &summary_text);
        }
        let verified =
            ecc_report.status == EccVerdict::Accept && ecc_report.unverified_indices.is_empty();

        let input = TurnInput::new(
            parent_branch,
            TurnRole::Assistant,
            BlobKind::TurnText,
            summary_text.clone().into_bytes(),
            self.now_ns(),
        )
        .with_authority(AuthorityTier::Assistant)
        .with_sensitivity(eff_sensitivity);
        let parent_handle = self.ingest_input(input, None).await?.ok_or_else(|| {
            compressllm_core::KernelError::InvalidSpan(
                "folded subtrajectory summary produced no parent handle".into(),
            )
        })?;

        let parent_after = {
            let k = self.kernel.lock().await;
            k.assemble(parent_branch, self.estimator.as_ref())?
        };
        let parent_prefix_unchanged = leading_blocks_match(&parent_before, &parent_after);

        Ok(SubtrajectoryFoldResult {
            child_branch,
            parent_handle,
            receipt,
            ecc_report,
            summary_text,
            verified,
            parent_prefix_unchanged,
        })
    }

    /// Runs a deterministic, bounded map pass over archived atoms in `branch_id` (or a single
    /// `blob_filter`), strictly enforcing `max_sensitivity` egress bounds against kernel blob
    /// metadata so disallowed/restricted atoms are never passed to `map_fn`.
    ///
    /// At most `max_atoms + 1` rows are fetched from the store so even fully blocked branches
    /// execute in bounded I/O time.
    pub async fn ctx_map<F>(
        &self,
        branch_id: BranchId,
        blob_filter: Option<BlobId>,
        max_sensitivity: SensitivityTier,
        max_atoms: usize,
        max_matches: usize,
        map_fn: F,
    ) -> Result<CtxMapResult, RuntimeError>
    where
        F: Fn(&QueryMatch) -> Option<String>,
    {
        if max_atoms == 0 || max_matches == 0 {
            return Ok(CtxMapResult::default());
        }

        let (tenant, sensitivity_map, redacted) = {
            let k = self.kernel.lock().await;
            k.branch(branch_id)?;
            let sens: std::collections::BTreeMap<BlobId, SensitivityTier> = k
                .blobs()
                .iter()
                .map(|(id, b)| (*id, b.sensitivity))
                .collect();
            (k.config().tenant.clone(), sens, k.redacted_blobs().clone())
        };

        let atoms = match blob_filter {
            Some(blob_id) => {
                self.store
                    .list_blob_atoms(&tenant, branch_id, blob_id)
                    .await?
            }
            None => {
                self.store
                    .list_branch_atoms_for_map(&tenant, branch_id, max_atoms.saturating_add(1))
                    .await?
            }
        };

        let mut result = CtxMapResult::default();
        for atom in atoms {
            if result
                .scanned_atoms
                .saturating_add(result.blocked_by_sensitivity)
                >= max_atoms
            {
                result.truncated = true;
                break;
            }
            if redacted.contains(&atom.blob_id) {
                continue;
            }
            // Fail closed if blob sensitivity metadata is missing from the kernel.
            let Some(&sens) = sensitivity_map.get(&atom.blob_id) else {
                result.blocked_by_sensitivity = result.blocked_by_sensitivity.saturating_add(1);
                continue;
            };
            if !sens.can_egress_to(max_sensitivity) {
                result.blocked_by_sensitivity = result.blocked_by_sensitivity.saturating_add(1);
                continue;
            }

            result.scanned_atoms = result.scanned_atoms.saturating_add(1);
            if let Some(mapped) = map_fn(&atom) {
                result.matched_atoms = result.matched_atoms.saturating_add(1);
                if result.matches.len() < max_matches {
                    result.matches.push(mapped);
                } else {
                    result.truncated = true;
                    break;
                }
            }
        }

        Ok(result)
    }
}

fn format_receipt_lines(receipt: &FoldControllerReceipt) -> Vec<String> {
    let mut lines = Vec::new();
    if !receipt.unresolved.is_empty() || receipt.overflow_dropped > 0 {
        lines.push(format!(
            "Controller receipt ({} unresolved, {} overflow dropped):",
            receipt.unresolved.len(),
            receipt.overflow_dropped
        ));
        for e in &receipt.unresolved {
            let kind = match e.outcome {
                ToolOutcomeKind::Success => "success",
                ToolOutcomeKind::Failed => "failed",
                ToolOutcomeKind::Denied => "denied",
            };
            let ref_note = e
                .output_ref
                .as_deref()
                .map_or(String::new(), |r| format!(" ref={r}"));
            lines.push(format!(
                "- {} {} ({}) {kind}: {}{ref_note}",
                e.scope, e.path, e.call_id, e.preview
            ));
        }
    }
    lines
}

fn leading_blocks_match(before: &AssembledPrompt, after: &AssembledPrompt) -> bool {
    let prev: Vec<_> = before
        .system_l_pin
        .iter()
        .chain(&before.history_l3)
        .chain(&before.history_l2)
        .chain(&before.history_l1)
        .chain(&before.history_l0)
        .collect();
    let curr: Vec<_> = after
        .system_l_pin
        .iter()
        .chain(&after.history_l3)
        .chain(&after.history_l2)
        .chain(&after.history_l1)
        .chain(&after.history_l0)
        .collect();
    curr.len() >= prev.len()
        && prev
            .iter()
            .zip(curr.iter())
            .all(|(a, b)| a.role == b.role && a.text == b.text && a.level == b.level)
}

fn is_recall_framing_word(lower: &str) -> bool {
    matches!(
        lower,
        "i" | "i'm"
            | "im"
            | "me"
            | "my"
            | "we"
            | "our"
            | "you"
            | "your"
            | "the"
            | "a"
            | "an"
            | "and"
            | "or"
            | "but"
            | "in"
            | "on"
            | "at"
            | "to"
            | "of"
            | "for"
            | "by"
            | "from"
            | "with"
            | "as"
            | "about"
            | "into"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "do"
            | "does"
            | "did"
            | "have"
            | "has"
            | "had"
            | "can"
            | "could"
            | "would"
            | "should"
            | "what"
            | "which"
            | "who"
            | "whom"
            | "where"
            | "when"
            | "why"
            | "how"
            | "many"
            | "much"
            | "this"
            | "that"
            | "these"
            | "those"
            | "there"
            | "their"
            | "they"
            | "it"
            | "its"
            | "some"
            | "any"
            | "checking"
            | "previous"
            | "chat"
            | "conversation"
            | "remind"
            | "remember"
            | "tell"
            | "please"
            | "earlier"
            | "mentioned"
            | "need"
            | "items"
            | "currently"
            | "am"
    )
}

fn tokenize_signal_terms(segment: &str) -> (Vec<String>, Vec<String>) {
    let mut proper_or_num = Vec::new();
    let mut content = Vec::new();
    let mut seen = std::collections::BTreeSet::new();

    for (idx, raw_word) in segment.split_whitespace().enumerate() {
        let clean = raw_word.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
        if clean.chars().count() < 2 {
            continue;
        }
        let lower = clean.to_ascii_lowercase();
        if is_recall_framing_word(&lower) {
            continue;
        }
        if !seen.insert(lower.clone()) {
            continue;
        }
        let is_all_caps = clean
            .chars()
            .all(|c| !c.is_alphabetic() || c.is_uppercase())
            && clean.chars().any(|c| c.is_alphabetic());
        let starts_upper_mid_sentence =
            idx > 0 && clean.chars().next().is_some_and(|c| c.is_uppercase());
        let has_digit = clean.chars().any(|c| c.is_ascii_digit());
        if is_all_caps || starts_upper_mid_sentence || has_digit {
            proper_or_num.push(clean.to_owned());
        } else {
            content.push(clean.to_owned());
        }
    }
    (proper_or_num, content)
}

fn push_unique_subquery(out: &mut Vec<String>, raw_lower: &str, cand: String) {
    let c_low = cand.to_ascii_lowercase();
    if cand.split_whitespace().count() >= 2
        && c_low != raw_lower
        && !out.iter().any(|e| e.to_ascii_lowercase() == c_low)
    {
        out.push(cand);
    }
}

/// Extracts up to `2` deterministic auxiliary sub-queries (entity-focused and disjunctive-clause)
/// so noisy conversational framing does not drown high-signal entities or multi-facet clauses in FTS5 BM25.
pub fn extract_recall_subqueries(query: &str) -> Vec<String> {
    let raw_trimmed = query.trim();
    if raw_trimmed.is_empty() {
        return Vec::new();
    }
    let raw_lower = raw_trimmed.to_ascii_lowercase();
    let mut out: Vec<String> = Vec::new();

    let (proper_or_num, content) = tokenize_signal_terms(raw_trimmed);
    if proper_or_num.len() >= 2 {
        let entity_only: Vec<String> = proper_or_num.iter().take(5).cloned().collect();
        push_unique_subquery(&mut out, &raw_lower, entity_only.join(" "));
    }

    let combined_signal: Vec<String> = proper_or_num
        .iter()
        .chain(content.iter())
        .take(6)
        .cloned()
        .collect();
    if combined_signal.len() >= 2 {
        push_unique_subquery(&mut out, &raw_lower, combined_signal.join(" "));
    }

    if out.len() < 2 {
        let split_clauses = raw_lower
            .find(" or ")
            .map(|pos| (&raw_trimmed[..pos], &raw_trimmed[pos + 4..]))
            .or_else(|| {
                raw_lower
                    .find(" and ")
                    .map(|pos| (&raw_trimmed[..pos], &raw_trimmed[pos + 5..]))
            });
        if let Some((left, right)) = split_clauses {
            let (lp, lc) = tokenize_signal_terms(left);
            let (rp, rc) = tokenize_signal_terms(right);
            let mut right_terms: Vec<String> = rp.into_iter().chain(rc).collect();
            let left_terms: Vec<String> = lp.into_iter().chain(lc).collect();
            if !left_terms.is_empty() && !right_terms.is_empty() {
                if let Some(anchor) = left_terms.first()
                    && !right_terms.iter().any(|t| t.eq_ignore_ascii_case(anchor))
                {
                    right_terms.insert(0, anchor.clone());
                }
                right_terms.truncate(6);
                push_unique_subquery(&mut out, &raw_lower, right_terms.join(" "));
            }
        }
    }

    out.truncate(2);
    out
}

async fn hydrate_sample_turns<S: FtsIndex>(
    store: &S,
    tenant: &TenantKey,
    branch_id: BranchId,
    query: &str,
    samples: &mut [QueryMatch],
) {
    let mut hydrate_turns = Vec::new();
    for s in samples.iter() {
        if !hydrate_turns.contains(&s.turn_seq) {
            hydrate_turns.push(s.turn_seq);
            if hydrate_turns.len() >= 8 {
                break;
            }
        }
    }
    if hydrate_turns.is_empty() {
        return;
    }
    if let Ok(all_turn_atoms) = store
        .get_turn_atoms(tenant, branch_id, &hydrate_turns)
        .await
    {
        let mut grouped: std::collections::BTreeMap<u64, Vec<&QueryMatch>> =
            std::collections::BTreeMap::new();
        for m in &all_turn_atoms {
            grouped.entry(m.turn_seq).or_default().push(m);
        }
        for sample in samples.iter_mut() {
            if let Some(atoms) = grouped.get(&sample.turn_seq) {
                let has_table = atoms
                    .iter()
                    .any(|a| a.excerpt.contains("\n|") || a.excerpt.trim_start().starts_with('|'));
                if atoms.len() > 1 || has_table {
                    let full_turn_text: String = atoms
                        .iter()
                        .map(|a| a.excerpt.trim())
                        .filter(|t| !t.is_empty())
                        .collect::<Vec<_>>()
                        .join("\n");
                    if !full_turn_text.is_empty() {
                        sample.excerpt = build_query_excerpt(&full_turn_text, Some(query), 420);
                    }
                }
            }
        }
    }
}

fn contains_whole_phrase_ascii(haystack_lower: &str, needle_lower: &str) -> bool {
    if needle_lower.len() < 2 {
        return false;
    }
    let hb = haystack_lower.as_bytes();
    let mut search_from = 0usize;
    while let Some(rel) = haystack_lower[search_from..].find(needle_lower) {
        let start = search_from + rel;
        let end = start + needle_lower.len();
        let left_ok = start == 0 || !hb[start - 1].is_ascii_alphanumeric();
        let right_ok = end == hb.len() || !hb[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        search_from = start + 1;
    }
    false
}

fn collect_query_dossier_entities(
    overlay: &compressllm_core::overlay::CausalOverlay,
    query: &str,
) -> Vec<String> {
    let mut candidates = compressllm_core::kernel::extract_salient_proper_nouns(query);
    let q_lower = query.to_ascii_lowercase();
    for ent in overlay.known_dossier_entities() {
        let ent_lower = ent.to_ascii_lowercase();
        if contains_whole_phrase_ascii(&q_lower, &ent_lower)
            && !candidates.iter().any(|c| c.eq_ignore_ascii_case(ent))
        {
            candidates.push(ent.to_owned());
        }
    }
    candidates.truncate(4);
    candidates
}

fn is_nominal_bridge_filler(word_lower: &str) -> bool {
    is_recall_framing_word(word_lower)
        || matches!(
            word_lower,
            "been"
                | "just"
                | "really"
                | "very"
                | "about"
                | "since"
                | "when"
                | "that"
                | "this"
                | "with"
                | "from"
                | "they"
                | "them"
                | "have"
                | "were"
                | "what"
                | "said"
                | "says"
                | "told"
                | "also"
                | "more"
                | "much"
                | "like"
                | "some"
                | "into"
                | "over"
                | "only"
                | "then"
                | "than"
                | "years"
                | "months"
                | "weeks"
                | "days"
                | "time"
                | "last"
                | "next"
                | "good"
                | "great"
                | "still"
                | "back"
                | "here"
                | "there"
                | "think"
                | "know"
                | "want"
                | "going"
                | "make"
                | "made"
                | "doing"
                | "done"
                | "she"
                | "her"
                | "hers"
                | "him"
                | "his"
                | "their"
                | "theirs"
                | "ours"
                | "your"
                | "yours"
        )
}

fn extract_nominal_bridge_bigrams(
    query_terms: &[String],
    seed_entities: &[String],
    hop1_samples: &[QueryMatch],
) -> Vec<String> {
    let q_lowers: Vec<String> = query_terms.iter().map(|t| t.to_ascii_lowercase()).collect();
    let entity_lowers: std::collections::BTreeSet<String> = seed_entities
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();

    let predicate_lowers: Vec<String> = {
        let non_ent: Vec<String> = q_lowers
            .iter()
            .filter(|q| !entity_lowers.contains(q.as_str()))
            .cloned()
            .collect();
        if non_ent.is_empty() {
            q_lowers.clone()
        } else {
            non_ent
        }
    };

    let mut scores: std::collections::BTreeMap<String, i64> = std::collections::BTreeMap::new();
    for (sample_idx, sample) in hop1_samples.iter().take(3).enumerate() {
        let words: Vec<String> = sample
            .excerpt
            .split_whitespace()
            .map(|w| {
                w.trim_matches(|c: char| !c.is_alphabetic())
                    .to_ascii_lowercase()
            })
            .filter(|w| !w.is_empty())
            .collect();

        let matched_indices: Vec<usize> = words
            .iter()
            .enumerate()
            .filter_map(|(idx, w)| {
                if w.chars().count() < 3 {
                    return None;
                }
                let is_match = predicate_lowers.iter().any(|q| {
                    if q.chars().count() < 3 {
                        return false;
                    }
                    if w == q {
                        return true;
                    }
                    w.chars().count() >= 4
                        && q.chars().count() >= 4
                        && w.chars().take(4).eq(q.chars().take(4))
                });
                is_match.then_some(idx)
            })
            .collect();

        let rank_bonus = if sample_idx == 0 { 2 } else { 0 };
        for win_idx in 0..words.len().saturating_sub(1) {
            let w1 = &words[win_idx];
            let w2 = &words[win_idx + 1];
            if w1.len() < 4
                || w2.len() < 4
                || w1 == w2
                || is_nominal_bridge_filler(w1)
                || is_nominal_bridge_filler(w2)
                || entity_lowers.contains(w1)
                || entity_lowers.contains(w2)
            {
                continue;
            }
            let in_query_both =
                q_lowers.iter().any(|q| q == w1) && q_lowers.iter().any(|q| q == w2);
            if in_query_both {
                continue;
            }
            let near_query = matched_indices
                .iter()
                .any(|&mi| mi.abs_diff(win_idx) <= 6 || mi.abs_diff(win_idx + 1) <= 6);
            let delta = rank_bonus + if near_query { 3 } else { 1 };
            let phrase = format!("{w1} {w2}");
            *scores.entry(phrase).or_insert(0) += delta;
        }
    }

    let mut ranked: Vec<(i64, String)> = scores.into_iter().map(|(p, s)| (s, p)).collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked.into_iter().map(|(_, p)| p).take(2).collect()
}

/// Extracts up to `2` deterministic Hop-2 bridge queries plus expanded entity seeds
/// by mining salient proper nouns and nominal content bigrams in Hop-1 excerpts and matching entity dossiers.
pub fn extract_hop2_bridge_queries(
    query: &str,
    hop1_samples: &[QueryMatch],
    seed_entities: &[String],
    dossier_lines: &[String],
) -> (Vec<String>, Vec<String>) {
    let raw_lower = query.trim().to_ascii_lowercase();
    let (q_proper, q_common) = tokenize_signal_terms(query);
    let mut query_terms: Vec<String> =
        Vec::with_capacity(q_proper.len() + q_common.len() + seed_entities.len());
    query_terms.extend(q_proper.iter().cloned());
    query_terms.extend(q_common.iter().cloned());
    query_terms.extend(seed_entities.iter().cloned());

    let mut bridge_counts: std::collections::BTreeMap<String, (usize, String)> =
        std::collections::BTreeMap::new();
    for text in hop1_samples
        .iter()
        .take(4)
        .map(|s| s.excerpt.as_str())
        .chain(dossier_lines.iter().take(16).map(String::as_str))
    {
        for noun in compressllm_core::kernel::extract_salient_proper_nouns(text) {
            let lower = noun.to_ascii_lowercase();
            if lower.len() < 3
                || is_recall_framing_word(&lower)
                || seed_entities.iter().any(|s| s.eq_ignore_ascii_case(&noun))
                || q_proper.iter().any(|p| p.eq_ignore_ascii_case(&noun))
            {
                continue;
            }
            let entry = bridge_counts.entry(lower).or_insert((0, noun));
            entry.0 += 1;
        }
    }

    let mut ranked_bridges: Vec<(usize, String)> = bridge_counts.into_values().collect();
    ranked_bridges.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let bridge_entities: Vec<String> = ranked_bridges.into_iter().map(|(_, s)| s).take(3).collect();
    let nominal_bigrams = extract_nominal_bridge_bigrams(&query_terms, seed_entities, hop1_samples);

    let mut ppr_entities: Vec<String> = Vec::new();
    for ent in seed_entities
        .iter()
        .chain(q_proper.iter())
        .chain(bridge_entities.iter().take(2))
    {
        if !ppr_entities.iter().any(|e| e.eq_ignore_ascii_case(ent)) {
            ppr_entities.push(ent.clone());
            if ppr_entities.len() >= 6 {
                break;
            }
        }
    }

    let mut out = Vec::new();
    let anchor = seed_entities
        .first()
        .or_else(|| q_proper.first())
        .or_else(|| q_common.first())
        .cloned();
    if let Some(bg) = nominal_bigrams.first() {
        let cand = match &anchor {
            Some(a) => format!("{a} \"{bg}\""),
            None => format!("\"{bg}\""),
        };
        push_unique_subquery(&mut out, &raw_lower, cand);
    }
    if out.len() < 2
        && let Some(first_bridge) = bridge_entities.first()
    {
        let mut terms = Vec::new();
        if let Some(ref a) = anchor {
            terms.push(a.clone());
        }
        terms.push(first_bridge.clone());
        for kw in q_common.iter().take(2) {
            if !terms.iter().any(|t| t.eq_ignore_ascii_case(kw)) {
                terms.push(kw.clone());
            }
        }
        push_unique_subquery(&mut out, &raw_lower, terms.join(" "));
    }
    if out.len() < 2
        && let Some(second_bridge) = bridge_entities.get(1)
    {
        let mut terms = Vec::new();
        if let Some(ref a) = anchor {
            terms.push(a.clone());
        }
        terms.push(second_bridge.clone());
        if let Some(kw) = q_common.first()
            && !terms.iter().any(|t| t.eq_ignore_ascii_case(kw))
        {
            terms.push(kw.clone());
        }
        push_unique_subquery(&mut out, &raw_lower, terms.join(" "));
    }
    if out.len() < 2
        && let Some(bg2) = nominal_bigrams.get(1)
    {
        let cand = match &anchor {
            Some(a) => format!("{a} \"{bg2}\""),
            None => format!("\"{bg2}\""),
        };
        push_unique_subquery(&mut out, &raw_lower, cand);
    }

    out.truncate(2);
    (out, ppr_entities)
}

#[cfg(test)]
mod tests {
    use super::*;
    use compressllm_core::{AuthorityTier, BlobKind, SensitivityTier, TenantKey, TurnRole};
    use compressllm_store::SqliteStore;
    use smallvec::SmallVec;

    #[tokio::test]
    async fn execute_ctx_search_with_limit_returns_chronological_turns() {
        let store = Arc::new(SqliteStore::open_in_memory().unwrap());
        let tenant = TenantKey::from_bytes([7u8; 32]);
        let (cfg, policy) =
            RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant, "chrono-test");
        let session = ContextSessionBuilder::new(store, cfg, policy)
            .build()
            .unwrap();

        let turns = [
            "Turn 1 earlier baseline mention of milestone rocket launch.",
            "Turn 2 noisy middle filler with repeated milestone rocket launch milestone rocket launch.",
            "Turn 3 latest milestone rocket update with exact launch outcome.",
        ];
        for (idx, text) in turns.iter().enumerate() {
            session
                .ingest_turn(
                    BranchId::MAIN,
                    TurnRole::User,
                    AuthorityTier::User,
                    SensitivityTier::Internal,
                    BlobKind::TurnText,
                    text.as_bytes().to_vec(),
                    SmallVec::new(),
                    (idx as u64 + 1) * 100,
                )
                .await
                .unwrap();
        }
        session.flush_background_tasks().await;

        let out = session
            .execute_ctx_search_with_limit(
                BranchId::MAIN,
                CtxSearchArgs {
                    query: "milestone rocket launch".into(),
                    scope: None,
                    count_only: Some(false),
                },
                8,
            )
            .await
            .unwrap();

        let seqs: Vec<u64> = out
            .lines()
            .filter_map(|l| l.strip_prefix("[turn "))
            .filter_map(|rest| rest.split(']').next()?.parse::<u64>().ok())
            .collect();
        assert_eq!(seqs.len(), 3, "out={out}");
        assert!(seqs.windows(2).all(|w| w[0] <= w[1]), "seqs={seqs:?}");
    }

    #[tokio::test]
    async fn execute_ctx_search_with_context_expands_adjacent_turn_for_coreference() {
        let store = Arc::new(SqliteStore::open_in_memory().unwrap());
        let tenant = TenantKey::from_bytes([8u8; 32]);
        let (cfg, policy) =
            RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant, "ctx-expand");
        let session = ContextSessionBuilder::new(store, cfg, policy)
            .build()
            .unwrap();

        let turns = [
            "Turn 1 unrelated opener about organizing kitchen shelves.",
            "Turn 2 greeting about weekend errands.",
            "Turn 3 assistant: The Cartwheel app is great for saving money at Target.",
            "Turn 4 user: I actually redeemed a $5 coupon on coffee creamer last Sunday.",
            "Turn 5 assistant: Glad the surprise coupon helped lower your bill!",
        ];
        for (idx, text) in turns.iter().enumerate() {
            let role = if idx == 2 || idx == 4 {
                TurnRole::Assistant
            } else {
                TurnRole::User
            };
            session
                .ingest_turn(
                    BranchId::MAIN,
                    role,
                    AuthorityTier::User,
                    SensitivityTier::Internal,
                    BlobKind::TurnText,
                    text.as_bytes().to_vec(),
                    SmallVec::new(),
                    (idx as u64 + 1) * 100,
                )
                .await
                .unwrap();
        }
        session.flush_background_tasks().await;

        let out = session
            .execute_ctx_search_with_context(
                BranchId::MAIN,
                CtxSearchArgs {
                    query: "Where did I redeem a $5 coupon on coffee creamer?".into(),
                    scope: None,
                    count_only: Some(false),
                },
                8,
                1,
            )
            .await
            .unwrap();

        assert!(
            out.contains("[turn 3 (ctx)]"),
            "expected turn 3 context in {out}"
        );
        assert!(
            out.contains("Target"),
            "expected Target from turn 3 in {out}"
        );
        assert!(
            out.contains("[turn 4]"),
            "expected direct hit turn 4 in {out}"
        );
    }

    #[tokio::test]
    async fn archived_verdicts_are_never_prefetch_candidates_or_mounts() {
        struct InspectRouter;
        #[async_trait::async_trait]
        impl PrefetchRouter for InspectRouter {
            fn max_allowed_sensitivity(&self) -> SensitivityTier {
                SensitivityTier::Internal
            }
            async fn route(
                &self,
                _: &str,
                candidates: &[ArchivedCandidate],
            ) -> Result<PrefetchDecision, CompactionFailure> {
                assert!(candidates.is_empty());
                Ok(PrefetchDecision::Mount {
                    handle: HandleId::main(1),
                    page: 1,
                    max_tokens: 128,
                })
            }
        }
        let store = Arc::new(SqliteStore::open_in_memory().unwrap());
        let (mut cfg, policy) = RuntimeConfig::from_persona(
            PersonaPreset::CodingAgentHarness,
            TenantKey::from_bytes([37; 32]),
            "check-prefetch",
        );
        cfg.budget = compressllm_core::TokenBudget::new(512).with_safety_margin(0, 0);
        let session = ContextSessionBuilder::new(store, cfg, policy)
            .with_estimator(Arc::new(compressllm_core::DefaultHeuristicEstimator))
            .with_prefetch_router(Arc::new(InspectRouter))
            .build()
            .unwrap();
        let main = BranchId::MAIN;
        let revision = session.workspace_revision(main).await.unwrap();
        let text = "violetprobe passed ".repeat(180);
        let handle = session
            .ingest_work(
                TurnInput::new(
                    main,
                    TurnRole::Tool,
                    BlobKind::LogOutput,
                    text.into_bytes(),
                    1,
                ),
                "suite".into(),
                WorkKind::Verification {
                    revision,
                    passed: true,
                },
                vec![],
            )
            .await
            .unwrap();
        assert_eq!(handle, HandleId::main(1));
        assert!(
            session
                .kernel
                .lock()
                .await
                .branch(main)
                .unwrap()
                .l0()
                .is_empty()
        );
        session
            .observe_entity(main, EntityId::Resource("src/lib.rs".into()))
            .await
            .unwrap();
        for query in ["violetprobe", "unmatched"] {
            let view = session
                .assemble_for_provider(main, Some(query))
                .await
                .unwrap();
            assert!(
                view.assembled
                    .ephemeral_post_turn_tail
                    .iter()
                    .all(|b| !b.text.contains("violetprobe") && !b.text.contains("[hint:"))
            );
        }
    }

    #[tokio::test]
    async fn assemble_for_provider_prefetch_finds_old_archived_handles_via_fts() {
        let store = Arc::new(SqliteStore::open_in_memory().unwrap());
        let tenant = TenantKey::from_bytes([9u8; 32]);
        let (mut cfg, mut policy) =
            RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant, "fts-prefetch");
        cfg.budget = compressllm_core::TokenBudget::new(1_200)
            .with_safety_margin(64, 500)
            .with_page_token_limit(96);
        cfg.l0_soft_watermark_bps = 3_000;
        cfg.l0_hard_cap_bps = 9_500;
        cfg.drain_fraction_bps = 8_000;
        policy.sync_compaction = true;

        let session = ContextSessionBuilder::new(store, cfg, policy)
            .build()
            .unwrap();
        session
            .ingest_turn(
                BranchId::MAIN,
                TurnRole::User,
                AuthorityTier::User,
                SensitivityTier::Internal,
                BlobKind::TurnText,
                b"Special unique artifact: sapphire_compass_912 stored in locker.".to_vec(),
                SmallVec::new(),
                1_000,
            )
            .await
            .unwrap();

        for idx in 2..=14u64 {
            let filler = format!(
                "Turn {idx} unrelated routine conversation about weather and grocery errands. {}",
                "more routine sentences without special artifact ".repeat(8)
            );
            session
                .ingest_turn(
                    BranchId::MAIN,
                    TurnRole::User,
                    AuthorityTier::User,
                    SensitivityTier::Internal,
                    BlobKind::TurnText,
                    filler.into_bytes(),
                    SmallVec::new(),
                    idx * 1_000,
                )
                .await
                .unwrap();
        }
        session.flush_background_tasks().await;

        let before = session
            .assemble_for_provider(BranchId::MAIN, None)
            .await
            .unwrap();
        let after = session
            .assemble_for_provider(
                BranchId::MAIN,
                Some("Where is sapphire_compass_912 stored?"),
            )
            .await
            .unwrap();

        assert_eq!(
            before.assembled.prefix_hash, after.assembled.prefix_hash,
            "I4 prefix hash must remain invariant when FTS prefetch attaches ephemeral tail"
        );
        let tail_text: String = after
            .assembled
            .ephemeral_post_turn_tail
            .iter()
            .map(|b| b.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            tail_text.contains("sapphire_compass_912") || tail_text.contains("[#"),
            "expected archived FTS match in ephemeral_post_turn_tail, got: {tail_text}"
        );
    }

    #[tokio::test]
    async fn hybrid_rrf_recall_retrieves_semantic_match_with_zero_lexical_overlap() {
        struct SemanticMockEmbedder;

        #[async_trait::async_trait]
        impl EmbedderStage for SemanticMockEmbedder {
            fn model_id(&self) -> &str {
                "semantic-mock"
            }

            fn max_allowed_sensitivity(&self) -> SensitivityTier {
                SensitivityTier::Restricted
            }

            async fn embed_documents(
                &self,
                inputs: &[String],
            ) -> Result<Vec<Vec<f32>>, CompactionFailure> {
                Ok(inputs
                    .iter()
                    .map(|s| {
                        let low = s.to_ascii_lowercase();
                        if low.contains("blazer") || low.contains("clothing") {
                            vec![0.98, 0.20, 0.0]
                        } else {
                            vec![0.0, 0.0, 1.0]
                        }
                    })
                    .collect())
            }
        }

        let store = Arc::new(SqliteStore::open_in_memory().unwrap());
        let tenant = TenantKey::from_bytes([12u8; 32]);
        let (cfg, mut policy) =
            RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant, "hybrid-rrf");
        policy.auto_embed_on_ingest = false;
        let session = ContextSessionBuilder::new(store, cfg, policy)
            .with_embedder(Arc::new(SemanticMockEmbedder))
            .build()
            .unwrap();

        let turns = [
            "Pick up dry cleaning for the navy blue blazer worn to the meeting.",
            "Discussed hiking trails and weekend weather forecast.",
        ];
        for (idx, txt) in turns.iter().enumerate() {
            session
                .ingest_turn(
                    BranchId::MAIN,
                    TurnRole::User,
                    AuthorityTier::User,
                    SensitivityTier::Internal,
                    BlobKind::TurnText,
                    txt.as_bytes().to_vec(),
                    SmallVec::new(),
                    (idx as u64 + 1) * 100,
                )
                .await
                .unwrap();
        }
        session.flush_background_tasks().await;

        let indexed = session
            .index_pending_embeddings(BranchId::MAIN, 16)
            .await
            .unwrap();
        assert_eq!(indexed, 2);

        // Zero lexical overlap with "blazer" or "cleaning"!
        let out = session
            .execute_ctx_search_with_context(
                BranchId::MAIN,
                CtxSearchArgs {
                    query: "clothing items errand".into(),
                    scope: None,
                    count_only: Some(false),
                },
                5,
                1,
            )
            .await
            .unwrap();
        assert!(out.contains("navy blue blazer"), "out={out}");
    }

    #[tokio::test]
    async fn same_turn_sibling_hydration_recovers_table_atom_when_title_atom_matches_first() {
        let store = Arc::new(SqliteStore::open_in_memory().unwrap());
        let tenant = TenantKey::from_bytes([19u8; 32]);
        let (cfg, mut policy) = RuntimeConfig::from_persona(
            PersonaPreset::CodingAgentHarness,
            tenant.clone(),
            "sibling-table",
        );
        policy.auto_embed_on_ingest = false;
        let session = ContextSessionBuilder::new(store.clone(), cfg, policy)
            .build()
            .unwrap();

        // Turn 1..=20: Distractor turns + Turn 5 containing split multi-atom table where Atom 1 is
        // the title/intro matching "shift rotation sheet" and Atom 2 is the table row for Sunday/Admon.
        let seg = compressllm_core::segment::DefaultLogicalSegmenter;
        let est = compressllm_core::DefaultHeuristicEstimator;
        for turn_seq in 1u64..=20 {
            let text = if turn_seq == 5 {
                concat!(
                    "Sure, here is the shift rotation sheet for GM social media agents.\n\n",
                    "| Day | 8 am - 4 pm (Day Shift) | 12 pm - 8 pm (Afternoon Shift) |\n",
                    "| --- | --- | --- |\n",
                    "| Sunday | Admon | Magdy |\n",
                    "| Monday | Mostafa | Nemr |"
                )
                .to_owned()
            } else {
                format!(
                    "Distractor chat turn {turn_seq} about grocery shopping and weather updates."
                )
            };
            let bid = store
                .put_blob(
                    &tenant,
                    &BlobKind::TurnText,
                    text.as_bytes(),
                    turn_seq * 100,
                )
                .await
                .unwrap();
            // Force multi-atom split on turn 5 using page_token_limit = 28.
            let atoms = compressllm_core::segment::Segmenter::segment(
                &seg,
                bid,
                &BlobKind::TurnText,
                text.as_bytes(),
                28,
                &est,
            );
            if turn_seq == 5 {
                assert!(atoms.len() >= 2, "expected turn 5 split into >=2 atoms");
            }
            store
                .index_atoms(&tenant, BranchId::MAIN, turn_seq, bid, &atoms)
                .await
                .unwrap();
        }

        let out = session
            .execute_ctx_search_with_context(
                BranchId::MAIN,
                CtxSearchArgs {
                    query: "I'm checking our previous chat about the shift rotation sheet for GM social media agents. Can you remind me what was the rotation for Admon on a Sunday?".into(),
                    scope: None,
                    count_only: Some(false),
                },
                8,
                1,
            )
            .await
            .unwrap();
        assert!(
            out.contains("8 am - 4 pm"),
            "missing table header in out:\n{out}"
        );
        assert!(
            out.contains("| Sunday | Admon | Magdy |"),
            "missing Sunday row in out:\n{out}"
        );
    }

    #[tokio::test]
    async fn multi_facet_subquery_rrf_recalls_entity_and_disjunctive_clauses() {
        let sub_table = extract_recall_subqueries(
            "I'm checking our previous chat about the shift rotation sheet for GM social media agents. Can you remind me what was the rotation for Admon on a Sunday?",
        );
        assert!(
            sub_table
                .iter()
                .any(|q| q.contains("Admon") && q.contains("Sunday")),
            "expected entity sub-query containing Admon and Sunday: {sub_table:?}"
        );

        let sub_or = extract_recall_subqueries(
            "How many items of clothing do I need to pick up or return from a store?",
        );
        assert!(
            sub_or
                .iter()
                .any(|q| q.contains("return") && q.contains("store")),
            "expected disjunctive sub-query containing return and store: {sub_or:?}"
        );

        let store = Arc::new(SqliteStore::open_in_memory().unwrap());
        let tenant = TenantKey::from_bytes([21u8; 32]);
        let (cfg, mut policy) =
            RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant, "multi-facet");
        policy.auto_embed_on_ingest = false;
        let session = ContextSessionBuilder::new(store, cfg, policy)
            .build()
            .unwrap();

        let turns = [
            "Checking my calendar for dentist appointment next week.",
            "Picked up my dry cleaning blazer after work yesterday.",
            "Need to pick up new exchange boots at Zara soon.",
            "Must return the oversized winter coat back to the store before Friday.",
        ];
        for (idx, txt) in turns.iter().enumerate() {
            session
                .ingest_turn(
                    BranchId::MAIN,
                    TurnRole::User,
                    AuthorityTier::User,
                    SensitivityTier::Internal,
                    BlobKind::TurnText,
                    txt.as_bytes().to_vec(),
                    SmallVec::new(),
                    (idx as u64 + 1) * 100,
                )
                .await
                .unwrap();
        }
        session.flush_background_tasks().await;

        let out = session
            .execute_ctx_search_with_context(
                BranchId::MAIN,
                CtxSearchArgs {
                    query:
                        "How many items of clothing do I need to pick up or return from a store?"
                            .into(),
                    scope: None,
                    count_only: Some(false),
                },
                8,
                0,
            )
            .await
            .unwrap();
        assert!(out.contains("Zara"), "expected pickup turn in out:\n{out}");
        assert!(
            out.contains("winter coat"),
            "expected return-store turn in out:\n{out}"
        );
    }

    #[tokio::test]
    async fn format_active_facts_block_and_assemble_surface_superseded_history() {
        let store = Arc::new(compressllm_store::InMemoryStore::new());
        let tenant = TenantKey::from_bytes([31u8; 32]);
        let (cfg, mut policy) = RuntimeConfig::from_persona(
            PersonaPreset::PersonalMcpAssistant,
            tenant,
            "superseded-facts",
        );
        policy.auto_embed_on_ingest = false;
        let session = ContextSessionBuilder::new(store, cfg, policy)
            .build()
            .unwrap();

        session
            .ingest_turn(
                BranchId::MAIN,
                TurnRole::User,
                AuthorityTier::User,
                SensitivityTier::Internal,
                BlobKind::TurnText,
                b"Turn 1 context".to_vec(),
                SmallVec::new(),
                100,
            )
            .await
            .unwrap();

        {
            let mut k = session.kernel.lock().await;
            let p1 = compressllm_core::PieceId([10u8; 32]);
            let p2 = compressllm_core::PieceId([20u8; 32]);
            let mut b = |e| k.record_causal_edge(BranchId::MAIN, e).unwrap();
            b(compressllm_core::overlay::CausalEdge::FactUpdated {
                slot: "home_city".into(),
                value: "Portland".into(),
                piece: p1,
                turn_seq: 1,
            });
            b(compressllm_core::overlay::CausalEdge::FactUpdated {
                slot: "home_city".into(),
                value: "Seattle".into(),
                piece: p2,
                turn_seq: 4,
            });
        }

        let block = session
            .format_active_facts_block(BranchId::MAIN, 8)
            .await
            .unwrap();
        assert!(
            block.contains("- home_city: Seattle (turn 4) [superseded: Portland (turn 1)]"),
            "unexpected active facts block:\n{block}"
        );

        let rendered = session
            .assemble_for_provider(BranchId::MAIN, Some("Did I live in Portland earlier?"))
            .await
            .unwrap();
        let tail_joined: String = rendered
            .assembled
            .ephemeral_post_turn_tail
            .iter()
            .map(|b| b.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            tail_joined.contains("[active_fact: home_city=Seattle (was: Portland)]"),
            "expected superseded note in tail:\n{tail_joined}"
        );
    }

    #[tokio::test]
    async fn coding_agent_persona_masks_stale_tool_outputs_losslessly() {
        let store = Arc::new(compressllm_store::InMemoryStore::new());
        let tenant = TenantKey::from_bytes([32u8; 32]);
        let (mut cfg, mut policy) =
            RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant, "masking-test");
        cfg.l0_tool_mask_min_tokens = 16;
        policy.auto_embed_on_ingest = false;
        let session = ContextSessionBuilder::new(store, cfg, policy)
            .build()
            .unwrap();

        let verbose = format!(
            "TOOL_FIRST_LINE_77\n{}\nEND_SENTINEL_99",
            "tool stdout diagnostic line ".repeat(10)
        );
        session
            .ingest_turn(
                BranchId::MAIN,
                TurnRole::Tool,
                AuthorityTier::ToolOutput,
                SensitivityTier::Internal,
                BlobKind::ToolPair {
                    tool_name: "grep".into(),
                },
                verbose.clone().into_bytes(),
                SmallVec::new(),
                100,
            )
            .await
            .unwrap();

        for i in 2..=5u64 {
            session
                .ingest_turn(
                    BranchId::MAIN,
                    TurnRole::User,
                    AuthorityTier::User,
                    SensitivityTier::Internal,
                    BlobKind::TurnText,
                    format!("Follow up {i}").into_bytes(),
                    SmallVec::new(),
                    i * 100,
                )
                .await
                .unwrap();
        }

        session
            .mask_stale_l0_tool_outputs(BranchId::MAIN)
            .await
            .unwrap();
        let rendered = session
            .assemble_for_provider(BranchId::MAIN, None)
            .await
            .unwrap();
        assert!(
            rendered.assembled.history_l0[0]
                .text
                .starts_with("[ToolOutput masked ")
        );
        assert!(
            rendered.assembled.history_l0[0]
                .text
                .contains("TOOL_FIRST_LINE_77")
        );

        let raw =
            String::from_utf8(session.reconstruct_raw(BranchId::MAIN).await.unwrap()).unwrap();
        assert!(raw.contains("END_SENTINEL_99"));
    }

    #[tokio::test]
    async fn two_hop_bridge_recall_resolves_home_country_to_sweden() {
        let store = Arc::new(SqliteStore::open_in_memory().unwrap());
        let tenant = TenantKey::from_bytes([17u8; 32]);
        let (cfg, policy) =
            RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant, "hop2-test");
        let session = ContextSessionBuilder::new(store, cfg, policy)
            .build()
            .unwrap();

        let turns = [
            "Caroline moved from her home country 4 years ago together with Astrid.",
            "Turn 2 filler about morning espresso and rainy commute.",
            "Turn 3 filler about grocery shopping lists and weekend errands.",
            "Turn 4 filler about watercolor brushes and sketchbook paper.",
            "Astrid grew up in Sweden and still visits Gothenburg every winter.",
        ];
        for (idx, text) in turns.iter().enumerate() {
            session
                .ingest_turn(
                    BranchId::MAIN,
                    TurnRole::User,
                    AuthorityTier::User,
                    SensitivityTier::Internal,
                    BlobKind::TurnText,
                    text.as_bytes().to_vec(),
                    SmallVec::new(),
                    (idx as u64 + 1) * 100,
                )
                .await
                .unwrap();
        }
        session.flush_background_tasks().await;

        let out = session
            .execute_ctx_search_with_limit(
                BranchId::MAIN,
                CtxSearchArgs {
                    query: "Where did Caroline move from 4 years ago?".into(),
                    scope: None,
                    count_only: Some(false),
                },
                5,
            )
            .await
            .unwrap();
        assert!(
            out.contains("Sweden") && out.contains("Caroline moved from her home country"),
            "expected Hop-1 and Hop-2/PPR bridge turn (`Sweden`) in ctx_search output:\n{out}"
        );
    }

    #[tokio::test]
    async fn entity_dossier_surfaces_single_parent_and_accumulated_activities() {
        let store = Arc::new(SqliteStore::open_in_memory().unwrap());
        let tenant = TenantKey::from_bytes([18u8; 32]);
        let (cfg, policy) =
            RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant, "dossier-test");
        let session = ContextSessionBuilder::new(store, cfg, policy)
            .build()
            .unwrap();

        for i in 1..=6u64 {
            let text = match i {
                1 => "Caroline became a single parent after her divorce.",
                2 => "Caroline enjoys pottery on weekends.",
                3 => "Caroline also runs half marathons with her local club.",
                _ => "General chat turn about weather and books.",
            };
            session
                .ingest_turn(
                    BranchId::MAIN,
                    TurnRole::User,
                    AuthorityTier::User,
                    SensitivityTier::Internal,
                    BlobKind::TurnText,
                    text.as_bytes().to_vec(),
                    SmallVec::new(),
                    i * 100,
                )
                .await
                .unwrap();
        }
        session.flush_background_tasks().await;

        {
            let mut k = session.kernel.lock().await;
            let p1 = compressllm_core::PieceId([21u8; 32]);
            let p2 = compressllm_core::PieceId([22u8; 32]);
            let p3 = compressllm_core::PieceId([23u8; 32]);
            let p4 = compressllm_core::PieceId([24u8; 32]);
            let mut b = |e| k.record_causal_edge(BranchId::MAIN, e).unwrap();
            b(compressllm_core::overlay::CausalEdge::FactUpdated {
                slot: "entity:Caroline|relationship status".into(),
                value: "Single (single parent)".into(),
                piece: p1,
                turn_seq: 1,
            });
            b(compressllm_core::overlay::CausalEdge::FactUpdated {
                slot: "entity:Caroline|activity".into(),
                value: "pottery".into(),
                piece: p2,
                turn_seq: 2,
            });
            b(compressllm_core::overlay::CausalEdge::FactUpdated {
                slot: "entity:Caroline|activity".into(),
                value: "running half marathons".into(),
                piece: p3,
                turn_seq: 3,
            });
            b(
                compressllm_core::overlay::CausalEdge::EntityObservationRecorded {
                    entity: "Caroline".into(),
                    text: "Caroline moved from Sweden 4 years ago.".into(),
                    piece: p4,
                    turn_seq: 4,
                },
            );
        }

        let dossier = session
            .format_entity_dossier_for_query(
                BranchId::MAIN,
                "What is Caroline's relationship status and what activities does she do?",
                8,
            )
            .await
            .expect("expected Caroline dossier");
        assert!(dossier.contains("relationship status: Single (single parent)"));
        assert!(dossier.contains("pottery"));
        assert!(dossier.contains("running half marathons"));
        assert!(dossier.contains("Sweden"));

        let rendered = session
            .assemble_for_provider(BranchId::MAIN, Some("Tell me about Caroline"))
            .await
            .unwrap();
        let tail_joined: String = rendered
            .assembled
            .ephemeral_post_turn_tail
            .iter()
            .map(|b| b.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            tail_joined.contains("[entity_dossier: Caroline:"),
            "expected entity_dossier in ephemeral_post_turn_tail:\n{tail_joined}"
        );
    }

    #[tokio::test]
    async fn two_hop_nominal_bridge_resolves_home_country_to_sweden() {
        let store = Arc::new(SqliteStore::open_in_memory().unwrap());
        let tenant = TenantKey::from_bytes([19u8; 32]);
        let (cfg, policy) = RuntimeConfig::from_persona(
            PersonaPreset::CodingAgentHarness,
            tenant,
            "nominal-bridge-test",
        );
        let session = ContextSessionBuilder::new(store, cfg, policy)
            .build()
            .unwrap();

        let turns = [
            "Caroline said she has known her friends for 4 years since moving from her home country.",
            "Caroline and Melanie talked about dark roast coffee on Monday.",
            "Caroline and Melanie discussed favorite fiction books and rainy weather.",
            "Caroline and Melanie chatted about grocery lists and weekend errands.",
            "Caroline and Melanie talked about ambient music and guitar strings.",
            "Caroline and Melanie mentioned walking in the park before dinner.",
            "Caroline shared a photo of a necklace from her grandma in her home country, Sweden.",
        ];
        for (idx, text) in turns.iter().enumerate() {
            session
                .ingest_turn(
                    BranchId::MAIN,
                    TurnRole::User,
                    AuthorityTier::User,
                    SensitivityTier::Internal,
                    BlobKind::TurnText,
                    text.as_bytes().to_vec(),
                    SmallVec::new(),
                    (idx as u64 + 1) * 100,
                )
                .await
                .unwrap();
        }
        session.flush_background_tasks().await;

        let out = session
            .execute_ctx_search_with_limit(
                BranchId::MAIN,
                CtxSearchArgs {
                    query: "Where did Caroline move from 4 years ago?".into(),
                    scope: None,
                    count_only: Some(false),
                },
                4,
            )
            .await
            .unwrap();
        assert!(
            out.contains("Sweden"),
            "expected nominal bigram bridge `home country` to retrieve Turn 7 (`Sweden`):\n{out}"
        );
    }
}
