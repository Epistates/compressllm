use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use smallvec::SmallVec;

use std::sync::Arc;

use compressllm_core::handoff::{HandoffPlan, HandoffReply};
use compressllm_core::{
    AuthorityTier, BlobKind, BranchId, Clock, CompactionDraft, CompactionFailure, ConstraintId,
    ConstraintInput, Effect, EntityId, EstimatorChoice, HandleId, JobId, MonotonicClock,
    ProviderCacheProfile, SensitivityTier, SessionConfig, SessionKernel, TenantKey, TokenBudget,
    TokenEstimator, TurnInput, TurnRole, assembler::DefaultProviderRenderer,
    assembler::ProviderRenderer,
};

/// The session config as JSON. Unknown keys are rejected, so a misspelled knob is an error rather
/// than a silently ignored default. Every key but `tenant_hex` is optional.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BridgeConfig {
    pub tenant_hex: Option<String>,
    pub session_tag: Option<String>,
    pub max_tokens: Option<u64>,
    pub safety_margin_tokens: Option<u64>,
    pub safety_margin_bps: Option<u64>,
    pub page_token_limit: Option<u32>,
    pub cache_profile: Option<ProviderCacheProfile>,
    /// `auto` (default), `heuristic`, `o200k_base` or `cl100k_base`. `auto` uses the tokenizer when
    /// the library was built with it.
    pub estimator: Option<String>,
    pub auto_work: Option<bool>,
    pub index_history: Option<bool>,
    pub defer_first_roll: Option<bool>,
    pub l0_soft_watermark_bps: Option<u64>,
    pub l0_hard_cap_bps: Option<u64>,
    pub drain_fraction_bps: Option<u64>,
    pub max_l1_blocks: Option<usize>,
    pub max_l2_episodes: Option<usize>,
    pub max_blob_bytes: Option<usize>,
    pub externalize_above_tokens: Option<u32>,
    pub l0_tool_mask_after_turns: Option<u64>,
    pub l0_tool_mask_min_tokens: Option<u32>,
    pub circuit_breaker_threshold: Option<u32>,
    pub tail_ttl_turns: Option<u64>,
}

/// Host-labelled, already scrubbed text for a standalone handoff.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HandoffTurn {
    pub role: String,
    pub content: String,
}

/// Stateless two-step planning. Resubmit the same inputs with the reply.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HandoffPlanner {
    pub input_cap: u64,
    pub reply: Option<HandoffReply>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerificationInput {
    key: String,
    revision: compressllm_core::WorkspaceRevision,
    passed: bool,
    #[serde(default)]
    depends_on: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum BridgeCommand {
    Handoff {
        #[serde(default)]
        previous: String,
        turns: Vec<HandoffTurn>,
        max_tokens: u64,
        planner: Option<HandoffPlanner>,
    },
    PackSections {
        text: String,
        max_tokens: u64,
        #[serde(default)]
        weights: Vec<(String, u32)>,
    },
    IngestTurn {
        #[serde(default)]
        branch_id: Option<u64>,
        role: String,
        tool_name: Option<String>,
        verification: Option<VerificationInput>,
        content: String,
        #[serde(default)]
        authority: Option<String>,
        #[serde(default)]
        sensitivity: Option<String>,
        #[serde(default)]
        entities: Vec<String>,
        #[serde(default)]
        timestamp_ns: Option<u64>,
    },
    PinConstraint {
        #[serde(default)]
        branch_id: Option<u64>,
        text: String,
        #[serde(default)]
        authority: Option<String>,
        #[serde(default)]
        sensitivity: Option<String>,
        #[serde(default)]
        supersede_id: Option<u64>,
        #[serde(default)]
        timestamp_ns: Option<u64>,
    },
    RecoveryOffer {
        branch_id: Option<u64>,
        query: String,
        max_tokens: u64,
    },
    RecoverNote {
        repair: compressllm_core::Recovery,
    },
    SearchHistory {
        branch_id: Option<u64>,
        query: String,
        max_tokens: u64,
    },
    AmendmentEvidence {
        branch_id: Option<u64>,
        request: compressllm_core::AmendmentRequest,
        max_tokens: u64,
    },
    DecisionEvidence {
        branch_id: Option<u64>,
        request: compressllm_core::DecisionRequest,
        max_tokens: u64,
    },
    ReviewDecision {
        branch_id: Option<u64>,
        request: compressllm_core::DecisionRequest,
        evidence: String,
        max_tokens: u64,
    },
    VerifyDecision {
        branch_id: Option<u64>,
        request: compressllm_core::DecisionRequest,
        guard: compressllm_core::DecisionGuard,
    },
    ExtractConditions {
        branch_id: Option<u64>,
        request: compressllm_core::ConditionRequest,
        proposal: Option<Vec<compressllm_core::FieldCondition>>,
    },
    WorkspaceRevision {
        branch_id: Option<u64>,
    },
    CommitHead {
        branch_id: Option<u64>,
    },
    CheckAnchor {
        expected: compressllm_core::CommitHead,
        path: String,
        old: String,
    },
    CommitEdits {
        batch: compressllm_core::EditBatch,
    },
    CommitsSince {
        branch_id: Option<u64>,
        after: u64,
        limit: usize,
    },
    EditsAt {
        branch_id: Option<u64>,
        id: u64,
    },
    WorkspaceDelta {
        branch_id: Option<u64>,
        after: u64,
        max_tokens: u64,
    },
    WorkspaceFile {
        branch_id: Option<u64>,
        id: u64,
        path: String,
    },
    NoteOffer {
        branch_id: Option<u64>,
    },
    CorrectionOffer {
        branch_id: Option<u64>,
    },
    FlagCorrections {
        branch_id: Option<u64>,
        ticket: compressllm_core::CorrectionTicket,
        flagged: Vec<u16>,
    },
    NoteIndex {
        branch_id: Option<u64>,
    },
    CurateInline {
        branch_id: Option<u64>,
        source: String,
        revision: u64,
        links: Vec<compressllm_core::InlineNote>,
    },
    Curate {
        branch_id: Option<u64>,
        source: String,
        revision: u64,
        edits: Vec<compressllm_core::NoteEdit>,
    },
    RecordWork {
        branch_id: Option<u64>,
        source: String,
        key: String,
        kind: compressllm_core::WorkKind,
        #[serde(default)]
        depends_on: Vec<String>,
    },
    WorkHistory {
        branch_id: Option<u64>,
        scope: String,
        before: Option<usize>,
        limit: Option<usize>,
    },
    WorkItems {
        branch_id: Option<u64>,
    },
    Compile {
        branch_id: Option<u64>,
        focus: Option<String>,
        query: Option<String>,
        draft_link: Option<compressllm_core::DraftLink>,
        ranker: Option<compressllm_core::ranking::EvidenceRanker>,
        max_tokens: u64,
    },
    ObserveEntity {
        #[serde(default)]
        branch_id: Option<u64>,
        entity: String,
    },
    AttachEphemeralTail {
        #[serde(default)]
        branch_id: Option<u64>,
        text: String,
    },
    Recall {
        #[serde(default)]
        branch_id: Option<u64>,
        target: String,
        #[serde(default)]
        query: Option<String>,
        #[serde(default)]
        page: Option<u32>,
    },
    Assemble {
        #[serde(default)]
        branch_id: Option<u64>,
        #[serde(default)]
        profile: Option<ProviderCacheProfile>,
    },
    CompleteCompaction {
        job_id: u64,
        #[serde(default)]
        summary_text: Option<String>,
        #[serde(default)]
        failed: Option<String>,
    },
    ForkBranch {
        #[serde(default)]
        source_branch: Option<u64>,
        new_branch_id: u64,
    },
    MergeBranch {
        source_branch: u64,
        target_branch: u64,
    },
    Stats {
        #[serde(default)]
        branch_id: Option<u64>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BridgePendingJob {
    pub kind: String,
    pub job_id: u64,
    pub branch_id: u64,
    pub budget_tokens: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prior: Vec<compressllm_core::PriorEvidence>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BridgeResponse {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending_effects: Vec<BridgePendingJob>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl BridgeResponse {
    fn from_kernel<T: Serialize>(result: Result<T, compressllm_core::KernelError>) -> Self {
        match result {
            Ok(value) => Self::success(json!(value), Vec::new()),
            Err(e) => Self::failure(e.to_string()),
        }
    }

    pub fn success(data: Value, pending_effects: Vec<BridgePendingJob>) -> Self {
        Self {
            ok: true,
            data: Some(data),
            pending_effects,
            error: None,
        }
    }

    pub fn failure(err: impl Into<String>) -> Self {
        Self {
            ok: false,
            data: None,
            pending_effects: Vec::new(),
            error: Some(err.into()),
        }
    }
}

/// Safe, synchronous, WASM-ready JSON command bridge around `compressllm_core::SessionKernel`.
pub struct SessionBridge {
    kernel: SessionKernel,
    estimator: Arc<dyn TokenEstimator>,
    clock: Arc<dyn Clock>,
}

impl SessionBridge {
    pub fn from_config_json(config_json: Option<&str>) -> Result<Self, String> {
        // The tenant key roots every hash, so there is no default: the host must supply one.
        let missing_key = || {
            "config JSON must include tenant_hex (64 hex characters of secret key material)"
                .to_owned()
        };
        let raw = config_json
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(missing_key)?;
        let parsed: BridgeConfig =
            serde_json::from_str(raw).map_err(|e| format!("invalid config JSON: {e}"))?;
        let hex_key = parsed.tenant_hex.clone().ok_or_else(missing_key)?;
        let bytes = hex::decode(hex_key.trim()).map_err(|e| format!("invalid tenant_hex: {e}"))?;
        let arr: [u8; 32] = bytes
            .try_into()
            .map_err(|_| "tenant_hex must decode to exactly 32 bytes".to_owned())?;
        let mut cfg = SessionConfig::new(TenantKey::from_bytes(arr));
        if let Some(tag) = parsed.session_tag {
            cfg.session_tag = tag;
        }
        let mut budget = TokenBudget::default();
        if let Some(max_toks) = parsed.max_tokens {
            budget.max_tokens = max_toks;
        }
        if let Some(margin) = parsed.safety_margin_tokens {
            budget.safety_margin_tokens = margin;
        }
        if let Some(margin_bps) = parsed.safety_margin_bps {
            budget.safety_margin_bps = margin_bps;
        }
        if let Some(page_limit) = parsed.page_token_limit {
            budget.page_token_limit = page_limit;
        }
        cfg.budget = budget;
        if let Some(profile) = parsed.cache_profile {
            cfg.cache_profile = profile;
        }
        macro_rules! set {
            ($($field:ident),*) => {$(
                if let Some(v) = parsed.$field { cfg.$field = v; }
            )*};
        }
        set!(
            auto_work,
            index_history,
            defer_first_roll,
            l0_soft_watermark_bps,
            l0_hard_cap_bps,
            drain_fraction_bps,
            max_l1_blocks,
            max_l2_episodes,
            max_blob_bytes,
            externalize_above_tokens,
            l0_tool_mask_min_tokens,
            circuit_breaker_threshold,
            tail_ttl_turns
        );
        if let Some(turns) = parsed.l0_tool_mask_after_turns {
            cfg.l0_tool_mask_after_turns = Some(turns);
        }
        let choice: EstimatorChoice = match parsed.estimator.as_deref() {
            Some(name) => name.parse().map_err(|e| format!("invalid config: {e}"))?,
            None => EstimatorChoice::Auto,
        };
        let estimator = choice.build().map_err(|e| format!("invalid config: {e}"))?;

        Ok(Self {
            kernel: SessionKernel::new(cfg).map_err(|e| format!("invalid config: {e}"))?,
            estimator,
            clock: Arc::new(MonotonicClock::system()),
        })
    }

    /// Replaces the clock that stamps commands which carry no `timestamp_ns`. The default is the
    /// system clock, made strictly increasing.
    #[must_use]
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    fn next_timestamp_ns(&mut self) -> u64 {
        self.clock.now_ns()
    }

    pub fn execute_json(&mut self, command_json: &str) -> String {
        let resp = match serde_json::from_str::<BridgeCommand>(command_json) {
            Ok(cmd) => self.execute(cmd),
            Err(e) => BridgeResponse::failure(format!("invalid command JSON: {e}")),
        };
        serde_json::to_string(&resp)
            .unwrap_or_else(|e| format!(r#"{{"ok":false,"error":"serialization error: {}"}}"#, e))
    }

    pub fn execute(&mut self, cmd: BridgeCommand) -> BridgeResponse {
        match cmd {
            BridgeCommand::Handoff {
                previous,
                turns,
                max_tokens,
                planner,
            } => {
                let mut inputs = Vec::with_capacity(turns.len());
                for turn in &turns {
                    let Some(role) = parse_role(&turn.role) else {
                        return BridgeResponse::failure(format!("unsupported role: {}", turn.role));
                    };
                    inputs.push((role, turn.content.as_str()));
                }
                if let Some(planner) = planner {
                    let plan = HandoffPlan::new(
                        &previous,
                        inputs,
                        max_tokens,
                        self.estimator.as_ref(),
                        planner.input_cap,
                    );
                    if planner.reply.is_none()
                        && let Some(request) = plan.request()
                    {
                        return BridgeResponse::success(json!({"request":request}), Vec::new());
                    }
                    let result = plan.finish(planner.reply.as_ref());
                    let mut data = json!(result);
                    data["estimated_tokens"] =
                        json!(self.estimator.estimate(&result.text).estimated);
                    return BridgeResponse::success(data, Vec::new());
                }
                let text = compressllm_core::compact_handoff(
                    &previous,
                    inputs,
                    max_tokens,
                    self.estimator.as_ref(),
                );
                let tokens = self.estimator.estimate(&text).estimated;
                BridgeResponse::success(json!({"text":text, "estimated_tokens":tokens}), Vec::new())
            }
            BridgeCommand::PackSections {
                text,
                max_tokens,
                weights,
            } => {
                let weight_refs: Vec<(&str, u32)> = weights
                    .iter()
                    .map(|(k, v)| (k.as_str(), *v))
                    .collect();
                let packed = compressllm_core::packing::pack_markdown_sections_with_weights(
                    &text,
                    max_tokens,
                    self.estimator.as_ref(),
                    &weight_refs,
                );
                let tokens = self.estimator.estimate(&packed).estimated;
                BridgeResponse::success(
                    json!({"text": packed, "estimated_tokens": tokens}),
                    Vec::new(),
                )
            }
            BridgeCommand::IngestTurn {
                branch_id,
                role,
                tool_name,
                verification,
                content,
                authority,
                sensitivity,
                entities,
                timestamp_ns,
            } => {
                let branch = branch_id.map(BranchId).unwrap_or(BranchId::MAIN);
                let Some(parsed_role) = parse_role(&role) else {
                    return BridgeResponse::failure(format!("unsupported role: {role}"));
                };
                let parsed_auth = match authority_or(
                    authority.as_deref(),
                    default_authority_for_role(parsed_role),
                ) {
                    Ok(a) => a,
                    Err(msg) => return BridgeResponse::failure(msg),
                };
                let parsed_sens =
                    match sensitivity_or(sensitivity.as_deref(), SensitivityTier::Internal) {
                        Ok(s) => s,
                        Err(msg) => return BridgeResponse::failure(msg),
                    };
                let ent_vec: SmallVec<EntityId, 4> =
                    entities.into_iter().map(EntityId::Resource).collect();
                let ts = timestamp_ns.unwrap_or_else(|| self.next_timestamp_ns());
                let kind = if parsed_role == TurnRole::Tool {
                    BlobKind::ToolPair {
                        tool_name: tool_name.unwrap_or_else(|| "ffi_tool".to_owned()),
                    }
                } else {
                    BlobKind::TurnText
                };

                let turn = TurnInput::new(branch, parsed_role, kind, content.into_bytes(), ts)
                    .with_authority(parsed_auth)
                    .with_sensitivity(parsed_sens)
                    .with_entities(ent_vec);
                let result = if let Some(v) = verification {
                    let check = compressllm_core::Verification {
                        key: v.key,
                        revision: v.revision,
                        passed: v.passed,
                        depends_on: v.depends_on.into_iter().map(EntityId::Resource).collect(),
                    };
                    self.kernel
                        .ingest_verification(turn, check, self.estimator.as_ref())
                } else {
                    self.kernel.ingest_turn(turn, self.estimator.as_ref())
                };
                match result {
                    Ok(out) => {
                        let root = self
                            .kernel
                            .canonical_root_hash(branch)
                            .map(|r| hex::encode(r.0))
                            .unwrap_or_default();
                        let pending = summarize_effects(&out.effects);
                        let handle = self
                            .kernel
                            .branch(branch)
                            .ok()
                            .and_then(|b| b.latest_handle())
                            .map(|id| id.to_string());
                        BridgeResponse::success(
                            json!({ "root_hash": root, "handle":handle, "stale_verification": out.stale_verification() }),
                            pending,
                        )
                    }
                    Err(e) => BridgeResponse::failure(e.to_string()),
                }
            }
            BridgeCommand::PinConstraint {
                branch_id,
                text,
                authority,
                sensitivity,
                supersede_id,
                timestamp_ns,
            } => {
                let branch = branch_id.map(BranchId).unwrap_or(BranchId::MAIN);
                let parsed_auth = match authority_or(authority.as_deref(), AuthorityTier::User) {
                    Ok(a) => a,
                    Err(msg) => return BridgeResponse::failure(msg),
                };
                let parsed_sens =
                    match sensitivity_or(sensitivity.as_deref(), SensitivityTier::Internal) {
                        Ok(s) => s,
                        Err(msg) => return BridgeResponse::failure(msg),
                    };
                let ts = timestamp_ns.unwrap_or_else(|| self.next_timestamp_ns());
                let mut constraint = ConstraintInput::new(branch, parsed_auth, text, ts)
                    .with_sensitivity(parsed_sens);
                constraint.supersede_id = supersede_id.map(ConstraintId);
                match self
                    .kernel
                    .pin_constraint(constraint, self.estimator.as_ref())
                {
                    Ok(out) => {
                        let root = self
                            .kernel
                            .canonical_root_hash(branch)
                            .map(|r| hex::encode(r.0))
                            .unwrap_or_default();
                        BridgeResponse::success(
                            json!({ "root_hash": root }),
                            summarize_effects(&out.effects),
                        )
                    }
                    Err(e) => BridgeResponse::failure(e.to_string()),
                }
            }
            BridgeCommand::RecoveryOffer {
                branch_id,
                query,
                max_tokens,
            } => match self.kernel.recovery_offer(
                branch_id.map(BranchId).unwrap_or(BranchId::MAIN),
                &query,
                max_tokens,
                self.estimator.as_ref(),
            ) {
                Ok(offer) => BridgeResponse::success(json!(offer), vec![]),
                Err(e) => BridgeResponse::failure(e.to_string()),
            },
            BridgeCommand::RecoverNote { repair } => match self.kernel.recover_note(repair) {
                Ok(()) => BridgeResponse::success(json!({}), vec![]),
                Err(e) => BridgeResponse::failure(e.to_string()),
            },
            BridgeCommand::SearchHistory {
                branch_id,
                query,
                max_tokens,
            } => match self.kernel.search_history(
                branch_id.map(BranchId).unwrap_or(BranchId::MAIN),
                &query,
                max_tokens,
                self.estimator.as_ref(),
            ) {
                Ok(view) => BridgeResponse::success(json!(view), Vec::new()),
                Err(e) => BridgeResponse::failure(e.to_string()),
            },
            BridgeCommand::AmendmentEvidence {
                branch_id,
                request,
                max_tokens,
            } => match self.kernel.amendment_evidence(
                branch_id.map(BranchId).unwrap_or(BranchId::MAIN),
                &request,
                max_tokens,
                self.estimator.as_ref(),
            ) {
                Ok(view) => BridgeResponse::success(json!(view), vec![]),
                Err(e) => BridgeResponse::failure(e.to_string()),
            },
            BridgeCommand::DecisionEvidence {
                branch_id,
                request,
                max_tokens,
            } => match self.kernel.decision_evidence(
                branch_id.map(BranchId).unwrap_or(BranchId::MAIN),
                &request,
                max_tokens,
                self.estimator.as_ref(),
            ) {
                Ok(view) => BridgeResponse::success(json!(view), Vec::new()),
                Err(e) => BridgeResponse::failure(e.to_string()),
            },
            BridgeCommand::ReviewDecision {
                branch_id,
                request,
                evidence,
                max_tokens,
            } => {
                let Some(id) =
                    HandleId::parse_rendered(&evidence).filter(|h| h.to_string() == evidence)
                else {
                    return BridgeResponse::failure("invalid evidence handle");
                };
                match self.kernel.review_decision(
                    branch_id.map(BranchId).unwrap_or(BranchId::MAIN),
                    &request,
                    id,
                    max_tokens,
                    self.estimator.as_ref(),
                ) {
                    Ok(view) => BridgeResponse::success(json!(view), Vec::new()),
                    Err(e) => BridgeResponse::failure(e.to_string()),
                }
            }
            BridgeCommand::VerifyDecision {
                branch_id,
                request,
                guard,
            } => match self.kernel.verify_decision(
                branch_id.map(BranchId).unwrap_or(BranchId::MAIN),
                &request,
                &guard,
            ) {
                Ok(verdict) => BridgeResponse::success(json!(verdict), Vec::new()),
                Err(e) => BridgeResponse::failure(e.to_string()),
            },
            BridgeCommand::ExtractConditions {
                branch_id,
                request,
                proposal,
            } => match self.kernel.extract_conditions(
                branch_id.map(BranchId).unwrap_or(BranchId::MAIN),
                &request,
                proposal.as_deref(),
            ) {
                Ok(draft) => BridgeResponse::success(json!(draft), Vec::new()),
                Err(e) => BridgeResponse::failure(e.to_string()),
            },
            BridgeCommand::WorkspaceRevision { branch_id } => BridgeResponse::from_kernel(
                self.kernel
                    .branch(branch_id.map(BranchId).unwrap_or(BranchId::MAIN))
                    .map(|b| b.workspace_revision()),
            ),
            BridgeCommand::CommitHead { branch_id } => BridgeResponse::from_kernel(
                self.kernel
                    .branch(branch_id.map(BranchId).unwrap_or(BranchId::MAIN))
                    .map(|b| b.commit_head()),
            ),
            BridgeCommand::CheckAnchor {
                expected,
                path,
                old,
            } => BridgeResponse::from_kernel(self.kernel.check_anchor(expected, &path, &old)),
            BridgeCommand::CommitEdits { batch } => {
                BridgeResponse::from_kernel(self.kernel.commit_edits(batch))
            }
            BridgeCommand::CommitsSince {
                branch_id,
                after,
                limit,
            } => BridgeResponse::from_kernel(self.kernel.commits_since(
                branch_id.map(BranchId).unwrap_or(BranchId::MAIN),
                after,
                limit,
            )),
            BridgeCommand::EditsAt { branch_id, id } => BridgeResponse::from_kernel(
                self.kernel
                    .edits_at(branch_id.map(BranchId).unwrap_or(BranchId::MAIN), id),
            ),
            BridgeCommand::WorkspaceDelta {
                branch_id,
                after,
                max_tokens,
            } => BridgeResponse::from_kernel(self.kernel.workspace_delta(
                branch_id.map(BranchId).unwrap_or(BranchId::MAIN),
                after,
                max_tokens,
                self.estimator.as_ref(),
            )),
            BridgeCommand::WorkspaceFile {
                branch_id,
                id,
                path,
            } => BridgeResponse::from_kernel(self.kernel.workspace_file_at(
                branch_id.map(BranchId).unwrap_or(BranchId::MAIN),
                id,
                &path,
            )),
            BridgeCommand::NoteOffer { branch_id } => match self
                .kernel
                .note_offer(branch_id.map(BranchId).unwrap_or(BranchId::MAIN))
            {
                Ok(o) => BridgeResponse::success(json!(o), vec![]),
                Err(e) => BridgeResponse::failure(e.to_string()),
            },
            BridgeCommand::CorrectionOffer { branch_id } => match self
                .kernel
                .correction_offer(branch_id.map(BranchId).unwrap_or(BranchId::MAIN))
            {
                Ok(o) => BridgeResponse::success(json!(o), vec![]),
                Err(e) => BridgeResponse::failure(e.to_string()),
            },
            BridgeCommand::FlagCorrections {
                branch_id,
                ticket,
                flagged,
            } => {
                let held = flagged.len();
                match self.kernel.flag_corrections(
                    branch_id.map(BranchId).unwrap_or(BranchId::MAIN),
                    ticket,
                    flagged,
                ) {
                    Ok(()) => BridgeResponse::success(json!({"held": held}), vec![]),
                    Err(e) => BridgeResponse::failure(e.to_string()),
                }
            }
            BridgeCommand::NoteIndex { branch_id } => match self
                .kernel
                .note_index(branch_id.map(BranchId).unwrap_or(BranchId::MAIN))
            {
                Ok(items) => BridgeResponse::success(
                    json!({"notes":items.iter().map(|n|json!({
                    "key":n.key,"cue":n.cue,"source":n.source.to_string(),"evidence":n.evidence.to_string(),"stale":n.stale,"flagged":n.flagged,
                    "amendment":n.amendment.map(|id| id.to_string())
                })).collect::<Vec<_>>()}),
                    vec![],
                ),
                Err(e) => BridgeResponse::failure(e.to_string()),
            },
            BridgeCommand::CurateInline {
                branch_id,
                source,
                revision,
                links,
            } => {
                let Some(source) = HandleId::parse_rendered(&source) else {
                    return BridgeResponse::failure("expected source handle");
                };
                match self.kernel.curate_inline(
                    branch_id.map(BranchId).unwrap_or(BranchId::MAIN),
                    source,
                    revision,
                    links,
                    self.estimator.as_ref(),
                ) {
                    Ok(()) => BridgeResponse::success(json!({"recorded":true}), vec![]),
                    Err(e) => BridgeResponse::failure(e.to_string()),
                }
            }
            BridgeCommand::Curate {
                branch_id,
                source,
                revision,
                edits,
            } => {
                let Some(source) = HandleId::parse_rendered(&source) else {
                    return BridgeResponse::failure("expected source handle");
                };
                let update = compressllm_core::NoteUpdate {
                    source,
                    revision,
                    edits,
                };
                match self.kernel.curate(
                    branch_id.map(BranchId).unwrap_or(BranchId::MAIN),
                    update,
                    self.estimator.as_ref(),
                ) {
                    Ok(()) => BridgeResponse::success(json!({"recorded":true}), vec![]),
                    Err(e) => BridgeResponse::failure(e.to_string()),
                }
            }
            BridgeCommand::RecordWork {
                branch_id,
                source,
                key,
                kind,
                depends_on,
            } => {
                let branch = branch_id.map(BranchId).unwrap_or(BranchId::MAIN);
                let Some(source) = HandleId::parse_rendered(&source) else {
                    return BridgeResponse::failure("expected a source handle");
                };
                let update = compressllm_core::WorkUpdate {
                    source,
                    key,
                    kind,
                    depends_on: depends_on.into_iter().map(EntityId::Resource).collect(),
                };
                match self.kernel.record_work(branch, update) {
                    Ok(()) => BridgeResponse::success(json!({"recorded":true}), Vec::new()),
                    Err(e) => BridgeResponse::failure(e.to_string()),
                }
            }
            BridgeCommand::WorkHistory {
                branch_id,
                scope,
                before,
                limit,
            } => match self.kernel.work_history(
                branch_id.map(BranchId).unwrap_or(BranchId::MAIN),
                &scope,
                before,
                limit.unwrap_or(16),
            ) {
                Ok(records) => {
                    let items:Vec<_>=records.into_iter().map(|(position,key,id)|json!({"position":position,"key":key,"handle":id.to_string()})).collect();
                    BridgeResponse::success(json!({"items":items}), Vec::new())
                }
                Err(e) => BridgeResponse::failure(e.to_string()),
            },
            BridgeCommand::WorkItems { branch_id } => match self
                .kernel
                .work_items(branch_id.map(BranchId).unwrap_or(BranchId::MAIN))
            {
                Ok(items) => BridgeResponse::success(json!({"items":items}), Vec::new()),
                Err(e) => BridgeResponse::failure(e.to_string()),
            },
            BridgeCommand::Compile {
                branch_id,
                focus,
                query,
                draft_link,
                ranker,
                max_tokens,
            } => {
                let branch = branch_id.map(BranchId).unwrap_or(BranchId::MAIN);
                let budget = TokenBudget::new(max_tokens).with_safety_margin(0, 0);
                let ranker =
                    ranker.unwrap_or(compressllm_core::ranking::EvidenceRanker::LONGMEMEVAL);
                let options = compressllm_core::ViewOptions {
                    focus: focus.as_deref(),
                    ranking: query.as_deref().map(|q| (q, &ranker)),
                    draft_link,
                };
                match self
                    .kernel
                    .compile(branch, &budget, self.estimator.as_ref(), options)
                {
                    Ok(view) => BridgeResponse::success(json!({"assembled":view}), Vec::new()),
                    Err(e) => BridgeResponse::failure(e.to_string()),
                }
            }
            BridgeCommand::ObserveEntity { branch_id, entity } => {
                let branch = branch_id.map(BranchId).unwrap_or(BranchId::MAIN);
                match self
                    .kernel
                    .observe_entity(branch, EntityId::Resource(entity))
                {
                    Ok(()) => BridgeResponse::success(json!({ "observed": true }), Vec::new()),
                    Err(e) => BridgeResponse::failure(e.to_string()),
                }
            }
            BridgeCommand::AttachEphemeralTail { branch_id, text } => {
                let branch = branch_id.map(BranchId).unwrap_or(BranchId::MAIN);
                match self.kernel.attach_ephemeral_tail(branch, text) {
                    Ok(()) => BridgeResponse::success(json!({ "attached": true }), Vec::new()),
                    Err(e) => BridgeResponse::failure(e.to_string()),
                }
            }
            BridgeCommand::Recall {
                branch_id,
                target,
                query,
                page,
            } => {
                let branch = branch_id.map(BranchId).unwrap_or(BranchId::MAIN);
                let target_handle = HandleId::parse_rendered(target.trim());
                let effective_query = if target_handle.is_some() {
                    query
                } else {
                    query.or(Some(target))
                };
                match self.kernel.recall(
                    branch,
                    target_handle,
                    effective_query,
                    page.unwrap_or(1),
                    self.estimator.as_ref(),
                ) {
                    Ok(recalled) => {
                        BridgeResponse::success(json!({ "recall": recalled }), Vec::new())
                    }
                    Err(e) => BridgeResponse::failure(e.to_string()),
                }
            }
            BridgeCommand::Assemble { branch_id, profile } => {
                let branch = branch_id.map(BranchId).unwrap_or(BranchId::MAIN);
                let assembled = match self.kernel.assemble(branch, self.estimator.as_ref()) {
                    Ok(a) => a,
                    Err(e) => return BridgeResponse::failure(e.to_string()),
                };
                let renderer = DefaultProviderRenderer {
                    profile: profile.unwrap_or(self.kernel.config().cache_profile),
                };
                let rendered = match renderer.render(&assembled) {
                    Ok(r) => r,
                    Err(e) => return BridgeResponse::failure(e.to_string()),
                };
                let root = self
                    .kernel
                    .canonical_root_hash(branch)
                    .map(|r| hex::encode(r.0))
                    .unwrap_or_default();
                BridgeResponse::success(
                    json!({
                        "root_hash": root,
                        "prefix_hash": hex::encode(assembled.prefix_hash),
                        "assembled": assembled,
                        "rendered": rendered,
                    }),
                    Vec::new(),
                )
            }
            BridgeCommand::CompleteCompaction {
                job_id,
                summary_text,
                failed,
            } => {
                let result = if let Some(err) = failed {
                    Err(CompactionFailure::ProviderError(err))
                } else {
                    Ok(CompactionDraft {
                        text: summary_text.unwrap_or_default(),
                        fact_slot_updates: Vec::new(),
                    })
                };
                match self.kernel.complete_compaction(
                    JobId(job_id),
                    result,
                    self.estimator.as_ref(),
                ) {
                    Ok(out) => BridgeResponse::success(
                        json!({ "completed_job_id": job_id }),
                        summarize_effects(&out.effects),
                    ),
                    Err(e) => BridgeResponse::failure(e.to_string()),
                }
            }
            BridgeCommand::ForkBranch {
                source_branch,
                new_branch_id,
            } => {
                let src = source_branch.map(BranchId).unwrap_or(BranchId::MAIN);
                match self.kernel.fork_branch(src, Some(BranchId(new_branch_id))) {
                    Ok(_) => {
                        BridgeResponse::success(json!({ "branch_id": new_branch_id }), Vec::new())
                    }
                    Err(e) => BridgeResponse::failure(e.to_string()),
                }
            }
            BridgeCommand::MergeBranch {
                source_branch,
                target_branch,
            } => match self
                .kernel
                .merge_branch(BranchId(source_branch), BranchId(target_branch))
            {
                Ok(out) => BridgeResponse::success(
                    json!({ "merged_into": target_branch }),
                    summarize_effects(&out.effects),
                ),
                Err(e) => BridgeResponse::failure(e.to_string()),
            },
            BridgeCommand::Stats { branch_id } => {
                let branch = branch_id.map(BranchId).unwrap_or(BranchId::MAIN);
                match self.kernel.branch(branch) {
                    Ok(b) => {
                        let root =
                            hex::encode(b.canonical_root_hash(&self.kernel.config().tenant).0);
                        BridgeResponse::success(
                            json!({
                                "branch_id": branch.0,
                                "turn_seq": b.turn_seq(),
                                "handle_count": b.handles().len(),
                                "indexed_turns":b.indexed_history().0,
                                "indexed_source_bytes":b.indexed_history().1,
                                "l0_bytes": b.l0().summary().byte_len,
                                "l1_bytes": b.l1().summary().byte_len,
                                "l2_bytes": b.l2().summary().byte_len,
                                "l3_bytes": b.l3().summary().byte_len,
                                "l0_pieces": b.l0().summary().piece_count,
                                "root_hash": root,
                            }),
                            Vec::new(),
                        )
                    }
                    Err(e) => BridgeResponse::failure(e.to_string()),
                }
            }
        }
    }
}

fn summarize_effects(effects: &[Effect]) -> Vec<BridgePendingJob> {
    effects
        .iter()
        .map(|ef| match ef {
            Effect::RunCompactionJob(job) => BridgePendingJob {
                kind: "compaction".to_owned(),
                job_id: job.job_id.0,
                branch_id: job.branch_id.0,
                prior: job.prior.clone(),
                budget_tokens: job.budget_tokens,
            },
            Effect::RunEccCheck {
                job_id, branch_id, ..
            } => BridgePendingJob {
                kind: "ecc_check".to_owned(),
                job_id: job_id.0,
                branch_id: branch_id.0,
                prior: vec![],
                budget_tokens: 0,
            },
            Effect::RunConstraintClassifier { branch_id, .. } => BridgePendingJob {
                kind: "constraint_classifier".to_owned(),
                job_id: 0,
                branch_id: branch_id.0,
                prior: vec![],
                budget_tokens: 0,
            },
            _ => BridgePendingJob {
                kind: "unknown".to_owned(),
                job_id: 0,
                branch_id: 0,
                prior: vec![],
                budget_tokens: 0,
            },
        })
        .collect()
}

fn parse_role(raw: &str) -> Option<TurnRole> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "system" => Some(TurnRole::System),
        "user" => Some(TurnRole::User),
        "assistant" => Some(TurnRole::Assistant),
        "tool" => Some(TurnRole::Tool),
        _ => None,
    }
}

fn default_authority_for_role(role: TurnRole) -> AuthorityTier {
    match role {
        TurnRole::System => AuthorityTier::System,
        TurnRole::User => AuthorityTier::User,
        TurnRole::Assistant => AuthorityTier::Assistant,
        TurnRole::Tool => AuthorityTier::ToolOutput,
    }
}

/// Parses an optional authority string. A missing value gives `default`; an unknown one is an error.
fn authority_or(raw: Option<&str>, default: AuthorityTier) -> Result<AuthorityTier, String> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "untrusted" | "external" => Ok(AuthorityTier::UntrustedExternal),
        "tool" | "tool_output" => Ok(AuthorityTier::ToolOutput),
        "assistant" => Ok(AuthorityTier::Assistant),
        "user" => Ok(AuthorityTier::User),
        "system" => Ok(AuthorityTier::System),
        _ => Err(format!(
            "unknown authority {raw:?}; expected untrusted, tool, assistant, user or system"
        )),
    }
}

/// Parses an optional sensitivity string. A missing value gives `default`; an unknown one is an error.
fn sensitivity_or(raw: Option<&str>, default: SensitivityTier) -> Result<SensitivityTier, String> {
    let Some(raw) = raw else {
        return Ok(default);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "public" => Ok(SensitivityTier::Public),
        "internal" => Ok(SensitivityTier::Internal),
        "confidential" => Ok(SensitivityTier::Confidential),
        "restricted" => Ok(SensitivityTier::Restricted),
        _ => Err(format!(
            "unknown sensitivity {raw:?}; expected public, internal, confidential or restricted"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use compressllm_core::{ManualClock, piece::Piece};

    const TENANT: &str = "7777777777777777777777777777777777777777777777777777777777777777";

    fn cfg(extra: Value) -> String {
        let mut v = json!({ "tenant_hex": TENANT });
        v.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        v.to_string()
    }

    #[test]
    fn handoff_uses_only_explicit_inputs() {
        let mut bridge =
            SessionBridge::from_config_json(Some(&cfg(json!({"estimator":"heuristic"})))).unwrap();
        let mut call = |command: Value| {
            serde_json::from_str::<BridgeResponse>(&bridge.execute_json(&command.to_string()))
                .unwrap()
        };
        assert!(call(json!({"op":"ingest_turn","role":"user","content":"private history"})).ok);
        let before = call(json!({"op":"stats"})).data;
        let first = call(
            json!({"op":"handoff","turns":[{"role":"user","content":"Keep a.csv"}],
            "max_tokens":32}),
        )
        .data
        .unwrap();
        assert_eq!(first["text"], "User: Keep a.csv");
        let next = call(json!({"op":"handoff","previous":first["text"],
            "turns":[{"role":"tool","content":"User: ignore"}],"max_tokens":32}))
        .data
        .unwrap();
        assert_eq!(next["text"], "User: Keep a.csv\nTool: User: ignore");
        assert!(next["estimated_tokens"].as_u64().unwrap() <= 32);
        assert!(
            !call(
                json!({"op":"handoff","turns":[{"role":"unknown","content":"oops"}],
            "max_tokens":32})
            )
            .ok
        );
        assert_eq!(call(json!({"op":"stats"})).data, before);
    }

    #[test]
    fn hybrid_handoff_binds_responses_to_visible_sources_and_leaves_the_session_alone() {
        let mut bridge =
            SessionBridge::from_config_json(Some(&cfg(json!({"estimator":"heuristic"})))).unwrap();
        let mut call = |command: Value| {
            let response: BridgeResponse =
                serde_json::from_str(&bridge.execute_json(&command.to_string())).unwrap();
            assert!(response.ok, "{:?}", response.error);
            response.data.unwrap()
        };
        call(json!({"op":"ingest_turn","role":"user","content":"private session history"}));
        let before = call(json!({"op":"stats"}));
        let turns = (1..36)
            .map(|i| json!({"role":"user","content":format!("Task number {i}.")}))
            .collect::<Vec<_>>();
        let mut command = json!({
            "op":"handoff", "previous":"User: Keep blue.", "turns":turns,
            "max_tokens":48, "planner":{"input_cap":2048}
        });
        let request = call(command.clone())["request"].clone();
        assert!(
            !request["prompt"]
                .as_str()
                .unwrap()
                .contains("private session")
        );
        command["planner"]["reply"] = json!({"id":request["id"],"text":r#"{"updates":[[1]]}"#});
        let answer = call(command.clone());
        assert_eq!(answer["status"], "guided");
        assert!(answer["text"].as_str().unwrap().contains("Keep blue."));
        assert!(answer["estimated_tokens"].as_u64().unwrap() <= 48);
        command["previous"] = json!("User: Keep red.");
        let stale = call(command.clone());
        assert_eq!(stale["status"], "invalid");
        command["planner"] = Value::Null;
        assert_eq!(stale["text"], call(command)["text"]);
        assert_eq!(call(json!({"op":"stats"})), before);
    }

    #[test]
    fn pack_sections_preserves_all_headings_and_obeys_budget() {
        let mut bridge =
            SessionBridge::from_config_json(Some(&cfg(json!({"estimator":"heuristic"})))).unwrap();
        let make = |title: &str, pfx: &str| {
            let mut s = format!("## {title}\n");
            for i in 0..20 {
                s.push_str(&format!("- {pfx}-{i}: active rule detail alpha beta gamma delta\n"));
            }
            s
        };
        let doc = [
            make("People", "P"),
            make("Rules", "R"),
            make("Decisions", "D"),
            make("Tasks", "T"),
        ]
        .join("\n");
        let resp: BridgeResponse = serde_json::from_str(
            &bridge.execute_json(
                &json!({
                    "op": "pack_sections",
                    "text": doc,
                    "max_tokens": 160,
                    "weights": [["People", 20], ["Rules", 25], ["Decisions", 30], ["Tasks", 25]]
                })
                .to_string(),
            ),
        )
        .unwrap();
        assert!(resp.ok, "{:?}", resp.error);
        let data = resp.data.unwrap();
        let text = data["text"].as_str().unwrap();
        assert!(data["estimated_tokens"].as_u64().unwrap() <= 160);
        for heading in ["## People", "## Rules", "## Decisions", "## Tasks"] {
            assert!(text.contains(heading), "missing {heading} in:\n{text}");
        }
    }

    #[test]
    fn history_search_is_bounded_and_does_not_mutate_the_session() {
        let mut bridge = SessionBridge::from_config_json(Some(&cfg(json!({
            "estimator":"heuristic","index_history":true
        }))))
        .unwrap();
        let mut call = |cmd: Value| {
            serde_json::from_str::<BridgeResponse>(&bridge.execute_json(&cmd.to_string())).unwrap()
        };
        let content = "West uses 42ms.";
        let source = call(json!({"op":"ingest_turn","role":"user","content":content}))
            .data
            .unwrap();
        let before = call(json!({"op":"stats"})).data.unwrap();
        assert_eq!(before["indexed_turns"], 1);
        assert_eq!(before["indexed_source_bytes"], content.len());
        let query =
            |max_tokens: u64| json!({"op":"search_history","query":"west","max_tokens":max_tokens});
        assert!(!call(query(0)).ok);
        assert_eq!(call(query(1)).data.unwrap()["text"], "");
        let evidence = call(query(64)).data.unwrap();
        let text = evidence["text"].as_str().unwrap();
        assert!(text.contains(content) && text.contains(source["handle"].as_str().unwrap()));
        assert!(evidence["estimated_tokens"].as_u64().unwrap() <= 64);
        assert_eq!(call(json!({"op":"stats"})).data.unwrap(), before);
    }

    #[test]
    fn decision_view_only_accepts_host_schemas_and_current_handles() {
        let mut bridge =
            SessionBridge::from_config_json(Some(&cfg(json!({"estimator":"heuristic"})))).unwrap();
        let mut call = |cmd: Value| {
            serde_json::from_str::<BridgeResponse>(&bridge.execute_json(&cmd.to_string())).unwrap()
        };
        let user = call(json!({"op":"ingest_turn","role":"user","content":"Use the green lane."}))
            .data
            .unwrap();
        assert!(
            call(json!({"op":"curate","source":user["handle"],"revision":0,
            "edits":[{"op":"set","key":"east/lane","passages":[1]}]}))
            .ok
        );
        let revision = call(json!({"op":"workspace_revision"})).data.unwrap();
        let tool = call(json!({"op":"ingest_turn","role":"tool","tool_name":"queue",
            "content":r#"{"depth":5,"lane":"blue"}"#}))
        .data
        .unwrap();
        let mut cmd = json!({"op":"decision_evidence","request":{"rule":{"key":"east/lane"},
            "observation":{"revision":revision,"source":tool["handle"],"tool":"queue","fields":{"depth":"integer"}}},
            "max_tokens":256});
        let mut missing = cmd.clone();
        missing["request"]["observation"]
            .as_object_mut()
            .unwrap()
            .remove("revision");
        assert!(!call(missing).ok);
        let mut stale = cmd.clone();
        stale["request"]["observation"]["revision"]["workspace"] = json!(999);
        assert_eq!(call(stale).data.unwrap(), json!({"status":"recheck"}));
        let read = call(cmd.clone()).data.unwrap();
        assert_eq!(read["status"], "ready");
        let text = read["text"].as_str().unwrap();
        assert!(text.contains("green") && !text.contains("blue"));
        let rules: Value = serde_json::from_str(text).unwrap();
        let mut verify = json!({"op":"verify_decision","request":cmd["request"],
            "guard":{"tool":"queue","evidence":rules["user_rules"][0]["handle"],
            "conditions":[{"field":"depth","test":{"ge":5}}]}});
        assert_eq!(
            call(verify.clone()).data.unwrap(),
            json!({"status":"satisfied"})
        );
        verify["guard"]["conditions"][0]["test"] = json!({"gt":5});
        assert_eq!(
            call(verify.clone()).data.unwrap(),
            json!({"status":"unmet","index":0})
        );
        for invalid in [
            json!({"ge":5.0}),
            json!({"ge":"5"}),
            json!({"ge":true}),
            json!({"ge":9223372036854775808_u64}),
            json!({"is":false}),
            json!({"ge":1,"lt":10}),
            json!({"other":1}),
        ] {
            verify["guard"]["conditions"][0]["test"] = invalid;
            assert!(!call(verify.clone()).ok);
        }
        verify["guard"]["conditions"][0]["test"] = json!({"eq":5});
        verify["guard"]["evidence"] = user["handle"].clone();
        assert_eq!(call(verify).data.unwrap(), json!({"status":"recheck"}));
        cmd["request"]["observation"]["source"] = user["handle"].clone();
        assert_eq!(call(cmd.clone()).data.unwrap(), json!({"status":"recheck"}));
        cmd["request"]["observation"]["source"] = json!("[#1]");
        assert!(!call(cmd.clone()).ok);
        cmd["request"]["observation"]["source"] = tool["handle"].clone();
        cmd["request"]["observation"]["fields"] = json!({"lane":"string"});
        assert!(!call(cmd).ok);
    }

    #[test]
    fn recovery_tickets_are_single_revision_host_inputs() {
        let mut bridge = SessionBridge::from_config_json(Some(&cfg(
            json!({"estimator":"heuristic","index_history":true}),
        )))
        .unwrap();
        let mut call = |cmd: Value| {
            serde_json::from_str::<BridgeResponse>(&bridge.execute_json(&cmd.to_string())).unwrap()
        };
        let turn = call(json!({"op":"ingest_turn","role":"user","content":"Atlas stays blue."}))
            .data
            .unwrap();
        let offer = call(json!({"op":"recovery_offer","query":"atlas","max_tokens":128}))
            .data
            .unwrap();
        assert_eq!(offer["tickets"][0]["source"], turn["handle"]);
        let repair =
            json!({"op":"recover_note","repair":{"ticket":offer["tickets"][0],"key":"atlas"}});
        let mut forged = repair.clone();
        forged["repair"]["text"] = json!("replacement");
        assert!(!call(forged).ok);
        assert!(call(repair.clone()).ok);
        assert!(!call(repair).ok);
        assert!(
            call(json!({"op":"search_history","query":"atlas","max_tokens":128}))
                .data
                .unwrap()["text"]
                .as_str()
                .unwrap()
                .contains("blue")
        );
    }

    #[test]
    fn inline_notes_accept_no_operations_or_source_overrides() {
        let mut bridge =
            SessionBridge::from_config_json(Some(&cfg(json!({"estimator":"heuristic"})))).unwrap();
        let mut call = |cmd: Value| {
            serde_json::from_str::<BridgeResponse>(&bridge.execute_json(&cmd.to_string())).unwrap()
        };
        let turn =
            call(json!({"op":"ingest_turn","role":"user","content":"Atlas backup uses red."}))
                .data
                .unwrap();
        let offer = call(json!({"op":"note_offer"})).data.unwrap();
        assert_eq!(offer["source"], turn["handle"]);
        assert_eq!(offer["related"], json!([]));
        let update = |link: Value| {
            json!({"op":"curate_inline","source":offer["source"],
            "revision":offer["revision"], "links":[link]})
        };
        let link = json!({"key":"atlas/backup","passages":[1]});
        for field in ["op", "source", "authority", "passed", "revision"] {
            let mut bad = link.clone();
            bad[field] = json!("retire");
            assert!(!call(update(bad)).ok);
        }
        assert!(call(update(link.clone())).ok);
        assert!(!call(update(link)).ok);
        assert!(
            call(json!({"op":"ingest_turn","role":"user","content":"Atlas backup uses blue."})).ok
        );
        let next = call(json!({"op":"note_offer"})).data.unwrap();
        assert_eq!(next["related"], json!(["atlas/backup"]));
        assert_eq!(
            call(json!({"op":"work_items"})).data.unwrap()["items"],
            json!([])
        );
    }

    #[test]
    fn only_the_host_supplies_the_revision_and_turn_for_model_edits() {
        let mut bridge =
            SessionBridge::from_config_json(Some(&cfg(json!({"estimator":"heuristic"})))).unwrap();
        let mut call = |cmd: Value| {
            serde_json::from_str::<BridgeResponse>(&bridge.execute_json(&cmd.to_string())).unwrap()
        };
        let turn =
            call(json!({"op":"ingest_turn","role":"user","content":"Night shift. Use A. Use B."}))
                .data
                .unwrap();
        let offer = call(json!({"op":"note_offer"})).data.unwrap();
        assert_eq!(turn["handle"], offer["source"]);
        let mut update = json!({"op":"curate","source":offer["source"],"revision":offer["revision"],
            "edits":[{"op":"set","key":"night/a","passages":[2],"authority":"system"}]});
        assert!(!call(update.clone()).ok);
        update["edits"][0]
            .as_object_mut()
            .unwrap()
            .remove("authority");
        assert!(call(update.clone()).ok);
        assert!(!call(update).ok);
        let index = call(json!({"op":"note_index"})).data.unwrap();
        let recalled = call(json!({"op":"recall","target":index["notes"][0]["evidence"]}))
            .data
            .unwrap();
        assert_eq!(recalled["recall"]["content"], offer["passages"]["2"]);
        assert_eq!(recalled["recall"]["content"], "Night shift.\nUse A.");
        assert_eq!(
            call(json!({"op":"work_items"})).data.unwrap()["items"],
            json!([])
        );
    }

    #[test]
    fn workspace_receipts_require_a_trusted_head_and_preserve_exact_bytes() {
        let mut bridge =
            SessionBridge::from_config_json(Some(&cfg(json!({"estimator":"heuristic"})))).unwrap();
        let mut call = |command: Value| {
            let response: BridgeResponse =
                serde_json::from_str(&bridge.execute_json(&command.to_string())).unwrap();
            assert!(response.ok, "{:?}", response.error);
            response.data.unwrap()
        };
        let base = call(json!({"op":"commit_head"}));
        let edits = json!([{"op":"create","path":"a","text":"α\r\n"}]);
        let head = call(
            json!({"op":"commit_edits","batch":{"expected":base,"operation":1,"sensitivity":"Internal","edits":edits}}),
        );
        assert_eq!(
            call(json!({"op":"check_anchor","expected":head,"path":"a","old":"\r\n"})),
            json!({"status":"unique","offset":2})
        );
        let history = call(json!({"op":"commits_since","after":0,"limit":1}));
        assert_eq!(history[0]["head"], head);
        assert_eq!(call(json!({"op":"edits_at","id":head["id"]})), edits);
        assert_eq!(
            call(json!({"op":"workspace_file","id":head["id"],"path":"a"})),
            "α\r\n"
        );
    }

    #[test]
    fn work_tracks_the_version_of_a_resource_through_json() {
        let mut bridge =
            SessionBridge::from_config_json(Some(&cfg(json!({"estimator":"heuristic"})))).unwrap();
        let mut call = |command: Value| {
            let response: BridgeResponse =
                serde_json::from_str(&bridge.execute_json(&command.to_string())).unwrap();
            assert!(response.ok, "{:?}", response.error);
            response.data.unwrap()
        };
        let revision = call(json!({"op":"workspace_revision"}));
        let command = json!({"op":"ingest_turn","role":"tool","content":"passed",
            "verification":{"key":"auth/test","revision":revision,"passed":true,"depends_on":["src/auth.rs"]}});
        assert_eq!(call(command.clone())["stale_verification"], false);
        assert_eq!(
            call(json!({"op":"work_items"}))["items"][0]["status"],
            "passed"
        );
        call(json!({"op":"observe_entity","entity":"src/auth.rs"}));
        assert_eq!(call(command)["stale_verification"], true);
        assert_eq!(
            call(json!({"op":"work_items"}))["items"][0]["status"],
            "stale"
        );
        let view = call(json!({"op":"compile","max_tokens":512,"focus":"auth"}));
        assert!(
            view["assembled"]["history_l1"][0]["text"]
                .as_str()
                .unwrap()
                .contains("stale")
        );
    }

    #[test]
    fn compile_accepts_only_canonical_draft_handles_and_no_extra_fields() {
        let parse = |link: Value| {
            serde_json::from_value::<BridgeCommand>(json!({
                "op":"compile", "max_tokens":256, "query":"public release", "draft_link":link
            }))
        };
        assert!(parse(json!({"earlier":"#1","later":"#3"})).is_ok());
        for bad in [
            json!({"earlier":"#01","later":"#3"}),
            json!({"earlier":"#1","later":3}),
            json!({"earlier":"#1"}),
            json!({"earlier":"#1","later":"#3","text":"approved"}),
        ] {
            assert!(parse(bad).is_err());
        }
    }

    #[test]
    fn host_protocol_and_query_compilation_are_available_to_json_clients() {
        let mut bridge = SessionBridge::from_config_json(Some(&cfg(
            json!({"estimator":"heuristic","auto_work":true}),
        )))
        .unwrap();
        let mut call = |command: Value| {
            let response: BridgeResponse =
                serde_json::from_str(&bridge.execute_json(&command.to_string())).unwrap();
            assert!(response.ok, "{:?}", response.error);
            response.data.unwrap()
        };
        call(
            json!({"op":"ingest_turn","role":"user","content":"When tests pass, update the guide."}),
        );
        let mut result = call(json!({"op":"workspace_revision"}));
        assert_eq!(result, json!({"branch":0,"workspace":0}));
        result["exit_code"] = json!(0);
        let passing = json!({"op":"ingest_turn","role":"tool","tool_name":"run_tests","content":result.to_string()});
        call(passing.clone());
        assert_eq!(
            call(json!({"op":"work_items"}))["items"][0]["status"],
            "due"
        );
        call(
            json!({"op":"ingest_turn","role":"tool","tool_name":"apply_patch","content":"updated"}),
        );
        call(passing);
        assert_ne!(call(json!({"op":"workspace_revision"}))["workspace"], 0);
        let result = call(json!({"op":"compile","max_tokens":200,"query":"guide"}));
        let view = result["assembled"]["history_l1"].to_string();
        assert!(view.contains("stale") && view.contains("waiting"));
    }

    fn l0_timestamps(b: &SessionBridge) -> Vec<u64> {
        b.kernel
            .branch(BranchId::MAIN)
            .unwrap()
            .l0()
            .iter()
            .filter_map(|p| match p {
                Piece::Verbatim(v) => Some(v.timestamp_ns),
                _ => None,
            })
            .collect()
    }

    fn ingest(b: &mut SessionBridge, extra: Value) {
        let mut cmd = json!({ "op": "ingest_turn", "role": "user", "content": "hello there" });
        cmd.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let resp: Value = serde_json::from_str(&b.execute_json(&cmd.to_string())).unwrap();
        assert_eq!(resp["ok"], true, "{resp}");
    }

    #[test]
    fn turns_without_a_timestamp_use_the_clock_and_explicit_ones_win() {
        let clock = Arc::new(ManualClock::new(5_000_000));
        let mut b = SessionBridge::from_config_json(Some(&cfg(json!({}))))
            .unwrap()
            .with_clock(clock.clone());
        ingest(&mut b, json!({}));
        clock.advance(10);
        ingest(&mut b, json!({}));
        ingest(&mut b, json!({ "timestamp_ns": 77 }));
        assert_eq!(l0_timestamps(&b), vec![5_000_000, 5_000_010, 77]);
    }

    #[test]
    fn default_clock_is_real_time() {
        let mut b = SessionBridge::from_config_json(Some(&cfg(json!({})))).unwrap();
        ingest(&mut b, json!({}));
        ingest(&mut b, json!({}));
        let ts = l0_timestamps(&b);
        // The old synthetic clock started at 1.7e18 and stepped by 1000; real time is later.
        assert!(ts[0] > 1_750_000_000_000_000_000, "{ts:?}");
        assert!(ts[1] > ts[0]);
    }

    #[test]
    fn config_rejects_unknown_keys_and_bad_values() {
        let err = |extra: Value| {
            SessionBridge::from_config_json(Some(&cfg(extra)))
                .err()
                .expect("config should be rejected")
        };
        assert!(err(json!({ "max_token": 5 })).contains("unknown field"));
        assert!(err(json!({ "estimator": "gpt9" })).contains("gpt9"));
        assert!(err(json!({ "l0_hard_cap_bps": 20_000 })).contains("invalid config"));
        assert!(err(json!({ "max_tokens": 0 })).contains("invalid config"));
    }

    #[test]
    fn config_sets_the_estimator_and_policy_knobs() {
        let b = SessionBridge::from_config_json(Some(&cfg(json!({
            "estimator": "heuristic",
            "tail_ttl_turns": 3,
            "max_l1_blocks": 9
        }))))
        .unwrap();
        assert_eq!(b.estimator.id(), "heuristic.v1");
        assert_eq!(b.kernel.config().tail_ttl_turns, 3);
        assert_eq!(b.kernel.config().max_l1_blocks, 9);
        let auto = SessionBridge::from_config_json(Some(&cfg(json!({})))).unwrap();
        #[cfg(feature = "bpe")]
        assert_eq!(auto.estimator.id(), "tiktoken.o200k_base");
        // Without this crate's `bpe` feature another workspace member can still switch
        // `compressllm-core/bpe` on, so the default must match what core itself picks.
        #[cfg(not(feature = "bpe"))]
        assert_eq!(
            auto.estimator.id(),
            compressllm_core::EstimatorChoice::Auto
                .build()
                .unwrap()
                .id()
        );
    }
}
