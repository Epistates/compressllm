use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use smallvec::SmallVec;

use std::sync::Arc;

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

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum BridgeCommand {
    IngestTurn {
        #[serde(default)]
        branch_id: Option<u64>,
        role: String,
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
            BridgeCommand::IngestTurn {
                branch_id,
                role,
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
                let ent_vec: SmallVec<[EntityId; 4]> =
                    entities.into_iter().map(EntityId::Resource).collect();
                let ts = timestamp_ns.unwrap_or_else(|| self.next_timestamp_ns());
                let kind = if parsed_role == TurnRole::Tool {
                    BlobKind::ToolPair {
                        tool_name: "ffi_tool".to_owned(),
                    }
                } else {
                    BlobKind::TurnText
                };

                let turn = TurnInput::new(branch, parsed_role, kind, content.into_bytes(), ts)
                    .with_authority(parsed_auth)
                    .with_sensitivity(parsed_sens)
                    .with_entities(ent_vec);
                match self.kernel.ingest_turn(turn, self.estimator.as_ref()) {
                    Ok(out) => {
                        let root = self
                            .kernel
                            .canonical_root_hash(branch)
                            .map(|r| hex::encode(r.0))
                            .unwrap_or_default();
                        let pending = summarize_effects(&out.effects);
                        BridgeResponse::success(json!({ "root_hash": root }), pending)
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
                budget_tokens: job.budget_tokens,
            },
            Effect::RunEccCheck {
                job_id, branch_id, ..
            } => BridgePendingJob {
                kind: "ecc_check".to_owned(),
                job_id: job_id.0,
                branch_id: branch_id.0,
                budget_tokens: 0,
            },
            Effect::RunConstraintClassifier { branch_id, .. } => BridgePendingJob {
                kind: "constraint_classifier".to_owned(),
                job_id: 0,
                branch_id: branch_id.0,
                budget_tokens: 0,
            },
            _ => BridgePendingJob {
                kind: "unknown".to_owned(),
                job_id: 0,
                branch_id: 0,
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
