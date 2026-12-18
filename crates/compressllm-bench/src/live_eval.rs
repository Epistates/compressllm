use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use compressllm_compactors::{
    ConnectLlmCaller, ConnectLlmEmbedder, PromptCompactorStage, ScrubMode, build_provider_client,
    ecc_stages::DeterministicEccStage,
};
use compressllm_core::{
    AuthorityTier, BlobKind, BranchId, DefaultHeuristicEstimator, SensitivityTier, TenantKey,
    TokenBudget, TokenEstimator, TurnRole, segment::DefaultLogicalSegmenter, segment::Segmenter,
};
use compressllm_runtime::{
    ContextSessionBuilder, PersonaPreset, RuntimeConfig, SurfaceMode, surface::CtxSearchArgs,
};
use compressllm_store::{BlobStore, CtxQueryRequest, FtsIndex, QueryMode, SqliteStore};
use connectllm::core::{CacheControl, DegradationPolicy, RawHttpRequest};
use connectllm::engine::catalog::Catalog;
use connectllm::engine::interceptor::BudgetGuardInterceptor;
use connectllm::prelude::{
    CallContext, ChatRequest, ChatResponse, Client, ContentBlock, Message, ReasoningConfig,
    ReasoningEffort, Role,
};
use smallvec::SmallVec;
use tokio::task::JoinSet;

use crate::external_datasets::{ExternalConversation, ExternalTurn, token_f1_score};

fn default_provider() -> String {
    "anthropic".to_owned()
}

fn default_answer_max_tokens() -> u32 {
    1_024
}

fn default_judge_max_tokens() -> u32 {
    512
}

fn default_true() -> bool {
    true
}

fn default_recall_max_samples() -> usize {
    12
}

fn default_systems() -> Vec<LiveSystemKind> {
    vec![
        LiveSystemKind::RawFullContext,
        LiveSystemKind::CompressLlmVNext,
    ]
}

fn default_concurrency() -> usize {
    4
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LiveSystemKind {
    RawFullContext,
    SlidingWindow,
    NaiveRollingSummary,
    AnchoredIterative,
    NaiveRag,
    CompressLlmVNext,
}

impl LiveSystemKind {
    pub const ALL: [Self; 6] = [
        Self::RawFullContext,
        Self::SlidingWindow,
        Self::NaiveRollingSummary,
        Self::AnchoredIterative,
        Self::NaiveRag,
        Self::CompressLlmVNext,
    ];

    pub const COMPETITORS_AND_VNEXT: [Self; 5] = [
        Self::SlidingWindow,
        Self::NaiveRollingSummary,
        Self::AnchoredIterative,
        Self::NaiveRag,
        Self::CompressLlmVNext,
    ];

    pub fn display_name(self) -> &'static str {
        match self {
            Self::RawFullContext => "RawFullContext",
            Self::SlidingWindow => "SlidingWindow (FIFO)",
            Self::NaiveRollingSummary => "NaiveRollingSummary",
            Self::AnchoredIterative => "AnchoredIterative",
            Self::NaiveRag => "NaiveRag (BM25)",
            Self::CompressLlmVNext => "CompressLLM vNext",
        }
    }
}

/// Parses `--systems` selector (`"all"`, `"competitors"`, or comma-separated system names).
pub fn parse_live_systems(raw: &str) -> Vec<LiveSystemKind> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return default_systems();
    }
    if trimmed == "all" {
        return LiveSystemKind::ALL.to_vec();
    }
    if trimmed == "competitors" {
        return LiveSystemKind::COMPETITORS_AND_VNEXT.to_vec();
    }
    let mut out = Vec::new();
    for part in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let kind = match part {
            "raw" | "rawfullcontext" | "raw-full-context" => Some(LiveSystemKind::RawFullContext),
            "sliding" | "slidingwindow" | "sliding-window" | "fifo" => {
                Some(LiveSystemKind::SlidingWindow)
            }
            "rolling" | "naiverolling" | "naive-rolling" | "naiverollingsummary" => {
                Some(LiveSystemKind::NaiveRollingSummary)
            }
            "anchored" | "anchorediterative" | "anchored-iterative" => {
                Some(LiveSystemKind::AnchoredIterative)
            }
            "rag" | "naiverag" | "naive-rag" | "bm25" => Some(LiveSystemKind::NaiveRag),
            "compressllm" | "compressllmvnext" | "compressllm-vnext" | "vnext" => {
                Some(LiveSystemKind::CompressLlmVNext)
            }
            _ => None,
        };
        if let Some(k) = kind
            && !out.contains(&k)
        {
            out.push(k);
        }
    }
    if out.is_empty() {
        default_systems()
    } else {
        out
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiveEvalConfig {
    #[serde(default = "default_provider")]
    pub provider: String,
    #[serde(default)]
    pub base_url: Option<String>,
    pub dataset_name: String,
    pub compactor_model: String,
    pub answer_model: String,
    #[serde(default)]
    pub judge_model: Option<String>,
    #[serde(default = "default_answer_max_tokens")]
    pub answer_max_tokens: u32,
    #[serde(default = "default_judge_max_tokens")]
    pub judge_max_tokens: u32,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub compactor_reasoning_effort: Option<String>,
    #[serde(default)]
    pub answer_reasoning_effort: Option<String>,
    #[serde(default)]
    pub judge_reasoning_effort: Option<String>,
    #[serde(default = "default_recall_max_samples")]
    pub recall_max_samples: usize,
    #[serde(default = "default_systems")]
    pub systems: Vec<LiveSystemKind>,
    #[serde(default = "default_concurrency")]
    pub concurrency: usize,
    #[serde(default = "default_true")]
    pub stratified: bool,
    pub budget_usd: f64,
    pub vcr_dir: PathBuf,
    pub max_conversations: usize,
    pub max_questions_per_conv: usize,
    pub working_budget_tokens: u64,
    #[serde(default)]
    pub trace_out: Option<PathBuf>,
    #[serde(default)]
    pub show_progress: bool,
    #[serde(default)]
    pub embed_model: Option<String>,
    #[serde(default)]
    pub embed_provider: Option<String>,
    #[serde(default)]
    pub embed_base_url: Option<String>,
}

impl LiveEvalConfig {
    pub fn effective_compactor_reasoning(&self) -> Option<&str> {
        self.compactor_reasoning_effort
            .as_deref()
            .or(self.reasoning_effort.as_deref())
    }

    pub fn effective_answer_reasoning(&self) -> Option<&str> {
        self.answer_reasoning_effort
            .as_deref()
            .or(self.reasoning_effort.as_deref())
    }

    pub fn effective_judge_reasoning(&self) -> Option<&str> {
        self.judge_reasoning_effort
            .as_deref()
            .or(self.reasoning_effort.as_deref())
    }
}

impl Default for LiveEvalConfig {
    fn default() -> Self {
        Self {
            provider: default_provider(),
            base_url: None,
            dataset_name: "locomo".to_owned(),
            compactor_model: "claude-haiku-4-5-20251001".to_owned(),
            answer_model: "claude-sonnet-4-6".to_owned(),
            judge_model: None,
            answer_max_tokens: default_answer_max_tokens(),
            judge_max_tokens: default_judge_max_tokens(),
            reasoning_effort: None,
            compactor_reasoning_effort: None,
            answer_reasoning_effort: None,
            judge_reasoning_effort: None,
            recall_max_samples: default_recall_max_samples(),
            systems: default_systems(),
            concurrency: default_concurrency(),
            stratified: true,
            budget_usd: 25.0,
            vcr_dir: PathBuf::from(".bench-vcr"),
            max_conversations: 10,
            max_questions_per_conv: 50,
            working_budget_tokens: 2_400,
            trace_out: None,
            show_progress: true,
            embed_model: None,
            embed_provider: None,
            embed_base_url: None,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CategoryMetrics {
    pub questions: usize,
    pub avg_token_f1: f64,
    pub avg_judge_accuracy: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QuestionTraceRecord {
    pub system_name: String,
    pub conv_id: String,
    pub category: String,
    #[serde(default)]
    pub is_abstention: bool,
    pub question: String,
    pub gold_answer: String,
    pub predicted_answer: String,
    pub raw_judge_output: String,
    pub token_f1: f64,
    pub judge_correct: Option<bool>,
    pub input_tokens: u64,
    pub cached_input_tokens: u64,
    pub output_tokens: u64,
    pub reasoning_tokens: u64,
    pub recall_matches: usize,
    pub empty_answer: bool,
    pub reasoning_truncated_answer: bool,
    pub reasoning_truncated_judge: bool,
    pub ttft_ms: u64,
    pub latency_ms: u64,
    pub replayed_from_vcr: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LiveSystemSummary {
    pub system_name: String,
    pub questions_evaluated: usize,
    pub avg_token_f1: f64,
    pub avg_judge_accuracy: f64,
    pub total_input_tokens: u64,
    pub total_cached_input_tokens: u64,
    pub total_cache_write_tokens: u64,
    pub total_output_tokens: u64,
    pub total_reasoning_tokens: u64,
    pub total_visible_output_tokens: u64,
    pub kv_cache_hit_ratio_pct: f64,
    pub total_cost_usd: f64,
    pub avg_latency_ms: f64,
    pub p50_latency_ms: f64,
    pub p95_latency_ms: f64,
    pub p50_ttft_ms: f64,
    pub p95_ttft_ms: f64,
    pub empty_answer_count: usize,
    pub reasoning_truncated_answers: usize,
    pub reasoning_truncated_judges: usize,
    pub unparseable_judges: usize,
    pub recall_hit_count: usize,
    pub total_recall_matches: usize,
    pub compaction_tier0_fallbacks: u64,
    pub compaction_ecc_rejects: u64,
    pub vcr_replays: usize,
    #[serde(default)]
    pub wall_time_ms: u64,
    #[serde(default)]
    pub abstention_questions: usize,
    #[serde(default)]
    pub abstention_accuracy: f64,
    pub by_category: BTreeMap<String, CategoryMetrics>,
    pub sample_misses: Vec<QuestionTraceRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiveEvalReport {
    pub provider: String,
    pub dataset_name: String,
    pub compactor_model: String,
    pub answer_model: String,
    pub judge_model: String,
    pub budget_cap_usd: f64,
    pub actual_spent_usd: f64,
    pub results: Vec<LiveSystemSummary>,
}

/// Removes `<think>...</think>` blocks emitted inline by reasoning models.
pub fn strip_think_tags(raw: &str) -> String {
    let mut s = raw.to_owned();
    while let Some(start) = s.find("<think>") {
        if let Some(end_rel) = s[start..].find("</think>") {
            s.replace_range(start..(start + end_rel + "</think>".len()), "");
        } else {
            s.truncate(start);
            break;
        }
    }
    s.trim().to_owned()
}

/// Parses a judge response (`CORRECT` vs `INCORRECT`), ignoring `<think>...</think>` preambles.
pub fn parse_judge_verdict(raw: &str) -> Option<bool> {
    let visible = strip_think_tags(raw);
    let last_line = visible
        .lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())?;
    let upper = last_line.to_ascii_uppercase();
    if upper.contains("INCORRECT") {
        Some(false)
    } else if upper.contains("CORRECT") {
        Some(true)
    } else {
        let all_upper = visible.to_ascii_uppercase();
        if all_upper.contains("INCORRECT") {
            Some(false)
        } else if all_upper.contains("CORRECT") {
            Some(true)
        } else {
            None
        }
    }
}

pub fn parse_reasoning_effort(raw: Option<&str>) -> Option<ReasoningEffort> {
    match raw?.trim().to_ascii_lowercase().as_str() {
        "none" | "off" => Some(ReasoningEffort::None),
        "low" => Some(ReasoningEffort::Low),
        "medium" | "med" => Some(ReasoningEffort::Medium),
        "high" => Some(ReasoningEffort::High),
        "max" => Some(ReasoningEffort::Max),
        _ => None,
    }
}

pub fn percentile(sorted: &[u64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let clamped = pct.clamp(0.0, 100.0) / 100.0;
    let idx = ((sorted.len() - 1) as f64 * clamped).round() as usize;
    sorted[idx.min(sorted.len() - 1)] as f64
}

fn parse_recall_match_count(recall_output: &str) -> usize {
    if let Some(rest) = recall_output.strip_prefix("Exact matches: ") {
        rest.split_whitespace()
            .next()
            .and_then(|tok| tok.parse::<usize>().ok())
            .unwrap_or(0)
    } else {
        0
    }
}

fn response_reasoning_tokens(resp: &ChatResponse) -> u64 {
    resp.usage.reasoning_tokens.unwrap_or_else(|| {
        if resp.text().trim().is_empty() && !resp.reasoning_blocks().is_empty() {
            resp.usage.output_tokens
        } else {
            0
        }
    })
}

fn build_call_ctx(endpoint: &str, model: &str, has_reasoning_cfg: bool) -> CallContext {
    let mut ctx = CallContext::pinned(endpoint, model);
    if has_reasoning_cfg {
        ctx = ctx.with_degradation(DegradationPolicy::WarnAndDrop);
    }
    ctx
}

fn maybe_apply_reasoning(mut req: ChatRequest, effort: Option<ReasoningEffort>) -> ChatRequest {
    if let Some(e) = effort {
        req = req.with_reasoning({
            let mut reasoning = ReasoningConfig::default();
            reasoning.effort = Some(e);
            reasoning
        });
    }
    req
}

fn lmstudio_reasoning_option_str(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::None => "off",
        // LM Studio has no "minimal" level; the lowest one it offers is "low".
        ReasoningEffort::Minimal | ReasoningEffort::Low => "low",
        ReasoningEffort::Medium => "medium",
        ReasoningEffort::High => "high",
        ReasoningEffort::XHigh | ReasoningEffort::Max => "xhigh",
        // Efforts added later fall back to the middle setting.
        _ => "medium",
    }
}

/// Discovers per-model `capabilities.reasoning.allowed_options` from LM Studio `GET /api/v1/models`.
pub async fn discover_lmstudio_reasoning_options(
    client: &Client,
    endpoint: &str,
) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    let ctx = CallContext::pinned(endpoint, "");
    let req = RawHttpRequest {
        method: http::Method::GET,
        relative_path: "/api/v1/models".to_owned(),
        headers: Vec::new(),
        body: None,
    };
    let Ok(resp) = client.send_raw(&ctx, endpoint, req).await else {
        return out;
    };
    if !(200..300).contains(&resp.status) {
        return out;
    }
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&resp.body) else {
        return out;
    };
    let Some(models) = val
        .get("models")
        .or_else(|| val.get("data"))
        .and_then(|v| v.as_array())
    else {
        return out;
    };
    for m in models {
        let Some(model_id) = m
            .get("key")
            .or_else(|| m.get("id"))
            .and_then(|v| v.as_str())
        else {
            continue;
        };
        if let Some(opts) = m
            .get("capabilities")
            .and_then(|c| c.get("reasoning"))
            .and_then(|r| r.get("allowed_options"))
            .and_then(|a| a.as_array())
        {
            let parsed: Vec<String> = opts
                .iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect();
            if !parsed.is_empty() {
                out.insert(model_id.to_owned(), parsed);
            }
        }
    }
    out
}

/// Discovers an available embedding model from LM Studio `GET /api/v1/models` (preferring loaded instances).
pub async fn discover_lmstudio_embedding_model(client: &Client, endpoint: &str) -> Option<String> {
    let ctx = CallContext::pinned(endpoint, "");
    let req = RawHttpRequest {
        method: http::Method::GET,
        relative_path: "/api/v1/models".to_owned(),
        headers: Vec::new(),
        body: None,
    };
    let resp = client.send_raw(&ctx, endpoint, req).await.ok()?;
    if !(200..300).contains(&resp.status) {
        return None;
    }
    let val = serde_json::from_slice::<serde_json::Value>(&resp.body).ok()?;
    let models = val
        .get("models")
        .or_else(|| val.get("data"))
        .and_then(|v| v.as_array())?;
    let mut fallback: Option<String> = None;
    for m in models {
        if m.get("type").and_then(|v| v.as_str()) != Some("embedding") {
            continue;
        }
        let Some(model_id) = m
            .get("key")
            .or_else(|| m.get("id"))
            .and_then(|v| v.as_str())
        else {
            continue;
        };
        let is_loaded = m
            .get("loaded_instances")
            .and_then(|v| v.as_array())
            .is_some_and(|arr| !arr.is_empty());
        if is_loaded {
            return Some(model_id.to_owned());
        }
        if fallback.is_none() {
            fallback = Some(model_id.to_owned());
        }
    }
    fallback
}

fn apply_lmstudio_native_params(
    mut req: ChatRequest,
    provider: &str,
    model: &str,
    effort: Option<ReasoningEffort>,
    allowed_map: &BTreeMap<String, Vec<String>>,
) -> ChatRequest {
    if provider == "lmstudio" {
        req.extra_params
            .insert("store".into(), serde_json::Value::Bool(false));
        if let Some(eff) = effort {
            let opt = lmstudio_reasoning_option_str(eff);
            if allowed_map
                .get(model)
                .is_some_and(|opts| opts.iter().any(|o| o == opt))
            {
                req.extra_params.insert(
                    "reasoning".into(),
                    serde_json::Value::String(opt.to_owned()),
                );
            }
        }
    }
    req
}

/// Evaluates `RawFullContext` vs. `CompressLLM vNext` against official external datasets using
/// `connectllm`'s multi-provider `Client`, `BudgetGuardInterceptor`, and VCR replay.
pub async fn run_live_eval(
    conversations: &[ExternalConversation],
    cfg: &LiveEvalConfig,
) -> Result<LiveEvalReport, String> {
    let cap_micros =
        u64::try_from((cfg.budget_usd.max(0.0) * 1_000_000.0) as i128).unwrap_or(u64::MAX);
    let (client, endpoint, budget) = build_provider_client(
        &cfg.provider,
        cfg.base_url.as_deref(),
        SensitivityTier::Internal,
        Some(cap_micros),
        Some(cfg.vcr_dir.clone()),
    )
    .map_err(|e| format!("{e:?}"))?;

    run_live_eval_with_client(&client, &endpoint, conversations, cfg, Some(budget)).await
}

/// Backwards-compatible Anthropic Messages entry point delegating to [`run_live_eval`].
pub async fn run_live_claude_eval(
    conversations: &[ExternalConversation],
    cfg: &LiveEvalConfig,
) -> Result<LiveEvalReport, String> {
    let mut anth_cfg = cfg.clone();
    if anth_cfg.provider.trim().is_empty() {
        anth_cfg.provider = "anthropic".to_owned();
    }
    run_live_eval(conversations, &anth_cfg).await
}

/// Selects up to `max_conversations` items, round-robin stratified across QA categories when requested.
pub fn select_conversations<'a>(
    conversations: &'a [ExternalConversation],
    max_conversations: usize,
    stratified: bool,
) -> Vec<&'a ExternalConversation> {
    let limit = max_conversations.max(1).min(conversations.len());
    if !stratified || limit >= conversations.len() {
        return conversations.iter().take(limit).collect();
    }

    let mut buckets: BTreeMap<&str, std::collections::VecDeque<&'a ExternalConversation>> =
        BTreeMap::new();
    for conv in conversations {
        let cat = match conv.qa.first() {
            Some(q) if q.is_abstention => "abstention",
            Some(q) if !q.category.is_empty() => q.category.as_str(),
            _ => "default",
        };
        buckets.entry(cat).or_default().push_back(conv);
    }

    let mut out = Vec::with_capacity(limit);
    while out.len() < limit {
        let mut progressed = false;
        for q in buckets.values_mut() {
            if out.len() >= limit {
                break;
            }
            if let Some(conv) = q.pop_front() {
                out.push(conv);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    out
}

pub async fn run_live_eval_with_client(
    client: &Client,
    endpoint: &str,
    conversations: &[ExternalConversation],
    cfg: &LiveEvalConfig,
    budget_guard: Option<Arc<BudgetGuardInterceptor>>,
) -> Result<LiveEvalReport, String> {
    let subset = select_conversations(conversations, cfg.max_conversations, cfg.stratified);
    let judge_model = cfg
        .judge_model
        .as_deref()
        .unwrap_or(&cfg.answer_model)
        .to_owned();
    let lmstudio_reasoning_caps = if cfg.provider == "lmstudio" {
        discover_lmstudio_reasoning_options(client, endpoint).await
    } else {
        BTreeMap::new()
    };
    let embed_provider_key = cfg
        .embed_provider
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let (resolved_embed_model, embed_client, embed_endpoint) =
        match cfg.embed_model.as_deref().map(str::trim) {
            Some("") | None => (None, None, None),
            Some(raw_model) => {
                if let Some(ep_provider) = embed_provider_key {
                    let (ec, eep, _) = build_provider_client(
                        ep_provider,
                        cfg.embed_base_url.as_deref(),
                        SensitivityTier::Internal,
                        None,
                        None,
                    )
                    .map_err(|e| {
                        format!("failed initializing embed provider `{ep_provider}`: {e:?}")
                    })?;
                    let model = if raw_model.eq_ignore_ascii_case("auto")
                        && ep_provider.eq_ignore_ascii_case("lmstudio")
                    {
                        discover_lmstudio_embedding_model(&ec, &eep).await
                    } else {
                        Some(raw_model.to_owned())
                    };
                    (model, Some(ec), Some(eep))
                } else {
                    let model =
                        if raw_model.eq_ignore_ascii_case("auto") && cfg.provider == "lmstudio" {
                            discover_lmstudio_embedding_model(client, endpoint).await
                        } else {
                            Some(raw_model.to_owned())
                        };
                    (model, None, None)
                }
            }
        };

    let mut trace_writer = match &cfg.trace_out {
        Some(path) => {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("failed creating trace dir: {e}"))?;
            }
            let f = std::fs::File::create(path)
                .map_err(|e| format!("failed creating trace file {}: {e}", path.display()))?;
            Some(std::io::BufWriter::new(f))
        }
        None => None,
    };

    let env = Arc::new(EvalEnv {
        client: client.clone(),
        endpoint: endpoint.to_owned(),
        judge_model: judge_model.clone(),
        cfg: cfg.clone(),
        lmstudio_reasoning_caps,
        resolved_embed_model,
        embed_client,
        embed_endpoint,
    });

    let systems = if cfg.systems.is_empty() {
        default_systems()
    } else {
        cfg.systems.clone()
    };

    let results = run_all_systems_parallel(&systems, &env, &subset, trace_writer.as_mut()).await?;

    if let Some(ref mut w) = trace_writer {
        let _ = w.flush();
    }

    let summed_cost: f64 = results.iter().map(|r| r.total_cost_usd).sum();
    let actual_spent_usd = budget_guard
        .map(|b| b.spent_microdollars() as f64 / 1_000_000.0)
        .unwrap_or(summed_cost);

    Ok(LiveEvalReport {
        provider: cfg.provider.clone(),
        dataset_name: cfg.dataset_name.clone(),
        compactor_model: cfg.compactor_model.clone(),
        answer_model: cfg.answer_model.clone(),
        judge_model,
        budget_cap_usd: cfg.budget_usd,
        actual_spent_usd,
        results,
    })
}

struct JudgeContext<'a> {
    client: &'a Client,
    endpoint: &'a str,
    judge_model: &'a str,
    cfg: &'a LiveEvalConfig,
    lmstudio_reasoning_caps: &'a BTreeMap<String, Vec<String>>,
}

struct JudgeOutcome {
    verdict: Option<bool>,
    raw_text: String,
    truncated_reasoning: bool,
}

async fn judge_answer(
    jctx: &JudgeContext<'_>,
    question: &str,
    gold: &str,
    prediction: &str,
) -> Result<JudgeOutcome, String> {
    if prediction.trim().is_empty() {
        return Ok(JudgeOutcome {
            verdict: Some(false),
            raw_text: "(skipped: empty prediction)".to_owned(),
            truncated_reasoning: false,
        });
    }
    let effort = parse_reasoning_effort(jctx.cfg.effective_judge_reasoning());
    let ctx = build_call_ctx(jctx.endpoint, jctx.judge_model, effort.is_some());
    let req = maybe_apply_reasoning(
        ChatRequest::new(
            jctx.judge_model,
            vec![Message::user(format!(
                "Question: {question}\nGold answer: {gold}\nPredicted answer: {prediction}\nReply strictly with CORRECT or INCORRECT."
            ))],
        )
        .with_system("You are a strict semantic equivalence judge for QA evaluation. Reply only CORRECT or INCORRECT.")
        .with_temperature(0.0)
        .with_max_output_tokens(jctx.cfg.judge_max_tokens.max(64)),
        effort,
    );
    let req = apply_lmstudio_native_params(
        req,
        &jctx.cfg.provider,
        jctx.judge_model,
        effort,
        jctx.lmstudio_reasoning_caps,
    );

    let resp = jctx
        .client
        .chat(&ctx, req)
        .await
        .map_err(|e| e.to_string())?;
    let raw_text = resp.text();
    let visible = strip_think_tags(&raw_text);
    let truncated_reasoning = visible.trim().is_empty() && !resp.reasoning_blocks().is_empty();
    let verdict = parse_judge_verdict(&raw_text);
    Ok(JudgeOutcome {
        verdict,
        raw_text: if raw_text.is_empty() && truncated_reasoning {
            "(empty visible text; exhausted tokens in reasoning)".to_owned()
        } else {
            raw_text
        },
        truncated_reasoning,
    })
}

#[derive(Default)]
struct CatAccum {
    questions: usize,
    f1_sum: f64,
    judge_sum: f64,
}

#[derive(Default)]
struct Accum {
    count: usize,
    f1_sum: f64,
    judge_sum: f64,
    in_tok: u64,
    cached_tok: u64,
    write_tok: u64,
    out_tok: u64,
    reasoning_tok: u64,
    visible_out_tok: u64,
    cost_micros: u64,
    latency_ms: u64,
    latencies: Vec<u64>,
    ttfts: Vec<u64>,
    empty_answers: usize,
    reasoning_truncated_answers: usize,
    reasoning_truncated_judges: usize,
    unparseable_judges: usize,
    recall_hits: usize,
    total_recall_matches: usize,
    compaction_tier0_fallbacks: u64,
    compaction_ecc_rejects: u64,
    vcr_replays: usize,
    abstention_count: usize,
    abstention_judge_sum: f64,
    by_category: BTreeMap<String, CatAccum>,
    sample_misses: Vec<QuestionTraceRecord>,
}

impl Accum {
    #[allow(clippy::too_many_arguments)]
    fn record_question(
        &mut self,
        resp: &ChatResponse,
        elapsed_ms: u64,
        system_name: &str,
        conv_id: &str,
        category: &str,
        is_abstention: bool,
        question: &str,
        gold: &str,
        visible_pred: String,
        judge: JudgeOutcome,
        f1: f64,
        recall_matches: usize,
        trace_writer: Option<&mut std::io::BufWriter<std::fs::File>>,
    ) {
        self.count += 1;
        self.f1_sum += f1;
        let judge_val = if judge.verdict == Some(true) {
            1.0
        } else {
            0.0
        };
        self.judge_sum += judge_val;
        if is_abstention {
            self.abstention_count += 1;
            self.abstention_judge_sum += judge_val;
        }

        self.in_tok = self.in_tok.saturating_add(resp.usage.input_tokens);
        let cached = resp.usage.cached_input_tokens.unwrap_or(0);
        self.cached_tok = self.cached_tok.saturating_add(cached);
        self.write_tok = self
            .write_tok
            .saturating_add(resp.usage.cache_write_tokens.unwrap_or(0));
        self.out_tok = self.out_tok.saturating_add(resp.usage.output_tokens);

        let r_tok = response_reasoning_tokens(resp);
        self.reasoning_tok = self.reasoning_tok.saturating_add(r_tok);
        let vis_tok = resp.usage.output_tokens.saturating_sub(r_tok);
        self.visible_out_tok = self.visible_out_tok.saturating_add(vis_tok);

        let cost = resp.usage.cost_microdollars.unwrap_or_else(|| {
            Catalog::builtin()
                .resolve(&resp.meta.resolved_model)
                .and_then(|e| e.pricing.as_ref())
                .map(|pricing| resp.usage.estimate_cost_microdollars(pricing))
                .unwrap_or(0)
        });
        self.cost_micros = self.cost_micros.saturating_add(cost);
        self.latency_ms = self.latency_ms.saturating_add(elapsed_ms);
        self.latencies.push(elapsed_ms);
        let ttft = resp.meta.ttft_ms.unwrap_or(elapsed_ms);
        self.ttfts.push(ttft);

        let empty_answer = visible_pred.trim().is_empty();
        let reasoning_truncated_answer = empty_answer && !resp.reasoning_blocks().is_empty();
        if empty_answer {
            self.empty_answers += 1;
        }
        if reasoning_truncated_answer {
            self.reasoning_truncated_answers += 1;
        }
        if judge.truncated_reasoning {
            self.reasoning_truncated_judges += 1;
        }
        if judge.verdict.is_none() {
            self.unparseable_judges += 1;
        }
        if recall_matches > 0 {
            self.recall_hits += 1;
        }
        self.total_recall_matches = self.total_recall_matches.saturating_add(recall_matches);
        if resp.meta.replayed_from_vcr {
            self.vcr_replays += 1;
        }

        let cat = self.by_category.entry(category.to_owned()).or_default();
        cat.questions += 1;
        cat.f1_sum += f1;
        cat.judge_sum += judge_val;

        let rec = QuestionTraceRecord {
            system_name: system_name.to_owned(),
            conv_id: conv_id.to_owned(),
            category: category.to_owned(),
            is_abstention,
            question: question.to_owned(),
            gold_answer: gold.to_owned(),
            predicted_answer: visible_pred,
            raw_judge_output: judge.raw_text,
            token_f1: f1,
            judge_correct: judge.verdict,
            input_tokens: resp.usage.input_tokens,
            cached_input_tokens: cached,
            output_tokens: resp.usage.output_tokens,
            reasoning_tokens: r_tok,
            recall_matches,
            empty_answer,
            reasoning_truncated_answer,
            reasoning_truncated_judge: judge.truncated_reasoning,
            ttft_ms: ttft,
            latency_ms: elapsed_ms,
            replayed_from_vcr: resp.meta.replayed_from_vcr,
        };

        if let Some(w) = trace_writer
            && let Ok(line) = serde_json::to_string(&rec)
        {
            let _ = writeln!(w, "{line}");
        }
        if judge.verdict != Some(true) && self.sample_misses.len() < 5 {
            self.sample_misses.push(rec);
        }
    }

    fn finish(mut self, system_name: &str, wall_time_ms: u64) -> LiveSystemSummary {
        let denom = self.count.max(1) as f64;
        let hit_pct = if self.in_tok > 0 {
            (self.cached_tok as f64 / self.in_tok as f64) * 100.0
        } else {
            0.0
        };
        self.latencies.sort_unstable();
        self.ttfts.sort_unstable();

        let by_category = self
            .by_category
            .into_iter()
            .map(|(k, c)| {
                let d = c.questions.max(1) as f64;
                (
                    k,
                    CategoryMetrics {
                        questions: c.questions,
                        avg_token_f1: c.f1_sum / d,
                        avg_judge_accuracy: c.judge_sum / d,
                    },
                )
            })
            .collect();

        LiveSystemSummary {
            system_name: system_name.to_owned(),
            questions_evaluated: self.count,
            avg_token_f1: self.f1_sum / denom,
            avg_judge_accuracy: self.judge_sum / denom,
            total_input_tokens: self.in_tok,
            total_cached_input_tokens: self.cached_tok,
            total_cache_write_tokens: self.write_tok,
            total_output_tokens: self.out_tok,
            total_reasoning_tokens: self.reasoning_tok,
            total_visible_output_tokens: self.visible_out_tok,
            kv_cache_hit_ratio_pct: hit_pct,
            total_cost_usd: self.cost_micros as f64 / 1_000_000.0,
            avg_latency_ms: self.latency_ms as f64 / denom,
            p50_latency_ms: percentile(&self.latencies, 50.0),
            p95_latency_ms: percentile(&self.latencies, 95.0),
            p50_ttft_ms: percentile(&self.ttfts, 50.0),
            p95_ttft_ms: percentile(&self.ttfts, 95.0),
            empty_answer_count: self.empty_answers,
            reasoning_truncated_answers: self.reasoning_truncated_answers,
            reasoning_truncated_judges: self.reasoning_truncated_judges,
            unparseable_judges: self.unparseable_judges,
            recall_hit_count: self.recall_hits,
            total_recall_matches: self.total_recall_matches,
            compaction_tier0_fallbacks: self.compaction_tier0_fallbacks,
            compaction_ecc_rejects: self.compaction_ecc_rejects,
            vcr_replays: self.vcr_replays,
            wall_time_ms,
            abstention_questions: self.abstention_count,
            abstention_accuracy: if self.abstention_count > 0 {
                self.abstention_judge_sum / self.abstention_count as f64
            } else {
                0.0
            },
            by_category,
            sample_misses: self.sample_misses,
        }
    }
}

struct EvalEnv {
    client: Client,
    endpoint: String,
    judge_model: String,
    cfg: LiveEvalConfig,
    lmstudio_reasoning_caps: BTreeMap<String, Vec<String>>,
    resolved_embed_model: Option<String>,
    embed_client: Option<Client>,
    embed_endpoint: Option<String>,
}

struct QaEvalItem {
    resp: ChatResponse,
    elapsed_ms: u64,
    conv_id: String,
    category: String,
    is_abstention: bool,
    question: String,
    gold: String,
    visible_pred: String,
    judge: JudgeOutcome,
    f1: f64,
    recall_matches: usize,
}

struct ConvEvalOutput {
    sys_idx: usize,
    conv_idx: usize,
    items: Vec<QaEvalItem>,
    tier0_fallbacks: u64,
    ecc_rejects: u64,
}

fn estimate_tokens(text: &str) -> u64 {
    #[cfg(feature = "bpe")]
    {
        use std::sync::OnceLock;
        static BPE: OnceLock<Option<compressllm_core::TiktokenEstimator>> = OnceLock::new();
        if let Some(bpe) =
            BPE.get_or_init(|| compressllm_core::TiktokenEstimator::o200k_base().ok())
        {
            return bpe.estimate(text).estimated;
        }
    }
    DefaultHeuristicEstimator.estimate(text).estimated
}

fn split_recent_tail_and_older(
    turns: &[ExternalTurn],
    recent_budget: u64,
) -> (Vec<&ExternalTurn>, Vec<&ExternalTurn>) {
    let mut tail_rev = Vec::new();
    let mut used = 0u64;
    let mut split_idx = turns.len();

    for (idx, turn) in turns.iter().enumerate().rev() {
        let tok = estimate_tokens(&turn.text).saturating_add(4);
        if used + tok > recent_budget && !tail_rev.is_empty() {
            break;
        }
        used += tok;
        split_idx = idx;
        tail_rev.push(turn);
        if used >= recent_budget {
            break;
        }
    }

    tail_rev.reverse();
    let older = turns[..split_idx].iter().collect();
    (older, tail_rev)
}

fn chunk_turns_by_budget(turns: &[&ExternalTurn], chunk_budget: u64) -> Vec<String> {
    let budget = chunk_budget.max(128);
    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut cur_tok = 0u64;

    for turn in turns {
        let tok = estimate_tokens(&turn.text).saturating_add(4);
        if cur_tok + tok > budget && !cur.is_empty() {
            chunks.push(std::mem::take(&mut cur));
            cur_tok = 0;
        }
        if !cur.is_empty() {
            cur.push('\n');
        }
        cur.push_str(&turn.text);
        cur_tok += tok;
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

#[allow(clippy::too_many_arguments)]
async fn answer_and_judge(
    env: &EvalEnv,
    system_prompt: &str,
    cached_prefix_title: &str,
    cached_prefix_body: &str,
    query_prefix: Option<&str>,
    conv_id: &str,
    q: &crate::external_datasets::ExternalQaItem,
    recall_matches: usize,
) -> Result<QaEvalItem, String> {
    let effort = parse_reasoning_effort(env.cfg.effective_answer_reasoning());
    let ctx = build_call_ctx(&env.endpoint, &env.cfg.answer_model, effort.is_some());

    let mut blocks = Vec::new();
    if !cached_prefix_body.trim().is_empty() {
        blocks.push(ContentBlock::text_cached(
            format!("{cached_prefix_title}\n{cached_prefix_body}"),
            CacheControl::ephemeral_5m(),
        ));
    }
    let date_line = q
        .question_date
        .as_deref()
        .map(|d| format!("Question date: {d}\n"))
        .unwrap_or_default();
    let query_text = match query_prefix {
        Some(prefix) => format!("{prefix}\n\n{date_line}Question: {}", q.question),
        None => format!(
            "Answer concisely using only facts from the conversation:\n{date_line}Question: {}",
            q.question
        ),
    };
    blocks.push(ContentBlock::text(query_text));

    let msg = Message::new(Role::User, blocks);
    let full_system_prompt = format!(
        "{system_prompt} When a fact, preference, or metric changes in a later session, treat the most recent session as authoritative and answer directly. For factual questions, if a specific named entity, employer, city, or event asked about was never mentioned (or contradicts the conversation), state clearly that it was not mentioned rather than substituting or computing an answer for a different entity. For 'would' or hypothetical/preference questions, give your best grounded inference (e.g., 'Likely yes', 'Likely no', or the best-supported option) based on the speaker's recorded habits and statements."
    );
    let req = apply_lmstudio_native_params(
        maybe_apply_reasoning(
            ChatRequest::new(&env.cfg.answer_model, vec![msg])
                .with_system(&full_system_prompt)
                .with_temperature(0.0)
                .with_max_output_tokens(env.cfg.answer_max_tokens),
            effort,
        ),
        &env.cfg.provider,
        &env.cfg.answer_model,
        effort,
        &env.lmstudio_reasoning_caps,
    );

    let t0 = Instant::now();
    let resp = env
        .client
        .chat(&ctx, req)
        .await
        .map_err(|e| e.to_string())?;
    let elapsed_ms = t0.elapsed().as_millis() as u64;
    let visible_pred = strip_think_tags(&resp.text());
    let f1 = token_f1_score(&visible_pred, &q.answer);
    let jctx = JudgeContext {
        client: &env.client,
        endpoint: &env.endpoint,
        judge_model: &env.judge_model,
        cfg: &env.cfg,
        lmstudio_reasoning_caps: &env.lmstudio_reasoning_caps,
    };
    let judge = judge_answer(&jctx, &q.question, &q.answer, &visible_pred).await?;

    Ok(QaEvalItem {
        resp,
        elapsed_ms,
        conv_id: conv_id.to_owned(),
        category: q.category.clone(),
        is_abstention: q.is_abstention,
        question: q.question.clone(),
        gold: q.answer.clone(),
        visible_pred,
        judge,
        f1,
        recall_matches,
    })
}

async fn run_all_systems_parallel(
    systems: &[LiveSystemKind],
    env: &Arc<EvalEnv>,
    conversations: &[&ExternalConversation],
    mut trace_writer: Option<&mut std::io::BufWriter<std::fs::File>>,
) -> Result<Vec<LiveSystemSummary>, String> {
    let concurrency = env.cfg.concurrency.max(1);
    let total_convs = conversations.len();
    let total_jobs = systems.len().saturating_mul(total_convs);

    let mut work = Vec::with_capacity(total_jobs);
    for (sys_idx, &kind) in systems.iter().enumerate() {
        for (conv_idx, &conv) in conversations.iter().enumerate() {
            work.push((sys_idx, kind, conv_idx, conv.clone()));
        }
    }

    let mut iter = work.into_iter();
    let mut set: JoinSet<Result<ConvEvalOutput, String>> = JoinSet::new();
    let mut sys_starts: Vec<Option<Instant>> = vec![None; systems.len()];
    let mut sys_ends: Vec<Option<Instant>> = vec![None; systems.len()];
    let mut sys_done = vec![0usize; systems.len()];

    for _ in 0..concurrency {
        if let Some((sys_idx, kind, conv_idx, conv)) = iter.next() {
            sys_starts[sys_idx].get_or_insert_with(Instant::now);
            let env_c = Arc::clone(env);
            set.spawn(async move { eval_one_conv(sys_idx, kind, env_c, conv_idx, conv).await });
        }
    }

    let mut finished = Vec::with_capacity(total_jobs);
    let mut done_total = 0usize;
    while let Some(joined) = set.join_next().await {
        let out = joined.map_err(|e| format!("task join error: {e}"))??;
        done_total += 1;
        sys_ends[out.sys_idx] = Some(Instant::now());
        sys_done[out.sys_idx] += 1;

        if env.cfg.show_progress {
            let sys_name = systems[out.sys_idx].display_name();
            let avg_f1 = if out.items.is_empty() {
                0.0
            } else {
                out.items.iter().map(|i| i.f1).sum::<f64>() / out.items.len() as f64
            };
            let ok_cnt = out
                .items
                .iter()
                .filter(|i| i.judge.verdict == Some(true))
                .count();
            eprintln!(
                "[{sys_name} conv {}/{total_convs} | total {done_total}/{total_jobs}] qs={} ok={ok_cnt}/{} f1={avg_f1:.3} fallbacks={}",
                sys_done[out.sys_idx],
                out.items.len(),
                out.items.len(),
                out.tier0_fallbacks
            );
        }
        finished.push(out);

        if let Some((sys_idx, kind, conv_idx, conv)) = iter.next() {
            sys_starts[sys_idx].get_or_insert_with(Instant::now);
            let env_c = Arc::clone(env);
            set.spawn(async move { eval_one_conv(sys_idx, kind, env_c, conv_idx, conv).await });
        }
    }

    finished.sort_by_key(|o| (o.sys_idx, o.conv_idx));

    let mut accs: Vec<Accum> = (0..systems.len()).map(|_| Accum::default()).collect();
    for out in finished {
        let acc = &mut accs[out.sys_idx];
        let sys_name = systems[out.sys_idx].display_name();
        acc.compaction_tier0_fallbacks = acc
            .compaction_tier0_fallbacks
            .saturating_add(out.tier0_fallbacks);
        acc.compaction_ecc_rejects = acc.compaction_ecc_rejects.saturating_add(out.ecc_rejects);
        for item in out.items {
            acc.record_question(
                &item.resp,
                item.elapsed_ms,
                sys_name,
                &item.conv_id,
                &item.category,
                item.is_abstention,
                &item.question,
                &item.gold,
                item.visible_pred,
                item.judge,
                item.f1,
                item.recall_matches,
                trace_writer.as_deref_mut(),
            );
        }
    }

    let mut summaries = Vec::with_capacity(systems.len());
    for (idx, acc) in accs.into_iter().enumerate() {
        let wall_ms = match (sys_starts[idx], sys_ends[idx]) {
            (Some(s), Some(e)) => e.saturating_duration_since(s).as_millis() as u64,
            _ => 0,
        };
        summaries.push(acc.finish(systems[idx].display_name(), wall_ms));
    }
    Ok(summaries)
}

async fn eval_one_conv(
    sys_idx: usize,
    kind: LiveSystemKind,
    env: Arc<EvalEnv>,
    conv_idx: usize,
    conv: ExternalConversation,
) -> Result<ConvEvalOutput, String> {
    let mut out = match kind {
        LiveSystemKind::RawFullContext => eval_conv_raw(&env, conv_idx, &conv).await?,
        LiveSystemKind::SlidingWindow => eval_conv_sliding_window(&env, conv_idx, &conv).await?,
        LiveSystemKind::NaiveRollingSummary | LiveSystemKind::AnchoredIterative => {
            eval_conv_iterative(kind, &env, conv_idx, &conv).await?
        }
        LiveSystemKind::NaiveRag => eval_conv_naive_rag(&env, conv_idx, &conv).await?,
        LiveSystemKind::CompressLlmVNext => eval_conv_compressllm(&env, conv_idx, &conv).await?,
    };
    out.sys_idx = sys_idx;
    Ok(out)
}

async fn eval_conv_raw(
    env: &EvalEnv,
    conv_idx: usize,
    conv: &ExternalConversation,
) -> Result<ConvEvalOutput, String> {
    let full_transcript = conv
        .turns
        .iter()
        .map(|t| t.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let mut items = Vec::new();
    for q in conv.qa.iter().take(env.cfg.max_questions_per_conv) {
        items.push(
            answer_and_judge(
                env,
                "Answer conversation memory questions concisely and accurately.",
                "Conversation history:",
                &full_transcript,
                None,
                &conv.id,
                q,
                0,
            )
            .await?,
        );
    }
    Ok(ConvEvalOutput {
        sys_idx: 0,
        conv_idx,
        items,
        tier0_fallbacks: 0,
        ecc_rejects: 0,
    })
}

async fn eval_conv_sliding_window(
    env: &EvalEnv,
    conv_idx: usize,
    conv: &ExternalConversation,
) -> Result<ConvEvalOutput, String> {
    let (_, recent_tail) = split_recent_tail_and_older(&conv.turns, env.cfg.working_budget_tokens);
    let tail_text = recent_tail
        .iter()
        .map(|t| t.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");

    let mut items = Vec::new();
    for q in conv.qa.iter().take(env.cfg.max_questions_per_conv) {
        items.push(
            answer_and_judge(
                env,
                "Answer conversation memory questions concisely and accurately.",
                "Recent conversation window (older turns evicted):",
                &tail_text,
                None,
                &conv.id,
                q,
                0,
            )
            .await?,
        );
    }
    Ok(ConvEvalOutput {
        sys_idx: 0,
        conv_idx,
        items,
        tier0_fallbacks: 0,
        ecc_rejects: 0,
    })
}

async fn eval_conv_iterative(
    kind: LiveSystemKind,
    env: &EvalEnv,
    conv_idx: usize,
    conv: &ExternalConversation,
) -> Result<ConvEvalOutput, String> {
    let recent_budget = ((env.cfg.working_budget_tokens * 35) / 100).max(256);
    let summary_max_tokens = ((env.cfg.working_budget_tokens * 65) / 100).clamp(256, 1_024) as u32;
    let chunk_budget = (env.cfg.working_budget_tokens / 2).max(256);

    let (older, recent_tail) = split_recent_tail_and_older(&conv.turns, recent_budget);
    let chunks = chunk_turns_by_budget(&older, chunk_budget);

    let comp_effort = parse_reasoning_effort(env.cfg.effective_compactor_reasoning());
    let ctx = build_call_ctx(
        &env.endpoint,
        &env.cfg.compactor_model,
        comp_effort.is_some(),
    );

    let sys_prompt = if kind == LiveSystemKind::AnchoredIterative {
        "Maintain a structured memory state card across conversation chunks using these exact sections:\n\
         ## User Profile & Preferences\n## Timeline & Dates\n## Key Facts & Updates\n## Open Issues & Decisions\n\
         Merge new facts into the existing state without losing dates, numbers, names, or reported issues."
    } else {
        "Update the running conversation summary concisely with facts, dates, entities, and outcomes from the new chunk."
    };

    let mut running_state = String::new();
    let mut fallbacks = 0u64;
    for chunk in chunks {
        let user_prompt = if running_state.is_empty() {
            format!("New conversation chunk:\n{chunk}")
        } else {
            format!("Previous state:\n{running_state}\n\nNew conversation chunk:\n{chunk}")
        };
        let req = apply_lmstudio_native_params(
            maybe_apply_reasoning(
                ChatRequest::new(&env.cfg.compactor_model, vec![Message::user(user_prompt)])
                    .with_system(sys_prompt)
                    .with_temperature(0.0)
                    .with_max_output_tokens(summary_max_tokens),
                comp_effort,
            ),
            &env.cfg.provider,
            &env.cfg.compactor_model,
            comp_effort,
            &env.lmstudio_reasoning_caps,
        );
        match env.client.chat(&ctx, req).await {
            Ok(resp) => {
                let text = strip_think_tags(&resp.text());
                if text.trim().is_empty() {
                    fallbacks += 1;
                    let snippet: String = chunk.chars().take(600).collect();
                    if !running_state.is_empty() {
                        running_state.push('\n');
                    }
                    running_state.push_str(&snippet);
                } else {
                    running_state = text;
                }
            }
            Err(_) => {
                fallbacks += 1;
                let snippet: String = chunk.chars().take(600).collect();
                if !running_state.is_empty() {
                    running_state.push('\n');
                }
                running_state.push_str(&snippet);
            }
        }
    }

    let tail_text = recent_tail
        .iter()
        .map(|t| t.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let combined = match (running_state.trim().is_empty(), tail_text.trim().is_empty()) {
        (true, true) => String::new(),
        (true, false) => tail_text,
        (false, true) => running_state,
        (false, false) => format!("{running_state}\n\n[Recent Verbatim Tail]\n{tail_text}"),
    };
    let title = if kind == LiveSystemKind::AnchoredIterative {
        "Anchored memory state:"
    } else {
        "Rolling conversation summary:"
    };

    let mut items = Vec::new();
    for q in conv.qa.iter().take(env.cfg.max_questions_per_conv) {
        items.push(
            answer_and_judge(
                env,
                "Answer concisely using only facts from the memory summary and recent conversation.",
                title,
                &combined,
                None,
                &conv.id,
                q,
                0,
            )
            .await?,
        );
    }
    Ok(ConvEvalOutput {
        sys_idx: 0,
        conv_idx,
        items,
        tier0_fallbacks: fallbacks,
        ecc_rejects: 0,
    })
}

pub fn is_aggregation_question(question: &str) -> bool {
    let lower = question.to_ascii_lowercase();
    lower.contains("how many")
        || lower.contains("list all")
        || lower.contains("all the")
        || lower.contains("total number")
        || lower.contains("count ")
        || lower.contains("how much total")
        || (lower.contains("which ") && lower.contains("have i"))
        || lower.contains("what activities")
        || lower.contains("what hobbies")
        || lower.contains("what projects")
        || lower.contains("what books")
        || lower.contains("what places")
        || lower.contains("what items")
        || lower.contains("what events")
        || lower.contains("what sports")
        || lower.contains("what things")
        || lower.contains("which items")
        || lower.contains("which projects")
        || lower.contains("which activities")
}

fn dedup_recall_against_prefix(recall_hits: &str, compacted_prefix: &str) -> String {
    let mut kept = Vec::new();
    let mut dropped_any = false;
    let mut skipping_continuation = false;
    for (idx, line) in recall_hits.lines().enumerate() {
        if idx == 0 && line.starts_with("Exact matches:") {
            kept.push(line.to_owned());
            continue;
        }
        if let Some((_, body)) = line
            .strip_prefix("[turn ")
            .and_then(|rest| rest.split_once("] "))
        {
            skipping_continuation = false;
            let without_session = if body.starts_with('[') {
                body.split_once(']')
                    .map(|(_, after)| after.trim())
                    .unwrap_or(body.trim())
            } else {
                body.trim()
            };
            let longest_seg = without_session
                .split("...")
                .map(str::trim)
                .filter(|seg| seg.chars().count() >= 24)
                .max_by_key(|seg| seg.chars().count());
            let probe: String = longest_seg
                .map(|seg| seg.chars().take(80).collect())
                .unwrap_or_default();
            if probe.chars().count() >= 24 && compacted_prefix.contains(&probe) {
                dropped_any = true;
                skipping_continuation = true;
                continue;
            }
        } else if skipping_continuation {
            continue;
        }
        kept.push(line.to_owned());
    }
    if dropped_any && kept.len() <= 1 {
        kept.push(
            "(Matching recent excerpts are already verbatim in L0 working memory above.)"
                .to_owned(),
        );
    }
    kept.join("\n")
}

async fn eval_conv_naive_rag(
    env: &EvalEnv,
    conv_idx: usize,
    conv: &ExternalConversation,
) -> Result<ConvEvalOutput, String> {
    let store = SqliteStore::open_in_memory().map_err(|e| e.to_string())?;
    let tenant = TenantKey::from_bytes([(conv_idx.wrapping_add(1)) as u8; 32]);
    let seg = DefaultLogicalSegmenter;
    let est = DefaultHeuristicEstimator;

    for (t_idx, turn) in conv.turns.iter().enumerate() {
        let ts = (t_idx as u64 + 1) * 1_000;
        let bid = store
            .put_blob(&tenant, &BlobKind::TurnText, turn.text.as_bytes(), ts)
            .await
            .map_err(|e| e.to_string())?;
        let atoms = Segmenter::segment(
            &seg,
            bid,
            &BlobKind::TurnText,
            turn.text.as_bytes(),
            320,
            &est,
        );
        store
            .index_atoms(&tenant, BranchId::MAIN, t_idx as u64 + 1, bid, &atoms)
            .await
            .map_err(|e| e.to_string())?;
    }

    let mut items = Vec::new();
    for q in conv.qa.iter().take(env.cfg.max_questions_per_conv) {
        let effective_samples = if is_aggregation_question(&q.question) {
            env.cfg.recall_max_samples.max(24)
        } else {
            env.cfg.recall_max_samples
        };
        let mut res = store
            .ctx_query(
                &tenant,
                &CtxQueryRequest {
                    branch_id: BranchId::MAIN,
                    mode: QueryMode::Bm25 {
                        text: q.question.clone(),
                    },
                    max_samples: effective_samples.clamp(1, 32),
                    page_token_limit: 320,
                },
            )
            .await
            .map_err(|e| e.to_string())?;
        res.samples.sort_by_key(|s| (s.turn_seq, s.atom_id.0));
        let excerpts = if res.samples.is_empty() {
            "No matching excerpts retrieved.".to_owned()
        } else {
            res.samples
                .iter()
                .map(|s| format!("[turn {}] {}", s.turn_seq, s.excerpt))
                .collect::<Vec<_>>()
                .join("\n")
        };
        items.push(
            answer_and_judge(
                env,
                "Answer concisely using only the retrieved conversation excerpts.",
                "Retrieved BM25 excerpts:",
                &excerpts,
                None,
                &conv.id,
                q,
                res.total_matches,
            )
            .await?,
        );
    }

    Ok(ConvEvalOutput {
        sys_idx: 0,
        conv_idx,
        items,
        tier0_fallbacks: 0,
        ecc_rejects: 0,
    })
}

async fn eval_conv_compressllm(
    env: &EvalEnv,
    conv_idx: usize,
    conv: &ExternalConversation,
) -> Result<ConvEvalOutput, String> {
    let cfg = &env.cfg;
    let compactor_effort = parse_reasoning_effort(cfg.effective_compactor_reasoning());

    let store = Arc::new(SqliteStore::open_in_memory().map_err(|e| e.to_string())?);
    let tenant = TenantKey::from_bytes([conv_idx.wrapping_add(1) as u8; 32]);
    let (persona_cfg, mut policy) =
        RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant.clone(), &conv.id);

    let page_limit = (cfg.working_budget_tokens / 16).clamp(420, 1_024) as u32;
    let mut config = persona_cfg;
    config.session_tag = conv.id.clone();
    config.budget = TokenBudget::new(cfg.working_budget_tokens)
        .with_safety_margin(128, 500)
        .with_page_token_limit(page_limit);
    config.l0_soft_watermark_bps = 7_000;
    config.l0_hard_cap_bps = 9_800;
    config.drain_fraction_bps = 8_500;
    config.max_l1_blocks = 4;
    config.max_l2_episodes = 8;
    policy.sync_compaction = true;
    policy.surface_mode = SurfaceMode::Mode1bSplitReadSearch;
    policy.scrub_mode = ScrubMode::Redact;
    policy.auto_embed_on_ingest = false;

    let mut raw_caller = ConnectLlmCaller::from_client(
        env.client.clone(),
        &env.endpoint,
        &cfg.compactor_model,
        SensitivityTier::Internal,
    );
    if let Some(eff) = compactor_effort {
        raw_caller = raw_caller.with_reasoning_effort(eff);
        if cfg.provider == "lmstudio" {
            let opt = lmstudio_reasoning_option_str(eff);
            if env
                .lmstudio_reasoning_caps
                .get(&cfg.compactor_model)
                .is_some_and(|opts| opts.iter().any(|o| o == opt))
            {
                raw_caller = raw_caller.with_extra_param("reasoning", serde_json::json!(opt));
            }
        }
    }
    if cfg.provider == "lmstudio" {
        raw_caller = raw_caller.with_extra_param("store", serde_json::Value::Bool(false));
    }
    let compactor = Arc::new(PromptCompactorStage::new(
        "connectllm.compactor",
        Arc::new(raw_caller),
    ));

    #[allow(unused_mut)]
    let mut builder = ContextSessionBuilder::new(store, config, policy)
        .with_compactor(compactor)
        .with_verifier(Arc::new(DeterministicEccStage));

    if let Some(embed_model) = &env.resolved_embed_model {
        let e_client = env.embed_client.as_ref().unwrap_or(&env.client).clone();
        let e_ep = env.embed_endpoint.as_deref().unwrap_or(&env.endpoint);
        builder = builder.with_embedder(Arc::new(ConnectLlmEmbedder::from_client(
            e_client,
            e_ep,
            embed_model,
            SensitivityTier::Internal,
        )));
    }

    #[cfg(feature = "bpe")]
    {
        if let Ok(bpe) = compressllm_core::TiktokenEstimator::o200k_base() {
            let est: Arc<dyn TokenEstimator> = Arc::new(bpe);
            builder = builder.with_estimator(est);
        }
    }
    #[cfg(not(feature = "bpe"))]
    let _ = std::marker::PhantomData::<dyn TokenEstimator>;

    let session = builder.build().unwrap();

    for (t_idx, turn) in conv.turns.iter().enumerate() {
        let role = if turn.speaker.eq_ignore_ascii_case("assistant") {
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
                turn.text.as_bytes().to_vec(),
                SmallVec::new(),
                (t_idx as u64 + 1) * 1_000,
            )
            .await
            .map_err(|e| e.to_string())?;
    }
    session.flush_background_tasks().await;
    if env.resolved_embed_model.is_some() {
        let _ = session.index_pending_embeddings(BranchId::MAIN, 64).await;
    }

    let sess_metrics = session.metrics_snapshot().await;
    let rendered = session
        .assemble_for_provider(BranchId::MAIN, None)
        .await
        .map_err(|e| e.to_string())?;

    let mut stable_blocks = Vec::new();
    for blk in rendered
        .assembled
        .history_l3
        .iter()
        .chain(rendered.assembled.history_l2.iter())
        .chain(rendered.assembled.history_l1.iter())
        .chain(rendered.assembled.history_l0.iter())
    {
        stable_blocks.push(blk.text.clone());
    }
    let mut compacted_prefix = stable_blocks.join("\n\n");
    if let Some(ledger_block) = session.format_active_facts_block(BranchId::MAIN, 16).await {
        if compacted_prefix.trim().is_empty() {
            compacted_prefix = ledger_block;
        } else {
            compacted_prefix = format!("{ledger_block}\n\n{compacted_prefix}");
        }
    }

    let mut items = Vec::new();
    for q in conv.qa.iter().take(cfg.max_questions_per_conv) {
        let is_agg = is_aggregation_question(&q.question);
        let effective_samples = if is_agg {
            cfg.recall_max_samples.max(24)
        } else {
            cfg.recall_max_samples
        };
        let recall_hits = session
            .execute_ctx_search_with_context(
                BranchId::MAIN,
                CtxSearchArgs {
                    query: q.question.clone(),
                    scope: None,
                    count_only: Some(false),
                },
                effective_samples,
                1,
            )
            .await
            .map_err(|e| e.to_string())?;
        let recall_matches = parse_recall_match_count(&recall_hits);
        let deduped_hits = dedup_recall_against_prefix(&recall_hits, &compacted_prefix);
        let dossier_limit = if is_agg { 20 } else { 12 };
        let entity_dossier = session
            .format_entity_dossier_for_query(BranchId::MAIN, &q.question, dossier_limit)
            .await;
        let q_prefix = match entity_dossier {
            Some(dossier) => {
                format!("{dossier}\n\nTargeted exact recall excerpts:\n{deduped_hits}")
            }
            None => format!("Targeted exact recall excerpts:\n{deduped_hits}"),
        };
        let ans_sys_prompt = if is_agg {
            "Answer concisely and directly from the compacted memory, entity dossier, and recalled excerpts. For counting or list questions, enumerate every distinct matching item across all sessions before stating the final list or count."
        } else {
            "Answer concisely and directly with the specific requested fact(s) first from the compacted memory, entity dossier, and recalled excerpts."
        };
        items.push(
            answer_and_judge(
                env,
                ans_sys_prompt,
                "Compacted conversation memory:",
                &compacted_prefix,
                Some(&q_prefix),
                &conv.id,
                q,
                recall_matches,
            )
            .await?,
        );
    }

    Ok(ConvEvalOutput {
        sys_idx: 0,
        conv_idx,
        items,
        tier0_fallbacks: sess_metrics
            .tier0_fallback_count
            .saturating_sub(sess_metrics.emergency_upgrade_count),
        ecc_rejects: sess_metrics.ecc_reject_count,
    })
}

pub fn render_live_eval_markdown(report: &LiveEvalReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "# CompressLLM vNext — Live Evaluation Report ({})\n\n",
        report.dataset_name
    ));
    out.push_str(&format!(
        "- Provider: `{}` | Compactor: `{}` | Answer: `{}` | Judge: `{}`\n- Spend Cap: `${:.2}` | Tracked Spend: `${:.4}`\n",
        report.provider,
        report.compactor_model,
        report.answer_model,
        report.judge_model,
        report.budget_cap_usd,
        report.actual_spent_usd
    ));

    let raw_sys = report
        .results
        .iter()
        .find(|r| r.system_name == LiveSystemKind::RawFullContext.display_name());
    let cmp_sys = report
        .results
        .iter()
        .find(|r| r.system_name == LiveSystemKind::CompressLlmVNext.display_name());
    if let (Some(raw), Some(cmp)) = (raw_sys, cmp_sys)
        && cmp.total_input_tokens > 0
        && raw.total_input_tokens > 0
    {
        let ratio = raw.total_input_tokens as f64 / cmp.total_input_tokens as f64;
        let saved_pct = ((raw.total_input_tokens as f64 - cmp.total_input_tokens as f64)
            / raw.total_input_tokens as f64)
            * 100.0;
        out.push_str(&format!(
                "- Input Compression (CompressLLM vNext vs RawFullContext): **{ratio:.2}x** (`{saved_pct:.1}%` fewer input tokens)\n"
            ));
    }

    let total_trunc_ans: usize = report
        .results
        .iter()
        .map(|r| r.reasoning_truncated_answers)
        .sum();
    let total_trunc_judge: usize = report
        .results
        .iter()
        .map(|r| r.reasoning_truncated_judges)
        .sum();
    if total_trunc_ans > 0 || total_trunc_judge > 0 {
        out.push_str(&format!(
            "\n> **Warning:** Detected `{total_trunc_ans}` reasoning-truncated answer(s) and `{total_trunc_judge}` reasoning-truncated judge response(s). Consider raising `--answer-max-tokens` / `--judge-max-tokens` or passing `--reasoning-effort none|low`.\n"
        ));
    }

    let raw_in_tok = raw_sys.map(|r| r.total_input_tokens).unwrap_or(0);
    out.push_str("\n## 1. Accuracy, Tokens & Cost\n\n");
    out.push_str(
        "| System | Qs | Token F1 | Judge Acc | Input Tok | Ratio | Cached Tok | Output (Reason) | KV Hit (%) | Cost ($) | p50 / p95 Lat (ms) | p50 TTFT (ms) | Wall (s) |\n",
    );
    out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for r in &report.results {
        let ratio = if raw_in_tok > 0 && r.total_input_tokens > 0 {
            raw_in_tok as f64 / r.total_input_tokens as f64
        } else {
            1.0
        };
        out.push_str(&format!(
            "| {} | {} | {:.3} | {:.1}% | {} | {:.2}x | {} | {} ({}) | {:.1} | {:.5} | {:.0} / {:.0} | {:.0} | {:.1} |\n",
            r.system_name,
            r.questions_evaluated,
            r.avg_token_f1,
            r.avg_judge_accuracy * 100.0,
            r.total_input_tokens,
            ratio,
            r.total_cached_input_tokens,
            r.total_output_tokens,
            r.total_reasoning_tokens,
            r.kv_cache_hit_ratio_pct,
            r.total_cost_usd,
            r.p50_latency_ms,
            r.p95_latency_ms,
            r.p50_ttft_ms,
            r.wall_time_ms as f64 / 1000.0
        ));
    }

    out.push_str("\n## 2. Health, Recall & Compaction Diagnostics\n\n");
    out.push_str(
        "| System | Empty Ans | Trunc Ans | Trunc Judge | Unparseable Judge | Recall Hit (%) | Avg Recall Hits | Tier-0 Fallbacks | ECC Rejects | VCR Replays |\n",
    );
    out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for r in &report.results {
        let qf = r.questions_evaluated.max(1) as f64;
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {:.1} | {:.2} | {} | {} | {} |\n",
            r.system_name,
            r.empty_answer_count,
            r.reasoning_truncated_answers,
            r.reasoning_truncated_judges,
            r.unparseable_judges,
            (r.recall_hit_count as f64 / qf) * 100.0,
            r.total_recall_matches as f64 / qf,
            r.compaction_tier0_fallbacks,
            r.compaction_ecc_rejects,
            r.vcr_replays
        ));
    }

    let mut all_cats = BTreeSet::new();
    for r in &report.results {
        for c in r.by_category.keys() {
            all_cats.insert(c.clone());
        }
    }
    if !all_cats.is_empty() && !report.results.is_empty() {
        out.push_str("\n## 3. Per-Category Breakdown (`Judge Acc (F1)`)\n\n");
        out.push_str("| Category | Qs |");
        for r in &report.results {
            out.push_str(&format!(" {} |", r.system_name));
        }
        out.push_str("\n|---|---:|");
        for _ in &report.results {
            out.push_str("---:|");
        }
        out.push('\n');
        for c in all_cats {
            let q_cnt = report
                .results
                .iter()
                .find_map(|r| r.by_category.get(&c).map(|m| m.questions))
                .unwrap_or(0);
            out.push_str(&format!("| {c} | {q_cnt} |"));
            for r in &report.results {
                if let Some(m) = r.by_category.get(&c) {
                    out.push_str(&format!(
                        " {:.1}% ({:.3}) |",
                        m.avg_judge_accuracy * 100.0,
                        m.avg_token_f1
                    ));
                } else {
                    out.push_str(" - |");
                }
            }
            out.push('\n');
        }
    }

    let has_abstention = report.results.iter().any(|r| r.abstention_questions > 0);
    if has_abstention {
        out.push_str("\n## 3b. Abstention (`_abs`) Accuracy\n\n");
        out.push_str("| System | `_abs` Qs | Abstention Acc |\n|---|---:|---:|\n");
        for r in &report.results {
            out.push_str(&format!(
                "| {} | {} | {:.1}% |\n",
                r.system_name,
                r.abstention_questions,
                r.abstention_accuracy * 100.0
            ));
        }
    }

    let has_misses = report.results.iter().any(|r| !r.sample_misses.is_empty());
    if has_misses {
        out.push_str("\n## 4. Diagnostic Sample Misses\n\n");
        for r in &report.results {
            for m in &r.sample_misses {
                let pred_preview: String = m.predicted_answer.chars().take(120).collect();
                out.push_str(&format!(
                    "- **{}** `[{} | {}]` Q: *{}* | Gold: `{}` | Pred: `{}` | recall={} | empty={} | trunc_ans={} | trunc_judge={}\n",
                    r.system_name,
                    m.conv_id,
                    m.category,
                    m.question,
                    m.gold_answer,
                    pred_preview,
                    m.recall_matches,
                    m.empty_answer,
                    m.reasoning_truncated_answer,
                    m.reasoning_truncated_judge
                ));
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::external_datasets::load_locomo_json;
    use connectllm::core::{
        BoxFuture, BoxStream, ChatResponse, FinishReason, LocalModelInstance, ModelCapabilities,
        ReasoningBlock, StreamEvent,
    };
    use connectllm::engine::interceptor::Interceptor;
    use connectllm::engine::protocols::InProcessBackend;

    struct SyntheticLiveMockBackend;

    impl InProcessBackend for SyntheticLiveMockBackend {
        fn model_capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
            None
        }

        fn infer<'a>(
            &'a self,
            _ctx: &'a CallContext,
            req: ChatRequest,
        ) -> BoxFuture<'a, Result<ChatResponse, connectllm::core::LlmError>> {
            Box::pin(async move {
                let prompt: String = req
                    .messages
                    .iter()
                    .flat_map(|m| m.content.iter())
                    .filter_map(|c| match c {
                        ContentBlock::Text { text, .. } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");

                let msg = if prompt.contains("Reply strictly with CORRECT or INCORRECT") {
                    if prompt.contains("Predicted answer: DuckDB") {
                        Message::assistant("<think>Exact match</think>\nCORRECT")
                    } else {
                        Message::assistant("INCORRECT")
                    }
                } else if prompt.contains("Summarize the tagged atoms") {
                    Message::assistant(
                        "Alice set initial budget $5000 [1]; Bob confirmed DuckDB migration [2].",
                    )
                } else if req.model == "reasoning-starved" {
                    Message::new(
                        Role::Assistant,
                        vec![ContentBlock::Reasoning(ReasoningBlock::text(
                            "Thinking without finishing visible output...",
                        ))],
                    )
                } else if prompt.contains("DuckDB") {
                    Message::assistant("DuckDB")
                } else {
                    Message::assistant("Unknown")
                };

                let mut resp = ChatResponse::new(msg, FinishReason::Stop);
                resp.usage.input_tokens = 120;
                resp.usage.output_tokens = 10;
                resp.usage.cached_input_tokens = Some(90);
                resp.usage.cache_write_tokens = Some(0);
                resp.usage.cost_microdollars = Some(150);
                resp.meta.resolved_endpoint = "mock".to_owned();
                resp.meta.resolved_protocol = "in_process".to_owned();
                resp.meta.resolved_model = req.model;
                resp.meta.ttft_ms = Some(15);
                resp.meta.total_latency_ms = 40;
                Ok(resp)
            })
        }

        fn infer_stream<'a>(
            &'a self,
            _ctx: &'a CallContext,
            _req: ChatRequest,
        ) -> BoxFuture<
            'a,
            Result<
                BoxStream<'static, Result<StreamEvent, connectllm::core::LlmError>>,
                connectllm::core::LlmError,
            >,
        > {
            Box::pin(async {
                Err(connectllm::core::LlmError::InvalidRequest {
                    message: "unused".into(),
                    provenance: Default::default(),
                })
            })
        }

        fn instances<'a>(
            &'a self,
            _ctx: &'a CallContext,
        ) -> BoxFuture<'a, Result<Vec<LocalModelInstance>, connectllm::core::LlmError>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn load<'a>(
            &'a self,
            _ctx: &'a CallContext,
            _model: &'a str,
            _context_window: Option<u64>,
        ) -> BoxFuture<'a, Result<(), connectllm::core::LlmError>> {
            Box::pin(async { Ok(()) })
        }

        fn unload<'a>(
            &'a self,
            _ctx: &'a CallContext,
            _model: &'a str,
        ) -> BoxFuture<'a, Result<(), connectllm::core::LlmError>> {
            Box::pin(async { Ok(()) })
        }
    }

    #[test]
    fn strip_think_tags_and_parse_judge_verdict_work() {
        assert_eq!(
            strip_think_tags("<think>step 1\nstep 2</think>\nCORRECT"),
            "CORRECT"
        );
        assert_eq!(
            parse_judge_verdict("<think>checking...</think>\nINCORRECT"),
            Some(false)
        );
        assert_eq!(
            parse_judge_verdict("<think>INCORRECT candidate? No, matches!</think>\nCORRECT"),
            Some(true)
        );
        assert_eq!(parse_judge_verdict(""), None);
    }

    #[test]
    fn select_conversations_stratified_balances_all_categories() {
        let cats = [
            ("alpha", false),
            ("alpha", false),
            ("beta", false),
            ("alpha", true),
            ("gamma", false),
        ];
        let convs: Vec<ExternalConversation> = cats
            .iter()
            .enumerate()
            .map(|(i, (cat, is_abs))| ExternalConversation {
                id: format!("c-{i}"),
                turns: Vec::new(),
                qa: vec![crate::external_datasets::ExternalQaItem {
                    question: "q".into(),
                    answer: "a".into(),
                    category: (*cat).to_owned(),
                    evidence: Vec::new(),
                    question_date: None,
                    is_abstention: *is_abs,
                }],
            })
            .collect();

        let picked = select_conversations(&convs, 4, true);
        assert_eq!(picked.len(), 4);
        assert!(picked.iter().any(|c| c.qa[0].is_abstention));
        let picked_cats: BTreeSet<&str> =
            picked.iter().map(|c| c.qa[0].category.as_str()).collect();
        assert_eq!(picked_cats.len(), 3);
    }

    #[test]
    fn parse_live_systems_handles_all_and_csv() {
        assert_eq!(parse_live_systems("all"), LiveSystemKind::ALL.to_vec());
        assert_eq!(
            parse_live_systems("raw,sliding,rag,compressllm"),
            vec![
                LiveSystemKind::RawFullContext,
                LiveSystemKind::SlidingWindow,
                LiveSystemKind::NaiveRag,
                LiveSystemKind::CompressLlmVNext,
            ]
        );
    }

    #[test]
    fn is_aggregation_question_detects_counting_and_enumeration() {
        assert!(is_aggregation_question(
            "How many model kits have I worked on or bought?"
        ));
        assert!(is_aggregation_question(
            "List all the restaurants I visited last month."
        ));
        assert!(is_aggregation_question(
            "Which certifications have I completed so far?"
        ));
        assert!(is_aggregation_question(
            "What activities does Melanie partake in?"
        ));
        assert!(!is_aggregation_question(
            "Where did I redeem my $5 coffee coupon?"
        ));
    }

    #[test]
    fn dedup_recall_against_prefix_removes_verbatim_l0_duplicates() {
        let l0_body = "[Session 3 | 2023/05/28] The user redeemed a $5 coffee creamer coupon at Target last Sunday and bought a bag of dark roast beans.";
        let centered_snippet = "The user redeemed a $5 coffee creamer coupon at Target last Sunday";
        let recall = format!(
            "Exact matches: 3 (across 3 blobs)\n\
             [turn 1] [Session 1 | 2023/05/01] Bought espresso beans on sale.\n\
             [turn 3] {l0_body}\nContinuation line from turn 3 table row\n\
             [turn 4] [Session 3 | 2023/05/28] ...{centered_snippet}..."
        );
        let deduped = dedup_recall_against_prefix(&recall, l0_body);
        assert!(deduped.contains("Exact matches: 3"));
        assert!(deduped.contains("Bought espresso beans on sale."));
        assert!(!deduped.contains("[turn 3]"));
        assert!(!deduped.contains("Continuation line from turn 3 table row"));
        assert!(!deduped.contains("[turn 4]"));
    }

    #[tokio::test]
    async fn live_eval_pipeline_runs_end_to_end_via_in_process_client() {
        let fixture = r#"[
            {
                "sample_id": "conv-live-mock",
                "conversation": {
                    "session_1": [
                        { "speaker": "Alice", "text": "Initial setup started on sqlite.", "dia_id": "D1:1" },
                        { "speaker": "Bob", "text": "Migrated analytics engine to DuckDB cleanly.", "dia_id": "D1:2" }
                    ]
                },
                "qa": [
                    { "question": "What engine did Bob migrate to?", "answer": "DuckDB", "category": "1", "evidence": ["D1:2"] }
                ]
            },
            {
                "sample_id": "conv-live-abs",
                "conversation": {
                    "session_1": [
                        { "speaker": "Alice", "text": "Our cat Luna loves salmon.", "dia_id": "D2:1" }
                    ]
                },
                "qa": [
                    { "question": "What is my hamster's name?", "answer": "Not mentioned", "category": "1", "evidence": [] }
                ]
            }
        ]"#;
        let mut convs = load_locomo_json(fixture).unwrap();
        convs[1].qa[0].is_abstention = true;
        let convs_slice = &convs[..1];
        let budget = Arc::new(BudgetGuardInterceptor::new(Some(1_000_000)));
        let client = Client::builder()
            .with_in_process("mock-ep", Arc::new(SyntheticLiveMockBackend))
            .with_interceptor(Arc::clone(&budget) as Arc<dyn Interceptor>)
            .build();

        let cfg = LiveEvalConfig {
            provider: "in-process".to_owned(),
            base_url: None,
            dataset_name: "locomo-mock".to_owned(),
            compactor_model: "mock-haiku".to_owned(),
            answer_model: "mock-sonnet".to_owned(),
            judge_model: Some("mock-judge".to_owned()),
            answer_max_tokens: 1024,
            judge_max_tokens: 256,
            reasoning_effort: Some("low".to_owned()),
            compactor_reasoning_effort: None,
            answer_reasoning_effort: None,
            judge_reasoning_effort: None,
            recall_max_samples: 12,
            systems: LiveSystemKind::ALL.to_vec(),
            concurrency: 4,
            stratified: true,
            budget_usd: 1.0,
            vcr_dir: std::env::temp_dir().join("ctx_bench_mock_vcr"),
            max_conversations: 1,
            max_questions_per_conv: 1,
            working_budget_tokens: 1_200,
            trace_out: None,
            show_progress: false,
            embed_model: None,
            embed_provider: None,
            embed_base_url: None,
        };

        let report = run_live_eval_with_client(&client, "mock-ep", convs_slice, &cfg, Some(budget))
            .await
            .unwrap();
        assert_eq!(report.results.len(), 6);
        for sys in &report.results {
            assert_eq!(sys.questions_evaluated, 1);
        }
        let cmp = report
            .results
            .iter()
            .find(|r| r.system_name == "CompressLLM vNext")
            .unwrap();
        assert_eq!(cmp.recall_hit_count, 1);
        assert!((cmp.avg_judge_accuracy - 1.0).abs() < 1e-9);
        let md = render_live_eval_markdown(&report);
        assert!(md.contains("CompressLLM vNext"));
        assert!(md.contains("SlidingWindow (FIFO)"));
        assert!(md.contains("AnchoredIterative"));
        assert!(md.contains("NaiveRag (BM25)"));
        assert!(md.contains("Health, Recall & Compaction Diagnostics"));
        assert!(md.contains("Per-Category Breakdown"));

        // Verify `_abs` summary and markdown rendering.
        let abs_cfg = LiveEvalConfig {
            systems: vec![LiveSystemKind::RawFullContext],
            max_conversations: 2,
            ..cfg.clone()
        };
        let abs_report = run_live_eval_with_client(&client, "mock-ep", &convs, &abs_cfg, None)
            .await
            .unwrap();
        assert_eq!(abs_report.results[0].abstention_questions, 1);
        assert!(render_live_eval_markdown(&abs_report).contains("Abstention (`_abs`) Accuracy"));

        // Verify reasoning-only truncation telemetry triggers warning accurately.
        let trunc_cfg = LiveEvalConfig {
            answer_model: "reasoning-starved".to_owned(),
            systems: vec![LiveSystemKind::RawFullContext],
            ..cfg
        };
        let trunc_report =
            run_live_eval_with_client(&client, "mock-ep", convs_slice, &trunc_cfg, None)
                .await
                .unwrap();
        assert_eq!(trunc_report.results[0].empty_answer_count, 1);
        assert_eq!(trunc_report.results[0].reasoning_truncated_answers, 1);
        assert!(render_live_eval_markdown(&trunc_report).contains("reasoning-truncated answer(s)"));
    }

    #[test]
    fn live_eval_config_defaults_cross_provider_embed_fields() {
        let raw_json = r#"{
            "dataset_name": "lme",
            "compactor_model": "claude-haiku-4-5-20251001",
            "answer_model": "claude-sonnet-4-6",
            "budget_usd": 10.0,
            "vcr_dir": ".bench-vcr",
            "max_conversations": 5,
            "max_questions_per_conv": 1,
            "working_budget_tokens": 2400
        }"#;
        let parsed: LiveEvalConfig = serde_json::from_str(raw_json).unwrap();
        assert_eq!(parsed.embed_provider, None);
        assert_eq!(parsed.embed_base_url, None);
        assert_eq!(parsed.embed_model, None);
    }
}
