use std::path::PathBuf;
use std::sync::Arc;

use compressllm_compactors::{
    ChainedCompactorStage, ConnectLlmCaller, ConnectLlmRerankPrefetchRouter, PromptCompactorStage,
    classifier::LlmConstraintClassifier, ecc_stages::SmallLlmEccStage,
};
use compressllm_core::{
    AssembledPrompt, AuthorityTier, BlobKind, BranchId, KernelError, LsmLevel,
    ProviderCacheProfile, SensitivityTier, TokenBudget, TurnRole,
    assembler::DefaultProviderRenderer, assembler::ProviderRenderer,
};
use compressllm_store::{BlobStore, FtsIndex, RefStore};
use connectllm::core::{
    CacheControl, CacheTtl, RoutingPolicy, TokenCountRequest, TokenCountResponse,
};
use connectllm::engine::hf_cache::HfCache;
use connectllm::prelude::{
    CallContext, ChatRequest, ChatResponse, Client, ContentBlock, LlmError, Message, Role,
    ToolDefinition,
};
use serde_json::Value;
use smallvec::SmallVec;

use crate::error::RuntimeError;
use crate::session::{ContextSession, ContextSessionBuilder, RenderedTurn};
use crate::surface::tool_definitions;

/// Renders CompressLLM [`AssembledPrompt`] + tool schemas directly into a [`ChatRequest`]
/// with KV-cache breakpoints, `cache_affinity_key`, and strict `I3`/`I4` channel isolation.
///
/// # End-to-End Turn Example (Explicit Cloud API Key or Local Runtime)
///
/// ```rust,no_run
/// use std::sync::Arc;
/// use connectllm::prelude::{CallContext, Client, Provider};
/// use compressllm_compactors::ConnectLlmCaller;
/// use compressllm_core::{BranchId, SensitivityTier, TenantKey};
/// use compressllm_runtime::{ConnectLlmRenderer, ContextSessionBuilder, PersonaPreset};
/// use compressllm_store::InMemoryStore;
///
/// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
/// let api_key = std::env::var("ANTHROPIC_API_KEY")?;
/// let client = Client::builder()
///     .with_provider("anthropic", Provider::ANTHROPIC, api_key)?
///     .build();
///
/// let compactor = Arc::new(ConnectLlmCaller::from_client(
///     client.clone(),
///     "anthropic",
///     "claude-haiku-4-5-20251001",
///     SensitivityTier::Internal,
/// ));
///
/// let session = ContextSessionBuilder::from_persona(
///     Arc::new(InMemoryStore::new()),
///     PersonaPreset::CodingAgentHarness,
///     TenantKey::from_bytes([0x11; 32]),
///     "docs-example",
/// )
/// .with_connectllm_stack(compactor)
/// .build()?;
///
/// let renderer = ConnectLlmRenderer::new("claude-sonnet-4-6");
/// let ctx = CallContext::pinned("anthropic", "claude-sonnet-4-6");
/// // Optional: auto-size budget via `builder.with_connectllm_auto_budget(...)`
/// // and calibrate turn 1 via `session.preflight_calibrate_if_supported(...)`.
/// let outcome = session
///     .complete_turn_with_connectllm(
///         BranchId::MAIN,
///         &client,
///         &ctx,
///         &renderer,
///         Some("Summarize active constraints."),
///         1_000_000,
///     )
///     .await?;
/// println!("{}", outcome.assistant_text);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct ConnectLlmRenderer {
    pub model: String,
    pub max_output_tokens: u32,
    pub cache_ttl: CacheTtl,
    pub prompt_cache_retention: Option<String>,
    pub temperature: Option<f32>,
}

impl Default for ConnectLlmRenderer {
    fn default() -> Self {
        Self {
            model: "claude-sonnet-4-6".to_owned(),
            max_output_tokens: 4096,
            cache_ttl: CacheTtl::Ephemeral5m,
            prompt_cache_retention: None,
            temperature: None,
        }
    }
}

impl ConnectLlmRenderer {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            ..Self::default()
        }
    }

    pub fn with_max_output_tokens(mut self, max_output_tokens: u32) -> Self {
        self.max_output_tokens = max_output_tokens;
        self
    }

    pub fn with_cache_ttl(mut self, cache_ttl: CacheTtl) -> Self {
        self.cache_ttl = cache_ttl;
        self
    }

    pub fn with_prompt_cache_retention(mut self, retention: impl Into<String>) -> Self {
        self.prompt_cache_retention = Some(retention.into());
        self
    }

    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Converts an [`AssembledPrompt`] and JSON tool definitions into a `connectllm::ChatRequest`
    /// while preserving `I3` system channel isolation and `I4` post-turn ephemeral tail boundaries.
    pub fn render_chat_request(
        &self,
        assembled: &AssembledPrompt,
        tools: &[Value],
    ) -> Result<ChatRequest, KernelError> {
        for blk in &assembled.system_l_pin {
            if !blk.trust_mask.is_high_integrity() || blk.level != LsmLevel::LPin {
                return Err(KernelError::ChannelIsolationViolation(
                    "ConnectLlmRenderer system channel attempted to include non-L-Pin block".into(),
                ));
            }
        }

        // Reuse core breakpoint budgeting (max 4 breakpoints total: 1 system + <=3 history).
        let payload = DefaultProviderRenderer {
            profile: ProviderCacheProfile::Anthropic,
        }
        .render(assembled)?;

        let make_cc = || {
            let mut cc = CacheControl::default();
            cc.ttl = self.cache_ttl;
            cc
        };

        let mut messages = Vec::new();

        if !assembled.system_l_pin.is_empty() {
            let sys_len = assembled.system_l_pin.len();
            let sys_blocks = assembled
                .system_l_pin
                .iter()
                .enumerate()
                .map(|(i, blk)| {
                    if i + 1 == sys_len {
                        ContentBlock::text_cached(&blk.text, make_cc())
                    } else {
                        ContentBlock::text(&blk.text)
                    }
                })
                .collect();
            messages.push(Message::new(Role::System, sys_blocks));
        }

        // Track history breakpoints over the stable prefix (`history_l3..history_l0` only).
        let mut msg_groups: Vec<(Role, Vec<ContentBlock>)> = Vec::new();
        for (idx, blk) in assembled
            .history_l3
            .iter()
            .chain(assembled.history_l2.iter())
            .chain(assembled.history_l1.iter())
            .chain(assembled.history_l0.iter())
            .enumerate()
        {
            let role = match blk.role {
                TurnRole::Assistant => Role::Assistant,
                TurnRole::User | TurnRole::Tool | TurnRole::System => Role::User,
            };
            let is_bp = payload.cache_breakpoints.contains(&idx);
            let block = if is_bp {
                ContentBlock::text_cached(&blk.text, make_cc())
            } else {
                ContentBlock::text(&blk.text)
            };
            if let Some((last_role, blocks)) = msg_groups.last_mut()
                && *last_role == role
            {
                blocks.push(block);
                continue;
            }
            msg_groups.push((role, vec![block]));
        }

        // Ephemeral post-turn tail lives strictly AFTER L0 and is NEVER cache-tagged (I4).
        if !assembled.ephemeral_post_turn_tail.is_empty() {
            let tail_blocks: Vec<ContentBlock> = assembled
                .ephemeral_post_turn_tail
                .iter()
                .map(|t| ContentBlock::text(&t.text))
                .collect();
            if let Some((last_role, blocks)) = msg_groups.last_mut() {
                if *last_role == Role::User {
                    blocks.extend(tail_blocks);
                } else {
                    msg_groups.push((Role::User, tail_blocks));
                }
            } else {
                msg_groups.push((Role::User, tail_blocks));
            }
        }

        for (role, blocks) in msg_groups {
            messages.push(Message::new(role, blocks));
        }

        let tool_defs: Vec<ToolDefinition> = tools
            .iter()
            .filter_map(|t| {
                let name = t.get("name")?.as_str()?.to_owned();
                let description = t
                    .get("description")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                let parameters = t
                    .get("input_schema")
                    .or_else(|| t.get("parameters"))
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({ "type": "object", "properties": {} }));
                let mut def = ToolDefinition::new(name, parameters);
                def.description = description;
                def.strict = t.get("strict").and_then(Value::as_bool).unwrap_or(false);
                Some(def)
            })
            .collect();

        let mut req = ChatRequest::new(&self.model, messages)
            .with_max_output_tokens(self.max_output_tokens)
            .with_cache_affinity(assembled.cache_key_material.clone());

        if !tool_defs.is_empty() {
            req = req.with_tools(tool_defs);
        }
        if let Some(retention) = &self.prompt_cache_retention {
            req = req.with_prompt_cache_retention(retention);
        }
        if let Some(temp) = self.temperature {
            req = req.with_temperature(temp);
        }

        Ok(req)
    }
}

/// Complete output of a ConnectLLM-backed session turn.
#[derive(Clone, Debug)]
pub struct ConnectLlmTurnOutcome {
    pub rendered: RenderedTurn,
    pub request: ChatRequest,
    pub response: ChatResponse,
    pub assistant_text: String,
}

/// Source that determined a model's context window size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ContextWindowSource {
    /// Active context window reported by a live local server (`/api/ps`, `/api/v1/models`, `/props`, `/v1/models`).
    LiveRuntime,
    /// Context window from `connectllm::Catalog` or endpoint capabilities.
    Catalog,
    /// `max_position_embeddings` / `context_window` read from a local HuggingFace Hub snapshot `config.json`.
    HfCache,
}

/// Resolved model metadata combining live runtime discovery, `Catalog`, and local HF Hub cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedModelInfo {
    pub model: String,
    pub context_window: u64,
    pub max_output_tokens: Option<u64>,
    pub source: ContextWindowSource,
    pub tokenizer_path: Option<PathBuf>,
}

/// Structured context-window overflow metadata extracted from a provider rejection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextOverflowInfo {
    pub limit: Option<u64>,
    pub requested: Option<u64>,
}

/// Classifies whether a `connectllm::LlmError` indicates a prompt-length / context-window
/// overflow. Prefers `LlmError::ContextOverflow` and falls back to conservative message
/// matching on `LlmError::InvalidRequest` only (never matching transport errors such as
/// `"context deadline exceeded"`).
pub fn classify_context_overflow(err: &LlmError) -> Option<ContextOverflowInfo> {
    match err {
        LlmError::ContextOverflow {
            limit, requested, ..
        } => Some(ContextOverflowInfo {
            limit: *limit,
            requested: *requested,
        }),
        LlmError::InvalidRequest { message, .. } if message_indicates_context_overflow(message) => {
            Some(ContextOverflowInfo {
                limit: None,
                requested: None,
            })
        }
        _ => None,
    }
}

fn message_indicates_context_overflow(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    let about_context = lower.contains("context")
        && (lower.contains("length")
            || lower.contains("window")
            || lower.contains("too long")
            || lower.contains("maximum"));
    let about_tokens =
        lower.contains("token") && (lower.contains("exceed") || lower.contains("too many"));
    let prompt_too_long =
        lower.contains("prompt is too long") || lower.contains("input is too long");
    about_context || about_tokens || prompt_too_long
}

/// Computes a [`TokenBudget`] sized to `context_window`, reserving `reserve_output_tokens`
/// for model generation and clamping `safety_margin_tokens` to at most 25% of input budget.
pub fn budget_for_context_window(
    base: &TokenBudget,
    context_window: u64,
    reserve_output_tokens: u64,
) -> TokenBudget {
    let max_tokens = context_window
        .saturating_sub(reserve_output_tokens)
        .max(512);
    TokenBudget::new(max_tokens)
        .with_safety_margin(
            base.safety_margin_tokens.min(max_tokens / 4),
            base.safety_margin_bps,
        )
        .with_page_token_limit(base.page_token_limit)
}

fn instance_matches_model(instance_id: &str, model: &str) -> bool {
    fn strip_latest(s: &str) -> &str {
        s.strip_suffix(":latest").unwrap_or(s)
    }
    fn tail(s: &str) -> &str {
        s.rsplit('/').next().unwrap_or(s)
    }

    let inst = instance_id.trim();
    let target = model.trim();
    if inst.eq_ignore_ascii_case(target) {
        return true;
    }
    if strip_latest(inst).eq_ignore_ascii_case(strip_latest(target)) {
        return true;
    }
    strip_latest(tail(inst)).eq_ignore_ascii_case(strip_latest(tail(target)))
}

/// Resolves model context window and optional local `tokenizer.json` path using precedence:
/// 1. Live local runtime (`client.list_local_models`) `active_context_window`
/// 2. Endpoint capabilities / `client.catalog().resolve(model)`
/// 3. Local HuggingFace Hub cache (`hf_cache.resolve_context_window`)
pub async fn resolve_model_info(
    client: &Client,
    endpoint: &str,
    model: &str,
    hf_cache: Option<&HfCache>,
) -> Option<ResolvedModelInfo> {
    let tokenizer_path = hf_cache.and_then(|c| c.resolve_tokenizer(model, None));

    // 1. Live local runtime active_context_window (most accurate for VRAM-constrained loads).
    let ctx = CallContext::pinned(endpoint, model);
    if let Ok(instances) = client.list_local_models(&ctx, endpoint).await
        && let Some(inst) = instances
            .iter()
            .find(|i| instance_matches_model(&i.id, model))
        && let Some(win) = inst.active_context_window.filter(|&w| w > 0)
    {
        return Some(ResolvedModelInfo {
            model: model.to_owned(),
            context_window: win,
            max_output_tokens: None,
            source: ContextWindowSource::LiveRuntime,
            tokenizer_path,
        });
    }

    // 2. Endpoint capabilities or Catalog entry.
    if let Some(caps) = client.capabilities(endpoint, model)
        && caps.context_window > 0
    {
        return Some(ResolvedModelInfo {
            model: model.to_owned(),
            context_window: caps.context_window,
            max_output_tokens: (caps.max_output_tokens > 0).then_some(caps.max_output_tokens),
            source: ContextWindowSource::Catalog,
            tokenizer_path,
        });
    }
    if let Some(entry) = client.catalog().resolve(model)
        && entry.capabilities.context_window > 0
    {
        return Some(ResolvedModelInfo {
            model: entry.id.clone(),
            context_window: entry.capabilities.context_window,
            max_output_tokens: (entry.capabilities.max_output_tokens > 0)
                .then_some(entry.capabilities.max_output_tokens),
            source: ContextWindowSource::Catalog,
            tokenizer_path,
        });
    }

    // 3. Unloaded local HuggingFace Hub cache fallback.
    if let Some(win) = hf_cache
        .and_then(|c| c.resolve_context_window(model, None))
        .filter(|&w| w > 0)
    {
        return Some(ResolvedModelInfo {
            model: model.to_owned(),
            context_window: win,
            max_output_tokens: None,
            source: ContextWindowSource::HfCache,
            tokenizer_path,
        });
    }

    None
}

/// Convenience wrapper for [`resolve_model_info`] using `HfCache::from_env()`.
pub async fn resolve_model_info_from_env(
    client: &Client,
    endpoint: &str,
    model: &str,
) -> Option<ResolvedModelInfo> {
    let hf = HfCache::from_env();
    resolve_model_info(client, endpoint, model, hf.as_ref()).await
}

impl<S: BlobStore + RefStore + FtsIndex + 'static> ContextSessionBuilder<S> {
    /// Wires a `ConnectLlmCaller`-backed `PromptCompactorStage` wrapped in `ChainedCompactorStage`
    /// with deterministic `Tier0` fallback (`I3` + `I8`).
    pub fn with_connectllm_compactor(self, caller: Arc<ConnectLlmCaller>) -> Self {
        let primary = Arc::new(PromptCompactorStage::new("connectllm.compactor", caller));
        self.with_compactor(Arc::new(ChainedCompactorStage::with_tier0_fallback(
            primary,
        )))
    }

    pub fn with_connectllm_verifier(self, caller: Arc<ConnectLlmCaller>) -> Self {
        self.with_verifier(Arc::new(SmallLlmEccStage::new(caller)))
    }

    pub fn with_connectllm_classifier(self, caller: Arc<ConnectLlmCaller>) -> Self {
        self.with_classifier(Arc::new(LlmConstraintClassifier { caller }))
    }

    pub fn with_connectllm_rerank_prefetcher(
        self,
        router: Arc<ConnectLlmRerankPrefetchRouter>,
    ) -> Self {
        self.with_prefetch_router(router)
    }

    /// Wires `ConnectLlmCaller` for compaction (with Tier 0 fallback), ECC verification, and
    /// isolated constraint classification.
    pub fn with_connectllm_stack(self, caller: Arc<ConnectLlmCaller>) -> Self {
        self.with_connectllm_compactor(Arc::clone(&caller))
            .with_connectllm_verifier(Arc::clone(&caller))
            .with_connectllm_classifier(caller)
    }

    /// Auto-sizes the session [`TokenBudget`] from live runtime discovery, `Catalog`, or an
    /// explicit [`HfCache`] instance.
    pub async fn with_connectllm_auto_budget_using_hf_cache(
        self,
        client: &Client,
        endpoint: &str,
        model: &str,
        reserve_output_tokens: u64,
        hf_cache: Option<&HfCache>,
    ) -> (Self, Option<ResolvedModelInfo>) {
        let info = resolve_model_info(client, endpoint, model, hf_cache).await;
        if let Some(ref resolved) = info {
            let sized = budget_for_context_window(
                self.token_budget(),
                resolved.context_window,
                reserve_output_tokens,
            );
            (self.with_token_budget(sized), info)
        } else {
            (self, None)
        }
    }

    /// Auto-sizes the session [`TokenBudget`] using `HfCache::from_env()` as fallback.
    pub async fn with_connectllm_auto_budget(
        self,
        client: &Client,
        endpoint: &str,
        model: &str,
        reserve_output_tokens: u64,
    ) -> (Self, Option<ResolvedModelInfo>) {
        let hf = HfCache::from_env();
        self.with_connectllm_auto_budget_using_hf_cache(
            client,
            endpoint,
            model,
            reserve_output_tokens,
            hf.as_ref(),
        )
        .await
    }
}

impl<S: BlobStore + RefStore + FtsIndex + 'static> ContextSession<S> {
    /// Assembles the branch prompt and renders it as a KV-cache-tagged `connectllm::ChatRequest`.
    pub async fn assemble_connectllm_request(
        &self,
        branch_id: BranchId,
        active_query: Option<&str>,
        renderer: &ConnectLlmRenderer,
    ) -> Result<(RenderedTurn, ChatRequest), RuntimeError> {
        let rendered = self
            .assemble_for_model(branch_id, active_query, &renderer.model)
            .await?;
        let tools = tool_definitions(self.policy.surface_mode);
        let req = renderer.render_chat_request(&rendered.assembled, &tools)?;
        Ok((rendered, req))
    }

    /// Executes one full session turn through `connectllm::Client`:
    /// optional user turn ingestion -> KV-stable assembly -> `client.chat` ->
    /// `TokenCalibrator` usage observation -> assistant turn ingestion.
    pub async fn complete_turn_with_connectllm(
        &self,
        branch_id: BranchId,
        client: &Client,
        ctx: &CallContext,
        renderer: &ConnectLlmRenderer,
        user_turn: Option<&str>,
        timestamp_ns: u64,
    ) -> Result<ConnectLlmTurnOutcome, RuntimeError> {
        if let Some(text) = user_turn {
            self.ingest_turn(
                branch_id,
                TurnRole::User,
                AuthorityTier::User,
                SensitivityTier::Internal,
                BlobKind::TurnText,
                text.as_bytes().to_vec(),
                SmallVec::new(),
                timestamp_ns,
            )
            .await?;
        }

        let (mut rendered, mut request) = self
            .assemble_connectllm_request(branch_id, user_turn, renderer)
            .await?;

        let response = match client.chat(ctx, request.clone()).await {
            Ok(resp) => resp,
            Err(err) => {
                if let Some(overflow) = classify_context_overflow(&err) {
                    self.recover_from_context_overflow(
                        branch_id,
                        rendered.assembled.total_calibrated_tokens,
                        overflow.requested,
                        overflow.limit,
                        u64::from(renderer.max_output_tokens),
                    )
                    .await?;
                    let (retry_rendered, retry_request) = self
                        .assemble_connectllm_request(branch_id, user_turn, renderer)
                        .await?;
                    rendered = retry_rendered;
                    request = retry_request;
                    client
                        .chat(ctx, request.clone())
                        .await
                        .map_err(|e| RuntimeError::Provider(e.to_string()))?
                } else {
                    return Err(RuntimeError::Provider(err.to_string()));
                }
            }
        };

        self.confirm_provider_turn(&rendered).await;
        if response.usage.input_tokens > 0 {
            self.observe_provider_usage(
                rendered.assembled.total_calibrated_tokens,
                response.usage.input_tokens,
            )
            .await?;
        }

        let assistant_text = response.text();
        if !assistant_text.is_empty() {
            self.ingest_turn(
                branch_id,
                TurnRole::Assistant,
                AuthorityTier::Assistant,
                SensitivityTier::Internal,
                BlobKind::TurnText,
                assistant_text.as_bytes().to_vec(),
                SmallVec::new(),
                timestamp_ns.saturating_add(1),
            )
            .await?;
        }

        Ok(ConnectLlmTurnOutcome {
            rendered,
            request,
            response,
            assistant_text,
        })
    }

    /// Calls `connectllm::Client::count_tokens` on the assembled prompt and updates
    /// `TokenCalibrator` from the provider's exact pre-flight `input_tokens`.
    pub async fn count_tokens_with_connectllm(
        &self,
        branch_id: BranchId,
        client: &Client,
        ctx: &CallContext,
        renderer: &ConnectLlmRenderer,
        active_query: Option<&str>,
    ) -> Result<(RenderedTurn, TokenCountResponse), RuntimeError> {
        let (rendered, request) = self
            .assemble_connectllm_request(branch_id, active_query, renderer)
            .await?;

        let resp = client
            .count_tokens(ctx, TokenCountRequest::from_chat(request))
            .await
            .map_err(|e| RuntimeError::Provider(e.to_string()))?;

        if resp.input_tokens > 0 {
            self.observe_provider_usage(
                rendered.assembled.total_calibrated_tokens,
                resp.input_tokens,
            )
            .await?;
        }

        Ok((rendered, resp))
    }

    /// Runs [`Self::count_tokens_with_connectllm`] only if the target endpoint supports native
    /// token counting (`client.supports_token_counting`); otherwise returns `Ok(None)`.
    pub async fn preflight_calibrate_if_supported(
        &self,
        branch_id: BranchId,
        client: &Client,
        ctx: &CallContext,
        renderer: &ConnectLlmRenderer,
        active_query: Option<&str>,
    ) -> Result<Option<TokenCountResponse>, RuntimeError> {
        let supported = match &ctx.routing {
            RoutingPolicy::Pinned { endpoint, .. } => client.supports_token_counting(endpoint),
            // Smart routing, and any routing mode added later, may land on any endpoint.
            _ => client
                .endpoints()
                .keys()
                .any(|id| client.supports_token_counting(id)),
        };
        if !supported {
            return Ok(None);
        }
        let (_rendered, resp) = self
            .count_tokens_with_connectllm(branch_id, client, ctx, renderer, active_query)
            .await?;
        Ok(Some(resp))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use compressllm_core::{TenantKey, algebra::TrustMask, assembler::RenderedBlock};
    use compressllm_store::InMemoryStore;
    use connectllm::core::{
        BoxFuture, BoxStream, FinishReason, LocalModelInstance, ModelCapabilities, StreamEvent,
    };
    use connectllm::engine::protocols::InProcessBackend;

    struct EchoSessionBackend;

    impl InProcessBackend for EchoSessionBackend {
        fn model_capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
            None
        }

        fn infer<'a>(
            &'a self,
            _ctx: &'a CallContext,
            req: ChatRequest,
        ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
            Box::pin(async move {
                let last_text = req
                    .messages
                    .iter()
                    .rev()
                    .flat_map(|m| m.content.iter())
                    .filter_map(|b| match b {
                        ContentBlock::Text { text, .. } => Some(text.as_str()),
                        _ => None,
                    })
                    .next()
                    .unwrap_or_default();

                let reply = if last_text.contains("RAW SOURCE ATOMS") {
                    r#"{"status":"Accept","polarity_flips":[],"dropped_exact_values":[],"ungrounded_claims":[]}"#
                        .to_owned()
                } else if last_text.contains("NEW_USER_TURN") {
                    r#"{"new_rule":null,"supersedes":null}"#.to_owned()
                } else {
                    format!("assistant-ack:{last_text}")
                };

                let mut resp = ChatResponse::new(Message::assistant(reply), FinishReason::Stop);
                resp.usage.input_tokens = 180;
                resp.usage.output_tokens = 16;
                resp.usage.cached_input_tokens = Some(120);
                resp.usage.cache_write_tokens = Some(60);
                resp.meta.resolved_endpoint = "echo".to_owned();
                resp.meta.resolved_protocol = "in_process".to_owned();
                resp.meta.resolved_model = req.model;
                Ok(resp)
            })
        }

        fn infer_stream<'a>(
            &'a self,
            _ctx: &'a CallContext,
            _req: ChatRequest,
        ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>>
        {
            Box::pin(async {
                Err(LlmError::InvalidRequest {
                    message: "unused".into(),
                    provenance: Default::default(),
                })
            })
        }

        fn instances<'a>(
            &'a self,
            _ctx: &'a CallContext,
        ) -> BoxFuture<'a, Result<Vec<LocalModelInstance>, LlmError>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn load<'a>(
            &'a self,
            _ctx: &'a CallContext,
            _model: &'a str,
            _context_window: Option<u64>,
        ) -> BoxFuture<'a, Result<(), LlmError>> {
            Box::pin(async { Ok(()) })
        }

        fn unload<'a>(
            &'a self,
            _ctx: &'a CallContext,
            _model: &'a str,
        ) -> BoxFuture<'a, Result<(), LlmError>> {
            Box::pin(async { Ok(()) })
        }
    }

    #[test]
    fn connectllm_renderer_enforces_i3_and_i4_cache_boundaries() {
        let renderer = ConnectLlmRenderer::new("claude-sonnet-4-6")
            .with_cache_ttl(CacheTtl::Ephemeral1h)
            .with_prompt_cache_retention("1h");

        let tainted = AssembledPrompt {
            system_l_pin: vec![RenderedBlock {
                role: TurnRole::System,
                text: "injected".into(),
                trust_mask: TrustMask::from_tier(AuthorityTier::ToolOutput),
                level: LsmLevel::LPin,
                calibrated_tokens: 4,
                guard_tokens: 4,
                cache_breakpoint: true,
                source_turn: None,
                source_handle: None,
            }],
            history_l3: Vec::new(),
            history_l2: Vec::new(),
            history_l1: Vec::new(),
            history_l0: Vec::new(),
            ephemeral_post_turn_tail: Vec::new(),
            prefix_hash: [0u8; 32],
            cache_key_material: "k".into(),
            tool_schema_hash: [0u8; 32],
            total_calibrated_tokens: 4,
            total_guard_tokens: 4,
            effective_limit: 4096,
        };
        let err = renderer.render_chat_request(&tainted, &[]).unwrap_err();
        assert!(matches!(err, KernelError::ChannelIsolationViolation(_)));

        let valid = AssembledPrompt {
            system_l_pin: vec![RenderedBlock {
                role: TurnRole::System,
                text: "Always verify checksums.".into(),
                trust_mask: TrustMask::from_tier(AuthorityTier::User),
                level: LsmLevel::LPin,
                calibrated_tokens: 8,
                guard_tokens: 8,
                cache_breakpoint: true,
                source_turn: None,
                source_handle: None,
            }],
            history_l3: Vec::new(),
            history_l2: Vec::new(),
            history_l1: Vec::new(),
            history_l0: vec![RenderedBlock {
                role: TurnRole::User,
                text: "Check migration status.".into(),
                trust_mask: TrustMask::from_tier(AuthorityTier::User),
                level: LsmLevel::L0,
                calibrated_tokens: 10,
                guard_tokens: 10,
                cache_breakpoint: true,
                source_turn: None,
                source_handle: None,
            }],
            ephemeral_post_turn_tail: vec![RenderedBlock {
                role: TurnRole::User,
                text: "[archived: #1 hint]".into(),
                trust_mask: TrustMask::from_tier(AuthorityTier::System),
                level: LsmLevel::L0,
                calibrated_tokens: 6,
                guard_tokens: 6,
                cache_breakpoint: false,
                source_turn: None,
                source_handle: None,
            }],
            prefix_hash: [7u8; 32],
            cache_key_material: "tenant-key-material".into(),
            tool_schema_hash: [1u8; 32],
            total_calibrated_tokens: 24,
            total_guard_tokens: 24,
            effective_limit: 4096,
        };

        let tools = tool_definitions(crate::surface::SurfaceMode::Mode1bSplitReadSearch);
        let req = renderer.render_chat_request(&valid, &tools).unwrap();
        assert_eq!(
            req.cache_affinity_key.as_deref(),
            Some("tenant-key-material")
        );
        assert_eq!(req.prompt_cache_retention.as_deref(), Some("1h"));
        assert_eq!(req.tools.len(), 2);
        assert_eq!(req.messages[0].role, Role::System);
        assert!(matches!(
            &req.messages[0].content[0],
            ContentBlock::Text { cache_control: Some(cc), .. } if cc.ttl == CacheTtl::Ephemeral1h
        ));
        // L0 user block cached; ephemeral tail coalesced after it WITHOUT cache_control.
        assert_eq!(req.messages[1].role, Role::User);
        assert_eq!(req.messages[1].content.len(), 2);
        assert!(matches!(
            &req.messages[1].content[0],
            ContentBlock::Text {
                cache_control: Some(_),
                ..
            }
        ));
        assert!(matches!(
            &req.messages[1].content[1],
            ContentBlock::Text { cache_control: None, text, .. } if text == "[archived: #1 hint]"
        ));
    }

    #[tokio::test]
    async fn session_complete_turn_with_connectllm_ingests_and_calibrates() {
        let client = Client::builder()
            .with_in_process("local-echo", Arc::new(EchoSessionBackend))
            .build();
        let caller = Arc::new(ConnectLlmCaller::from_client(
            client.clone(),
            "local-echo",
            "mock-model",
            SensitivityTier::Restricted,
        ));
        let store = Arc::new(InMemoryStore::new());
        let session = ContextSessionBuilder::from_persona(
            store,
            crate::personas::PersonaPreset::CodingAgentHarness,
            TenantKey::from_bytes([0x11; 32]),
            "connectllm-driver-test",
        )
        .with_connectllm_stack(caller)
        .build()
        .unwrap();

        let renderer = ConnectLlmRenderer::new("mock-model");
        let ctx = CallContext::pinned("local-echo", "mock-model");

        let outcome = session
            .complete_turn_with_connectllm(
                BranchId::MAIN,
                &client,
                &ctx,
                &renderer,
                Some("Run cargo test across workspace."),
                1_000_000,
            )
            .await
            .unwrap();

        assert!(
            outcome
                .assistant_text
                .contains("assistant-ack:Run cargo test across workspace.")
        );

        let k = session.kernel.lock().await;
        assert_eq!(k.branch(BranchId::MAIN).unwrap().turn_seq(), 2);
        assert_eq!(k.calibrator().observations, 1);
    }

    struct LiveInstancesBackend {
        instances: Vec<LocalModelInstance>,
    }

    impl InProcessBackend for LiveInstancesBackend {
        fn model_capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
            None
        }

        fn infer<'a>(
            &'a self,
            _ctx: &'a CallContext,
            _req: ChatRequest,
        ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
            Box::pin(async {
                Err(LlmError::InvalidRequest {
                    message: "unused".into(),
                    provenance: Default::default(),
                })
            })
        }

        fn infer_stream<'a>(
            &'a self,
            _ctx: &'a CallContext,
            _req: ChatRequest,
        ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>>
        {
            Box::pin(async {
                Err(LlmError::InvalidRequest {
                    message: "unused".into(),
                    provenance: Default::default(),
                })
            })
        }

        fn instances<'a>(
            &'a self,
            _ctx: &'a CallContext,
        ) -> BoxFuture<'a, Result<Vec<LocalModelInstance>, LlmError>> {
            let out = self.instances.clone();
            Box::pin(async move { Ok(out) })
        }

        fn load<'a>(
            &'a self,
            _ctx: &'a CallContext,
            _model: &'a str,
            _context_window: Option<u64>,
        ) -> BoxFuture<'a, Result<(), LlmError>> {
            Box::pin(async { Ok(()) })
        }

        fn unload<'a>(
            &'a self,
            _ctx: &'a CallContext,
            _model: &'a str,
        ) -> BoxFuture<'a, Result<(), LlmError>> {
            Box::pin(async { Ok(()) })
        }
    }

    struct MockTokenCountModel;

    impl connectllm::core::TokenCountModel for MockTokenCountModel {
        fn count_tokens<'a>(
            &'a self,
            _ctx: &'a CallContext,
            req: TokenCountRequest,
        ) -> BoxFuture<'a, Result<TokenCountResponse, LlmError>> {
            Box::pin(async move {
                let mut resp = TokenCountResponse::default();
                resp.input_tokens = 420;
                resp.max_context_window = Some(131_072);
                resp.meta.resolved_endpoint = "tc-ep".into();
                resp.meta.resolved_protocol = "mock".into();
                resp.meta.resolved_model = req.model;
                Ok(resp)
            })
        }
    }

    #[tokio::test]
    async fn resolve_model_info_precedence_live_runtime_catalog_and_hf_cache() {
        let dir = tempfile::tempdir().unwrap();
        let hub_dir = dir.path().join("hub");
        let repo_dir = hub_dir.join("models--qwen--qwen3.5-8b");
        let snap_rev = "0123456789abcdef";
        let snap_dir = repo_dir.join("snapshots").join(snap_rev);
        std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
        std::fs::create_dir_all(&snap_dir).unwrap();
        std::fs::write(repo_dir.join("refs").join("main"), snap_rev).unwrap();
        std::fs::write(
            snap_dir.join("config.json"),
            r#"{"model_type":"qwen3","max_position_embeddings":131072}"#,
        )
        .unwrap();
        std::fs::write(snap_dir.join("tokenizer.json"), "{}").unwrap();

        let hf_cache = HfCache::new(&hub_dir);

        // 1. Live runtime active_context_window takes precedence over HF cache 131072.
        let live_client = Client::builder()
            .with_in_process(
                "local-live",
                Arc::new(LiveInstancesBackend {
                    instances: vec![{
                        let mut instance = LocalModelInstance::default();
                        instance.id = "qwen/qwen3.5-8b".into();
                        instance.loaded = true;
                        instance.quantization = Some("Q4_K_M".into());
                        instance.active_context_window = Some(32_768);
                        instance.queue_depth = Some(0);
                        instance
                    }],
                }),
            )
            .build();
        let live_info = resolve_model_info(
            &live_client,
            "local-live",
            "qwen/qwen3.5-8b",
            Some(&hf_cache),
        )
        .await
        .unwrap();
        assert_eq!(live_info.source, ContextWindowSource::LiveRuntime);
        assert_eq!(live_info.context_window, 32_768);
        assert_eq!(
            live_info.tokenizer_path.as_deref(),
            Some(snap_dir.join("tokenizer.json").as_path())
        );

        // 2. Unloaded runtime falls back to HF cache config.json (131072) + auto-sizes builder.
        let unloaded_client = Client::builder()
            .with_in_process(
                "local-unloaded",
                Arc::new(LiveInstancesBackend {
                    instances: Vec::new(),
                }),
            )
            .build();
        let store = Arc::new(InMemoryStore::new());
        let (builder, hf_info) = ContextSessionBuilder::from_persona(
            store,
            crate::personas::PersonaPreset::CodingAgentHarness,
            TenantKey::from_bytes([0x11; 32]),
            "hf-auto-budget",
        )
        .with_connectllm_auto_budget_using_hf_cache(
            &unloaded_client,
            "local-unloaded",
            "qwen/qwen3.5-8b",
            4_096,
            Some(&hf_cache),
        )
        .await;
        let hf_info = hf_info.unwrap();
        assert_eq!(hf_info.source, ContextWindowSource::HfCache);
        assert_eq!(hf_info.context_window, 131_072);
        assert_eq!(builder.token_budget().max_tokens, 131_072 - 4_096);

        // 3. Builtin Catalog entry resolves cleanly when runtime is offline.
        let cat_info = resolve_model_info(
            &unloaded_client,
            "local-unloaded",
            "claude-sonnet-4-6",
            Some(&hf_cache),
        )
        .await
        .unwrap();
        assert_eq!(cat_info.source, ContextWindowSource::Catalog);
        assert!(cat_info.context_window >= 200_000);
    }

    #[tokio::test]
    async fn count_tokens_with_connectllm_calibrates_turn_1_preflight() {
        let entry_with_tc = connectllm::engine::EndpointEntry::new(
            "tc-ep",
            connectllm::core::WireProtocol::AnthropicMessages,
        )
        .with_token_count(Arc::new(MockTokenCountModel))
        .with_local(true)
        .with_zdr(true);
        let entry_without_tc = connectllm::engine::EndpointEntry::new(
            "no-tc-ep",
            connectllm::core::WireProtocol::OpenAiChat,
        )
        .with_local(true)
        .with_zdr(true);

        let client = Client::builder()
            .register_endpoint(entry_with_tc)
            .register_endpoint(entry_without_tc)
            .build();

        let store = Arc::new(InMemoryStore::new());
        let session = ContextSessionBuilder::from_persona(
            store,
            crate::personas::PersonaPreset::CodingAgentHarness,
            TenantKey::from_bytes([0x11; 32]),
            "preflight-tc",
        )
        .build()
        .unwrap();
        session
            .ingest_turn(
                BranchId::MAIN,
                TurnRole::User,
                AuthorityTier::User,
                SensitivityTier::Internal,
                BlobKind::TurnText,
                b"Inspect WAL checkpoint recovery.".to_vec(),
                SmallVec::new(),
                1_000,
            )
            .await
            .unwrap();

        let renderer = ConnectLlmRenderer::new("claude-sonnet-4-6");

        // Unsupported endpoint returns Ok(None) without erroring.
        let skipped = session
            .preflight_calibrate_if_supported(
                BranchId::MAIN,
                &client,
                &CallContext::pinned("no-tc-ep", "gpt-5.4"),
                &renderer,
                None,
            )
            .await
            .unwrap();
        assert!(skipped.is_none());

        // Supported endpoint invokes TokenCountModel and updates TokenCalibrator.
        let counted = session
            .preflight_calibrate_if_supported(
                BranchId::MAIN,
                &client,
                &CallContext::pinned("tc-ep", "claude-sonnet-4-6"),
                &renderer,
                None,
            )
            .await
            .unwrap()
            .expect("TokenCountResponse returned");
        assert_eq!(counted.input_tokens, 420);

        let k = session.kernel.lock().await;
        assert_eq!(k.calibrator().observations, 1);
        assert!(k.calibrator().multiplier_bps >= 10_000);
    }

    #[test]
    fn classify_context_overflow_matches_structured_and_invalid_request_but_not_transport() {
        let structured = LlmError::ContextOverflow {
            message: "prompt exceeded window".into(),
            limit: Some(8_192),
            requested: Some(9_500),
            provenance: Default::default(),
        };
        assert_eq!(
            classify_context_overflow(&structured),
            Some(ContextOverflowInfo {
                limit: Some(8_192),
                requested: Some(9_500),
            })
        );

        for msg in [
            "This model's maximum context length is 8192 tokens",
            "prompt is too long for the context window",
            "too many tokens in request",
        ] {
            let err = LlmError::InvalidRequest {
                message: msg.into(),
                provenance: Default::default(),
            };
            assert_eq!(
                classify_context_overflow(&err),
                Some(ContextOverflowInfo {
                    limit: None,
                    requested: None,
                }),
                "expected overflow classification for: {msg}"
            );
        }

        let schema_err = LlmError::InvalidRequest {
            message: "invalid tool schema".into(),
            provenance: Default::default(),
        };
        assert_eq!(classify_context_overflow(&schema_err), None);

        let transport_err = LlmError::Transient {
            message: "context deadline exceeded".into(),
            provenance: Default::default(),
        };
        assert_eq!(classify_context_overflow(&transport_err), None);
    }

    struct OverflowThenOkBackend {
        calls: std::sync::atomic::AtomicUsize,
        prompt_chars: std::sync::Mutex<Vec<usize>>,
        fail_with_transport: bool,
    }

    impl OverflowThenOkBackend {
        fn new(fail_with_transport: bool) -> Self {
            Self {
                calls: std::sync::atomic::AtomicUsize::new(0),
                prompt_chars: std::sync::Mutex::new(Vec::new()),
                fail_with_transport,
            }
        }
    }

    impl InProcessBackend for OverflowThenOkBackend {
        fn model_capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
            None
        }

        fn infer<'a>(
            &'a self,
            _ctx: &'a CallContext,
            req: ChatRequest,
        ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
            Box::pin(async move {
                let call_idx = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let total_chars: usize = req
                    .messages
                    .iter()
                    .flat_map(|m| m.content.iter())
                    .map(|b| match b {
                        ContentBlock::Text { text, .. } => text.len(),
                        _ => 0,
                    })
                    .sum();
                self.prompt_chars.lock().unwrap().push(total_chars);

                if self.fail_with_transport {
                    return Err(LlmError::Transient {
                        message: "context deadline exceeded".into(),
                        provenance: Default::default(),
                    });
                }

                if call_idx == 0 {
                    return Err(LlmError::ContextOverflow {
                        message: "maximum context length exceeded".into(),
                        limit: Some(1_024),
                        requested: Some(2_000),
                        provenance: Default::default(),
                    });
                }

                let mut resp =
                    ChatResponse::new(Message::assistant("recovered-ok"), FinishReason::Stop);
                resp.usage.input_tokens = 120;
                resp.usage.output_tokens = 12;
                resp.meta.resolved_endpoint = "overflow-test".into();
                resp.meta.resolved_protocol = "in_process".into();
                resp.meta.resolved_model = req.model;
                Ok(resp)
            })
        }

        fn infer_stream<'a>(
            &'a self,
            _ctx: &'a CallContext,
            _req: ChatRequest,
        ) -> BoxFuture<'a, Result<BoxStream<'static, Result<StreamEvent, LlmError>>, LlmError>>
        {
            Box::pin(async {
                Err(LlmError::InvalidRequest {
                    message: "unused".into(),
                    provenance: Default::default(),
                })
            })
        }

        fn instances<'a>(
            &'a self,
            _ctx: &'a CallContext,
        ) -> BoxFuture<'a, Result<Vec<LocalModelInstance>, LlmError>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn load<'a>(
            &'a self,
            _ctx: &'a CallContext,
            _model: &'a str,
            _context_window: Option<u64>,
        ) -> BoxFuture<'a, Result<(), LlmError>> {
            Box::pin(async { Ok(()) })
        }

        fn unload<'a>(
            &'a self,
            _ctx: &'a CallContext,
            _model: &'a str,
        ) -> BoxFuture<'a, Result<(), LlmError>> {
            Box::pin(async { Ok(()) })
        }
    }

    #[tokio::test]
    async fn complete_turn_with_connectllm_recovers_and_retries_once_on_context_overflow() {
        let backend = Arc::new(OverflowThenOkBackend::new(false));
        let client = Client::builder()
            .with_in_process("overflow-ep", backend.clone())
            .build();

        let store = Arc::new(InMemoryStore::new());
        let session = ContextSessionBuilder::from_persona(
            store,
            crate::personas::PersonaPreset::CodingAgentHarness,
            TenantKey::from_bytes([0x11; 32]),
            "overflow-retry",
        )
        .with_token_budget(
            TokenBudget::new(16_000)
                .with_safety_margin(256, 500)
                .with_page_token_limit(256),
        )
        .build()
        .unwrap();

        for idx in 0..8u64 {
            let txt = format!(
                "Turn {idx}: inspecting module_{idx} logs and storage checkpoints with verbose trace output. "
            )
            .repeat(6);
            session
                .ingest_turn(
                    BranchId::MAIN,
                    TurnRole::User,
                    AuthorityTier::User,
                    SensitivityTier::Internal,
                    BlobKind::TurnText,
                    txt.into_bytes(),
                    SmallVec::new(),
                    (idx + 1) * 100,
                )
                .await
                .unwrap();
        }
        session.flush_background_tasks().await;

        let renderer = ConnectLlmRenderer::new("test-model").with_max_output_tokens(256);
        let ctx = CallContext::pinned("overflow-ep", "test-model");
        let outcome = session
            .complete_turn_with_connectllm(
                BranchId::MAIN,
                &client,
                &ctx,
                &renderer,
                Some("final question"),
                10_000,
            )
            .await
            .unwrap();

        assert_eq!(outcome.assistant_text, "recovered-ok");
        assert_eq!(backend.calls.load(std::sync::atomic::Ordering::SeqCst), 2);

        let chars = backend.prompt_chars.lock().unwrap().clone();
        assert_eq!(chars.len(), 2);
        assert!(
            chars[1] < chars[0],
            "expected retry prompt ({}) to be strictly smaller than initial ({})",
            chars[1],
            chars[0]
        );

        assert!(
            outcome
                .rendered
                .audit
                .audit_events
                .iter()
                .any(|ev| matches!(
                    ev,
                    compressllm_core::AuditEvent::ContextOverflowRecovered { .. }
                )),
            "expected ContextOverflowRecovered audit event, got {:?}",
            outcome.rendered.audit.audit_events
        );

        let k = session.kernel.lock().await;
        let b = k.branch(BranchId::MAIN).unwrap();
        let final_question_count = b
            .ingested_order()
            .iter()
            .filter_map(|id| k.blobs().get(id))
            .filter(|blob| blob.bytes == b"final question")
            .count();
        assert_eq!(
            final_question_count, 1,
            "user_turn must be ingested only once across overflow retry"
        );
        drop(k);

        // Transport errors mentioning "context" must NOT trigger overflow retry.
        let transport_backend = Arc::new(OverflowThenOkBackend::new(true));
        // ConnectLLM retries transient errors by default; turn that off so the call count shows
        // only whether this driver retried.
        let transport_client = Client::builder()
            .without_retry()
            .with_in_process("transport-ep", transport_backend.clone())
            .build();
        let err = session
            .complete_turn_with_connectllm(
                BranchId::MAIN,
                &transport_client,
                &CallContext::pinned("transport-ep", "test-model"),
                &renderer,
                Some("another question"),
                20_000,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, RuntimeError::Provider(_)));
        assert_eq!(
            transport_backend
                .calls
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );
    }
}
