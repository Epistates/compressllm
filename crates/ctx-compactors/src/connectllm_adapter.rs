use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use connectllm::core::{DegradationPolicy, EmbeddingRequest, RerankRequest};
use connectllm::engine::catalog::Catalog;
use connectllm::engine::hf_cache::HfCache;
use connectllm::engine::interceptor::{BudgetGuardInterceptor, Interceptor, RetryInterceptor};
use connectllm::engine::vcr::{VcrInterceptor, VcrMode};
use connectllm::prelude::{
    BearerAuthSigner, CallContext, ChatRequest, ChatResponse, Client, HeaderAuthSigner, LlmError,
    Message, PiiPolicy, Provider, ReasoningConfig, ReasoningEffort, SmartStrategy,
    TrustedHostPolicy,
};
use ctx_core::{CompactionFailure, SensitivityTier};

use crate::traits::{
    ArchivedCandidate, EmbedderStage, LlmCaller, PrefetchDecision, PrefetchRouter,
};

fn map_llm_error(err: LlmError) -> CompactionFailure {
    match err {
        LlmError::RateLimited { message, .. } => {
            CompactionFailure::ProviderError(format!("rate_limited: {message}"))
        }
        LlmError::QuotaExceeded { message, .. } => {
            CompactionFailure::ProviderError(format!("budget/quota exceeded: {message}"))
        }
        LlmError::ContentFiltered { message, .. } => {
            let _ = message;
            CompactionFailure::SafetyRefusal
        }
        LlmError::Transient { message, .. } => CompactionFailure::ProviderError(message),
        other => CompactionFailure::ProviderError(other.to_string()),
    }
}

/// Maps CompressLLM `SensitivityTier` bounds to ConnectLLM's `PiiPolicy`.
pub fn pii_policy_for_sensitivity(max_sensitivity: SensitivityTier) -> PiiPolicy {
    match max_sensitivity {
        SensitivityTier::Restricted => PiiPolicy::PinToLocalOnly,
        SensitivityTier::Confidential => PiiPolicy::PinToLocalOrZdr,
        SensitivityTier::Public | SensitivityTier::Internal => PiiPolicy::Disabled,
    }
}

/// Routing mode used by [`ConnectLlmCaller`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum ConnectLlmRouting {
    Pinned {
        endpoint: String,
    },
    Smart {
        strategy: SmartStrategy,
        fallback_chain: Vec<(String, String)>,
    },
}

fn read_env_non_empty(var_name: &str) -> Result<String, CompactionFailure> {
    let val = std::env::var(var_name).map_err(|_| {
        CompactionFailure::ProviderError(format!("{var_name} environment variable is not set"))
    })?;
    if val.trim().is_empty() {
        return Err(CompactionFailure::ProviderError(format!(
            "{var_name} environment variable is empty"
        )));
    }
    Ok(val)
}

fn host_policy_from_url(base_url: &str) -> Result<TrustedHostPolicy, CompactionFailure> {
    let without_scheme = base_url
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(base_url);
    let authority = without_scheme.split('/').next().unwrap_or("");
    let host_no_port = if authority.starts_with('[') {
        authority
            .split(']')
            .next()
            .map(|h| h.trim_start_matches('['))
            .unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    if matches!(host_no_port, "localhost" | "127.0.0.1" | "::1") {
        Ok(TrustedHostPolicy::localhost_only())
    } else if !authority.is_empty() {
        Ok(TrustedHostPolicy::https_hosts([authority]))
    } else {
        Err(CompactionFailure::ProviderError(format!(
            "invalid provider base URL `{base_url}`"
        )))
    }
}

/// Builds a configured `connectllm::Client`, primary endpoint id, and `BudgetGuardInterceptor`
/// for any supported ConnectLLM provider (`anthropic`, `openai`, `openai-chat`, `gemini`,
/// `ollama`, `lmstudio`, `llamacpp`, `groq`, `deepseek`, `together`, `fireworks`, `xai`,
/// `openai-compat`).
pub fn build_provider_client(
    provider: &str,
    base_url: Option<&str>,
    max_sensitivity: SensitivityTier,
    budget_cap_microdollars: Option<u64>,
    vcr_dir: Option<PathBuf>,
) -> Result<(Client, String, Arc<BudgetGuardInterceptor>), CompactionFailure> {
    let budget = Arc::new(BudgetGuardInterceptor::new(budget_cap_microdollars));
    let mut builder = Client::builder()
        .with_pii_policy(pii_policy_for_sensitivity(max_sensitivity))
        .with_interceptor(Arc::new(RetryInterceptor::default()))
        .with_interceptor(Arc::clone(&budget) as Arc<dyn Interceptor>);

    if let Some(dir) = vcr_dir {
        builder =
            builder.with_interceptor(Arc::new(VcrInterceptor::new(dir, VcrMode::RecordOrReplay)));
    }

    let provider_key = provider.trim().to_ascii_lowercase();
    let is_local_runtime = matches!(provider_key.as_str(), "ollama" | "lmstudio" | "llamacpp");
    let endpoint = match provider_key.as_str() {
        "anthropic" => {
            let key = read_env_non_empty("ANTHROPIC_API_KEY")?;
            let url = base_url.unwrap_or("https://api.anthropic.com");
            let policy = host_policy_from_url(url)?;
            let signer = HeaderAuthSigner::new("x-api-key", key, policy).map_err(map_llm_error)?;
            builder = builder
                .with_anthropic("anthropic", url, Arc::new(signer))
                .map_err(map_llm_error)?;
            "anthropic".to_owned()
        }
        "openai" => {
            let key = read_env_non_empty("OPENAI_API_KEY")?;
            let url = base_url.unwrap_or("https://api.openai.com/v1");
            let policy = host_policy_from_url(url)?;
            let signer = BearerAuthSigner::new(key, policy);
            builder = builder
                .with_openai_responses("openai", url, Arc::new(signer))
                .map_err(map_llm_error)?;
            "openai".to_owned()
        }
        "openai-chat" => {
            let key = read_env_non_empty("OPENAI_API_KEY")?;
            let url = base_url.unwrap_or("https://api.openai.com/v1");
            let policy = host_policy_from_url(url)?;
            let signer = BearerAuthSigner::new(key, policy);
            builder = builder
                .with_openai_chat("openai-chat", url, Arc::new(signer))
                .map_err(map_llm_error)?;
            "openai-chat".to_owned()
        }
        "gemini" => {
            let key = read_env_non_empty("GEMINI_API_KEY")?;
            builder = if let Some(url) = base_url {
                builder
                    .with_provider("gemini", Provider::GEMINI.at(url), key)
                    .map_err(map_llm_error)?
            } else {
                builder
                    .with_provider("gemini", Provider::GEMINI, key)
                    .map_err(map_llm_error)?
            };
            "gemini".to_owned()
        }
        "ollama" => {
            let env_url = std::env::var("OLLAMA_URL")
                .ok()
                .filter(|u| !u.trim().is_empty());
            let url = base_url
                .or(env_url.as_deref())
                .unwrap_or("http://127.0.0.1:11434");
            builder = builder.with_ollama("ollama", url).map_err(map_llm_error)?;
            "ollama".to_owned()
        }
        "lmstudio" => {
            let env_url = std::env::var("LMSTUDIO_URL")
                .ok()
                .filter(|u| !u.trim().is_empty());
            let url = base_url
                .or(env_url.as_deref())
                .unwrap_or("http://127.0.0.1:1234");
            builder = builder
                .with_lmstudio("lmstudio", url)
                .map_err(map_llm_error)?;
            "lmstudio".to_owned()
        }
        "llamacpp" => {
            let env_url = std::env::var("LLAMACPP_URL")
                .ok()
                .filter(|u| !u.trim().is_empty());
            let url = base_url
                .or(env_url.as_deref())
                .unwrap_or("http://127.0.0.1:8080");
            builder = builder
                .with_llamacpp("llamacpp", url)
                .map_err(map_llm_error)?;
            "llamacpp".to_owned()
        }
        "groq" => {
            let key = read_env_non_empty("GROQ_API_KEY")?;
            builder = builder
                .with_provider("groq", Provider::GROQ, key)
                .map_err(map_llm_error)?;
            "groq".to_owned()
        }
        "deepseek" => {
            let key = read_env_non_empty("DEEPSEEK_API_KEY")?;
            builder = builder
                .with_provider("deepseek", Provider::DEEPSEEK, key)
                .map_err(map_llm_error)?;
            "deepseek".to_owned()
        }
        "together" => {
            let key = read_env_non_empty("TOGETHER_API_KEY")?;
            builder = builder
                .with_provider("together", Provider::TOGETHER, key)
                .map_err(map_llm_error)?;
            "together".to_owned()
        }
        "fireworks" => {
            let key = read_env_non_empty("FIREWORKS_API_KEY")?;
            builder = builder
                .with_provider("fireworks", Provider::FIREWORKS, key)
                .map_err(map_llm_error)?;
            "fireworks".to_owned()
        }
        "xai" => {
            let key = read_env_non_empty("XAI_API_KEY")?;
            builder = builder
                .with_provider("xai", Provider::XAI, key)
                .map_err(map_llm_error)?;
            "xai".to_owned()
        }
        "openai-compat" => {
            let url = base_url.ok_or_else(|| {
                CompactionFailure::ProviderError(
                    "base_url is required for provider `openai-compat`".into(),
                )
            })?;
            let key = std::env::var("OPENAI_COMPAT_API_KEY")
                .or_else(|_| std::env::var("OPENAI_API_KEY"))
                .unwrap_or_default();
            builder = builder
                .with_provider("openai-compat", Provider::openai_compatible(url), key)
                .map_err(map_llm_error)?;
            "openai-compat".to_owned()
        }
        other => {
            return Err(CompactionFailure::ProviderError(format!(
                "unsupported connectllm provider `{other}`"
            )));
        }
    };

    if is_local_runtime {
        if let Some(hf_cache) = HfCache::from_env() {
            if let Ok(models) = hf_cache.discover_models() {
                if !models.is_empty() {
                    let mut catalog = Catalog::builtin();
                    catalog.overlay_hf_models(&models);
                    builder = builder.with_catalog(Arc::new(catalog));
                }
            }
        }
    }

    Ok((builder.build(), endpoint, budget))
}

/// Pure-Rust (`rustls`) LLM caller backed by `connectllm::prelude::Client`.
///
/// # Cloud API Key Example
///
/// ```rust,no_run
/// use ctx_compactors::ConnectLlmCaller;
/// use ctx_core::SensitivityTier;
///
/// # async fn example() -> Result<(), String> {
/// // Reads ANTHROPIC_API_KEY (or use "openai", "gemini", "groq", "deepseek", etc.)
/// let (caller, _budget) = ConnectLlmCaller::from_env_provider(
///     "anthropic",
///     "claude-haiku-4-5-20251001",
///     None,
///     SensitivityTier::Internal,
///     Some(5_000_000),
///     None,
/// )
/// .map_err(|e| format!("{e:?}"))?;
/// let _ = caller.endpoint();
/// # Ok(())
/// # }
/// ```
///
/// # Local LLM & Hybrid Smart Routing Example
///
/// ```rust,no_run
/// use connectllm::prelude::{Client, Provider, SmartStrategy};
/// use ctx_compactors::{pii_policy_for_sensitivity, ConnectLlmCaller};
/// use ctx_core::SensitivityTier;
///
/// # fn example() -> Result<(), Box<dyn std::error::Error>> {
/// // Strictly local Ollama & LM Studio on default ports (SensitivityTier::Restricted).
/// // Use `ollama_at` / `lmstudio_at` only if you changed the default host or port.
/// let (ollama_caller, _budget) =
///     ConnectLlmCaller::ollama("qwen/qwen3.5-8b", None, None)
///         .map_err(|e| format!("{e:?}"))?;
/// let _ = ollama_caller.endpoint();
///
/// let (lmstudio_caller, _budget) =
///     ConnectLlmCaller::lmstudio("qwen/qwen3.5-8b", None, None)
///         .map_err(|e| format!("{e:?}"))?;
/// let _ = lmstudio_caller.endpoint();
///
/// // Hybrid local-first with cloud ZDR fallback
/// let client = Client::builder()
///     .with_ollama("local-ollama", "http://127.0.0.1:11434")?
///     .with_provider("cloud-anthropic", Provider::ANTHROPIC, "sk-ant-...")?
///     .with_pii_policy(pii_policy_for_sensitivity(SensitivityTier::Confidential))
///     .build();
/// let _smart = ConnectLlmCaller::smart(
///     client,
///     "qwen/qwen3.5-8b",
///     SmartStrategy::LocalFirst,
///     SensitivityTier::Confidential,
/// )
/// .with_fallback_chain(vec![
///     ("local-ollama".into(), "qwen/qwen3.5-8b".into()),
///     ("cloud-anthropic".into(), "claude-haiku-4-5-20251001".into()),
/// ]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct ConnectLlmCaller {
    client: Client,
    routing: ConnectLlmRouting,
    model: String,
    max_sensitivity: SensitivityTier,
    degradation: DegradationPolicy,
    reasoning_effort: Option<ReasoningEffort>,
    extra_params: BTreeMap<String, serde_json::Value>,
}

impl ConnectLlmCaller {
    pub fn from_client(
        client: Client,
        endpoint: impl Into<String>,
        model: impl Into<String>,
        max_sensitivity: SensitivityTier,
    ) -> Self {
        Self {
            client,
            routing: ConnectLlmRouting::Pinned {
                endpoint: endpoint.into(),
            },
            model: model.into(),
            max_sensitivity,
            degradation: DegradationPolicy::Strict,
            reasoning_effort: None,
            extra_params: BTreeMap::new(),
        }
    }

    pub fn smart(
        client: Client,
        model: impl Into<String>,
        strategy: SmartStrategy,
        max_sensitivity: SensitivityTier,
    ) -> Self {
        Self {
            client,
            routing: ConnectLlmRouting::Smart {
                strategy,
                fallback_chain: Vec::new(),
            },
            model: model.into(),
            max_sensitivity,
            degradation: DegradationPolicy::Strict,
            reasoning_effort: None,
            extra_params: BTreeMap::new(),
        }
    }

    pub fn with_fallback_chain(mut self, chain: Vec<(String, String)>) -> Self {
        if let ConnectLlmRouting::Smart { fallback_chain, .. } = &mut self.routing {
            *fallback_chain = chain;
        }
        self
    }

    pub fn with_degradation(mut self, degradation: DegradationPolicy) -> Self {
        self.degradation = degradation;
        self
    }

    pub fn with_reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        if self.degradation == DegradationPolicy::Strict {
            self.degradation = DegradationPolicy::WarnAndDrop;
        }
        self
    }

    pub fn with_extra_param(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.extra_params.insert(key.into(), value);
        self
    }

    pub fn client(&self) -> &Client {
        &self.client
    }

    pub fn endpoint(&self) -> &str {
        match &self.routing {
            ConnectLlmRouting::Pinned { endpoint } => endpoint,
            ConnectLlmRouting::Smart { .. } => "smart",
        }
    }

    pub fn routing(&self) -> &ConnectLlmRouting {
        &self.routing
    }

    pub fn anthropic_from_env(
        model: impl Into<String>,
        max_sensitivity: SensitivityTier,
        budget_cap_microdollars: Option<u64>,
        vcr_dir: Option<PathBuf>,
    ) -> Result<(Self, Arc<BudgetGuardInterceptor>), CompactionFailure> {
        let signer = HeaderAuthSigner::from_env(
            "x-api-key",
            "ANTHROPIC_API_KEY",
            TrustedHostPolicy::https_hosts(["api.anthropic.com"]),
        )
        .map_err(map_llm_error)?;

        let budget = Arc::new(BudgetGuardInterceptor::new(budget_cap_microdollars));
        let mut builder = Client::builder()
            .with_pii_policy(pii_policy_for_sensitivity(max_sensitivity))
            .with_anthropic("anthropic", "https://api.anthropic.com", Arc::new(signer))
            .map_err(map_llm_error)?
            .with_interceptor(Arc::new(RetryInterceptor::default()))
            .with_interceptor(Arc::clone(&budget) as Arc<dyn Interceptor>);

        if let Some(dir) = vcr_dir {
            builder = builder
                .with_interceptor(Arc::new(VcrInterceptor::new(dir, VcrMode::RecordOrReplay)));
        }

        let caller = Self::from_client(builder.build(), "anthropic", model, max_sensitivity);
        Ok((caller, budget))
    }

    pub fn openai_from_env(
        model: impl Into<String>,
        max_sensitivity: SensitivityTier,
        budget_cap_microdollars: Option<u64>,
        vcr_dir: Option<PathBuf>,
    ) -> Result<(Self, Arc<BudgetGuardInterceptor>), CompactionFailure> {
        let signer = BearerAuthSigner::from_env(
            "OPENAI_API_KEY",
            TrustedHostPolicy::https_hosts(["api.openai.com"]),
        )
        .map_err(map_llm_error)?;

        let budget = Arc::new(BudgetGuardInterceptor::new(budget_cap_microdollars));
        let mut builder = Client::builder()
            .with_pii_policy(pii_policy_for_sensitivity(max_sensitivity))
            .with_openai_chat("openai", "https://api.openai.com/v1", Arc::new(signer))
            .map_err(map_llm_error)?
            .with_interceptor(Arc::new(RetryInterceptor::default()))
            .with_interceptor(Arc::clone(&budget) as Arc<dyn Interceptor>);

        if let Some(dir) = vcr_dir {
            builder = builder
                .with_interceptor(Arc::new(VcrInterceptor::new(dir, VcrMode::RecordOrReplay)));
        }

        let caller = Self::from_client(builder.build(), "openai", model, max_sensitivity);
        Ok((caller, budget))
    }

    pub fn gemini_from_env(
        model: impl Into<String>,
        max_sensitivity: SensitivityTier,
        budget_cap_microdollars: Option<u64>,
        vcr_dir: Option<PathBuf>,
    ) -> Result<(Self, Arc<BudgetGuardInterceptor>), CompactionFailure> {
        Self::from_env_provider(
            "gemini",
            model,
            None,
            max_sensitivity,
            budget_cap_microdollars,
            vcr_dir,
        )
    }

    /// Connects to Ollama using `OLLAMA_URL` or the default `http://127.0.0.1:11434`.
    pub fn ollama(
        model: impl Into<String>,
        budget_cap_microdollars: Option<u64>,
        vcr_dir: Option<PathBuf>,
    ) -> Result<(Self, Arc<BudgetGuardInterceptor>), CompactionFailure> {
        Self::from_env_provider(
            "ollama",
            model,
            None,
            SensitivityTier::Restricted,
            budget_cap_microdollars,
            vcr_dir,
        )
    }

    /// Connects to Ollama at an explicit custom base URL.
    pub fn ollama_at(
        base_url: impl Into<String>,
        model: impl Into<String>,
        budget_cap_microdollars: Option<u64>,
        vcr_dir: Option<PathBuf>,
    ) -> Result<(Self, Arc<BudgetGuardInterceptor>), CompactionFailure> {
        let url = base_url.into();
        Self::from_env_provider(
            "ollama",
            model,
            Some(&url),
            SensitivityTier::Restricted,
            budget_cap_microdollars,
            vcr_dir,
        )
    }

    /// Connects to LM Studio using `LMSTUDIO_URL` or the default `http://127.0.0.1:1234`.
    pub fn lmstudio(
        model: impl Into<String>,
        budget_cap_microdollars: Option<u64>,
        vcr_dir: Option<PathBuf>,
    ) -> Result<(Self, Arc<BudgetGuardInterceptor>), CompactionFailure> {
        Self::from_env_provider(
            "lmstudio",
            model,
            None,
            SensitivityTier::Restricted,
            budget_cap_microdollars,
            vcr_dir,
        )
    }

    /// Connects to LM Studio at an explicit custom base URL.
    pub fn lmstudio_at(
        base_url: impl Into<String>,
        model: impl Into<String>,
        budget_cap_microdollars: Option<u64>,
        vcr_dir: Option<PathBuf>,
    ) -> Result<(Self, Arc<BudgetGuardInterceptor>), CompactionFailure> {
        let url = base_url.into();
        Self::from_env_provider(
            "lmstudio",
            model,
            Some(&url),
            SensitivityTier::Restricted,
            budget_cap_microdollars,
            vcr_dir,
        )
    }

    /// Connects to `llama.cpp` server using `LLAMACPP_URL` or the default `http://127.0.0.1:8080`.
    pub fn llamacpp(
        model: impl Into<String>,
        budget_cap_microdollars: Option<u64>,
        vcr_dir: Option<PathBuf>,
    ) -> Result<(Self, Arc<BudgetGuardInterceptor>), CompactionFailure> {
        Self::from_env_provider(
            "llamacpp",
            model,
            None,
            SensitivityTier::Restricted,
            budget_cap_microdollars,
            vcr_dir,
        )
    }

    /// Connects to `llama.cpp` server at an explicit custom base URL.
    pub fn llamacpp_at(
        base_url: impl Into<String>,
        model: impl Into<String>,
        budget_cap_microdollars: Option<u64>,
        vcr_dir: Option<PathBuf>,
    ) -> Result<(Self, Arc<BudgetGuardInterceptor>), CompactionFailure> {
        let url = base_url.into();
        Self::from_env_provider(
            "llamacpp",
            model,
            Some(&url),
            SensitivityTier::Restricted,
            budget_cap_microdollars,
            vcr_dir,
        )
    }

    pub fn openai_compat(
        endpoint_id: impl Into<String>,
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
        max_sensitivity: SensitivityTier,
        budget_cap_microdollars: Option<u64>,
        vcr_dir: Option<PathBuf>,
    ) -> Result<(Self, Arc<BudgetGuardInterceptor>), CompactionFailure> {
        let endpoint_id = endpoint_id.into();
        let budget = Arc::new(BudgetGuardInterceptor::new(budget_cap_microdollars));
        let mut builder = Client::builder()
            .with_pii_policy(pii_policy_for_sensitivity(max_sensitivity))
            .with_provider(
                endpoint_id.clone(),
                Provider::openai_compatible(base_url),
                api_key.into(),
            )
            .map_err(map_llm_error)?
            .with_interceptor(Arc::new(RetryInterceptor::default()))
            .with_interceptor(Arc::clone(&budget) as Arc<dyn Interceptor>);

        if let Some(dir) = vcr_dir {
            builder = builder
                .with_interceptor(Arc::new(VcrInterceptor::new(dir, VcrMode::RecordOrReplay)));
        }

        let caller = Self::from_client(builder.build(), endpoint_id, model, max_sensitivity);
        Ok((caller, budget))
    }

    pub fn from_env_provider(
        provider: &str,
        model: impl Into<String>,
        base_url: Option<&str>,
        max_sensitivity: SensitivityTier,
        budget_cap_microdollars: Option<u64>,
        vcr_dir: Option<PathBuf>,
    ) -> Result<(Self, Arc<BudgetGuardInterceptor>), CompactionFailure> {
        let (client, endpoint, budget) = build_provider_client(
            provider,
            base_url,
            max_sensitivity,
            budget_cap_microdollars,
            vcr_dir,
        )?;
        Ok((
            Self::from_client(client, endpoint, model, max_sensitivity),
            budget,
        ))
    }

    /// Builds a `CallContext` enforcing `sensitivity` constraints (`require_local` for
    /// `Restricted`, `require_zdr` for `Confidential`) when using smart routing.
    pub fn call_context_for_sensitivity(&self, sensitivity: SensitivityTier) -> CallContext {
        match &self.routing {
            ConnectLlmRouting::Pinned { endpoint } => {
                CallContext::pinned(endpoint, &self.model).with_degradation(self.degradation)
            }
            ConnectLlmRouting::Smart {
                strategy,
                fallback_chain,
            } => {
                let mut ctx = CallContext::smart(*strategy).with_degradation(self.degradation);
                if !fallback_chain.is_empty() {
                    ctx = ctx.with_fallback_chain(fallback_chain.clone());
                }
                match sensitivity {
                    SensitivityTier::Restricted => ctx.with_require_local(true),
                    SensitivityTier::Confidential => ctx.with_require_zdr(true),
                    SensitivityTier::Public | SensitivityTier::Internal => ctx,
                }
            }
        }
    }

    /// Invokes the underlying `connectllm::Client` with explicit `SensitivityTier` enforcement.
    pub async fn chat_response_with_sensitivity(
        &self,
        req: ChatRequest,
        sensitivity: SensitivityTier,
    ) -> Result<ChatResponse, CompactionFailure> {
        if !sensitivity.can_egress_to(self.max_sensitivity) {
            return Err(CompactionFailure::SafetyRefusal);
        }
        let ctx = self.call_context_for_sensitivity(sensitivity);
        self.client.chat(&ctx, req).await.map_err(map_llm_error)
    }

    /// Invokes the underlying `connectllm::Client` returning full `ChatResponse` (text + `Usage`).
    pub async fn chat_response(&self, req: ChatRequest) -> Result<ChatResponse, CompactionFailure> {
        self.chat_response_with_sensitivity(req, self.max_sensitivity)
            .await
    }
}

#[async_trait]
impl LlmCaller for ConnectLlmCaller {
    fn model_id(&self) -> &str {
        &self.model
    }

    fn max_allowed_sensitivity(&self) -> SensitivityTier {
        self.max_sensitivity
    }

    async fn complete(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        max_tokens: u32,
    ) -> Result<String, CompactionFailure> {
        let effective_max_tokens = match self.reasoning_effort {
            Some(ReasoningEffort::None) => max_tokens,
            _ => max_tokens.max(512),
        };
        let mut req = ChatRequest::new(&self.model, vec![Message::user(user_prompt)])
            .with_system(system_prompt)
            .with_max_output_tokens(effective_max_tokens)
            .with_temperature(0.0);
        if let Some(effort) = self.reasoning_effort {
            let mut reasoning = ReasoningConfig::default();
            reasoning.effort = Some(effort);
            req = req.with_reasoning(reasoning);
        }
        for (k, v) in &self.extra_params {
            req.extra_params.insert(k.clone(), v.clone());
        }
        if matches!(&self.routing, ConnectLlmRouting::Pinned { endpoint } if endpoint == "lmstudio")
            && !req.extra_params.contains_key("store")
        {
            req.extra_params
                .insert("store".into(), serde_json::Value::Bool(false));
        }
        let resp = self.chat_response(req).await?;
        let visible = strip_think_tags(&resp.text());
        if visible.trim().is_empty() {
            return Err(CompactionFailure::ProviderError(
                "compactor exhausted output tokens in reasoning before emitting text".into(),
            ));
        }
        Ok(visible)
    }
}

fn strip_think_tags(raw: &str) -> String {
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

/// Semantic rerank-backed prefetch router using `connectllm::Client::rerank`.
#[derive(Clone)]
pub struct ConnectLlmRerankPrefetchRouter {
    client: Client,
    endpoint: Option<String>,
    model: String,
    max_sensitivity: SensitivityTier,
    hint_threshold: f32,
    auto_mount_threshold: Option<f32>,
    max_hints: usize,
    mount_budget_tokens: u32,
}

impl ConnectLlmRerankPrefetchRouter {
    pub fn new(
        client: Client,
        endpoint: Option<String>,
        model: impl Into<String>,
        max_sensitivity: SensitivityTier,
    ) -> Self {
        Self {
            client,
            endpoint,
            model: model.into(),
            max_sensitivity,
            hint_threshold: 0.25,
            auto_mount_threshold: None,
            max_hints: 5,
            mount_budget_tokens: 600,
        }
    }

    pub fn with_thresholds(
        mut self,
        hint_threshold: f32,
        auto_mount_threshold: Option<f32>,
    ) -> Self {
        self.hint_threshold = hint_threshold;
        self.auto_mount_threshold = auto_mount_threshold;
        self
    }

    pub fn with_max_hints(mut self, max_hints: usize) -> Self {
        self.max_hints = max_hints.max(1);
        self
    }

    pub fn with_mount_budget_tokens(mut self, mount_budget_tokens: u32) -> Self {
        self.mount_budget_tokens = mount_budget_tokens;
        self
    }
}

#[async_trait]
impl PrefetchRouter for ConnectLlmRerankPrefetchRouter {
    fn max_allowed_sensitivity(&self) -> SensitivityTier {
        self.max_sensitivity
    }

    async fn route(
        &self,
        query: &str,
        candidates: &[ArchivedCandidate],
    ) -> Result<PrefetchDecision, CompactionFailure> {
        if candidates.is_empty() || query.trim().is_empty() {
            return Ok(PrefetchDecision::None);
        }

        let documents: Vec<String> = candidates
            .iter()
            .map(|cand| {
                if cand.entities.is_empty() {
                    cand.excerpt.clone()
                } else {
                    let ents = cand
                        .entities
                        .iter()
                        .map(|e| e.label())
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("{} [entities: {ents}]", cand.excerpt)
                }
            })
            .collect();

        let mut ctx = match &self.endpoint {
            Some(ep) => CallContext::pinned(ep, &self.model),
            None => CallContext::smart(SmartStrategy::Fastest),
        };
        if self.endpoint.is_none() {
            match self.max_sensitivity {
                SensitivityTier::Restricted => ctx = ctx.with_require_local(true),
                SensitivityTier::Confidential => ctx = ctx.with_require_zdr(true),
                SensitivityTier::Public | SensitivityTier::Internal => {}
            }
        }

        let req = {
            let mut req = RerankRequest::new(self.model.clone(), query.to_owned(), documents);
            req.top_n = Some(self.max_hints);
            req
        };
        let resp = self.client.rerank(&ctx, req).await.map_err(map_llm_error)?;

        let mut scored: Vec<(f32, &ArchivedCandidate)> = resp
            .results
            .into_iter()
            .filter_map(|r| {
                candidates
                    .get(r.index)
                    .filter(|_| r.relevance_score >= self.hint_threshold)
                    .map(|c| (r.relevance_score, c))
            })
            .collect();

        if scored.is_empty() {
            return Ok(PrefetchDecision::None);
        }

        scored.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.handle.cmp(&b.1.handle))
        });

        if let Some(mount_thresh) = self.auto_mount_threshold {
            if scored[0].0 >= mount_thresh {
                return Ok(PrefetchDecision::Mount {
                    handle: scored[0].1.handle,
                    page: 1,
                    max_tokens: self.mount_budget_tokens,
                });
            }
        }

        let hints = scored
            .into_iter()
            .take(self.max_hints)
            .map(|(_, c)| {
                let short: String = c.excerpt.chars().take(72).collect();
                format!("[archived: {} {short}]", c.handle)
            })
            .collect();
        Ok(PrefetchDecision::Hints(hints))
    }
}

/// Batched dense embedder backed by `connectllm::Client::embed` (with automatic Nomic task prefixes
/// and UTF-8-safe length bounding).
#[derive(Clone)]
pub struct ConnectLlmEmbedder {
    pub client: Client,
    pub endpoint_id: String,
    pub model: String,
    pub max_sensitivity: SensitivityTier,
    pub batch_size: usize,
    pub max_input_chars: usize,
}

impl ConnectLlmEmbedder {
    pub fn from_client(
        client: Client,
        endpoint_id: impl Into<String>,
        model: impl Into<String>,
        max_sensitivity: SensitivityTier,
    ) -> Self {
        Self {
            client,
            endpoint_id: endpoint_id.into(),
            model: model.into(),
            max_sensitivity,
            batch_size: 64,
            max_input_chars: 2_000,
        }
    }

    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.clamp(1, 128);
        self
    }

    fn is_nomic_model(&self) -> bool {
        self.model.to_ascii_lowercase().contains("nomic-embed")
    }

    fn format_with_prefix(&self, prefix: &str, text: &str) -> String {
        let truncated = truncate_chars(text.trim(), self.max_input_chars);
        if self.is_nomic_model() && !truncated.starts_with(prefix) {
            format!("{prefix}{truncated}")
        } else {
            truncated
        }
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        text.to_owned()
    } else {
        text.chars().take(max_chars).collect()
    }
}

#[async_trait]
impl EmbedderStage for ConnectLlmEmbedder {
    fn model_id(&self) -> &str {
        &self.model
    }

    fn max_allowed_sensitivity(&self) -> SensitivityTier {
        self.max_sensitivity
    }

    async fn embed_documents(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>, CompactionFailure> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let ctx = CallContext::pinned(&self.endpoint_id, &self.model);
        let mut all = Vec::with_capacity(inputs.len());
        for chunk in inputs.chunks(self.batch_size.max(1)) {
            let formatted: Vec<String> = chunk
                .iter()
                .map(|s| self.format_with_prefix("search_document: ", s))
                .collect();
            let req = EmbeddingRequest::new(&self.model, formatted);
            let resp = self.client.embed(&ctx, req).await.map_err(map_llm_error)?;
            if resp.embeddings.len() != chunk.len() {
                return Err(CompactionFailure::ProviderError(format!(
                    "embedder returned {} vectors for {} inputs",
                    resp.embeddings.len(),
                    chunk.len()
                )));
            }
            all.extend(resp.embeddings);
        }
        Ok(all)
    }

    async fn embed_query(&self, query: &str) -> Result<Vec<f32>, CompactionFailure> {
        let ctx = CallContext::pinned(&self.endpoint_id, &self.model);
        let formatted = self.format_with_prefix("search_query: ", query);
        let req = EmbeddingRequest::new(&self.model, vec![formatted]);
        let mut resp = self.client.embed(&ctx, req).await.map_err(map_llm_error)?;
        resp.embeddings.pop().ok_or_else(|| {
            CompactionFailure::ProviderError("embedder returned empty vector".into())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use connectllm::core::{
        BoxFuture, BoxStream, FinishReason, LocalModelInstance, ModelCapabilities, RerankModel,
        RerankResponse, RerankResult, StreamEvent, WireProtocol,
    };
    use connectllm::engine::EndpointEntry;
    use connectllm::engine::protocols::InProcessBackend;
    use ctx_core::HandleId;

    struct MockLocalBackend {
        tag: &'static str,
    }

    impl InProcessBackend for MockLocalBackend {
        fn model_capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
            None
        }

        fn infer<'a>(
            &'a self,
            _ctx: &'a CallContext,
            req: ChatRequest,
        ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
            let tag = self.tag;
            Box::pin(async move {
                let user_msg = req
                    .messages
                    .last()
                    .and_then(|m| m.content.first())
                    .and_then(|b| match b {
                        connectllm::core::ContentBlock::Text { text, .. } => Some(text.clone()),
                        _ => None,
                    })
                    .unwrap_or_default();
                let mut resp = ChatResponse::new(
                    Message::assistant(format!("{tag}:{user_msg}")),
                    FinishReason::Stop,
                );
                resp.usage.input_tokens = 42;
                resp.usage.output_tokens = 8;
                resp.usage.cached_input_tokens = Some(30);
                resp.usage.cache_write_tokens = Some(12);
                resp.meta.resolved_endpoint = tag.to_owned();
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
                    message: "stream unused in test".into(),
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

    struct MockRerankModel;

    impl RerankModel for MockRerankModel {
        fn rerank<'a>(
            &'a self,
            _ctx: &'a CallContext,
            req: RerankRequest,
        ) -> BoxFuture<'a, Result<RerankResponse, LlmError>> {
            Box::pin(async move {
                let results = req
                    .documents
                    .iter()
                    .enumerate()
                    .map(|(idx, doc)| {
                        let score = if doc.contains("wal_checkpoint") {
                            0.92
                        } else if doc.contains("sqlite") {
                            0.45
                        } else {
                            0.05
                        };
                        RerankResult {
                            index: idx,
                            relevance_score: score,
                        }
                    })
                    .collect();
                let mut resp = RerankResponse::default();
                resp.results = results;
                resp.meta.resolved_endpoint = "mock-rerank".to_owned();
                resp.meta.resolved_protocol = "rerank".to_owned();
                resp.meta.resolved_model = req.model;
                Ok(resp)
            })
        }
    }

    #[tokio::test]
    async fn connectllm_caller_executes_in_process_roundtrip() {
        let client = Client::builder()
            .with_in_process(
                "local-test",
                Arc::new(MockLocalBackend { tag: "compacted" }),
            )
            .build();
        let caller = ConnectLlmCaller::from_client(
            client,
            "local-test",
            "mock-model",
            SensitivityTier::Internal,
        );

        assert_eq!(caller.model_id(), "mock-model");
        assert_eq!(caller.max_allowed_sensitivity(), SensitivityTier::Internal);

        let text = caller
            .complete("system rule", "raw trace [1]", 256)
            .await
            .unwrap();
        assert_eq!(text, "compacted:raw trace [1]");
    }

    #[tokio::test]
    async fn smart_routing_enforces_sensitivity_local_and_zdr_bounds() {
        let client = Client::builder()
            .with_in_process("cloud-ep", Arc::new(MockLocalBackend { tag: "cloud" }))
            .set_endpoint_flags("cloud-ep", Some(false), Some(false))
            .unwrap()
            .with_in_process("zdr-ep", Arc::new(MockLocalBackend { tag: "zdr" }))
            .set_endpoint_flags("zdr-ep", Some(true), Some(false))
            .unwrap()
            .with_in_process("local-ep", Arc::new(MockLocalBackend { tag: "local" }))
            .build();

        // Restricted smart caller must route only to local endpoint.
        let restricted = ConnectLlmCaller::smart(
            client.clone(),
            "mock-model",
            SmartStrategy::Fastest,
            SensitivityTier::Restricted,
        )
        .with_fallback_chain(vec![
            ("cloud-ep".into(), "mock-model".into()),
            ("zdr-ep".into(), "mock-model".into()),
            ("local-ep".into(), "mock-model".into()),
        ]);
        let resp = restricted
            .chat_response_with_sensitivity(
                ChatRequest::new("mock-model", vec![Message::user("secret")]),
                SensitivityTier::Restricted,
            )
            .await
            .unwrap();
        assert_eq!(resp.meta.resolved_endpoint, "local");
        assert_eq!(resp.text(), "local:secret");

        // Confidential caller with only non-ZDR cloud endpoint must be refused.
        let cloud_only = Client::builder()
            .with_in_process("cloud-only", Arc::new(MockLocalBackend { tag: "cloud" }))
            .set_endpoint_flags("cloud-only", Some(false), Some(false))
            .unwrap()
            .build();
        let conf = ConnectLlmCaller::smart(
            cloud_only,
            "mock-model",
            SmartStrategy::Fastest,
            SensitivityTier::Confidential,
        );
        let err = conf
            .chat_response_with_sensitivity(
                ChatRequest::new("mock-model", vec![Message::user("conf")]),
                SensitivityTier::Confidential,
            )
            .await
            .unwrap_err();
        assert!(matches!(err, CompactionFailure::ProviderError(_)));

        // Caller exceeding its own max_allowed_sensitivity returns SafetyRefusal.
        let internal_caller = ConnectLlmCaller::smart(
            client,
            "mock-model",
            SmartStrategy::Fastest,
            SensitivityTier::Internal,
        );
        let refused = internal_caller
            .chat_response_with_sensitivity(
                ChatRequest::new("mock-model", vec![Message::user("top secret")]),
                SensitivityTier::Restricted,
            )
            .await
            .unwrap_err();
        assert_eq!(refused, CompactionFailure::SafetyRefusal);
    }

    #[tokio::test]
    async fn connectllm_rerank_prefetch_router_returns_hints_and_mount() {
        let mut entry = EndpointEntry::new("rerank-ep", WireProtocol::OpenAiChat);
        entry.rerank = Some(Arc::new(MockRerankModel));
        entry.local = true;
        entry.zdr = true;
        let client = Client::builder().register_endpoint(entry).build();

        let candidates = vec![
            ArchivedCandidate {
                handle: HandleId::main(1),
                excerpt: "unrelated css layout note".into(),
                entities: Vec::new(),
                score_bps: 0,
                raw_tokens: 40,
            },
            ArchivedCandidate {
                handle: HandleId::main(2),
                excerpt: "sqlite schema index migration".into(),
                entities: Vec::new(),
                score_bps: 0,
                raw_tokens: 60,
            },
            ArchivedCandidate {
                handle: HandleId::main(3),
                excerpt: "wal_checkpoint prevented db lockout".into(),
                entities: Vec::new(),
                score_bps: 0,
                raw_tokens: 80,
            },
        ];

        let hint_router = ConnectLlmRerankPrefetchRouter::new(
            client.clone(),
            Some("rerank-ep".into()),
            "rerank-v2",
            SensitivityTier::Restricted,
        )
        .with_thresholds(0.30, None);
        let dec = hint_router
            .route("why did wal_checkpoint help?", &candidates)
            .await
            .unwrap();
        match dec {
            PrefetchDecision::Hints(hints) => {
                assert_eq!(hints.len(), 2);
                assert!(hints[0].contains("#3"));
                assert!(hints[1].contains("#2"));
            }
            other => panic!("expected Hints, got {other:?}"),
        }

        let mount_router = ConnectLlmRerankPrefetchRouter::new(
            client,
            Some("rerank-ep".into()),
            "rerank-v2",
            SensitivityTier::Restricted,
        )
        .with_thresholds(0.30, Some(0.80))
        .with_mount_budget_tokens(450);
        let dec_mount = mount_router
            .route("why did wal_checkpoint help?", &candidates)
            .await
            .unwrap();
        assert_eq!(
            dec_mount,
            PrefetchDecision::Mount {
                handle: HandleId::main(3),
                page: 1,
                max_tokens: 450,
            }
        );
    }

    #[tokio::test]
    async fn connectllm_caller_rejects_reasoning_only_empty_text_and_strips_think_tags() {
        use connectllm::core::ReasoningBlock;

        struct ReasoningOnlyBackend;
        impl InProcessBackend for ReasoningOnlyBackend {
            fn model_capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
                None
            }
            fn infer<'a>(
                &'a self,
                _ctx: &'a CallContext,
                req: ChatRequest,
            ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
                Box::pin(async move {
                    let is_think = req
                        .messages
                        .last()
                        .and_then(|m| m.content.first())
                        .and_then(|c| match c {
                            connectllm::core::ContentBlock::Text { text, .. } => {
                                Some(text.as_str())
                            }
                            _ => None,
                        })
                        .is_some_and(|t| t.contains("strip"));
                    let msg = if is_think {
                        Message::assistant("<think>internal notes</think>\nFinal clean summary.")
                    } else {
                        Message::new(
                            connectllm::core::Role::Assistant,
                            vec![connectllm::core::ContentBlock::Reasoning(
                                ReasoningBlock::text("exhausted tokens thinking"),
                            )],
                        )
                    };
                    Ok(ChatResponse::new(msg, FinishReason::Length))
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

        let client = Client::builder()
            .with_in_process("mock", Arc::new(ReasoningOnlyBackend))
            .build();
        let caller = ConnectLlmCaller::from_client(
            client,
            "mock",
            "reasoning-model",
            SensitivityTier::Internal,
        )
        .with_reasoning_effort(ReasoningEffort::Low);

        let err = caller.complete("sys", "exhaust", 100).await.unwrap_err();
        assert!(matches!(err, CompactionFailure::ProviderError(_)));

        let stripped = caller.complete("sys", "strip", 100).await.unwrap();
        assert_eq!(stripped, "Final clean summary.");
    }

    #[tokio::test]
    async fn connectllm_caller_forwards_extra_params_and_defaults_lmstudio_store_false() {
        use std::sync::Mutex;

        use connectllm::core::{
            BoxFuture, BoxStream, FinishReason, LlmError, LocalModelInstance, ModelCapabilities,
            StreamEvent,
        };

        type ExtraPair = (Option<serde_json::Value>, Option<serde_json::Value>);

        struct CaptureBackend {
            seen_extra: Arc<Mutex<Vec<ExtraPair>>>,
        }
        impl InProcessBackend for CaptureBackend {
            fn model_capabilities(&self, _model: &str) -> Option<ModelCapabilities> {
                None
            }
            fn infer<'a>(
                &'a self,
                _ctx: &'a CallContext,
                req: ChatRequest,
            ) -> BoxFuture<'a, Result<ChatResponse, LlmError>> {
                let cap = Arc::clone(&self.seen_extra);
                Box::pin(async move {
                    cap.lock().unwrap().push((
                        req.extra_params.get("store").cloned(),
                        req.extra_params.get("reasoning").cloned(),
                    ));
                    Ok(ChatResponse::new(
                        Message::assistant("compacted ok [1]"),
                        FinishReason::Stop,
                    ))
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

        let seen = Arc::new(Mutex::new(Vec::new()));
        let client = Client::builder()
            .with_in_process(
                "lmstudio",
                Arc::new(CaptureBackend {
                    seen_extra: Arc::clone(&seen),
                }),
            )
            .build();
        let caller = ConnectLlmCaller::from_client(
            client,
            "lmstudio",
            "qwen/qwen4-35b-a3b",
            SensitivityTier::Restricted,
        )
        .with_reasoning_effort(ReasoningEffort::Low)
        .with_extra_param("reasoning", serde_json::json!("low"));

        let out = caller.complete("sys", "user prompt", 256).await.unwrap();
        assert_eq!(out, "compacted ok [1]");
        let recorded = seen.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].0, Some(serde_json::json!(false)));
        assert_eq!(recorded[0].1, Some(serde_json::json!("low")));
    }

    #[tokio::test]
    async fn connectllm_embedder_batches_truncates_utf8_and_adds_nomic_prefixes() {
        use connectllm::core::{EmbeddingModel, EmbeddingResponse};
        use std::sync::Mutex;

        struct CaptureEmbedModel {
            batches: Arc<Mutex<Vec<Vec<String>>>>,
        }

        impl EmbeddingModel for CaptureEmbedModel {
            fn embed<'a>(
                &'a self,
                _ctx: &'a CallContext,
                req: EmbeddingRequest,
            ) -> BoxFuture<'a, Result<EmbeddingResponse, LlmError>> {
                let batches = Arc::clone(&self.batches);
                Box::pin(async move {
                    let count = req.inputs.len();
                    batches.lock().unwrap().push(req.inputs);
                    let mut resp = EmbeddingResponse::default();
                    resp.embeddings = vec![vec![1.0, 0.0, 0.0]; count];
                    resp.dimensions = 3;
                    Ok(resp)
                })
            }
        }

        let captured = Arc::new(Mutex::new(Vec::new()));
        let mut entry = EndpointEntry::new("emb-ep", WireProtocol::OpenAiChat);
        entry.embeddings = Some(Arc::new(CaptureEmbedModel {
            batches: Arc::clone(&captured),
        }));
        entry.local = true;
        entry.zdr = true;
        let client = Client::builder().register_endpoint(entry).build();

        let embedder = ConnectLlmEmbedder::from_client(
            client,
            "emb-ep",
            "text-embedding-nomic-embed-text-v1.5",
            SensitivityTier::Restricted,
        )
        .with_batch_size(2);

        let long_cjk = "東京駅 ".repeat(900);
        let docs = vec![long_cjk, "second doc".into(), "third doc".into()];
        let vecs = embedder.embed_documents(&docs).await.unwrap();
        assert_eq!(vecs.len(), 3);

        let q = embedder.embed_query("clothing store").await.unwrap();
        assert_eq!(q, vec![1.0, 0.0, 0.0]);

        let recorded = captured.lock().unwrap();
        assert_eq!(recorded.len(), 3); // 2 docs + 1 doc + 1 query
        assert_eq!(recorded[0].len(), 2);
        assert!(recorded[0][0].starts_with("search_document: "));
        assert!(recorded[0][0].chars().count() <= 2_032);
        assert!(recorded[2][0].starts_with("search_query: clothing store"));
    }
}
