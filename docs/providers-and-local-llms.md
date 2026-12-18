# Providers, API Keys, and Local LLMs

CompressLLM integrates the [`connectllm`](https://crates.io/crates/connectllm) SDK by default in all native crates (`compressllm-compactors`, `compressllm-runtime`, `compressllm-mcp`, `compressllm-bench`) using pure-Rust `rustls` TLS (no OpenSSL). `compressllm-core` and `compressllm-ffi` remain zero-I/O and `wasm32-unknown-unknown`-compatible.

---

## 1. Supported Providers & Environment Variables

`ConnectLlmCaller::from_env_provider` and `compressllm_compactors::build_provider_client` accept the provider IDs below:

| Provider ID | API / Dialect | Environment Variable(s) | Default Base URL | Recommended `SensitivityTier` |
| :--- | :--- | :--- | :--- | :--- |
| `anthropic` | Anthropic Messages (`/v1/messages`) | `ANTHROPIC_API_KEY` | `https://api.anthropic.com` | `Internal` |
| `openai` | OpenAI Responses (`/v1/responses`) | `OPENAI_API_KEY` | `https://api.openai.com/v1` | `Internal` |
| `openai-chat` | OpenAI Chat (`/v1/chat/completions`) | `OPENAI_API_KEY` | `https://api.openai.com/v1` | `Internal` |
| `gemini` | Google Gemini (`v1beta`) | `GEMINI_API_KEY` | `https://generativelanguage.googleapis.com/v1beta` | `Internal` |
| `groq` | OpenAI-compatible | `GROQ_API_KEY` | `https://api.groq.com/openai/v1` | `Internal` |
| `deepseek` | OpenAI-compatible | `DEEPSEEK_API_KEY` | `https://api.deepseek.com/v1` | `Internal` |
| `together` | OpenAI-compatible | `TOGETHER_API_KEY` | `https://api.together.xyz/v1` | `Internal` |
| `fireworks` | OpenAI-compatible | `FIREWORKS_API_KEY` | `https://api.fireworks.ai/inference/v1` | `Internal` |
| `xai` | OpenAI-compatible | `XAI_API_KEY` | `https://api.x.ai/v1` | `Internal` |
| `openai-compat` | Custom OpenAI-compatible URL | `OPENAI_COMPAT_API_KEY` or `OPENAI_API_KEY` (optional) | *Requires explicit `base_url`* | `Internal` (or `Restricted` if local) |
| `ollama` | Ollama local runtime | Optional `OLLAMA_URL` (override only if non-default) | `http://127.0.0.1:11434` | `Restricted` |
| `lmstudio` | LM Studio local runtime | Optional `LMSTUDIO_URL` (override only if non-default) | `http://127.0.0.1:1234` | `Restricted` |
| `llamacpp` | `llama.cpp` server | Optional `LLAMACPP_URL` (override only if non-default) | `http://127.0.0.1:8080` | `Restricted` |

Additionally, `ConnectLlmProxyForwarder::from_env()` in `compressllm-mcp` checks `ANTHROPIC_API_KEY` (+ optional `ANTHROPIC_BASE_URL`), `OPENAI_API_KEY` (+ optional `OPENAI_BASE_URL`), `GEMINI_API_KEY`, `OLLAMA_URL`, and `LMSTUDIO_URL`.

---

## 2. Cloud Providers with API Keys (Rust SDK)

### Option A: Environment-Variable Helpers (`ConnectLlmCaller`)

`ConnectLlmCaller` exposes dedicated environment-variable constructors as well as a unified `from_env_provider` factory with built-in retry, spend caps (`BudgetGuardInterceptor`), and optional VCR record/replay:

```rust,no_run
use std::path::PathBuf;
use std::sync::Arc;
use compressllm_compactors::ConnectLlmCaller;
use compressllm_core::{SensitivityTier, TenantKey};
use compressllm_runtime::{ContextSessionBuilder, PersonaPreset};
use compressllm_store::InMemoryStore;

async fn setup_cloud_compactor() -> Result<(), String> {
    // Reads ANTHROPIC_API_KEY from the environment; enforces a $5.00 spend cap.
    let (caller, budget) = ConnectLlmCaller::anthropic_from_env(
        "claude-haiku-4-5-20251001",
        SensitivityTier::Internal,
        Some(5_000_000), // microdollars ($5.00)
        Some(PathBuf::from(".vcr-cache")),
    )
    .map_err(|e| format!("{e:?}"))?;

    // Equivalent generic constructor for "openai", "gemini", "groq", "deepseek", etc.:
    let (_openai_caller, _) = ConnectLlmCaller::from_env_provider(
        "openai",
        "gpt-5.4-mini",
        None,
        SensitivityTier::Internal,
        Some(5_000_000),
        None,
    )
    .map_err(|e| format!("{e:?}"))?;

    let store = Arc::new(InMemoryStore::new());
    let _session = ContextSessionBuilder::from_persona(
        store,
        PersonaPreset::CodingAgentHarness,
        tenant_key,
        "cloud-session",
    )
    .with_connectllm_stack(Arc::new(caller))
    .build()?;

    println!("Tracked spend: {} microdollars", budget.spent_microdollars());
    Ok(())
}
```

### Option B: Explicit API Keys via `connectllm::prelude::Client::builder()`

When passing API keys directly (from a secret manager, config file, or runtime prompt), build a `connectllm::prelude::Client` with `.with_anthropic_api_key(...)`, `.with_openai_api_key(...)`, `.with_gemini_api_key(...)`, `.with_groq(...)`, `.with_deepseek(...)`, `.with_xai(...)`, or `.with_openai_compat(...)`, then drive full turns via `ContextSession::complete_turn_with_connectllm`:

```rust,no_run
use std::sync::Arc;
use connectllm::prelude::{CallContext, Client};
use compressllm_compactors::ConnectLlmCaller;
use compressllm_core::{BranchId, SensitivityTier, TenantKey};
use compressllm_runtime::{ConnectLlmRenderer, ContextSessionBuilder, PersonaPreset};
use compressllm_store::InMemoryStore;

async fn run_turn_with_explicit_key() -> Result<(), Box<dyn std::error::Error>> {
    let api_key = std::env::var("ANTHROPIC_API_KEY")?;
    let client = Client::builder()
        .with_anthropic_api_key("anthropic", api_key)?
        .build();

    // Use a fast model for background compaction/ECC/classification:
    let compactor_caller = Arc::new(ConnectLlmCaller::from_client(
        client.clone(),
        "anthropic",
        "claude-haiku-4-5-20251001",
        SensitivityTier::Internal,
    ));

    let store = Arc::new(InMemoryStore::new());
    let session = ContextSessionBuilder::from_persona(
        store,
        PersonaPreset::CodingAgentHarness,
        tenant_key,
        "explicit-key-session",
    )
    .with_connectllm_stack(compactor_caller)
    .build()?;

    // Use a primary model for the main assistant turn with KV-cache breakpoints:
    let renderer = ConnectLlmRenderer::new("claude-sonnet-4-6");
    let ctx = CallContext::pinned("anthropic", "claude-sonnet-4-6");

    let outcome = session
        .complete_turn_with_connectllm(
            BranchId::MAIN,
            &client,
            &ctx,
            &renderer,
            Some("Summarize the failing migration in crates/compressllm-store."),
            1_000_000,
        )
        .await?;

    println!("Assistant: {}", outcome.assistant_text);
    Ok(())
}
```

For custom OpenAI-compatible endpoints (e.g., LiteLLM, OpenRouter, Together, or a self-hosted gateway), use `ConnectLlmCaller::openai_compat` or `Client::builder().with_openai_compat(id, base_url, api_key)`.

---

## 3. Local LLMs (Ollama, LM Studio, `llama.cpp`, vLLM)

Local runtimes require no cloud API keys and mark endpoints with `local = true, zdr = true`, allowing `SensitivityTier::Restricted` data to be compacted and verified without leaving localhost. When running on default ports (`11434` for Ollama, `1234` for LM Studio, `8080` for `llama.cpp`), omit any URL argument/flag; use `ollama_at` / `lmstudio_at` / `llamacpp_at` (or `--base-url` / `--compactor-base-url`) only if you changed the default host or port.

### Ollama & LM Studio (`ConnectLlmCaller` Shortcuts)

```rust,no_run
use std::sync::Arc;
use connectllm::prelude::CallContext;
use compressllm_compactors::ConnectLlmCaller;
use compressllm_core::{BranchId, TenantKey};
use compressllm_runtime::{ConnectLlmRenderer, ContextSessionBuilder, PersonaPreset};
use compressllm_store::InMemoryStore;

async fn run_local_ollama_or_lmstudio() -> Result<(), Box<dyn std::error::Error>> {
    // Zero cloud egress: sets SensitivityTier::Restricted and PiiPolicy::PinToLocalOnly.
    // Connects to http://127.0.0.1:11434 (or OLLAMA_URL if set).
    let (caller, _budget) = ConnectLlmCaller::ollama("qwen/qwen3.5-8b", None, None)
        .map_err(|e| format!("{e:?}"))?;

    // For LM Studio on http://127.0.0.1:1234 (or LMSTUDIO_URL if set):
    // let (caller, _budget) = ConnectLlmCaller::lmstudio("qwen/qwen3.5-8b", None, None)
    //     .map_err(|e| format!("{e:?}"))?;
    //
    // Only pass an explicit URL when overriding the default port:
    // ConnectLlmCaller::lmstudio_at("http://127.0.0.1:4321", "qwen/qwen3.5-8b", None, None)

    let client = caller.client().clone();
    let store = Arc::new(InMemoryStore::new());
    let session = ContextSessionBuilder::from_persona(
        store,
        PersonaPreset::LocalEdgeSmallWindow,
        tenant_key,
        "local-ollama-session",
    )
    .with_connectllm_stack(Arc::new(caller))
    .build()?;

    let renderer = ConnectLlmRenderer::new("qwen/qwen3.5-8b");
    let ctx = CallContext::pinned("ollama", "qwen/qwen3.5-8b");
    let outcome = session
        .complete_turn_with_connectllm(
            BranchId::MAIN,
            &client,
            &ctx,
            &renderer,
            Some("List the active WAL checkpoints."),
            1_000_000,
        )
        .await?;

    println!("{}", outcome.assistant_text);
    Ok(())
}
```

### `llama.cpp` and vLLM via `Client::builder()`

```rust,no_run
use std::sync::Arc;
use connectllm::prelude::{Client, NoAuthSigner, TrustedHostPolicy};
use compressllm_compactors::ConnectLlmCaller;
use compressllm_core::SensitivityTier;

fn build_llamacpp_and_vllm() -> Result<(), connectllm::prelude::LlmError> {
    let local_signer = Arc::new(NoAuthSigner::with_policy(TrustedHostPolicy::localhost_only()));

    let client = Client::builder()
        .with_llamacpp("llamacpp", "http://127.0.0.1:8080")?
        .with_vllm("vllm", "http://127.0.0.1:8000", local_signer)?
        .build();

    let _llamacpp_caller = ConnectLlmCaller::from_client(
        client.clone(),
        "llamacpp",
        "qwen/qwen2.5-coder-7b",
        SensitivityTier::Restricted,
    );
    let _vllm_caller = ConnectLlmCaller::from_client(
        client,
        "vllm",
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        SensitivityTier::Restricted,
    );
    Ok(())
}
```

If your vLLM server requires a bearer token over HTTPS, pass `Arc::new(BearerAuthSigner::new(token, TrustedHostPolicy::https_hosts(["vllm.internal"])))` instead of `NoAuthSigner`.

---

## 4. Hybrid Local-First + Cloud Routing & Sensitivity Governance

`ConnectLlmCaller::smart` combines CompressLLM's `SensitivityTier` lattice with ConnectLLM's `SmartStrategy` and `PiiPolicy`:

| `SensitivityTier` | `pii_policy_for_sensitivity(tier)` | `CallContext` Constraint in `Smart` Mode |
| :--- | :--- | :--- |
| `Public` / `Internal` | `PiiPolicy::Disabled` | Allows all registered endpoints |
| `Confidential` | `PiiPolicy::PinToLocalOrZdr` | Sets `require_zdr(true)` (only local or ZDR endpoints) |
| `Restricted` | `PiiPolicy::PinToLocalOnly` | Sets `require_local(true)` (local endpoints only) |

```rust,no_run
use connectllm::prelude::{Client, PiiPolicy, SmartStrategy};
use compressllm_compactors::{pii_policy_for_sensitivity, ConnectLlmCaller};
use compressllm_core::SensitivityTier;

fn build_hybrid_router(anthropic_key: String) -> Result<ConnectLlmCaller, connectllm::prelude::LlmError> {
    let client = Client::builder()
        .with_ollama("local-ollama", "http://127.0.0.1:11434")?
        .with_anthropic_api_key("cloud-anthropic", anthropic_key)?
        .with_pii_policy(pii_policy_for_sensitivity(SensitivityTier::Confidential))
        .build();

    let caller = ConnectLlmCaller::smart(
        client,
        "qwen/qwen3.5-8b",
        SmartStrategy::LocalFirst,
        SensitivityTier::Confidential,
    )
    .with_fallback_chain(vec![
        ("local-ollama".into(), "qwen/qwen3.5-8b".into()),
        ("cloud-anthropic".into(), "claude-haiku-4-5-20251001".into()),
    ]);

    Ok(caller)
}
```

### Semantic Rerank Prefetching (`ConnectLlmRerankPrefetchRouter`)

Register a rerank endpoint (`Cohere v2`, `Voyage`, `Jina`, `vLLM`, or `HuggingFace TEI`) and wire `ConnectLlmRerankPrefetchRouter` into `ContextSessionBuilder::with_connectllm_rerank_prefetcher`:

```rust,no_run
use std::sync::Arc;
use connectllm::prelude::{BearerAuthSigner, Client, TrustedHostPolicy};
use compressllm_compactors::ConnectLlmRerankPrefetchRouter;
use compressllm_core::SensitivityTier;

fn build_rerank_router(api_key: String) -> Result<Arc<ConnectLlmRerankPrefetchRouter>, connectllm::prelude::LlmError> {
    let signer = Arc::new(BearerAuthSigner::new(
        api_key,
        TrustedHostPolicy::https_hosts(["api.cohere.com"]),
    ));
    let client = Client::builder()
        .with_rerank("cohere", "https://api.cohere.com", Some("/v2/rerank".into()), signer)?
        .build();

    let router = ConnectLlmRerankPrefetchRouter::new(
        client,
        Some("cohere".into()),
        "rerank-v3.5",
        SensitivityTier::Internal,
    )
    .with_thresholds(0.30, Some(0.85));

    Ok(Arc::new(router))
}
```

---

## 5. CLI Usage (`compressllm-mcp` & `compressllm-bench`)

### `compressllm-mcp`: Live Cloud Proxy + LLM Compaction

```sh
export ANTHROPIC_API_KEY="sk-ant-..."
export OPENAI_API_KEY="sk-..."

cargo run -p compressllm-mcp -- \
  --persona coding \
  --db ./ctx.sqlite \
  --mode 1b \
  --proxy-listen 127.0.0.1:8787 \
  --upstream live \
  --compactor-provider anthropic \
  --compactor-model claude-haiku-4-5-20251001 \
  --auto-budget \
  --enable-llm-ecc \
  --budget-usd 10.0 \
  --vcr-dir ./.mcp-vcr
```

When `--proxy-listen` is active, point any Anthropic or OpenAI SDK client at `http://127.0.0.1:8787`:
- `POST /v1/messages` (Anthropic Messages)
- `POST /v1/chat/completions` (OpenAI Chat Completions)
- `POST /v1/responses` (OpenAI Responses)
- `GET /health`

### `compressllm-mcp`: Fully Local with Ollama or LM Studio

On default localhost ports (`11434` for Ollama, `1234` for LM Studio), omit `--compactor-base-url` and env vars. Pass `--compactor-base-url <url>` (or set `OLLAMA_URL` / `LMSTUDIO_URL`) only if you changed the default host or port:

```sh
# Ollama on default port (http://127.0.0.1:11434)
cargo run -p compressllm-mcp -- \
  --persona edge \
  --db ./ctx.sqlite \
  --mode 1b \
  --proxy-listen 127.0.0.1:8787 \
  --upstream live \
  --compactor-provider ollama \
  --compactor-model qwen/qwen3.5-8b

# LM Studio on default port (http://127.0.0.1:1234)
cargo run -p compressllm-mcp -- \
  --persona edge \
  --db ./ctx.sqlite \
  --mode 1b \
  --proxy-listen 127.0.0.1:8787 \
  --upstream live \
  --compactor-provider lmstudio \
  --compactor-model qwen/qwen3.5-8b
```

### `compressllm-bench`: Live Evaluation & Catalog Pricing

```sh
# Live LoCoMo evaluation against Anthropic with $25 spend cap & VCR replay
ANTHROPIC_API_KEY="sk-ant-..." cargo run -p compressllm-bench --features bpe -- \
  --suite live-locomo \
  --provider anthropic \
  --compactor-model claude-haiku-4-5-20251001 \
  --answer-model claude-sonnet-4-6 \
  --budget-usd 25.0 \
  --vcr-dir ./.bench-vcr \
  --dataset ./locomo10.json

# Live LongMemEval evaluation against local Ollama or LM Studio (default ports; pass --base-url only if customized)
cargo run -p compressllm-bench --features bpe -- \
  --suite live-longmemeval \
  --provider ollama \
  --compactor-model qwen/qwen3.5-8b \
  --answer-model qwen/qwen3.5-8b \
  --dataset ./longmemeval_oracle.json

cargo run -p compressllm-bench --features bpe -- \
  --suite live-longmemeval \
  --provider lmstudio \
  --compactor-model qwen/qwen3.5-8b \
  --answer-model qwen/qwen3.5-8b \
  --dataset ./longmemeval_oracle.json
```

In Rust code, `PricingProfile::from_builtin_catalog("claude-sonnet-4-6")` (or `"gpt-5.4"`, `"gemini-2.5-pro"`, etc.) resolves per-1M microdollar rates directly from `connectllm::Catalog::builtin()`.

---

## 6. Context Window Auto-Sizing, HF Local Cache & Pre-Flight Token Counting

`compressllm-runtime` integrates ConnectLLM's live runtime discovery, `Catalog`, local HuggingFace Hub cache (`HfCache`), and provider `count_tokens` endpoints:

- **Context Window Resolution Precedence (`resolve_model_info` / `with_connectllm_auto_budget`)**:
  1. **Live local runtime** (`client.list_local_models` `active_context_window` from Ollama `/api/ps`, LM Studio `/api/v1/models`, `llama.cpp` `/props`, vLLM `/v1/models`) — most accurate when a local model is loaded with a VRAM-constrained context window.
  2. **Endpoint capabilities & `Catalog`** (`client.capabilities` / `client.catalog().resolve`, with HF local models automatically overlaid by `build_provider_client` for `ollama`, `lmstudio`, and `llamacpp`).
  3. **Local HuggingFace Hub cache** (`$HF_HUB_CACHE` → `$HF_HOME/hub` → `$XDG_CACHE_HOME/huggingface/hub` → OS default `~/.cache/huggingface/hub` / `%USERPROFILE%\.cache\huggingface\hub`), reading `config.json` (`context_window` / `max_position_embeddings`) and resolving cached `tokenizer.json` (`ResolvedModelInfo::tokenizer_path`).
- **Pre-Flight Turn-1 Token Calibration (`count_tokens_with_connectllm` / `preflight_calibrate_if_supported`)**:
  - Calls `connectllm::Client::count_tokens` (Anthropic `/v1/messages/count_tokens`, Gemini `:countTokens`, `llama.cpp` `/tokenize`, vLLM `/tokenize`) when supported by the endpoint and feeds the exact count directly into `TokenCalibrator` before Turn 1 executes.
- **CLI Flag**: Pass `--auto-budget` to `compressllm-mcp` (alongside `--compactor-provider` / `--compactor-model`) to auto-size the session `TokenBudget` at startup.

```rust,no_run
use std::sync::Arc;
use connectllm::prelude::CallContext;
use compressllm_compactors::ConnectLlmCaller;
use compressllm_core::{BranchId, TenantKey};
use compressllm_runtime::{ConnectLlmRenderer, ContextSessionBuilder, PersonaPreset};
use compressllm_store::InMemoryStore;

async fn auto_sized_session() -> Result<(), Box<dyn std::error::Error>> {
    let (caller, _budget) = ConnectLlmCaller::ollama("qwen/qwen3.5-8b", None, None)
        .map_err(|e| format!("{e:?}"))?;
    let client = caller.client().clone();

    let (builder, model_info) = ContextSessionBuilder::from_persona(
        Arc::new(InMemoryStore::new()),
        PersonaPreset::LocalEdgeSmallWindow,
        tenant_key,
        "auto-budget-session",
    )
    .with_connectllm_stack(Arc::new(caller))
    .with_connectllm_auto_budget(&client, "ollama", "qwen/qwen3.5-8b", 4_096)
    .await;

    if let Some(info) = &model_info {
        println!(
            "Resolved {} window={} ({:?}), tokenizer={:?}",
            info.model, info.context_window, info.source, info.tokenizer_path
        );
    }

    let session = builder.build();
    let renderer = ConnectLlmRenderer::new("qwen/qwen3.5-8b");
    let ctx = CallContext::pinned("ollama", "qwen/qwen3.5-8b");

    // Pre-flight turn-1 calibration if the endpoint supports count_tokens:
    let _ = session
        .preflight_calibrate_if_supported(BranchId::MAIN, &client, &ctx, &renderer, None)
        .await?;
    Ok(())
}
```

---

## 7. Zero-HTTP Opt-Out & WASM Builds

If you want purely deterministic Tier 0 compaction with zero network/HTTP dependencies:

```sh
cargo check -p compressllm-compactors -p compressllm-runtime -p compressllm-mcp -p compressllm-bench --no-default-features
```

The kernel (`compressllm-core`) and FFI bridge (`compressllm-ffi`) never depend on `connectllm` and compile directly to `wasm32-unknown-unknown`:

```sh
cargo check -p compressllm-core -p compressllm-ffi --target wasm32-unknown-unknown
```
