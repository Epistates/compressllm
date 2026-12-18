# CompressLLM

**Lossless, KV-cache-preserving context compaction, provenance verification, and multi-surface runtime for long-horizon LLM agents.**

CompressLLM is architected as **5 lean core crates + 2 thin surface crates** built around a pure synchronous Sans-I/O kernel (`compressllm-core`) with zero network or filesystem side effects inside core state transitions.

---

## Workspace Architecture

| Crate | Role | Target Compatibility |
| :--- | :--- | :--- |
| **`compressllm-core`** | Pure synchronous Sans-I/O kernel (`SessionKernel`), canonical wire v1 codec, keyed-BLAKE3 IDs, `SumTree`, `HandleTable`, `Provenanced<T>`, `StalenessState` & `SensitivityTier` lattices, channel-isolated `LsmPromptAssembler`, honest `SpanAligner`, and `DeterministicEcc`. | Native & `wasm32-unknown-unknown` |
| **`compressllm-store`** | Async persistence (`BlobStore`, `RefStore`, `FtsIndex`), `InMemoryStore`, `SqliteStore` (WAL, `IMMEDIATE` CAS `BranchHead`s, FTS5/BM25 query sanitizer, per-blob `XChaCha20Poly1305` crypto-shredding, mark-and-sweep GC), wire compatibility fixtures, and `GitExporter`. | Native async |
| **`compressllm-compactors`** | Zero-LLM `Tier0Deterministic` (forward-only deduplication, pre-`L0` externalization, AST/log/structured segmenters via `tree-sitter`, secret scrubbing with `Redact`/`EscalateToRestricted`), BYOC `CompactorStage`, `VerifierStage` ECC, `PrefetchRouter`, `ConstraintClassifier`, and default-on `connectllm` multi-provider caller (`ConnectLlmCaller`), SAP JSON recovery, and `ConnectLlmRerankPrefetchRouter`. | Native async |
| **`compressllm-runtime`** | Async `ContextSession` driver executing kernel `Effect`s, optimistic-rebase concurrency runner, circuit breakers, provider KV-cache renderers (`AnthropicRenderer`, `OpenAiRenderer`, `GeminiRenderer`, `VllmRadixRenderer`, `ConnectLlmRenderer`), `KvCacheSimulator`, scoped cross-session promotion (`Session`/`Project`/`User`), forensic replay (`AuditLog`), Mode 0/1a/1b/2 tool surfaces, and 6 persona presets. | Native async |
| **`compressllm-bench`** | 4-axis SOTA benchmark suite (OOLONG, LoCoMo, LongMemEval, Coding Traces, Compaction Cliff), provider KV-cache billing simulator (with `connectllm::Catalog` pricing), controlled ablation matrix, multi-provider live evaluation (`run_live_eval`), and optional ACON-style failure-driven distillation (`SFT`/`DPO` JSONL exporter). | Native async |
| **`compressllm-mcp`** | Standalone MCP JSON-RPC 2.0 server (`McpServer`) across Modes 0/1a/1b/2, CLI compaction via `connectllm`, and transparent local HTTP/1.1 API proxy (`LocalApiProxy` for `/v1/messages`, `/v1/chat/completions`, `/v1/responses`, `/health`) backed by `ConnectLlmProxyForwarder`. | Native async |
| **`compressllm-ffi`** | Synchronous WASM-ready JSON bridge (`SessionBridge`), panic-safe C ABI (`ctx_ffi.h`), and thin Python (`ctypes`) & TypeScript wrappers. | Native (`rlib` + `cdylib`) & `wasm32-unknown-unknown` |

---

## Core Invariants (`I1–I8`)

1. **`I1` — Total Losslessness & Wire Stability:** Every ingested turn, tool output, and pinned constraint is persisted with canonical v1 framing and raw byte reconstruction (`reconstruct_raw`).
2. **`I2` — Referential Integrity & Honest Provenance:** Monotonic `[#42]` handles always resolve to source spans or explicit redaction tombstones; spans from `SpanAligner` never fabricate cross-line coverage.
3. **`I3` — Authority Channel Isolation & DLP Egress Gating:** High-integrity `L-Pin` constraints (`AuthorityTier::{User, System}`) are rendered strictly in the `system` channel and cannot be overwritten or evicted by untrusted tool/external turns; `SensitivityTier` gates block confidential/restricted blobs from leaking to external compactors/verifiers.
4. **`I4` — KV-Cache Prefix Stability:** Prefix hashes commit strictly over `(tool_schema_hash, system_l_pin, history_l3..history_l0)`; read-time prefetch hints live exclusively in the strictly post-turn `ephemeral_post_turn_tail`.
5. **`I5` — Hard Token Bounds:** Assembled prompts enforce calibrated token budgets (`TokenBudget` + monotonic `TokenCalibrator`) under adversarial UTF-8, CJK, and unbreakable single-line payloads.
6. **`I6` — Bounded Compaction Depth:** LSM compaction respects bounded `L1`/`L2` depth and deep-drain hysteresis.
7. **`I7` — Deterministic Replay & Merge Semantics:** Seeded chaos simulations and branch merges preserve causal `VersionVector` ordering independent of tokenizer estimates.
8. **`I8` — Guaranteed Liveness Under ML Outage:** Total ML compactor/ECC unavailability falls back cleanly to `Tier0Deterministic` and `DeterministicEcc`.

---

## Quickstart

Requires Rust 1.89 or later (edition 2024). Clone the repository and build from its root:

```sh
git clone https://github.com/epistates/compressllm
cd compressllm
cargo build --workspace --release
```

### Build, Lint, Docs, and Test Workspace
```sh
cargo test --workspace
cargo test --workspace --all-features
cargo clippy --workspace --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo check -p compressllm-compactors -p compressllm-runtime -p compressllm-mcp -p compressllm-bench --no-default-features
cargo check -p compressllm-core --target wasm32-unknown-unknown
cargo check -p compressllm-ffi --target wasm32-unknown-unknown
```

### Run Benchmarks, Ablations, Live Evals, and Distillation (`compressllm-bench`)
The live suites read third-party datasets (LoCoMo, LongMemEval) that are not included in this repository; download them yourself and pass the file with `--dataset`. Runs are recorded to `.bench-vcr/` so replays are free.

```sh
# Full 4-axis SOTA suite + controlled ablation matrix (Markdown or JSON)
cargo run -p compressllm-bench -- --suite all --format markdown --seed 42

# Live LoCoMo evaluation against Anthropic (with $25 spend cap & VCR caching)
ANTHROPIC_API_KEY="sk-ant-..." cargo run -p compressllm-bench --features bpe -- \
  --suite live-locomo --provider anthropic --budget-usd 25.0 --dataset ./locomo10.json

# Live LongMemEval evaluation against local Ollama or LM Studio (uses default localhost ports; pass --base-url only if customized)
cargo run -p compressllm-bench --features bpe -- \
  --suite live-longmemeval --provider ollama \
  --compactor-model qwen/qwen3.5-8b --answer-model qwen/qwen3.5-8b --dataset ./longmemeval_oracle.json

cargo run -p compressllm-bench --features bpe -- \
  --suite live-longmemeval --provider lmstudio \
  --compactor-model qwen/qwen3.5-8b --answer-model qwen/qwen3.5-8b --dataset ./longmemeval_oracle.json

# Optional ACON-style failure-driven distillation & SFT/DPO JSONL export
cargo run -p compressllm-bench -- --suite distill --format markdown --seed 42
cargo run -p compressllm-bench -- --suite distill --format sft-jsonl --seed 42
cargo run -p compressllm-bench -- --suite distill --format dpo-jsonl --seed 42
```

### Run the MCP Server & Local API Proxy (`compressllm-mcp`)
```sh
# Mode 1b (split ctx_read + ctx_search) with SQLite WAL persistence over MCP stdio
cargo run -p compressllm-mcp -- --persona coding --db ./ctx.sqlite --mode 1b

# Live cloud proxy (/v1/messages, /v1/chat/completions, /v1/responses) + LLM compaction, auto-budget & ECC
ANTHROPIC_API_KEY="sk-ant-..." OPENAI_API_KEY="sk-..." cargo run -p compressllm-mcp -- \
  --persona swarm --db ./ctx.sqlite --mode 2 \
  --proxy-listen 127.0.0.1:8787 --upstream live \
  --compactor-provider anthropic --compactor-model claude-haiku-4-5-20251001 \
  --auto-budget --enable-llm-ecc --budget-usd 10.0

# Fully local MCP + proxy backed by Ollama or LM Studio (SensitivityTier::Restricted; pass --compactor-base-url or OLLAMA_URL/LMSTUDIO_URL only if non-default)
cargo run -p compressllm-mcp -- \
  --persona edge --db ./ctx.sqlite --mode 1b \
  --proxy-listen 127.0.0.1:8787 --upstream live \
  --compactor-provider ollama --compactor-model qwen/qwen3.5-8b

cargo run -p compressllm-mcp -- \
  --persona edge --db ./ctx.sqlite --mode 1b \
  --proxy-listen 127.0.0.1:8787 --upstream live \
  --compactor-provider lmstudio --compactor-model qwen/qwen3.5-8b
```

The proxy follows each conversation (a client id in `x-compressllm-conversation`, `x-session-id` or Anthropic's `metadata.user_id` session, else a hash of the system prompt and first message), ingests only messages it has not seen, forwards every request field it does not rewrite, and streams the upstream answer as it arrives. It listens on loopback only unless a token is set with `--proxy-token` or `COMPRESSLLM_PROXY_TOKEN`; clients send the token as `x-compressllm-token`, `x-api-key` or `Authorization: Bearer`. The MCP client is treated as untrusted by default (assistant authority at most, no `ctx_pin`); `--client-trust user|system` raises that for a client you control.

Models with preserved thinking (Fable and Mythos 5.1 and later, Opus, Sonnet and Haiku 5.5 and later) sign each thinking block with a fingerprint of `system`, `tools` and every earlier message, so a fold that rewrites the history makes the thinking after it invalid. For these models the proxy keeps the system prompt it last sent until a fold changes the messages, leaves out the retrieval note it would put after the newest message, and removes the thinking a fold invalidated (and, once removed, keeps it out). It reports the number of blocks it leaves out of a request in the `x-compressllm-thinking-removed` response header. The client's `thinking.block_binding` setting and `anthropic-beta` header go upstream as sent, and the provider's `input_transformations` and prefix errors come back unchanged. `--preserved-thinking auto|on|off` chooses how the proxy decides a model has preserved thinking: `auto` asks the model catalog of the upstream client and falls back to the model id, `on` treats every Anthropic Messages request that way, `off` sends thinking as the kernel renders it. The proxy never sets `drop_block` for a client.

#### Policy flags

Every runtime knob has a flag. A bad value (or a bad combination, such as a snapshot floor above the ceiling) stops the server at startup with an error that names the flag.

```text
  --estimator <auto|heuristic|o200k_base|cl100k_base>   token estimator (default auto)
  --scrub <redact|escalate>                              secret/PII handling on ingest
  --durability <strict|normal>                           SQLite fsync mode
  --auto-prefetch <true|false>                           mount likely recalls ahead of the model
  --sync-compaction <true|false>                         compact inline instead of in the background
  --auto-embed <true|false>                              embed turns on ingest
  --checkpoint-every-turns <N>                           also snapshot every N turns (0 = off, the default)
  --snapshot-log-fraction-bps <1..=100000>               snapshot when log reaches this share of the last snapshot (default 5000)
  --snapshot-floor-bytes <N>                             least log bytes before a byte-rule snapshot (default 262144)
  --snapshot-ceiling-bytes <N>                           most log bytes before a byte-rule snapshot (default 67108864)
  --gc-interval-secs <N>                                 seconds between scheduled GC sweeps (0 = off)
  --gc-grace-secs <N>                                    blobs younger than this are never swept
```

The same fields exist on `compressllm_runtime::RuntimePolicy` and `PersistencePolicy` (with `with_*` builders and `validate()`), which `ContextSessionBuilder` checks at build time.

**Token estimator.** `auto` is the `o200k_base` tokenizer when the `bpe` feature is on (it is by default in `compressllm-runtime`, `compressllm-mcp` and `compressllm-ffi`) and the heuristic otherwise. Measured on a laptop: 60 ms to load once, 7 to 12 MB/s against the heuristic's roughly 900 MB/s, and counts within a few percent where the heuristic can be 50% off. Calibration never raises a count past the estimator's own worst-case upper bound.

### Use `compressllm-ffi` from C, Python, or TypeScript
- **C99:** Include [`crates/compressllm-ffi/include/ctx_ffi.h`](crates/compressllm-ffi/include/ctx_ffi.h) (`ctx_version`, `ctx_session_new`, `ctx_session_exec`, `ctx_string_free`, `ctx_session_free`) and link `libcompressllm_ffi`. Calls on one handle are serialized by an internal lock; a panic poisons the handle.
- **Python (`ctypes`):** Build `cargo build -p compressllm-ffi` and import [`crates/compressllm-ffi/bindings/python/compressllm.py`](crates/compressllm-ffi/bindings/python/compressllm.py) (`CompressLlmSession`).
- **TypeScript / WASM:** Use [`crates/compressllm-ffi/bindings/typescript/index.ts`](crates/compressllm-ffi/bindings/typescript/index.ts) (`CompressLlmBridge`) over any synchronous JSON `SessionBridge` executor.

---

## Tenant Key, Persistence, and What Is Encrypted

- **Tenant key.** The 32-byte `TenantKey` roots every hash and encryption key (per-purpose keys come from BLAKE3 `derive_key`). There is no default: supply one from your own secret store, or use `compressllm_store::load_or_create_tenant_key(compressllm_store::default_key_path(db))`, which keeps a random key in a private file beside the database. `compressllm-mcp` does this for `--db`; the FFI requires `tenant_hex` in its config. The FFI config also takes `estimator` and the kernel policy knobs (`l0_soft_watermark_bps`, `l0_hard_cap_bps`, `drain_fraction_bps`, `max_l1_blocks`, `max_l2_episodes`, `max_blob_bytes`, `externalize_above_tokens`, `l0_tool_mask_after_turns`, `l0_tool_mask_min_tokens`, `circuit_breaker_threshold`, `tail_ttl_turns`); unknown keys and invalid values are rejected. Commands without `timestamp_ns` are stamped with the system clock.
- **Persistence.** The runtime appends each kernel event to an encrypted log and writes a full snapshot when the log since the last snapshot reaches `snapshot_log_fraction_bps` of that snapshot's size (bounded by `snapshot_floor_bytes` and `snapshot_ceiling_bytes`), so total snapshot work stays linear in session length, and also after compaction or redaction, on `shutdown()`, and on demand. `checkpoint_every_turns` adds an optional turn-count trigger (off by default). A superseded snapshot and the log records it covers are deleted. Resume loads the latest snapshot and replays the log.
- **GC.** A scheduled sweep (`gc_interval_secs`) removes expired and unreachable data; blobs younger than `gc_grace_secs` are never swept.
- **At rest.** Blob payloads, snapshots, log records and `state_kv` values are encrypted. Indexed atom text (the FTS5 index and `atoms_meta`) is plaintext, because full-text search needs it, so protect the database file. Redaction deletes that text, zeroes freed pages (`secure_delete`), optimizes the FTS index, and truncates the WAL.
- **Schema.** The SQLite file carries `PRAGMA user_version`; a newer version is refused.

---

## ConnectLLM Integration: Cloud API Keys & Local LLMs

CompressLLM uses the [`connectllm`](https://crates.io/crates/connectllm) SDK (version 0.2, from crates.io) via `[workspace.dependencies]` in `Cargo.toml`. The `connectllm` Cargo feature is **enabled by default** in all native crates (`compressllm-compactors`, `compressllm-runtime`, `compressllm-mcp`, `compressllm-bench`), while `compressllm-core` and `compressllm-ffi` remain zero-I/O and `wasm32-unknown-unknown`-compatible (native crates can opt out with `--no-default-features`).

See the full guide in [`docs/providers-and-local-llms.md`](docs/providers-and-local-llms.md) for all 13 provider presets, `llama.cpp` / vLLM setup, and rerank prefetching.

### Cloud Providers (API Keys via Env Vars or Explicit Keys)

```rust,no_run
use std::sync::Arc;
use connectllm::prelude::{CallContext, Client};
use compressllm_compactors::ConnectLlmCaller;
use compressllm_core::{BranchId, SensitivityTier, TenantKey};
use compressllm_runtime::{ConnectLlmRenderer, ContextSessionBuilder, PersonaPreset};
use compressllm_store::InMemoryStore;

async fn cloud_example() -> Result<(), Box<dyn std::error::Error>> {
    // Option 1: From environment (ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, GROQ_API_KEY, etc.)
    let (compactor_caller, _budget) = ConnectLlmCaller::from_env_provider(
        "anthropic",
        "claude-haiku-4-5-20251001",
        None,
        SensitivityTier::Internal,
        Some(5_000_000), // $5.00 cap in microdollars
        None,
    )
    .map_err(|e| format!("{e:?}"))?;

    // Option 2: Explicit API key on connectllm::Client
    let client = Client::builder()
        .with_anthropic_api_key("anthropic", std::env::var("ANTHROPIC_API_KEY")?)?
        .build();

    let session = ContextSessionBuilder::from_persona(
        Arc::new(InMemoryStore::new()),
        PersonaPreset::CodingAgentHarness,
        tenant_key,
        "cloud-session",
    )
    .with_connectllm_stack(Arc::new(compactor_caller))
    .build()?;

    let renderer = ConnectLlmRenderer::new("claude-sonnet-4-6");
    let ctx = CallContext::pinned("anthropic", "claude-sonnet-4-6");
    let outcome = session
        .complete_turn_with_connectllm(
            BranchId::MAIN,
            &client,
            &ctx,
            &renderer,
            Some("Summarize the latest migration."),
            1_000_000,
        )
        .await?;
    println!("{}", outcome.assistant_text);
    Ok(())
}
```

### Local LLMs (Ollama, LM Studio, `llama.cpp`, vLLM)

```rust,no_run
use std::sync::Arc;
use connectllm::prelude::{CallContext, Client};
use compressllm_compactors::ConnectLlmCaller;
use compressllm_core::{BranchId, TenantKey};
use compressllm_runtime::{ConnectLlmRenderer, ContextSessionBuilder, PersonaPreset};
use compressllm_store::InMemoryStore;

async fn local_llm_example() -> Result<(), Box<dyn std::error::Error>> {
    // Connects to default localhost ports (11434 for Ollama, 1234 for LM Studio) with
    // SensitivityTier::Restricted (zero cloud egress). Use `ollama_at` / `lmstudio_at`
    // only if you changed the default host or port.
    let (caller, _budget) = ConnectLlmCaller::ollama("qwen/qwen3.5-8b", None, None)
        .map_err(|e| format!("{e:?}"))?;
    // Or for LM Studio:
    // let (caller, _budget) = ConnectLlmCaller::lmstudio("qwen/qwen3.5-8b", None, None)
    //     .map_err(|e| format!("{e:?}"))?;

    let client: Client = caller.client().clone();
    let session = ContextSessionBuilder::from_persona(
        Arc::new(InMemoryStore::new()),
        PersonaPreset::LocalEdgeSmallWindow,
        tenant_key,
        "local-session",
    )
    .with_connectllm_stack(Arc::new(caller))
    .build()?;

    let outcome = session
        .complete_turn_with_connectllm(
            BranchId::MAIN,
            &client,
            &CallContext::pinned("ollama", "qwen/qwen3.5-8b"),
            &ConnectLlmRenderer::new("qwen/qwen3.5-8b"),
            Some("Check WAL checkpoint status."),
            1_000_000,
        )
        .await?;
    println!("{}", outcome.assistant_text);
    Ok(())
}
```

### Hybrid Local-First + Sensitivity Routing

```rust,no_run
use connectllm::prelude::{Client, SmartStrategy};
use compressllm_compactors::{pii_policy_for_sensitivity, ConnectLlmCaller};
use compressllm_core::SensitivityTier;

fn hybrid_smart_caller(anthropic_key: String) -> Result<ConnectLlmCaller, connectllm::prelude::LlmError> {
    let client = Client::builder()
        .with_ollama("local-ollama", "http://127.0.0.1:11434")?
        .with_anthropic_api_key("cloud-anthropic", anthropic_key)?
        .with_pii_policy(pii_policy_for_sensitivity(SensitivityTier::Confidential))
        .build();

    Ok(ConnectLlmCaller::smart(
        client,
        "qwen/qwen3.5-8b",
        SmartStrategy::LocalFirst,
        SensitivityTier::Confidential,
    )
    .with_fallback_chain(vec![
        ("local-ollama".into(), "qwen/qwen3.5-8b".into()),
        ("cloud-anthropic".into(), "claude-haiku-4-5-20251001".into()),
    ]))
}
```

### Provider Environment Variables Quick Reference

| Provider ID | Env Var(s) | Default Endpoint |
| :--- | :--- | :--- |
| `anthropic` | `ANTHROPIC_API_KEY` (`ANTHROPIC_BASE_URL`) | `https://api.anthropic.com` |
| `openai` / `openai-chat` | `OPENAI_API_KEY` (`OPENAI_BASE_URL`) | `https://api.openai.com/v1` |
| `gemini` | `GEMINI_API_KEY` | `https://generativelanguage.googleapis.com/v1beta` |
| `groq` / `deepseek` / `together` / `fireworks` / `xai` | `<PROVIDER>_API_KEY` | Built-in provider URL |
| `openai-compat` | `OPENAI_COMPAT_API_KEY` / `OPENAI_API_KEY` | Explicit `--compactor-base-url` / `base_url` |
| `ollama` / `lmstudio` / `llamacpp` | Optional `OLLAMA_URL` / `LMSTUDIO_URL` / `LLAMACPP_URL` | `127.0.0.1:{11434,1234,8080}` |

### Crate Capabilities

- **`compressllm-compactors`:** `ConnectLlmCaller` (pinned or `SmartStrategy` routing + `SensitivityTier` -> `PiiPolicy` enforcement + `HfCache` catalog overlay for local runtimes), `ConnectLlmRerankPrefetchRouter` (`connectllm::Client::rerank`), and SAP JSON recovery (`parse_typed`) in `SmallLlmEccStage` / `LlmConstraintClassifier`.
- **`compressllm-runtime`:** `ConnectLlmRenderer` (KV-cache breakpoints + `cache_affinity_key` + `I3`/`I4` isolation), `ContextSessionBuilder::with_connectllm_auto_budget` (live runtime `active_context_window` → `Catalog` → local HF Hub cache `$HF_HUB_CACHE` / `$HF_HOME/hub` / `~/.cache/huggingface/hub`), `ContextSession::{count_tokens_with_connectllm, preflight_calibrate_if_supported, complete_turn_with_connectllm}`.
- **`compressllm-mcp`:** `ConnectLlmProxyForwarder` routing `/v1/messages`, `/v1/chat/completions`, and `/v1/responses` through `connectllm::Client` (`send_raw` pass-through or `Client::chat` translation), plus `--auto-budget`.
- **`compressllm-bench`:** `PricingProfile::from_builtin_catalog` / `from_catalog` backed by `connectllm::Catalog`, plus multi-provider `run_live_eval`.

---

## License

Licensed under either of MIT or Apache-2.0 at your option, as declared in `Cargo.toml`.
