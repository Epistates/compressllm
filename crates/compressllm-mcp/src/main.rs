use std::env;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};

use compressllm_core::{AuthorityTier, TenantKey};
use compressllm_mcp::{
    LocalApiProxy, McpError, McpServer, McpTrust, PreservedThinking, ProxyConfig,
    ProxyUpstreamResponse, UpstreamForwarder,
};
use compressllm_runtime::{ContextSessionBuilder, PersonaPreset, RuntimeConfig, SurfaceMode};
use compressllm_store::{DurabilityMode, SqliteStore};

struct StandaloneDryRunForwarder;

#[async_trait]
impl UpstreamForwarder for StandaloneDryRunForwarder {
    async fn forward(
        &self,
        path: &str,
        wire_payload: Value,
        _headers: &[(String, String)],
    ) -> Result<ProxyUpstreamResponse, McpError> {
        Ok(ProxyUpstreamResponse::new(
            200,
            json!({
                "mode": "dry_run_local_proxy",
                "endpoint": path,
                "forwarded_payload": wire_payload,
            }),
        ))
    }
}

fn parse_persona(arg: &str) -> PersonaPreset {
    match arg {
        "swarm" => PersonaPreset::MultiAgentSwarm,
        "enterprise" => PersonaPreset::EnterpriseRegulated,
        "assistant" => PersonaPreset::PersonalMcpAssistant,
        "edge" => PersonaPreset::LocalEdgeSmallWindow,
        "research" => PersonaPreset::MlBenchmarkResearcher,
        _ => PersonaPreset::CodingAgentHarness,
    }
}

fn parse_trust(arg: &str) -> Option<McpTrust> {
    let max_authority = match arg {
        "untrusted" => return Some(McpTrust::UNTRUSTED_CLIENT),
        "tool" => AuthorityTier::ToolOutput,
        "assistant" => AuthorityTier::Assistant,
        "user" => AuthorityTier::User,
        "system" => AuthorityTier::System,
        _ => return None,
    };
    Some(McpTrust {
        max_authority,
        ..McpTrust::default()
    })
}

fn parse_mode(arg: &str) -> Option<SurfaceMode> {
    match arg {
        "0" | "mode0" => Some(SurfaceMode::Mode0Transparent),
        "1a" | "mode1a" => Some(SurfaceMode::Mode1aUnifiedRecall),
        "1b" | "mode1b" => Some(SurfaceMode::Mode1bSplitReadSearch),
        "2" | "mode2" => Some(SurfaceMode::Mode2ExtendedMcp),
        _ => None,
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let mut persona = PersonaPreset::CodingAgentHarness;
    let mut db_path: Option<String> = None;
    let mut mode_override: Option<SurfaceMode> = None;
    let mut proxy_listen: Option<String> = None;
    let mut use_live_upstream = false;
    let mut use_bpe = false;
    let mut compactor_provider: Option<String> = None;
    let mut compactor_model: Option<String> = None;
    let mut compactor_base_url: Option<String> = None;
    let mut enable_llm_ecc = false;
    let mut budget_usd: Option<f64> = None;
    let mut vcr_dir: Option<String> = None;
    let mut auto_budget = false;
    let mut proxy_token: Option<String> = env::var("COMPRESSLLM_PROXY_TOKEN")
        .ok()
        .filter(|t| !t.trim().is_empty());
    let mut preserved_thinking = PreservedThinking::default();
    let mut client_trust = McpTrust::default();
    let mut policy_flags: Vec<(String, String)> = Vec::new();

    // Logs go to stderr: stdout carries the MCP protocol.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    let mut i = 1;
    while i < args.len() {
        if compressllm_mcp::cli::is_policy_flag(&args[i]) {
            let value = args
                .get(i + 1)
                .ok_or_else(|| std::io::Error::other(format!("{} needs a value", args[i])))?;
            policy_flags.push((args[i].clone(), value.clone()));
            i += 2;
            continue;
        }
        match args[i].as_str() {
            "--persona" if i + 1 < args.len() => {
                persona = parse_persona(&args[i + 1]);
                i += 2;
            }
            "--db" if i + 1 < args.len() => {
                db_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--mode" if i + 1 < args.len() => {
                mode_override = Some(parse_mode(&args[i + 1]).ok_or_else(|| {
                    std::io::Error::other(format!(
                        "--mode: expected 0, 1a, 1b or 2, got `{}`",
                        args[i + 1]
                    ))
                })?);
                i += 2;
            }
            "--proxy-listen" if i + 1 < args.len() => {
                proxy_listen = Some(args[i + 1].clone());
                i += 2;
            }
            "--proxy-token" if i + 1 < args.len() => {
                proxy_token = Some(args[i + 1].clone()).filter(|t| !t.trim().is_empty());
                i += 2;
            }
            "--preserved-thinking" if i + 1 < args.len() => {
                preserved_thinking = args[i + 1]
                    .parse()
                    .map_err(|e| std::io::Error::other(format!("--preserved-thinking: {e}")))?;
                i += 2;
            }
            "--client-trust" if i + 1 < args.len() => {
                client_trust = parse_trust(&args[i + 1]).ok_or_else(|| {
                    std::io::Error::other(
                        "--client-trust must be untrusted, tool, assistant, user or system",
                    )
                })?;
                i += 2;
            }
            "--upstream" if i + 1 < args.len() => {
                use_live_upstream = args[i + 1] == "live";
                i += 2;
            }
            "--bpe" => {
                use_bpe = true;
                i += 1;
            }
            "--compactor-provider" if i + 1 < args.len() => {
                compactor_provider = Some(args[i + 1].clone());
                i += 2;
            }
            "--compactor-model" if i + 1 < args.len() => {
                compactor_model = Some(args[i + 1].clone());
                i += 2;
            }
            "--compactor-base-url" if i + 1 < args.len() => {
                compactor_base_url = Some(args[i + 1].clone());
                i += 2;
            }
            "--enable-llm-ecc" => {
                enable_llm_ecc = true;
                i += 1;
            }
            "--budget-usd" if i + 1 < args.len() => {
                budget_usd = args[i + 1].parse::<f64>().ok();
                i += 2;
            }
            "--vcr-dir" if i + 1 < args.len() => {
                vcr_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--auto-budget" => {
                auto_budget = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    let store = match db_path.as_deref() {
        Some(path) if path != ":memory:" => {
            Arc::new(SqliteStore::open(path, DurabilityMode::Normal)?)
        }
        _ => Arc::new(SqliteStore::open_in_memory()?),
    };

    // The tenant key roots all hashing and encryption. With a database file it lives in a private
    // key file beside it; an in-memory session gets a fresh random key.
    let tenant: TenantKey = match db_path.as_deref() {
        Some(path) if path != ":memory:" => {
            compressllm_store::load_or_create_tenant_key(compressllm_store::default_key_path(path))?
        }
        _ => compressllm_store::generate_tenant_key(),
    };
    let (config, mut policy) = RuntimeConfig::from_persona(persona, tenant, "mcp-session");
    if let Some(m) = mode_override {
        policy.surface_mode = m;
    }
    for (flag, value) in &policy_flags {
        compressllm_mcp::cli::apply_policy_flag(&mut policy, flag, value)
            .map_err(std::io::Error::other)?;
    }
    policy.validate()?;

    #[allow(unused_mut)]
    let mut builder = ContextSessionBuilder::new(store, config, policy);
    #[cfg(feature = "bpe")]
    if use_bpe {
        builder =
            builder.with_estimator(Arc::new(compressllm_core::TiktokenEstimator::o200k_base()?));
    }
    #[cfg(not(feature = "bpe"))]
    let _ = use_bpe;

    #[cfg(feature = "connectllm")]
    let compactor_caller: Option<Arc<compressllm_compactors::ConnectLlmCaller>> =
        if let Some(provider) = compactor_provider.as_deref() {
            let model = compactor_model
                .as_deref()
                .unwrap_or("claude-haiku-4-5-20251001");
            let budget_micros = budget_usd
                .map(|u| u64::try_from((u.max(0.0) * 1_000_000.0) as i128).unwrap_or(u64::MAX));
            let max_sens = match provider.to_ascii_lowercase().as_str() {
                "ollama" | "lmstudio" | "llamacpp" => compressllm_core::SensitivityTier::Restricted,
                _ => compressllm_core::SensitivityTier::Internal,
            };
            let (caller, _budget) = compressllm_compactors::ConnectLlmCaller::from_env_provider(
                provider,
                model,
                compactor_base_url.as_deref(),
                max_sens,
                budget_micros,
                vcr_dir.as_deref().map(std::path::PathBuf::from),
            )
            .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
            let caller = Arc::new(caller);
            builder = builder.with_connectllm_compactor(Arc::clone(&caller));
            if enable_llm_ecc {
                builder = builder.with_connectllm_verifier(Arc::clone(&caller));
            }
            if auto_budget {
                let (updated, _info) = builder
                    .with_connectllm_auto_budget(caller.client(), caller.endpoint(), model, 4_096)
                    .await;
                builder = updated;
            }
            Some(caller)
        } else {
            None
        };
    #[cfg(not(feature = "connectllm"))]
    {
        let _ = (
            compactor_provider,
            compactor_model,
            compactor_base_url,
            enable_llm_ecc,
            budget_usd,
            vcr_dir,
            auto_budget,
        );
    }

    let session = Arc::new(
        builder
            .open_or_create(compressllm_core::BranchId::MAIN)
            .await?,
    );

    if let Some(addr) = proxy_listen {
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        let forwarder: Arc<dyn UpstreamForwarder> = {
            #[cfg(feature = "connectllm")]
            if use_live_upstream {
                let env_forwarder = compressllm_mcp::ConnectLlmProxyForwarder::from_env();
                if env_forwarder.client().endpoints().is_empty() {
                    if let Some(caller) = compactor_caller.as_ref() {
                        Arc::new(compressllm_mcp::ConnectLlmProxyForwarder::from_client(
                            caller.client().clone(),
                        ))
                    } else {
                        Arc::new(env_forwarder)
                    }
                } else {
                    Arc::new(env_forwarder)
                }
            } else {
                Arc::new(StandaloneDryRunForwarder)
            }
            #[cfg(not(feature = "connectllm"))]
            {
                let _ = use_live_upstream;
                Arc::new(StandaloneDryRunForwarder)
            }
        };
        let proxy = Arc::new(
            LocalApiProxy::new(Arc::clone(&session), forwarder).with_config(ProxyConfig {
                auth_token: proxy_token,
                preserved_thinking,
                ..ProxyConfig::default()
            }),
        );
        // Refuse to start on a non-loopback address without a token.
        proxy.ensure_bind_allowed(&listener.local_addr()?)?;
        tokio::spawn(async move {
            if let Err(e) = proxy.serve_listener(listener).await {
                tracing::error!(error = %e, "proxy stopped");
            }
        });
    }

    let server = McpServer::new(session).with_trust(client_trust);
    server
        .serve_io(tokio::io::stdin(), tokio::io::stdout())
        .await?;
    Ok(())
}
