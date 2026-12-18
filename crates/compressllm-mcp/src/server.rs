use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::Deserialize;
use serde_json::{Value, json};
use smallvec::SmallVec;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tracing::warn;

use compressllm_core::{
    AuthorityTier, BlobKind, BranchId, ConstraintId, EntityId, HandleId, KernelError,
    SensitivityTier, TurnRole,
};
use compressllm_runtime::{
    ContextSession, RuntimeError, Scope, surface::CtxReadArgs, surface::CtxSearchArgs,
    surface::RecallArgs,
};
use compressllm_store::{BlobStore, FtsIndex, RefStore};

use crate::protocol::{
    JSONRPC_INTERNAL_ERROR, JSONRPC_INVALID_PARAMS, JSONRPC_INVALID_REQUEST,
    JSONRPC_METHOD_NOT_FOUND, JSONRPC_PARSE_ERROR, JSONRPC_SERVER_NOT_INITIALIZED, JsonRpcRequest,
    JsonRpcResponse, MCP_PROTOCOL_VERSION, McpError, McpToolDescriptor, mcp_tool_descriptors,
    text_tool_result,
};

/// Longest accepted JSON-RPC line on the stdio transport.
pub const DEFAULT_MAX_LINE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Deserialize)]
struct ToolCallParams {
    name: String,
    #[serde(default)]
    arguments: Value,
}

#[derive(Debug, Deserialize)]
struct ResourceReadParams {
    uri: String,
}

#[derive(Debug, Deserialize)]
struct CtxPromoteArgs {
    ref_id: String,
    target_scope: String,
    reason: String,
    #[serde(default)]
    authority: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CtxIngestArgs {
    role: String,
    content: String,
    #[serde(default)]
    authority: Option<String>,
    #[serde(default)]
    sensitivity: Option<String>,
    #[serde(default)]
    entities: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct CtxPinArgs {
    text: String,
    #[serde(default)]
    authority: Option<String>,
    #[serde(default)]
    sensitivity: Option<String>,
    #[serde(default)]
    supersede_id: Option<u64>,
}

/// How far the host trusts the client on the other end of the transport.
///
/// Authority and sensitivity come from this setting, never from tool arguments alone. A tool
/// call may ask for a lower authority or a higher sensitivity than the limits here, but never the
/// reverse; the request is clamped. The default treats the client as a model that can be
/// steered by untrusted content: its turns carry at most assistant authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct McpTrust {
    /// The highest authority any turn from this client can carry.
    pub max_authority: AuthorityTier,
    /// The lowest sensitivity any turn from this client can carry.
    pub min_sensitivity: SensitivityTier,
}

impl McpTrust {
    /// An untrusted client: assistant authority at most, internal sensitivity at least.
    pub const UNTRUSTED_CLIENT: Self = Self {
        max_authority: AuthorityTier::Assistant,
        min_sensitivity: SensitivityTier::Internal,
    };

    /// A client the host fully controls, such as the user's own tooling: system authority.
    pub const TRUSTED_HOST: Self = Self {
        max_authority: AuthorityTier::System,
        min_sensitivity: SensitivityTier::Internal,
    };
}

impl Default for McpTrust {
    fn default() -> Self {
        Self::UNTRUSTED_CLIENT
    }
}

/// MCP JSON-RPC 2.0 server backed by an async `ContextSession`.
pub struct McpServer<S> {
    pub session: Arc<ContextSession<S>>,
    pub server_name: String,
    pub server_version: String,
    pub default_branch: BranchId,
    trust: McpTrust,
    max_line_bytes: usize,
    initialized: AtomicBool,
}

impl<S: BlobStore + RefStore + FtsIndex + 'static> McpServer<S> {
    pub fn new(session: Arc<ContextSession<S>>) -> Self {
        Self {
            session,
            server_name: "compressllm-compressllm-mcp".to_owned(),
            server_version: env!("CARGO_PKG_VERSION").to_owned(),
            default_branch: BranchId::MAIN,
            trust: McpTrust::default(),
            max_line_bytes: DEFAULT_MAX_LINE_BYTES,
            initialized: AtomicBool::new(false),
        }
    }

    pub fn with_metadata(
        mut self,
        name: impl Into<String>,
        version: impl Into<String>,
        branch: BranchId,
    ) -> Self {
        self.server_name = name.into();
        self.server_version = version.into();
        self.default_branch = branch;
        self
    }

    /// Sets how far the client is trusted. See [`McpTrust`].
    pub fn with_trust(mut self, trust: McpTrust) -> Self {
        self.trust = trust;
        self
    }

    /// Sets the longest accepted stdio line. Longer lines get an error response and are skipped.
    pub fn with_max_line_bytes(mut self, max: usize) -> Self {
        self.max_line_bytes = max.max(1024);
        self
    }

    pub fn trust(&self) -> McpTrust {
        self.trust
    }

    pub fn is_initialized(&self) -> bool {
        self.initialized.load(Ordering::Acquire)
    }

    /// The tools this server lists and accepts: those of the surface mode, minus the ones the
    /// client's trust cannot use.
    fn allowed_tools(&self) -> Vec<McpToolDescriptor> {
        let pin_usable = self.trust.max_authority.is_high_integrity();
        mcp_tool_descriptors(self.session.policy.surface_mode)
            .into_iter()
            .filter(|t| pin_usable || t.name != "ctx_pin")
            .collect()
    }

    fn tool_is_allowed(&self, name: &str) -> bool {
        self.allowed_tools().iter().any(|t| t.name == name)
    }

    /// Serves newline-delimited JSON-RPC 2.0 frames over arbitrary async streams
    /// (stdio in production, `tokio::io::duplex` in tests).
    ///
    /// A line longer than the limit gets an invalid-request error and is skipped without being
    /// buffered. A line may also hold a JSON-RPC batch (an array of requests).
    pub async fn serve_io<R, W>(&self, reader: R, mut writer: W) -> Result<(), McpError>
    where
        R: AsyncRead + Unpin,
        W: AsyncWrite + Unpin,
    {
        let mut reader = BufReader::new(reader);
        let mut line = Vec::new();
        loop {
            line.clear();
            let reply = match read_bounded_line(&mut reader, self.max_line_bytes, &mut line).await?
            {
                LineRead::Eof => break,
                LineRead::TooLong => Some(encode(&JsonRpcResponse::err(
                    Value::Null,
                    JSONRPC_INVALID_REQUEST,
                    format!("message exceeds {} bytes", self.max_line_bytes),
                    None,
                ))?),
                LineRead::Line => match std::str::from_utf8(&line) {
                    Ok(text) if text.trim().is_empty() => None,
                    Ok(text) => self.handle_frame(text.trim()).await,
                    Err(_) => Some(encode(&JsonRpcResponse::err(
                        Value::Null,
                        JSONRPC_PARSE_ERROR,
                        "parse error: message is not valid UTF-8",
                        None,
                    ))?),
                },
            };
            if let Some(encoded) = reply {
                writer.write_all(encoded.as_bytes()).await?;
                writer.write_all(b"\n").await?;
                writer.flush().await?;
            }
        }
        Ok(())
    }

    /// Handles one frame, which is a single JSON-RPC message or a batch, and returns the encoded
    /// reply, or `None` when nothing is owed (notifications, client responses).
    pub async fn handle_frame(&self, frame: &str) -> Option<String> {
        let parsed: Value = match serde_json::from_str(frame) {
            Ok(v) => v,
            Err(e) => {
                return encode(&JsonRpcResponse::err(
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    format!("parse error: {e}"),
                    None,
                ))
                .ok();
            }
        };
        match parsed {
            Value::Array(items) => {
                if items.is_empty() {
                    return encode(&JsonRpcResponse::err(
                        Value::Null,
                        JSONRPC_INVALID_REQUEST,
                        "empty batch",
                        None,
                    ))
                    .ok();
                }
                let mut replies = Vec::new();
                for item in items {
                    if let Some(resp) = self.handle_value(item).await {
                        replies.push(resp);
                    }
                }
                if replies.is_empty() {
                    None
                } else {
                    serde_json::to_string(&replies).ok()
                }
            }
            other => {
                let resp = self.handle_value(other).await?;
                encode(&resp).ok()
            }
        }
    }

    /// Handles one decoded message. Responses from the client (no `method`) are ignored.
    async fn handle_value(&self, value: Value) -> Option<JsonRpcResponse> {
        if let Value::Object(map) = &value
            && !map.contains_key("method")
            && (map.contains_key("result") || map.contains_key("error"))
        {
            return None;
        }
        let req: JsonRpcRequest = match serde_json::from_value(value) {
            Ok(r) => r,
            Err(e) => {
                return Some(JsonRpcResponse::err(
                    Value::Null,
                    JSONRPC_INVALID_REQUEST,
                    format!("invalid request: {e}"),
                    None,
                ));
            }
        };
        if req.jsonrpc != "2.0" {
            let id = req.id.unwrap_or(Value::Null);
            return Some(JsonRpcResponse::err(
                id,
                JSONRPC_INVALID_REQUEST,
                "jsonrpc must equal \"2.0\"",
                None,
            ));
        }
        self.handle_request(req).await
    }

    pub async fn handle_json_line(&self, line: &str) -> Option<JsonRpcResponse> {
        let value: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                return Some(JsonRpcResponse::err(
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    format!("parse error: {e}"),
                    None,
                ));
            }
        };
        self.handle_value(value).await
    }

    pub async fn handle_request(&self, req: JsonRpcRequest) -> Option<JsonRpcResponse> {
        let is_notification = req.id.is_none();
        let id = req.id.clone().unwrap_or(Value::Null);

        let pre_init_ok = matches!(req.method.as_str(), "initialize" | "ping")
            || req.method.starts_with("notifications/");
        if !pre_init_ok && !self.is_initialized() {
            if is_notification {
                return None;
            }
            return Some(JsonRpcResponse::err(
                id,
                JSONRPC_SERVER_NOT_INITIALIZED,
                "server not initialized: send `initialize` first",
                None,
            ));
        }

        match req.method.as_str() {
            "notifications/initialized" | "notifications/cancelled" => None,
            "initialize" => {
                self.initialized.store(true, Ordering::Release);
                if is_notification {
                    return None;
                }
                Some(JsonRpcResponse::ok(
                    id,
                    json!({
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {
                            "tools": { "listChanged": false },
                            "resources": { "subscribe": false, "listChanged": false }
                        },
                        "serverInfo": {
                            "name": self.server_name,
                            "version": self.server_version
                        }
                    }),
                ))
            }
            "ping" => {
                if is_notification {
                    return None;
                }
                Some(JsonRpcResponse::ok(id, json!({})))
            }
            "tools/list" => {
                if is_notification {
                    return None;
                }
                Some(JsonRpcResponse::ok(
                    id,
                    json!({ "tools": self.allowed_tools() }),
                ))
            }
            "tools/call" => {
                if is_notification {
                    return None;
                }
                let params_val = req.params.unwrap_or(Value::Null);
                let params: ToolCallParams = match serde_json::from_value(params_val) {
                    Ok(p) => p,
                    Err(e) => {
                        return Some(JsonRpcResponse::err(
                            id,
                            JSONRPC_INVALID_PARAMS,
                            format!("invalid tools/call params: {e}"),
                            None,
                        ));
                    }
                };
                Some(self.dispatch_tool_call(id, params).await)
            }
            "resources/list" => {
                if is_notification {
                    return None;
                }
                match self.list_resources().await {
                    Ok(resources) => {
                        Some(JsonRpcResponse::ok(id, json!({ "resources": resources })))
                    }
                    Err(e) => {
                        warn!(error = %e, "resources/list failed");
                        Some(JsonRpcResponse::err(
                            id,
                            JSONRPC_INTERNAL_ERROR,
                            "failed to list resources",
                            None,
                        ))
                    }
                }
            }
            "resources/read" => {
                if is_notification {
                    return None;
                }
                let params_val = req.params.unwrap_or(Value::Null);
                let params: ResourceReadParams = match serde_json::from_value(params_val) {
                    Ok(p) => p,
                    Err(e) => {
                        return Some(JsonRpcResponse::err(
                            id,
                            JSONRPC_INVALID_PARAMS,
                            format!("invalid resources/read params: {e}"),
                            None,
                        ));
                    }
                };
                match self.read_resource(&params.uri).await {
                    Ok(contents) => Some(JsonRpcResponse::ok(id, json!({ "contents": contents }))),
                    Err(msg) => Some(JsonRpcResponse::err(id, JSONRPC_INVALID_PARAMS, msg, None)),
                }
            }
            other => {
                if is_notification {
                    return None;
                }
                Some(JsonRpcResponse::err(
                    id,
                    JSONRPC_METHOD_NOT_FOUND,
                    format!("method not found: {other}"),
                    None,
                ))
            }
        }
    }

    /// Resolves an authority argument. A missing one gives `default`; an unknown one is an error.
    /// The result never exceeds the client's trust. The flag says whether it was lowered.
    fn authority_arg(
        &self,
        raw: Option<&str>,
        default: AuthorityTier,
    ) -> Result<(AuthorityTier, bool), String> {
        let wanted = match raw {
            None => default,
            Some(r) => parse_authority(r).ok_or_else(|| {
                format!(
                    "unknown authority {r:?}; expected untrusted, tool, assistant, user or system"
                )
            })?,
        };
        let allowed = wanted.min(self.trust.max_authority);
        Ok((allowed, allowed < wanted))
    }

    /// Resolves a sensitivity argument. A missing one gives the trust floor; an unknown one is an
    /// error. The result is never below the floor.
    fn sensitivity_arg(&self, raw: Option<&str>) -> Result<SensitivityTier, String> {
        let wanted = match raw {
            None => self.trust.min_sensitivity,
            Some(r) => parse_sensitivity(r).ok_or_else(|| {
                format!(
                    "unknown sensitivity {r:?}; expected public, internal, confidential or restricted"
                )
            })?,
        };
        Ok(wanted.join(self.trust.min_sensitivity))
    }

    async fn dispatch_tool_call(&self, id: Value, params: ToolCallParams) -> JsonRpcResponse {
        if !self.tool_is_allowed(&params.name) {
            return JsonRpcResponse::err(
                id,
                JSONRPC_METHOD_NOT_FOUND,
                format!("unknown tool: {}", params.name),
                None,
            );
        }
        let tool = params.name.as_str();
        match tool {
            "recall" => {
                let args: RecallArgs = match serde_json::from_value(params.arguments) {
                    Ok(a) => a,
                    Err(e) => {
                        return JsonRpcResponse::err(
                            id,
                            JSONRPC_INVALID_PARAMS,
                            format!("invalid recall args: {e}"),
                            None,
                        );
                    }
                };
                match self.session.execute_recall(self.default_branch, args).await {
                    Ok(text) => JsonRpcResponse::ok(id, text_tool_result(text, false)),
                    Err(e) => tool_failure(id, tool, &e),
                }
            }
            "ctx_read" => {
                let args: CtxReadArgs = match serde_json::from_value(params.arguments) {
                    Ok(a) => a,
                    Err(e) => {
                        return JsonRpcResponse::err(
                            id,
                            JSONRPC_INVALID_PARAMS,
                            format!("invalid ctx_read args: {e}"),
                            None,
                        );
                    }
                };
                match self
                    .session
                    .execute_ctx_read(self.default_branch, args)
                    .await
                {
                    Ok(text) => JsonRpcResponse::ok(id, text_tool_result(text, false)),
                    Err(e) => tool_failure(id, tool, &e),
                }
            }
            "ctx_search" => {
                let args = match parse_ctx_search_args(params.arguments) {
                    Ok(a) => a,
                    Err(msg) => {
                        return JsonRpcResponse::err(id, JSONRPC_INVALID_PARAMS, msg, None);
                    }
                };
                match self
                    .session
                    .execute_ctx_search(self.default_branch, args)
                    .await
                {
                    Ok(text) => JsonRpcResponse::ok(id, text_tool_result(text, false)),
                    Err(e) => tool_failure(id, tool, &e),
                }
            }
            "ctx_promote" => {
                let args: CtxPromoteArgs = match serde_json::from_value(params.arguments) {
                    Ok(a) => a,
                    Err(e) => {
                        return JsonRpcResponse::err(
                            id,
                            JSONRPC_INVALID_PARAMS,
                            format!("invalid ctx_promote args: {e}"),
                            None,
                        );
                    }
                };
                let handle = match HandleId::parse_rendered(&args.ref_id) {
                    Some(h) => h,
                    None => {
                        return JsonRpcResponse::ok(
                            id,
                            text_tool_result(
                                format!("invalid handle ref_id: {}", args.ref_id),
                                true,
                            ),
                        );
                    }
                };
                let target_scope = match parse_scope_label(&args.target_scope) {
                    Ok(s) => s,
                    Err(msg) => return JsonRpcResponse::err(id, JSONRPC_INVALID_PARAMS, msg, None),
                };
                let (caller_authority, _) =
                    match self.authority_arg(args.authority.as_deref(), AuthorityTier::User) {
                        Ok(a) => a,
                        Err(msg) => {
                            return JsonRpcResponse::err(id, JSONRPC_INVALID_PARAMS, msg, None);
                        }
                    };
                let ts = self.session.now_ns();
                match self
                    .session
                    .promote_handle(
                        self.default_branch,
                        handle,
                        target_scope,
                        caller_authority,
                        args.reason,
                        ts,
                    )
                    .await
                {
                    Ok(fact) => JsonRpcResponse::ok(
                        id,
                        text_tool_result(
                            format!("Promoted {} to scope {:?}", fact.fact_id, fact.scope),
                            false,
                        ),
                    ),
                    Err(e) => tool_failure(id, tool, &e),
                }
            }
            "ctx_ingest" => {
                let args: CtxIngestArgs = match serde_json::from_value(params.arguments) {
                    Ok(a) => a,
                    Err(e) => {
                        return JsonRpcResponse::err(
                            id,
                            JSONRPC_INVALID_PARAMS,
                            format!("invalid ctx_ingest args: {e}"),
                            None,
                        );
                    }
                };
                let role = match parse_role(&args.role) {
                    Some(r) => r,
                    None => {
                        return JsonRpcResponse::err(
                            id,
                            JSONRPC_INVALID_PARAMS,
                            format!("unsupported role: {}", args.role),
                            None,
                        );
                    }
                };
                let (authority, clamped) = match self
                    .authority_arg(args.authority.as_deref(), default_authority_for_role(role))
                {
                    Ok(a) => a,
                    Err(msg) => return JsonRpcResponse::err(id, JSONRPC_INVALID_PARAMS, msg, None),
                };
                let sensitivity = match self.sensitivity_arg(args.sensitivity.as_deref()) {
                    Ok(s) => s,
                    Err(msg) => return JsonRpcResponse::err(id, JSONRPC_INVALID_PARAMS, msg, None),
                };
                let entities: SmallVec<[EntityId; 4]> =
                    args.entities.into_iter().map(EntityId::Resource).collect();
                let kind = if role == TurnRole::Tool {
                    BlobKind::ToolPair {
                        tool_name: "mcp_tool".to_owned(),
                    }
                } else {
                    BlobKind::TurnText
                };
                let ts = self.session.now_ns();
                match self
                    .session
                    .ingest_turn(
                        self.default_branch,
                        role,
                        authority,
                        sensitivity,
                        kind,
                        args.content.into_bytes(),
                        entities,
                        ts,
                    )
                    .await
                {
                    Ok(()) => {
                        let root = {
                            let k = self.session.kernel.lock().await;
                            k.canonical_root_hash(self.default_branch)
                                .map(|r| hex::encode(r.0))
                                .unwrap_or_default()
                        };
                        let note = if clamped {
                            format!("; authority limited to {authority:?} for this client")
                        } else {
                            String::new()
                        };
                        JsonRpcResponse::ok(
                            id,
                            text_tool_result(format!("ingested (root_hash={root}{note})"), false),
                        )
                    }
                    Err(e) => tool_failure(id, tool, &e),
                }
            }
            "ctx_pin" => {
                let args: CtxPinArgs = match serde_json::from_value(params.arguments) {
                    Ok(a) => a,
                    Err(e) => {
                        return JsonRpcResponse::err(
                            id,
                            JSONRPC_INVALID_PARAMS,
                            format!("invalid ctx_pin args: {e}"),
                            None,
                        );
                    }
                };
                let (authority, _) =
                    match self.authority_arg(args.authority.as_deref(), AuthorityTier::User) {
                        Ok(a) => a,
                        Err(msg) => {
                            return JsonRpcResponse::err(id, JSONRPC_INVALID_PARAMS, msg, None);
                        }
                    };
                let sensitivity = match self.sensitivity_arg(args.sensitivity.as_deref()) {
                    Ok(s) => s,
                    Err(msg) => return JsonRpcResponse::err(id, JSONRPC_INVALID_PARAMS, msg, None),
                };
                let ts = self.session.now_ns();
                match self
                    .session
                    .pin_constraint(
                        self.default_branch,
                        authority,
                        sensitivity,
                        args.text,
                        args.supersede_id.map(ConstraintId),
                        ts,
                    )
                    .await
                {
                    Ok(()) => JsonRpcResponse::ok(id, text_tool_result("pinned constraint", false)),
                    Err(e) => tool_failure(id, tool, &e),
                }
            }
            "ctx_stats" => {
                let metrics = self.session.metrics_snapshot().await;
                let (turn_seq, handle_count, root_hex) = {
                    let k = self.session.kernel.lock().await;
                    let b = k.branch(self.default_branch);
                    match b {
                        Ok(branch) => (
                            branch.turn_seq(),
                            branch.handles().len(),
                            hex::encode(branch.canonical_root_hash(&k.config().tenant).0),
                        ),
                        Err(_) => (0, 0, String::new()),
                    }
                };
                let body = json!({
                    "turn_seq": turn_seq,
                    "handle_count": handle_count,
                    "root_hash": root_hex,
                    "metrics": metrics,
                });
                JsonRpcResponse::ok(
                    id,
                    text_tool_result(
                        serde_json::to_string_pretty(&body).unwrap_or_default(),
                        false,
                    ),
                )
            }
            unknown => JsonRpcResponse::err(
                id,
                JSONRPC_METHOD_NOT_FOUND,
                format!("unknown tool: {unknown}"),
                None,
            ),
        }
    }

    async fn list_resources(&self) -> Result<Vec<Value>, McpError> {
        let mut resources = vec![
            json!({
                "uri": "ctx://session/metrics",
                "name": "Session Metrics",
                "mimeType": "application/json"
            }),
            json!({
                "uri": "ctx://session/constraints",
                "name": "Active High-Integrity Constraints",
                "mimeType": "text/plain"
            }),
            json!({
                "uri": "ctx://session/assembled",
                "name": "Assembled Provider Prompt",
                "mimeType": "application/json"
            }),
        ];

        let handles: Vec<HandleId> = {
            let k = self.session.kernel.lock().await;
            let b = k.branch(self.default_branch)?;
            b.handles().iter().map(|(h, _)| *h).collect()
        };

        for h in handles {
            resources.push(json!({
                "uri": format!("ctx://handle/{}", h.seq),
                "name": format!("Archived Handle {h}"),
                "mimeType": "text/plain"
            }));
        }

        Ok(resources)
    }

    async fn read_resource(&self, uri: &str) -> Result<Vec<Value>, String> {
        match uri {
            "ctx://session/metrics" => {
                let metrics = self.session.metrics_snapshot().await;
                let text = serde_json::to_string_pretty(&metrics).map_err(internal_text)?;
                Ok(vec![json!({
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": text
                })])
            }
            "ctx://session/constraints" => {
                let text = {
                    let k = self.session.kernel.lock().await;
                    let b = k.branch(self.default_branch).map_err(internal_text)?;
                    let active: Vec<String> = b
                        .constraints()
                        .active_constraints()
                        .map(|c| format!("[c{}] {}", c.constraint_id.0, c.text))
                        .collect();
                    active.join("\n")
                };
                Ok(vec![json!({
                    "uri": uri,
                    "mimeType": "text/plain",
                    "text": text
                })])
            }
            "ctx://session/assembled" => {
                let rendered = self
                    .session
                    .assemble_for_provider(self.default_branch, None)
                    .await
                    .map_err(|e| runtime_error_text(&e))?;
                let text =
                    serde_json::to_string_pretty(&rendered.assembled).map_err(internal_text)?;
                Ok(vec![json!({
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": text
                })])
            }
            other if other.starts_with("ctx://handle/") => {
                let raw = other.trim_start_matches("ctx://handle/");
                let normalized = if raw.starts_with('#') {
                    raw.to_owned()
                } else {
                    format!("#{raw}")
                };
                let text = self
                    .session
                    .execute_recall(
                        self.default_branch,
                        RecallArgs {
                            target: normalized,
                            query: None,
                            page: Some(1),
                        },
                    )
                    .await
                    .map_err(|e| runtime_error_text(&e))?;
                Ok(vec![json!({
                    "uri": uri,
                    "mimeType": "text/plain",
                    "text": text
                })])
            }
            _ => Err(format!("unknown resource URI: {uri}")),
        }
    }
}

enum LineRead {
    Eof,
    Line,
    TooLong,
}

/// Reads one `\n`-terminated line into `buf` without ever holding more than `max` bytes.
/// An over-long line is consumed up to its newline and reported as `TooLong`.
async fn read_bounded_line<R: AsyncBufRead + Unpin>(
    reader: &mut R,
    max: usize,
    buf: &mut Vec<u8>,
) -> io::Result<LineRead> {
    let mut too_long = false;
    let mut saw_any = false;
    loop {
        let chunk = reader.fill_buf().await?;
        if chunk.is_empty() {
            return Ok(if too_long {
                LineRead::TooLong
            } else if saw_any {
                LineRead::Line
            } else {
                LineRead::Eof
            });
        }
        saw_any = true;
        let newline = chunk.iter().position(|b| *b == b'\n');
        let take = newline.map_or(chunk.len(), |p| p + 1);
        if !too_long {
            if buf.len() + take > max + 1 {
                too_long = true;
                buf.clear();
            } else {
                buf.extend_from_slice(&chunk[..take]);
            }
        }
        reader.consume(take);
        if newline.is_some() {
            return Ok(if too_long {
                LineRead::TooLong
            } else {
                LineRead::Line
            });
        }
    }
}

fn encode(resp: &JsonRpcResponse) -> Result<String, McpError> {
    Ok(serde_json::to_string(resp)?)
}

/// What a client may be told about a failed tool call. The full error goes to the log.
fn runtime_error_text(e: &RuntimeError) -> String {
    match e {
        RuntimeError::Core(KernelError::DanglingHandle(_) | KernelError::UnknownBlob(_)) => {
            "unknown or expired handle".to_owned()
        }
        RuntimeError::Core(KernelError::AuthorityViolation(_)) => {
            "this client's authority does not permit that action".to_owned()
        }
        RuntimeError::Core(KernelError::SensitivityEgressViolation { .. }) => {
            "blocked by the data sensitivity policy".to_owned()
        }
        RuntimeError::PromotionDenied(_) => "promotion denied".to_owned(),
        RuntimeError::InvalidToolCall(_) => "invalid tool call arguments".to_owned(),
        other => {
            warn!(error = %other, "tool call failed");
            "internal error; see the server log".to_owned()
        }
    }
}

fn internal_text(e: impl std::fmt::Display) -> String {
    warn!(error = %e, "resource read failed");
    "internal error; see the server log".to_owned()
}

fn tool_failure(id: Value, tool: &str, e: &RuntimeError) -> JsonRpcResponse {
    warn!(tool, error = %e, "tool call returned an error");
    JsonRpcResponse::ok(id, text_tool_result(runtime_error_text(e), true))
}

fn parse_ctx_search_args(val: Value) -> Result<CtxSearchArgs, String> {
    let query = val
        .get("query")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing required string field `query`".to_owned())?
        .to_owned();
    let count_only = val.get("count_only").and_then(|v| v.as_bool());
    let scope = match val.get("scope") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => match s.as_str() {
            "session" => Some(Scope::Session),
            "project" => Some(Scope::Project("default".to_owned())),
            "user" => Some(Scope::User("default".to_owned())),
            other => Some(parse_scope_label(other)?),
        },
        Some(other) => Some(
            serde_json::from_value::<Scope>(other.clone())
                .map_err(|_| "invalid `scope` value".to_owned())?,
        ),
    };
    Ok(CtxSearchArgs {
        query,
        scope,
        count_only,
    })
}

fn parse_scope_label(raw: &str) -> Result<Scope, String> {
    let trimmed = raw.trim();
    if trimmed == "session" {
        Ok(Scope::Session)
    } else if trimmed == "project" {
        Ok(Scope::Project("default".to_owned()))
    } else if let Some(name) = trimmed.strip_prefix("project:") {
        Ok(Scope::Project(name.to_owned()))
    } else if trimmed == "user" {
        Ok(Scope::User("default".to_owned()))
    } else if let Some(name) = trimmed.strip_prefix("user:") {
        Ok(Scope::User(name.to_owned()))
    } else {
        Err(format!("invalid scope label: {raw}"))
    }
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

fn parse_authority(raw: &str) -> Option<AuthorityTier> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "untrusted" | "external" => Some(AuthorityTier::UntrustedExternal),
        "tool" | "tool_output" => Some(AuthorityTier::ToolOutput),
        "assistant" => Some(AuthorityTier::Assistant),
        "user" => Some(AuthorityTier::User),
        "system" => Some(AuthorityTier::System),
        _ => None,
    }
}

fn parse_sensitivity(raw: &str) -> Option<SensitivityTier> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "public" => Some(SensitivityTier::Public),
        "internal" => Some(SensitivityTier::Internal),
        "confidential" => Some(SensitivityTier::Confidential),
        "restricted" => Some(SensitivityTier::Restricted),
        _ => None,
    }
}
