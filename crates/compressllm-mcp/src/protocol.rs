use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use compressllm_runtime::{RuntimeError, SurfaceMode, tool_definitions};

pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

pub const JSONRPC_PARSE_ERROR: i64 = -32700;
pub const JSONRPC_INVALID_REQUEST: i64 = -32600;
pub const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
pub const JSONRPC_INVALID_PARAMS: i64 = -32602;
pub const JSONRPC_INTERNAL_ERROR: i64 = -32603;
/// A request other than `initialize` or `ping` arrived before the handshake.
pub const JSONRPC_SERVER_NOT_INITIALIZED: i64 = -32002;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum McpError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("runtime error: {0}")]
    Runtime(#[from] RuntimeError),
    #[error("kernel error: {0}")]
    Kernel(#[from] compressllm_core::KernelError),
    #[error("HTTP protocol error: {0}")]
    Http(String),
    #[error("upstream forward error: {0}")]
    Upstream(String),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcRequest {
    pub jsonrpc: String,
    #[serde(default)]
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Option<Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcError {
    pub code: i64,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

impl JsonRpcResponse {
    pub fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: "2.0".to_owned(),
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn err(id: Value, code: i64, message: impl Into<String>, data: Option<Value>) -> Self {
        Self {
            jsonrpc: "2.0".to_owned(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
                data,
            }),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct McpToolDescriptor {
    pub name: String,
    pub description: String,
    #[serde(rename = "inputSchema")]
    pub input_schema: Value,
}

/// Converts `compressllm_runtime::tool_definitions(mode)` into MCP tool descriptors (`inputSchema`)
/// and attaches Mode 2 host management tools (`ctx_ingest`, `ctx_pin`, `ctx_stats`).
pub fn mcp_tool_descriptors(mode: SurfaceMode) -> Vec<McpToolDescriptor> {
    let mut tools: Vec<McpToolDescriptor> = tool_definitions(mode)
        .into_iter()
        .filter_map(|v| {
            let name = v.get("name")?.as_str()?.to_owned();
            let description = v.get("description")?.as_str()?.to_owned();
            let input_schema = v.get("input_schema")?.clone();
            Some(McpToolDescriptor {
                name,
                description,
                input_schema,
            })
        })
        .collect();

    if mode == SurfaceMode::Mode2ExtendedMcp {
        tools.push(McpToolDescriptor {
            name: "ctx_ingest".to_owned(),
            description: "Ingest a new turn or artifact into the active CompressLLM branch. The \
                server caps the authority at the level it trusts this client with and never \
                lowers sensitivity below its floor."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "role": { "type": "string", "enum": ["system", "user", "assistant", "tool"] },
                    "content": { "type": "string" },
                    "authority": { "type": "string", "enum": ["untrusted", "tool", "assistant", "user", "system"] },
                    "sensitivity": { "type": "string", "enum": ["public", "internal", "confidential", "restricted"] },
                    "entities": { "type": "array", "items": { "type": "string" } }
                },
                "required": ["role", "content"]
            }),
        });
        tools.push(McpToolDescriptor {
            name: "ctx_pin".to_owned(),
            description: "Pin a high-integrity system/user constraint into L-Pin.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "text": { "type": "string" },
                    "authority": { "type": "string", "enum": ["user", "system"] },
                    "sensitivity": { "type": "string", "enum": ["public", "internal", "confidential", "restricted"] },
                    "supersede_id": { "type": "integer", "minimum": 1 }
                },
                "required": ["text"]
            }),
        });
        tools.push(McpToolDescriptor {
            name: "ctx_stats".to_owned(),
            description: "Inspect kernel metrics, token counts, and canonical branch root hash."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {}
            }),
        });
    }

    tools
}

pub fn text_tool_result(text: impl Into<String>, is_error: bool) -> Value {
    json!({
        "content": [
            {
                "type": "text",
                "text": text.into(),
            }
        ],
        "isError": is_error,
    })
}
