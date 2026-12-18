use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::scope::Scope;

/// Selectable model-facing tool surfaces for Modes 0, 1a, 1b, and 2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum SurfaceMode {
    Mode0Transparent,
    Mode1aUnifiedRecall,
    #[default]
    Mode1bSplitReadSearch,
    Mode2ExtendedMcp,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallArgs {
    pub target: String,
    pub query: Option<String>,
    pub page: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CtxReadArgs {
    pub ref_id: String,
    pub page: Option<u32>,
    pub query: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CtxSearchArgs {
    pub query: String,
    pub scope: Option<Scope>,
    pub count_only: Option<bool>,
}

/// Returns JSON tool definitions for the selected `SurfaceMode`.
pub fn tool_definitions(mode: SurfaceMode) -> Vec<Value> {
    let recall_def = json!({
        "name": "recall",
        "description": "Retrieve paginated history by handle (#42), diff (#12..#42), entity timeline (entity:auth.rs), or search.",
        "input_schema": {
            "type": "object",
            "properties": {
                "target": { "type": "string" },
                "query": { "type": "string" },
                "page": { "type": "integer", "minimum": 1 }
            },
            "required": ["target"]
        }
    });

    let read_def = json!({
        "name": "ctx_read",
        "description": "Read/paginate a specific handle (#42) or diff (#12..#42).",
        "input_schema": {
            "type": "object",
            "properties": {
                "ref_id": { "type": "string" },
                "page": { "type": "integer", "minimum": 1 },
                "query": { "type": "string" }
            },
            "required": ["ref_id"]
        }
    });

    let search_def = json!({
        "name": "ctx_search",
        "description": "Exact keyword/regex search or global count across session or promoted project/user scopes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": { "type": "string" },
                "scope": { "type": "string", "enum": ["session", "project", "user"] },
                "count_only": { "type": "boolean" }
            },
            "required": ["query"]
        }
    });

    let promote_def = json!({
        "name": "ctx_promote",
        "description": "Explicitly promote a verified handle or fact to project or user cross-session scope.",
        "input_schema": {
            "type": "object",
            "properties": {
                "ref_id": { "type": "string" },
                "target_scope": { "type": "string" },
                "reason": { "type": "string" }
            },
            "required": ["ref_id", "target_scope", "reason"]
        }
    });

    match mode {
        SurfaceMode::Mode0Transparent => Vec::new(),
        SurfaceMode::Mode1aUnifiedRecall => vec![recall_def],
        SurfaceMode::Mode1bSplitReadSearch => vec![read_def, search_def],
        SurfaceMode::Mode2ExtendedMcp => vec![read_def, search_def, promote_def],
    }
}

/// Computes deterministic BLAKE3 hash of serialized tool schemas for KV-cache observability.
pub fn tool_schema_hash(mode: SurfaceMode) -> [u8; 32] {
    let defs = tool_definitions(mode);
    let bytes = serde_json::to_vec(&defs).unwrap_or_default();
    *blake3::hash(&bytes).as_bytes()
}
