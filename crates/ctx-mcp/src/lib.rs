#![forbid(unsafe_code)]

//! MCP JSON-RPC 2.0 server and transparent local HTTP/1.1 API proxy (`/v1/messages`,
//! `/v1/chat/completions`, `/v1/responses`, `/health`) backed by `ConnectLlmProxyForwarder`
//! for **CompressLLM vNext**.

pub mod cli;
mod conversation;
mod http;
mod native;
pub mod protocol;
pub mod proxy;
pub mod server;
mod sse;
mod thinking;
#[cfg(feature = "connectllm")]
mod translate;

pub use conversation::Dialect;
pub use protocol::{
    JsonRpcError, JsonRpcRequest, JsonRpcResponse, MCP_PROTOCOL_VERSION, McpError,
    McpToolDescriptor, mcp_tool_descriptors,
};
#[cfg(feature = "connectllm")]
pub use proxy::ConnectLlmProxyForwarder;
pub use proxy::{
    LocalApiProxy, ProxyConfig, ProxyReply, ProxyUpstreamResponse, ProxyUpstreamStream,
    UpstreamForwarder,
};
pub use server::{DEFAULT_MAX_LINE_BYTES, McpServer, McpTrust};
pub use sse::synthesized_sse_frames;
pub use thinking::{PreservedThinking, model_has_preserved_thinking};
