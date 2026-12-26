//! FFI, WASM-ready JSON bridge, C ABI (`ctx_ffi.h`), and thin Python/TypeScript wrappers
//! for **CompressLLM**.

#[forbid(unsafe_code)]
pub mod bridge;
pub mod c_abi;

pub use bridge::{
    BridgeCommand, BridgeConfig, BridgePendingJob, BridgeResponse, HandoffPlanner, HandoffTurn,
    SessionBridge,
};
pub use c_abi::{
    CtxSessionHandle, ctx_session_exec, ctx_session_free, ctx_session_new, ctx_string_free,
    ctx_version,
};
