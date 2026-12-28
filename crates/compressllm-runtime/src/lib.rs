#![forbid(unsafe_code)]

//! Asynchronous runtime engine for **CompressLLM**:
//! concurrent optimistic-rebase `ContextSession`, provider KV-cache renderers (`Anthropic`,
//! `OpenAI`, `Gemini`, `vLLM`, and `ConnectLlmRenderer`), `KvCacheSimulator`, explicit scoped
//! cross-session memory, forensic byte-exact `TurnAuditRecord` replay, Mode 0/1a/1b/2 tool
//! surfaces, and 6 persona presets.
//!
//! The crate root re-exports what a host needs to run a session. The per-vendor renderers, the
//! tool argument types and the audit hash helper are public under their modules.

pub mod audit;
#[cfg(feature = "connectllm")]
pub mod connectllm_driver;
pub mod error;
mod persist;
pub mod personas;
pub mod providers;
pub mod scope;
pub mod session;
pub mod surface;

pub use audit::{AuditLog, MetricsSnapshot, RuntimeMetrics, TurnAuditRecord};
#[cfg(feature = "connectllm")]
pub use connectllm_driver::{
    ConnectLlmRenderer, ConnectLlmTurnOutcome, ContextOverflowInfo, ContextWindowSource,
    ResolvedModelInfo, budget_for_context_window, classify_context_overflow, resolve_model_info,
    resolve_model_info_from_env,
};
pub use error::RuntimeError;
pub use persist::PersistStats;
pub use personas::{PersistencePolicy, PersonaPreset, RuntimeConfig, RuntimePolicy};
pub use providers::{KvCacheSimulator, ProviderWireOutput, render_for_profile};
pub use scope::{PromotedFact, Scope, ScopeStore};
pub use session::{
    CachePolicy, ContextSession, ContextSessionBuilder, CtxMapResult, RenderedTurn,
    SubtrajectoryFoldResult,
};
pub use surface::{SurfaceMode, tool_definitions, tool_schema_hash};
