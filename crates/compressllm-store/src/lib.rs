#![forbid(unsafe_code)]

//! Persistence layer for **CompressLLM**:
//! tenant-isolated content-addressed blobs (`XChaCha20Poly1305` per-blob crypto-shredding),
//! atomic CAS `BranchHead`s, mark-and-sweep GC with `LegalHold`, SQLite FTS5 `ctx_query`,
//! and optional Git fast-import auditing.
//!
//! The crate root re-exports the stores, their traits and the key file helpers. The crypto
//! primitives, the Git exporter and the query-fusion helpers are public under their modules.

pub mod crypto;
pub mod error;
pub mod git_export;
pub mod graph;
pub mod keyfile;
pub mod memory;
pub mod retrieval;
pub mod sqlite;
pub mod temporal;
pub mod traits;
pub mod vec_index;

pub use error::StoreError;
pub use graph::{DEFAULT_MAX_PPR_EDGES, SparsifiedGraphStats, SparsifyConfig, sparsify_entity_graph};
pub use keyfile::{default_key_path, generate_tenant_key, load_or_create_tenant_key};
pub use memory::InMemoryStore;
pub use retrieval::{
    CompactPackConfig, PackedContext, RetrievedTurn, WeightedRetrievalConfig,
    extract_entity_subqueries, pack_retrieved_turns, rank_temporal_candidates,
    rank_temporal_semantic_candidates,
};
pub use sqlite::{
    SqliteStore, fuse_rrf_lists, fuse_rrf_matches, fuse_weighted_rrf_lists,
    fuse_weighted_rrf_lists_with_k,
};
pub use temporal::{
    CalendarDate, TemporalWindow, parse_temporal_window, score_date_in_window,
};
pub use traits::{
    BlobStore, BranchHeadRecord, CtxQueryRequest, CtxQueryResult, DurabilityMode, FtsIndex,
    GcStats, QueryMatch, QueryMode, RefStore, StateStats, StoredNode,
};
pub use vec_index::{
    BRUTE_FORCE_THRESHOLD, BranchVectorIndex, VectorEntryKey, VectorQueryStats,
};
