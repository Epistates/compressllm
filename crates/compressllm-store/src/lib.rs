#![forbid(unsafe_code)]

//! Persistence layer for **CompressLLM vNext**:
//! tenant-isolated content-addressed blobs (`XChaCha20Poly1305` per-blob crypto-shredding),
//! atomic CAS `BranchHead`s, mark-and-sweep GC with `LegalHold`, `<10ms` SQLite FTS5 `ctx_query`,
//! canonical wire compatibility verification, and optional Git fast-import auditing.
//!
//! The crate root re-exports the stores, their traits and the key file helpers. The crypto
//! primitives, the Git exporter and the query-fusion helpers are public under their modules.

pub mod crypto;
pub mod error;
pub mod git_export;
pub mod keyfile;
pub mod memory;
pub mod sqlite;
pub mod traits;
pub mod wire_compat;

pub use error::StoreError;
pub use keyfile::{default_key_path, generate_tenant_key, load_or_create_tenant_key};
pub use memory::InMemoryStore;
pub use sqlite::SqliteStore;
pub use traits::{
    BlobStore, BranchHeadRecord, CtxQueryRequest, CtxQueryResult, DurabilityMode, FtsIndex,
    GcStats, QueryMatch, QueryMode, RefStore, StateStats, StoredNode,
};
