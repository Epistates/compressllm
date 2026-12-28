use std::collections::BTreeMap;
use std::ops::Range;

use async_trait::async_trait;
use bytes::Bytes;
use compressllm_core::{
    AtomId, BlobId, BlobKind, BranchId, RedactionReason, RetentionPolicy, RootHash, SourceSpan,
    TenantKey, segment::LogicalAtom,
};
use serde::{Deserialize, Serialize};

use crate::error::StoreError;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DurabilityMode {
    #[default]
    StrictFsync,
    Normal,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchHeadRecord {
    pub branch_id: BranchId,
    pub root_hash: RootHash,
    pub retention: RetentionPolicy,
    pub expires_at_ns: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredNode {
    pub node_hash: [u8; 32],
    pub canonical_bytes: Vec<u8>,
    pub child_hashes: Vec<[u8; 32]>,
    pub blob_refs: Vec<BlobId>,
}

/// Size of the persisted session state, for monitoring and bounded-growth tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateStats {
    pub nodes: u64,
    pub node_bytes: u64,
    pub log_entries: u64,
    pub log_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GcStats {
    pub swept_blobs: usize,
    pub swept_nodes: usize,
    pub protected_legal_hold_roots: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum QueryMode {
    Bm25 {
        text: String,
    },
    Regex {
        pattern: String,
    },
    ExactSubstring {
        needle: String,
        case_sensitive: bool,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CtxQueryRequest {
    pub branch_id: BranchId,
    pub mode: QueryMode,
    pub max_samples: usize,
    pub page_token_limit: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryMatch {
    pub blob_id: BlobId,
    pub atom_id: AtomId,
    pub turn_seq: u64,
    pub span: SourceSpan,
    pub excerpt: String,
    pub score_bps: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CtxQueryResult {
    pub total_matches: usize,
    pub matched_blobs: usize,
    pub per_turn_counts: BTreeMap<u64, u32>,
    pub samples: Vec<QueryMatch>,
    pub truncated: bool,
}

#[async_trait]
pub trait BlobStore: Send + Sync {
    async fn put_blob(
        &self,
        tenant: &TenantKey,
        kind: &BlobKind,
        bytes: &[u8],
        created_at_ns: u64,
    ) -> Result<BlobId, StoreError>;

    async fn get_blob(&self, tenant: &TenantKey, id: BlobId) -> Result<Bytes, StoreError>;

    async fn get_blob_range(
        &self,
        tenant: &TenantKey,
        id: BlobId,
        range: Range<u64>,
    ) -> Result<Bytes, StoreError>;

    async fn is_redacted(&self, tenant: &TenantKey, id: BlobId) -> Result<bool, StoreError>;

    async fn redact_blob(
        &self,
        tenant: &TenantKey,
        id: BlobId,
        reason: RedactionReason,
    ) -> Result<(), StoreError>;

    async fn put_node(&self, tenant: &TenantKey, node: &StoredNode) -> Result<(), StoreError>;

    async fn get_node(
        &self,
        tenant: &TenantKey,
        node_hash: [u8; 32],
    ) -> Result<Option<StoredNode>, StoreError>;

    /// Deletes one node (for example a superseded snapshot). Deleting a missing node is a no-op.
    async fn delete_node(&self, tenant: &TenantKey, node_hash: [u8; 32]) -> Result<(), StoreError>;
}

#[async_trait]
pub trait RefStore: Send + Sync {
    async fn get_branch_head(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
    ) -> Result<Option<BranchHeadRecord>, StoreError>;

    async fn cas_branch_head(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
        expected: Option<RootHash>,
        next: BranchHeadRecord,
    ) -> Result<bool, StoreError>;

    async fn list_branch_heads(
        &self,
        tenant: &TenantKey,
    ) -> Result<Vec<BranchHeadRecord>, StoreError>;

    /// Mark-and-sweep GC. Expired heads (and their event logs) are dropped, then every node and blob
    /// unreachable from a remaining head is deleted, except blobs created within `grace_ns` of
    /// `now_ns`. The grace period protects blobs that were stored but are not yet referenced by a
    /// head. Nodes get no grace: write a node and move its head while no sweep runs.
    async fn gc_sweep_with_grace(
        &self,
        tenant: &TenantKey,
        now_ns: u64,
        grace_ns: u64,
    ) -> Result<GcStats, StoreError>;

    /// [`RefStore::gc_sweep_with_grace`] with no grace period.
    async fn gc_sweep(&self, tenant: &TenantKey, now_ns: u64) -> Result<GcStats, StoreError> {
        self.gc_sweep_with_grace(tenant, now_ns, 0).await
    }

    /// Appends one (already encrypted) record to the append-only event log `stream`.
    /// Writing the same `seq` again replaces the record.
    async fn append_log(
        &self,
        tenant: &TenantKey,
        stream: BranchId,
        seq: u64,
        record: &[u8],
    ) -> Result<(), StoreError>;

    /// Reads log records with `seq > after_seq` in ascending order.
    async fn read_log(
        &self,
        tenant: &TenantKey,
        stream: BranchId,
        after_seq: u64,
    ) -> Result<Vec<(u64, Vec<u8>)>, StoreError>;

    /// Deletes log records with `seq <= through_seq` and returns how many went.
    async fn prune_log(
        &self,
        tenant: &TenantKey,
        stream: BranchId,
        through_seq: u64,
    ) -> Result<usize, StoreError>;

    /// Counts persisted snapshot nodes and log records.
    async fn state_stats(&self, tenant: &TenantKey) -> Result<StateStats, StoreError>;

    async fn put_state_kv(
        &self,
        tenant: &TenantKey,
        key: &str,
        value: &[u8],
    ) -> Result<(), StoreError>;

    async fn get_state_kv(
        &self,
        tenant: &TenantKey,
        key: &str,
    ) -> Result<Option<Vec<u8>>, StoreError>;
}

/// What a proxy remembers about one client conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConversationRecord {
    /// The kernel branch that mirrors the conversation.
    pub branch_id: BranchId,
    /// When the conversation was last used, in nanoseconds on the caller's clock. Least recently
    /// used rows go first when the table is pruned.
    pub last_used_ns: u64,
    /// The caller's own state (which client messages are already in the branch). Stored encrypted.
    pub state: Vec<u8>,
}

/// A bounded table of conversations, keyed by an opaque string the caller derives from the client.
///
/// The key is stored only as a keyed hash, so a client's session id is not readable from the
/// database file, and `state` is encrypted under the tenant key.
#[async_trait]
pub trait ConversationStore: Send + Sync {
    /// Inserts or replaces the record for `key`.
    async fn put_conversation(
        &self,
        tenant: &TenantKey,
        key: &str,
        record: &ConversationRecord,
    ) -> Result<(), StoreError>;

    async fn get_conversation(
        &self,
        tenant: &TenantKey,
        key: &str,
    ) -> Result<Option<ConversationRecord>, StoreError>;

    /// Deleting a missing record is a no-op.
    async fn delete_conversation(&self, tenant: &TenantKey, key: &str) -> Result<(), StoreError>;

    async fn count_conversations(&self, tenant: &TenantKey) -> Result<usize, StoreError>;

    /// The kernel branch of every stored record (duplicates removed, ascending).
    async fn conversation_branches(&self, tenant: &TenantKey) -> Result<Vec<BranchId>, StoreError>;

    /// Deletes records last used before `older_than_ns`, then the least recently used records
    /// until at most `max_rows` remain. Returns the branch of each deleted record, so the caller
    /// can drop the branches that nothing else uses.
    async fn prune_conversations(
        &self,
        tenant: &TenantKey,
        max_rows: usize,
        older_than_ns: u64,
    ) -> Result<Vec<BranchId>, StoreError>;
}

#[async_trait]
pub trait FtsIndex: Send + Sync {
    async fn index_atoms(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
        turn_seq: u64,
        blob_id: BlobId,
        atoms: &[LogicalAtom],
    ) -> Result<(), StoreError>;

    async fn purge_blob_atoms(&self, tenant: &TenantKey, blob_id: BlobId)
    -> Result<(), StoreError>;

    /// Removes every indexed atom, embedding and entity row of one branch. Rows of the same blob
    /// under other branches stay. Call it when the kernel drops the branch.
    async fn purge_branch_index(
        &self,
        _tenant: &TenantKey,
        _branch_id: BranchId,
    ) -> Result<(), StoreError> {
        Ok(())
    }

    async fn ctx_query(
        &self,
        tenant: &TenantKey,
        req: &CtxQueryRequest,
    ) -> Result<CtxQueryResult, StoreError>;

    async fn get_turn_atoms(
        &self,
        _tenant: &TenantKey,
        _branch_id: BranchId,
        _turn_seqs: &[u64],
    ) -> Result<Vec<QueryMatch>, StoreError> {
        Ok(Vec::new())
    }

    async fn list_blob_atoms(
        &self,
        _tenant: &TenantKey,
        _branch_id: BranchId,
        _blob_id: BlobId,
    ) -> Result<Vec<QueryMatch>, StoreError> {
        Ok(Vec::new())
    }

    async fn list_branch_atoms_for_map(
        &self,
        _tenant: &TenantKey,
        _branch_id: BranchId,
        _max_atoms: usize,
    ) -> Result<Vec<QueryMatch>, StoreError> {
        Ok(Vec::new())
    }

    async fn index_atom_embeddings(
        &self,
        _tenant: &TenantKey,
        _branch_id: BranchId,
        _turn_seq: u64,
        _blob_id: BlobId,
        _embeddings: &[(AtomId, Vec<f32>)],
    ) -> Result<(), StoreError> {
        Ok(())
    }

    async fn list_unindexed_embedding_atoms(
        &self,
        _tenant: &TenantKey,
        _branch_id: BranchId,
        _limit: usize,
    ) -> Result<Vec<(u64, BlobId, AtomId, String)>, StoreError> {
        Ok(Vec::new())
    }

    async fn vector_query(
        &self,
        _tenant: &TenantKey,
        _branch_id: BranchId,
        _query_embedding: &[f32],
        _query_text: Option<&str>,
        _max_samples: usize,
    ) -> Result<Vec<QueryMatch>, StoreError> {
        Ok(Vec::new())
    }

    async fn ppr_related_turns(
        &self,
        _tenant: &TenantKey,
        _branch_id: BranchId,
        _seed_turns: &[u64],
        _seed_entities: &[String],
        _query_text: Option<&str>,
        _max_samples: usize,
    ) -> Result<Vec<QueryMatch>, StoreError> {
        Ok(Vec::new())
    }
}
