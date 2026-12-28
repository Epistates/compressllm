use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::Range;
use std::sync::{Arc, RwLock};

use async_trait::async_trait;
use bytes::Bytes;
use compressllm_core::{
    AtomId, BlobId, BlobKind, BranchId, RedactionReason, RetentionPolicy, RootHash, TenantKey,
    segment::LogicalAtom, wire::CanonicalEncode, wire::hash_blob,
};
use regex::Regex;

use crate::crypto::{
    BlobDek, conversation_key_hash, decrypt_blob, decrypt_tenant_bytes, encrypt_blob,
    encrypt_tenant_bytes, tenant_namespace,
};
use crate::error::StoreError;
use crate::traits::{
    BlobStore, BranchHeadRecord, ConversationRecord, ConversationStore, CtxQueryRequest,
    CtxQueryResult, FtsIndex, GcStats, QueryMatch, QueryMode, RefStore, StateStats, StoredNode,
};

#[derive(Clone, Debug)]
struct BlobRecord {
    payload_enc: Vec<u8>,
    created_at_ns: u64,
    redacted_reason: Option<RedactionReason>,
}

#[derive(Clone, Debug)]
struct IndexedAtomRow {
    turn_seq: u64,
    blob_id: BlobId,
    atom: LogicalAtom,
}

type EmbeddingKey = ([u8; 32], BranchId, u64, BlobId, AtomId);
/// (tenant, key hash) to (branch, last used, state).
type ConversationMap = BTreeMap<([u8; 32], [u8; 32]), (BranchId, u64, Vec<u8>)>;
type TurnEntityMap = BTreeMap<([u8; 32], BranchId), Vec<(u64, BlobId, String)>>;

#[derive(Default)]
struct MemoryInner {
    blobs: BTreeMap<([u8; 32], BlobId), BlobRecord>,
    deks: BTreeMap<([u8; 32], BlobId), BlobDek>,
    nodes: BTreeMap<([u8; 32], [u8; 32]), StoredNode>,
    heads: BTreeMap<([u8; 32], BranchId), BranchHeadRecord>,
    atoms: BTreeMap<([u8; 32], BranchId), Vec<IndexedAtomRow>>,
    embeddings: BTreeMap<EmbeddingKey, (u64, Vec<f32>)>,
    turn_entities: TurnEntityMap,
    state_kv: BTreeMap<([u8; 32], String), Vec<u8>>,
    logs: BTreeMap<([u8; 32], BranchId), BTreeMap<u64, Vec<u8>>>,
    conversations: ConversationMap,
}

/// Thread-safe, tenant-isolated in-memory CAS, ref store, and query engine (tests, benchmarks, WASM hosts).
#[derive(Clone, Default)]
pub struct InMemoryStore {
    inner: Arc<RwLock<MemoryInner>>,
}

impl InMemoryStore {
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl BlobStore for InMemoryStore {
    async fn put_blob(
        &self,
        tenant: &TenantKey,
        kind: &BlobKind,
        bytes: &[u8],
        created_at_ns: u64,
    ) -> Result<BlobId, StoreError> {
        let ns = tenant_namespace(tenant);
        let id = hash_blob(tenant, &kind.to_canonical_bytes(), bytes);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        if let Some(rec) = guard.blobs.get_mut(&(ns, id)) {
            // A repeat put counts as fresh use, so GC's grace period protects it again.
            rec.created_at_ns = rec.created_at_ns.max(created_at_ns);
            return Ok(id);
        }
        let dek = BlobDek::generate();
        let payload_enc = encrypt_blob(&dek, &ns, &id, bytes)?;
        guard.deks.insert((ns, id), dek);
        guard.blobs.insert(
            (ns, id),
            BlobRecord {
                payload_enc,
                created_at_ns,
                redacted_reason: None,
            },
        );
        Ok(id)
    }

    async fn get_blob(&self, tenant: &TenantKey, id: BlobId) -> Result<Bytes, StoreError> {
        let ns = tenant_namespace(tenant);
        let guard = self
            .inner
            .read()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        let rec = guard
            .blobs
            .get(&(ns, id))
            .ok_or_else(|| StoreError::NotFound(format!("blob {id}")))?;
        if let Some(ref reason) = rec.redacted_reason {
            return Err(StoreError::Redacted {
                blob_id: id,
                reason: reason.clone(),
            });
        }
        let dek = guard
            .deks
            .get(&(ns, id))
            .ok_or_else(|| StoreError::CryptoError(format!("missing DEK for {id}")))?;
        let plain = decrypt_blob(dek, &ns, &id, &rec.payload_enc)?;
        Ok(Bytes::from(plain))
    }

    async fn get_blob_range(
        &self,
        tenant: &TenantKey,
        id: BlobId,
        range: Range<u64>,
    ) -> Result<Bytes, StoreError> {
        let full = self.get_blob(tenant, id).await?;
        let start = (range.start as usize).min(full.len());
        let end = (range.end as usize).min(full.len());
        if start > end {
            return Err(StoreError::NotFound(format!("invalid range {range:?}")));
        }
        Ok(full.slice(start..end))
    }

    async fn is_redacted(&self, tenant: &TenantKey, id: BlobId) -> Result<bool, StoreError> {
        let ns = tenant_namespace(tenant);
        let guard = self
            .inner
            .read()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        Ok(guard
            .blobs
            .get(&(ns, id))
            .is_some_and(|r| r.redacted_reason.is_some()))
    }

    async fn redact_blob(
        &self,
        tenant: &TenantKey,
        id: BlobId,
        reason: RedactionReason,
    ) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        guard.deks.remove(&(ns, id));
        if let Some(rec) = guard.blobs.get_mut(&(ns, id)) {
            rec.payload_enc.clear();
            rec.redacted_reason = Some(reason);
        }
        for ((row_ns, _), list) in guard.atoms.iter_mut() {
            if *row_ns == ns {
                list.retain(|row| row.blob_id != id);
            }
        }
        guard
            .embeddings
            .retain(|(row_ns, _, _, bid, _), _| !(*row_ns == ns && *bid == id));
        for ((row_ns, _), list) in guard.turn_entities.iter_mut() {
            if *row_ns == ns {
                list.retain(|(_, row_bid, _)| *row_bid != id);
            }
        }
        Ok(())
    }

    async fn put_node(&self, tenant: &TenantKey, node: &StoredNode) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        guard
            .nodes
            .entry((ns, node.node_hash))
            .or_insert_with(|| node.clone());
        Ok(())
    }

    async fn delete_node(&self, tenant: &TenantKey, node_hash: [u8; 32]) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        guard.nodes.remove(&(ns, node_hash));
        Ok(())
    }

    async fn get_node(
        &self,
        tenant: &TenantKey,
        node_hash: [u8; 32],
    ) -> Result<Option<StoredNode>, StoreError> {
        let ns = tenant_namespace(tenant);
        let guard = self
            .inner
            .read()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        Ok(guard.nodes.get(&(ns, node_hash)).cloned())
    }
}

#[async_trait]
impl RefStore for InMemoryStore {
    async fn get_branch_head(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
    ) -> Result<Option<BranchHeadRecord>, StoreError> {
        let ns = tenant_namespace(tenant);
        let guard = self
            .inner
            .read()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        Ok(guard.heads.get(&(ns, branch_id)).cloned())
    }

    async fn cas_branch_head(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
        expected: Option<RootHash>,
        next: BranchHeadRecord,
    ) -> Result<bool, StoreError> {
        let ns = tenant_namespace(tenant);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        let current = guard.heads.get(&(ns, branch_id)).map(|r| r.root_hash);
        if current != expected {
            return Ok(false);
        }
        guard.heads.insert((ns, branch_id), next);
        Ok(true)
    }

    async fn list_branch_heads(
        &self,
        tenant: &TenantKey,
    ) -> Result<Vec<BranchHeadRecord>, StoreError> {
        let ns = tenant_namespace(tenant);
        let guard = self
            .inner
            .read()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        Ok(guard
            .heads
            .iter()
            .filter(|((row_ns, _), _)| *row_ns == ns)
            .map(|(_, r)| r.clone())
            .collect())
    }

    async fn append_log(
        &self,
        tenant: &TenantKey,
        stream: BranchId,
        seq: u64,
        record: &[u8],
    ) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        guard
            .logs
            .entry((ns, stream))
            .or_default()
            .insert(seq, record.to_vec());
        Ok(())
    }

    async fn read_log(
        &self,
        tenant: &TenantKey,
        stream: BranchId,
        after_seq: u64,
    ) -> Result<Vec<(u64, Vec<u8>)>, StoreError> {
        let ns = tenant_namespace(tenant);
        let guard = self
            .inner
            .read()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        Ok(guard
            .logs
            .get(&(ns, stream))
            .map(|log| {
                log.range(after_seq.saturating_add(1)..)
                    .map(|(k, v)| (*k, v.clone()))
                    .collect()
            })
            .unwrap_or_default())
    }

    async fn prune_log(
        &self,
        tenant: &TenantKey,
        stream: BranchId,
        through_seq: u64,
    ) -> Result<usize, StoreError> {
        let ns = tenant_namespace(tenant);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        let Some(log) = guard.logs.get_mut(&(ns, stream)) else {
            return Ok(0);
        };
        let keep = log.split_off(&through_seq.saturating_add(1));
        let removed = log.len();
        *log = keep;
        Ok(removed)
    }

    async fn state_stats(&self, tenant: &TenantKey) -> Result<StateStats, StoreError> {
        let ns = tenant_namespace(tenant);
        let guard = self
            .inner
            .read()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        let mut stats = StateStats::default();
        for ((row_ns, _), n) in &guard.nodes {
            if *row_ns == ns {
                stats.nodes += 1;
                stats.node_bytes += n.canonical_bytes.len() as u64;
            }
        }
        for ((row_ns, _), log) in &guard.logs {
            if *row_ns == ns {
                stats.log_entries += log.len() as u64;
                stats.log_bytes += log.values().map(|v| v.len() as u64).sum::<u64>();
            }
        }
        Ok(stats)
    }

    async fn gc_sweep_with_grace(
        &self,
        tenant: &TenantKey,
        now_ns: u64,
        grace_ns: u64,
    ) -> Result<GcStats, StoreError> {
        let ns = tenant_namespace(tenant);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;

        let mut protected_legal_hold_roots = 0usize;
        let mut expired_branches = Vec::new();
        let mut queue = VecDeque::new();

        for ((row_ns, bid), rec) in &guard.heads {
            if *row_ns != ns {
                continue;
            }
            let is_legal_hold = matches!(rec.retention, RetentionPolicy::LegalHold { .. });
            let is_expired = !is_legal_hold && rec.expires_at_ns.is_some_and(|exp| exp <= now_ns);
            if is_expired {
                expired_branches.push(*bid);
            } else {
                if is_legal_hold {
                    protected_legal_hold_roots += 1;
                }
                queue.push_back(rec.root_hash.0);
            }
        }

        for bid in expired_branches {
            guard.heads.remove(&(ns, bid));
            guard.logs.remove(&(ns, bid));
            guard.atoms.remove(&(ns, bid));
            guard.turn_entities.remove(&(ns, bid));
            guard
                .embeddings
                .retain(|(row_ns, row_bid, _, _, _), _| !(*row_ns == ns && *row_bid == bid));
        }

        let mut live_nodes = BTreeSet::new();
        let mut live_blobs = BTreeSet::new();
        while let Some(nh) = queue.pop_front() {
            if !live_nodes.insert(nh) {
                continue;
            }
            if let Some(node) = guard.nodes.get(&(ns, nh)) {
                for b in &node.blob_refs {
                    live_blobs.insert(*b);
                }
                for ch in &node.child_hashes {
                    queue.push_back(*ch);
                }
            }
        }

        let young_after = now_ns.saturating_sub(grace_ns);
        let dead_blobs: Vec<BlobId> = guard
            .blobs
            .iter()
            .filter(|((row_ns, bid), rec)| {
                *row_ns == ns && !live_blobs.contains(bid) && rec.created_at_ns <= young_after
            })
            .map(|((_, bid), _)| *bid)
            .collect();
        let swept_blobs = dead_blobs.len();
        for bid in dead_blobs {
            guard.blobs.remove(&(ns, bid));
            guard.deks.remove(&(ns, bid));
            guard
                .embeddings
                .retain(|(row_ns, _, _, row_blob, _), _| !(*row_ns == ns && *row_blob == bid));
        }

        let dead_nodes: Vec<[u8; 32]> = guard
            .nodes
            .keys()
            .filter(|(row_ns, nh)| *row_ns == ns && !live_nodes.contains(nh))
            .map(|(_, nh)| *nh)
            .collect();
        let swept_nodes = dead_nodes.len();
        for nh in dead_nodes {
            guard.nodes.remove(&(ns, nh));
        }

        Ok(GcStats {
            swept_blobs,
            swept_nodes,
            protected_legal_hold_roots,
        })
    }

    async fn put_state_kv(
        &self,
        tenant: &TenantKey,
        key: &str,
        value: &[u8],
    ) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let enc = encrypt_tenant_bytes(tenant, key.as_bytes(), value)?;
        let mut guard = self
            .inner
            .write()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        guard.state_kv.insert((ns, key.to_owned()), enc);
        Ok(())
    }

    async fn get_state_kv(
        &self,
        tenant: &TenantKey,
        key: &str,
    ) -> Result<Option<Vec<u8>>, StoreError> {
        let ns = tenant_namespace(tenant);
        let enc_opt = {
            let guard = self
                .inner
                .read()
                .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
            guard.state_kv.get(&(ns, key.to_owned())).cloned()
        };
        enc_opt
            .map(|enc| decrypt_tenant_bytes(tenant, key.as_bytes(), &enc))
            .transpose()
    }
}

#[async_trait]
impl ConversationStore for InMemoryStore {
    async fn put_conversation(
        &self,
        tenant: &TenantKey,
        key: &str,
        record: &ConversationRecord,
    ) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let key_hash = conversation_key_hash(tenant, key);
        let enc = encrypt_tenant_bytes(tenant, &key_hash, &record.state)?;
        let mut guard = self
            .inner
            .write()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        guard
            .conversations
            .insert((ns, key_hash), (record.branch_id, record.last_used_ns, enc));
        Ok(())
    }

    async fn get_conversation(
        &self,
        tenant: &TenantKey,
        key: &str,
    ) -> Result<Option<ConversationRecord>, StoreError> {
        let ns = tenant_namespace(tenant);
        let key_hash = conversation_key_hash(tenant, key);
        let row = {
            let guard = self
                .inner
                .read()
                .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
            guard.conversations.get(&(ns, key_hash)).cloned()
        };
        row.map(|(branch_id, last_used_ns, enc)| {
            Ok(ConversationRecord {
                branch_id,
                last_used_ns,
                state: decrypt_tenant_bytes(tenant, &key_hash, &enc)?,
            })
        })
        .transpose()
    }

    async fn delete_conversation(&self, tenant: &TenantKey, key: &str) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let key_hash = conversation_key_hash(tenant, key);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        guard.conversations.remove(&(ns, key_hash));
        Ok(())
    }

    async fn count_conversations(&self, tenant: &TenantKey) -> Result<usize, StoreError> {
        let ns = tenant_namespace(tenant);
        let guard = self
            .inner
            .read()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        Ok(guard.conversations.keys().filter(|(n, _)| *n == ns).count())
    }

    async fn conversation_branches(&self, tenant: &TenantKey) -> Result<Vec<BranchId>, StoreError> {
        let ns = tenant_namespace(tenant);
        let guard = self
            .inner
            .read()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        let branches: BTreeSet<BranchId> = guard
            .conversations
            .iter()
            .filter(|((n, _), _)| *n == ns)
            .map(|(_, (branch, _, _))| *branch)
            .collect();
        Ok(branches.into_iter().collect())
    }

    async fn prune_conversations(
        &self,
        tenant: &TenantKey,
        max_rows: usize,
        older_than_ns: u64,
    ) -> Result<Vec<BranchId>, StoreError> {
        let ns = tenant_namespace(tenant);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        let mut removed = Vec::new();
        guard
            .conversations
            .retain(|(n, _), (branch, last_used, _)| {
                let keep = *n != ns || *last_used >= older_than_ns;
                if !keep {
                    removed.push(*branch);
                }
                keep
            });
        // Most recently used first; ties on the key hash match the SQLite backend.
        let mut live: Vec<_> = guard
            .conversations
            .iter()
            .filter(|((n, _), _)| *n == ns)
            .map(|((_, h), (_, last_used, _))| (*last_used, *h))
            .collect();
        live.sort_by(|a, b| b.cmp(a));
        for (_, h) in live.into_iter().skip(max_rows) {
            if let Some((branch, _, _)) = guard.conversations.remove(&(ns, h)) {
                removed.push(branch);
            }
        }
        Ok(removed)
    }
}

#[async_trait]
impl FtsIndex for InMemoryStore {
    async fn index_atoms(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
        turn_seq: u64,
        blob_id: BlobId,
        atoms: &[LogicalAtom],
    ) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        if guard
            .blobs
            .get(&(ns, blob_id))
            .is_some_and(|b| b.redacted_reason.is_some())
        {
            return Ok(());
        }
        let rows = guard.atoms.entry((ns, branch_id)).or_default();
        // Re-indexing is idempotent per (branch, turn, blob); other turns keep their rows.
        rows.retain(|r| !(r.blob_id == blob_id && r.turn_seq == turn_seq));
        for atom in atoms {
            rows.push(IndexedAtomRow {
                turn_seq,
                blob_id,
                atom: atom.clone(),
            });
        }
        let ents = crate::sqlite::extract_indexable_turn_entities(atoms);
        let te_rows = guard.turn_entities.entry((ns, branch_id)).or_default();
        te_rows.retain(|(row_turn, row_bid, _)| !(*row_bid == blob_id && *row_turn == turn_seq));
        for e in ents {
            te_rows.push((turn_seq, blob_id, e));
        }
        Ok(())
    }

    async fn purge_blob_atoms(
        &self,
        tenant: &TenantKey,
        blob_id: BlobId,
    ) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        for ((row_ns, _), list) in guard.atoms.iter_mut() {
            if *row_ns == ns {
                list.retain(|r| r.blob_id != blob_id);
            }
        }
        for ((row_ns, _), list) in guard.turn_entities.iter_mut() {
            if *row_ns == ns {
                list.retain(|(_, r_bid, _)| *r_bid != blob_id);
            }
        }
        guard
            .embeddings
            .retain(|(row_ns, _, _, row_blob, _), _| !(*row_ns == ns && *row_blob == blob_id));
        Ok(())
    }

    async fn purge_branch_index(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
    ) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        guard.atoms.remove(&(ns, branch_id));
        guard.turn_entities.remove(&(ns, branch_id));
        guard
            .embeddings
            .retain(|(row_ns, row_bid, _, _, _), _| !(*row_ns == ns && *row_bid == branch_id));
        Ok(())
    }

    async fn ctx_query(
        &self,
        tenant: &TenantKey,
        req: &CtxQueryRequest,
    ) -> Result<CtxQueryResult, StoreError> {
        let ns = tenant_namespace(tenant);
        let compiled_regex = match &req.mode {
            QueryMode::Regex { pattern } => Some(Regex::new(pattern)?),
            _ => None,
        };
        let guard = self
            .inner
            .read()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        let Some(rows) = guard.atoms.get(&(ns, req.branch_id)) else {
            return Ok(CtxQueryResult::default());
        };

        let mut scored_matches = Vec::new();
        let mut unique_blobs = BTreeSet::new();
        let mut per_turn_counts: BTreeMap<u64, u32> = BTreeMap::new();

        let query_hint = match &req.mode {
            QueryMode::Bm25 { text } => Some(text.as_str()),
            QueryMode::ExactSubstring { needle, .. } => Some(needle.as_str()),
            QueryMode::Regex { .. } => None,
        };

        for row in rows {
            if guard
                .blobs
                .get(&(ns, row.blob_id))
                .is_some_and(|r| r.redacted_reason.is_some())
            {
                continue;
            }
            let score = score_atom_match(&row.atom.text, &req.mode, compiled_regex.as_ref());
            if score > 0 {
                unique_blobs.insert(row.blob_id);
                *per_turn_counts.entry(row.turn_seq).or_insert(0) += 1;
                scored_matches.push(QueryMatch {
                    blob_id: row.blob_id,
                    atom_id: row.atom.atom_id,
                    turn_seq: row.turn_seq,
                    span: row.atom.span.clone(),
                    excerpt: crate::sqlite::build_query_excerpt(&row.atom.text, query_hint, 420),
                    score_bps: score,
                });
            }
        }

        let max_samples = req.max_samples.max(1);
        let final_matched_blobs = unique_blobs.len();
        let final_per_turn_counts = per_turn_counts;

        if scored_matches.len() < max_samples
            && let QueryMode::Bm25 { text } = &req.mode
        {
            let keywords: Vec<String> = text
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .map(|t| t.to_ascii_lowercase())
                .filter(|t| t.len() >= 2 && !crate::sqlite::is_english_stopword(t))
                .collect();
            if !keywords.is_empty() {
                let mut or_matches = Vec::new();
                for row in rows {
                    if guard
                        .blobs
                        .get(&(ns, row.blob_id))
                        .is_some_and(|r| r.redacted_reason.is_some())
                    {
                        continue;
                    }
                    let lower = row.atom.text.to_ascii_lowercase();
                    let distinct_hits = keywords
                        .iter()
                        .filter(|k| lower.contains(k.as_str()))
                        .count();
                    if distinct_hits > 0 {
                        let score =
                            u32::try_from(((distinct_hits * 10_000) / keywords.len()).max(1))
                                .unwrap_or(10_000);
                        or_matches.push(QueryMatch {
                            blob_id: row.blob_id,
                            atom_id: row.atom.atom_id,
                            turn_seq: row.turn_seq,
                            span: row.atom.span.clone(),
                            excerpt: crate::sqlite::build_query_excerpt(
                                &row.atom.text,
                                Some(text.as_str()),
                                420,
                            ),
                            score_bps: score,
                        });
                    }
                }
                or_matches.sort_by(|a, b| {
                    b.score_bps
                        .cmp(&a.score_bps)
                        .then_with(|| a.turn_seq.cmp(&b.turn_seq))
                });
                scored_matches.sort_by(|a, b| {
                    b.score_bps
                        .cmp(&a.score_bps)
                        .then_with(|| a.turn_seq.cmp(&b.turn_seq))
                });

                if !or_matches.is_empty() {
                    let mut seen_keys = BTreeSet::new();
                    let mut union_blobs = BTreeSet::new();
                    let mut union_turns: BTreeMap<u64, u32> = BTreeMap::new();
                    for m in scored_matches.iter().chain(or_matches.iter()) {
                        if seen_keys.insert((m.blob_id, m.turn_seq, m.atom_id)) {
                            union_blobs.insert(m.blob_id);
                            *union_turns.entry(m.turn_seq).or_insert(0) += 1;
                        }
                    }
                    let final_total_matches = seen_keys.len();
                    let final_matched_blobs = union_blobs.len();
                    let final_per_turn_counts = union_turns;
                    let diversified = if scored_matches.is_empty() {
                        crate::sqlite::diversify_matches_by_turn(or_matches, max_samples)
                    } else {
                        crate::sqlite::fuse_rrf_matches(&scored_matches, &or_matches, max_samples)
                    };
                    let truncated = final_total_matches > diversified.len();
                    return Ok(CtxQueryResult {
                        total_matches: final_total_matches,
                        matched_blobs: final_matched_blobs,
                        per_turn_counts: final_per_turn_counts,
                        samples: diversified,
                        truncated,
                    });
                }
            }
        }

        scored_matches.sort_by(|a, b| {
            b.score_bps
                .cmp(&a.score_bps)
                .then_with(|| a.turn_seq.cmp(&b.turn_seq))
        });

        let final_total_matches = scored_matches.len();
        let diversified = crate::sqlite::diversify_matches_by_turn(scored_matches, max_samples);
        let truncated = final_total_matches > diversified.len();

        Ok(CtxQueryResult {
            total_matches: final_total_matches,
            matched_blobs: final_matched_blobs,
            per_turn_counts: final_per_turn_counts,
            samples: diversified,
            truncated,
        })
    }

    async fn get_turn_atoms(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
        turn_seqs: &[u64],
    ) -> Result<Vec<QueryMatch>, StoreError> {
        if turn_seqs.is_empty() {
            return Ok(Vec::new());
        }
        let ns = tenant_namespace(tenant);
        let want: BTreeSet<u64> = turn_seqs.iter().copied().collect();
        let guard = self
            .inner
            .read()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        let Some(rows) = guard.atoms.get(&(ns, branch_id)) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for row in rows {
            if !want.contains(&row.turn_seq) {
                continue;
            }
            if guard
                .blobs
                .get(&(ns, row.blob_id))
                .is_some_and(|r| r.redacted_reason.is_some())
            {
                continue;
            }
            out.push(QueryMatch {
                blob_id: row.blob_id,
                atom_id: row.atom.atom_id,
                turn_seq: row.turn_seq,
                span: row.atom.span.clone(),
                excerpt: crate::sqlite::build_query_excerpt(&row.atom.text, None, 2_400),
                score_bps: 0,
            });
        }
        out.sort_by_key(|m| (m.turn_seq, m.atom_id.0));
        Ok(out)
    }

    async fn list_blob_atoms(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
        blob_id: BlobId,
    ) -> Result<Vec<QueryMatch>, StoreError> {
        let ns = tenant_namespace(tenant);
        let guard = self
            .inner
            .read()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        if guard
            .blobs
            .get(&(ns, blob_id))
            .is_some_and(|r| r.redacted_reason.is_some())
        {
            return Ok(Vec::new());
        }
        let Some(rows) = guard.atoms.get(&(ns, branch_id)) else {
            return Ok(Vec::new());
        };
        let mut out: Vec<QueryMatch> = rows
            .iter()
            .filter(|row| row.blob_id == blob_id)
            .map(|row| QueryMatch {
                blob_id: row.blob_id,
                atom_id: row.atom.atom_id,
                turn_seq: row.turn_seq,
                span: row.atom.span.clone(),
                excerpt: crate::sqlite::build_query_excerpt(&row.atom.text, None, 2_400),
                score_bps: 0,
            })
            .collect();
        out.sort_by_key(|m| (m.turn_seq, m.atom_id.0));
        Ok(out)
    }

    async fn list_branch_atoms_for_map(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
        max_atoms: usize,
    ) -> Result<Vec<QueryMatch>, StoreError> {
        if max_atoms == 0 {
            return Ok(Vec::new());
        }
        let ns = tenant_namespace(tenant);
        let guard = self
            .inner
            .read()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        let Some(rows) = guard.atoms.get(&(ns, branch_id)) else {
            return Ok(Vec::new());
        };
        let mut out: Vec<QueryMatch> = rows
            .iter()
            .filter(|row| {
                !guard
                    .blobs
                    .get(&(ns, row.blob_id))
                    .is_some_and(|r| r.redacted_reason.is_some())
            })
            .map(|row| QueryMatch {
                blob_id: row.blob_id,
                atom_id: row.atom.atom_id,
                turn_seq: row.turn_seq,
                span: row.atom.span.clone(),
                excerpt: crate::sqlite::build_query_excerpt(&row.atom.text, None, 2_400),
                score_bps: 0,
            })
            .collect();
        out.sort_by_key(|m| (m.turn_seq, m.atom_id.0));
        out.truncate(max_atoms);
        Ok(out)
    }

    async fn index_atom_embeddings(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
        turn_seq: u64,
        blob_id: BlobId,
        embeddings: &[(AtomId, Vec<f32>)],
    ) -> Result<(), StoreError> {
        if embeddings.is_empty() {
            return Ok(());
        }
        let ns = tenant_namespace(tenant);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        if guard
            .blobs
            .get(&(ns, blob_id))
            .is_some_and(|r| r.redacted_reason.is_some())
        {
            return Ok(());
        }
        for (aid, vec) in embeddings {
            if let Some(normed) = crate::sqlite::normalize_l2(vec) {
                guard
                    .embeddings
                    .insert((ns, branch_id, turn_seq, blob_id, *aid), (turn_seq, normed));
            }
        }
        Ok(())
    }

    async fn list_unindexed_embedding_atoms(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
        limit: usize,
    ) -> Result<Vec<(u64, BlobId, AtomId, String)>, StoreError> {
        let ns = tenant_namespace(tenant);
        let guard = self
            .inner
            .read()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        let Some(rows) = guard.atoms.get(&(ns, branch_id)) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for row in rows {
            if guard
                .blobs
                .get(&(ns, row.blob_id))
                .is_some_and(|r| r.redacted_reason.is_some())
            {
                continue;
            }
            if !guard.embeddings.contains_key(&(
                ns,
                branch_id,
                row.turn_seq,
                row.blob_id,
                row.atom.atom_id,
            )) {
                out.push((
                    row.turn_seq,
                    row.blob_id,
                    row.atom.atom_id,
                    row.atom.text.clone(),
                ));
            }
        }
        out.sort_by_key(|(t, _, aid, _)| (*t, aid.0));
        out.truncate(limit.max(1));
        Ok(out)
    }

    async fn vector_query(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
        query_embedding: &[f32],
        query_text: Option<&str>,
        max_samples: usize,
    ) -> Result<Vec<QueryMatch>, StoreError> {
        let Some(unit_query) = crate::sqlite::normalize_l2(query_embedding) else {
            return Ok(Vec::new());
        };
        let ns = tenant_namespace(tenant);
        let guard = self
            .inner
            .read()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        let Some(rows) = guard.atoms.get(&(ns, branch_id)) else {
            return Ok(Vec::new());
        };

        let mut scored = Vec::new();
        for row in rows {
            if guard
                .blobs
                .get(&(ns, row.blob_id))
                .is_some_and(|r| r.redacted_reason.is_some())
            {
                continue;
            }
            let Some((_, vec)) =
                guard
                    .embeddings
                    .get(&(ns, branch_id, row.turn_seq, row.blob_id, row.atom.atom_id))
            else {
                continue;
            };
            if vec.len() != unit_query.len() {
                continue;
            }
            let sim: f32 = unit_query.iter().zip(vec.iter()).map(|(a, b)| a * b).sum();
            if sim <= 0.0 {
                continue;
            }
            let score_bps = ((sim.clamp(0.0, 1.0) * 10_000.0) as u32).max(1);
            scored.push(QueryMatch {
                blob_id: row.blob_id,
                atom_id: row.atom.atom_id,
                turn_seq: row.turn_seq,
                span: row.atom.span.clone(),
                excerpt: crate::sqlite::build_query_excerpt(&row.atom.text, query_text, 420),
                score_bps,
            });
        }
        scored.sort_by(|a, b| {
            b.score_bps
                .cmp(&a.score_bps)
                .then_with(|| a.turn_seq.cmp(&b.turn_seq))
                .then_with(|| a.atom_id.0.cmp(&b.atom_id.0))
        });
        Ok(crate::sqlite::diversify_matches_by_turn(
            scored,
            max_samples.max(1),
        ))
    }

    async fn ppr_related_turns(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
        seed_turns: &[u64],
        seed_entities: &[String],
        query_text: Option<&str>,
        max_samples: usize,
    ) -> Result<Vec<QueryMatch>, StoreError> {
        if (seed_turns.is_empty() && seed_entities.is_empty()) || max_samples == 0 {
            return Ok(Vec::new());
        }
        let ns = tenant_namespace(tenant);
        let guard = self
            .inner
            .read()
            .map_err(|_| StoreError::Concurrency("rwlock poisoned".into()))?;
        let Some(te_rows) = guard.turn_entities.get(&(ns, branch_id)) else {
            return Ok(Vec::new());
        };
        let edges: Vec<(u64, String)> = te_rows
            .iter()
            .filter(|(_, bid, _)| {
                !guard
                    .blobs
                    .get(&(ns, *bid))
                    .is_some_and(|r| r.redacted_reason.is_some())
            })
            .map(|(t, _, e)| (*t, e.clone()))
            .collect();

        let (sparse_edges, _) = crate::graph::sparsify_entity_graph(
            &edges,
            seed_turns,
            &crate::graph::SparsifyConfig::default(),
        );
        let ranked = crate::graph::compute_bipartite_ppr(
            &sparse_edges,
            seed_turns,
            seed_entities,
            max_samples.clamp(1, 32),
        );
        if ranked.is_empty() {
            return Ok(Vec::new());
        }
        let Some(atom_rows) = guard.atoms.get(&(ns, branch_id)) else {
            return Ok(Vec::new());
        };

        let mut by_turn: BTreeMap<u64, &IndexedAtomRow> = BTreeMap::new();
        for row in atom_rows {
            if guard
                .blobs
                .get(&(ns, row.blob_id))
                .is_some_and(|r| r.redacted_reason.is_some())
            {
                continue;
            }
            by_turn.entry(row.turn_seq).or_insert(row);
        }

        let mut out = Vec::with_capacity(ranked.len());
        for (turn_seq, score_bps) in ranked {
            if let Some(row) = by_turn.get(&turn_seq) {
                out.push(QueryMatch {
                    blob_id: row.blob_id,
                    atom_id: row.atom.atom_id,
                    turn_seq: row.turn_seq,
                    span: row.atom.span.clone(),
                    excerpt: crate::sqlite::build_query_excerpt(&row.atom.text, query_text, 420),
                    score_bps,
                });
            }
        }
        Ok(out)
    }
}

pub(crate) fn score_atom_match(
    text: &str,
    mode: &QueryMode,
    compiled_regex: Option<&Regex>,
) -> u32 {
    match mode {
        QueryMode::Bm25 { text: query } => {
            let q_terms: Vec<String> = query
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .filter(|t| !t.is_empty())
                .map(|t| t.to_ascii_lowercase())
                .collect();
            if q_terms.is_empty() {
                return 0;
            }
            let lower = text.to_ascii_lowercase();
            let hits: usize = q_terms
                .iter()
                .map(|t| lower.matches(t.as_str()).count())
                .sum();
            let all_present = q_terms.iter().all(|t| lower.contains(t.as_str()));
            if !all_present {
                0
            } else {
                u32::try_from((hits * 1_000).min(10_000)).unwrap_or(10_000)
            }
        }
        QueryMode::Regex { .. } => {
            if let Some(re) = compiled_regex {
                let cnt = re.find_iter(text).count();
                if cnt > 0 {
                    u32::try_from(cnt.min(10_000)).unwrap_or(10_000)
                } else {
                    0
                }
            } else {
                0
            }
        }
        QueryMode::ExactSubstring {
            needle,
            case_sensitive,
        } => {
            if needle.is_empty() {
                return 0;
            }
            let matched = if *case_sensitive {
                text.contains(needle.as_str())
            } else {
                text.to_ascii_lowercase()
                    .contains(&needle.to_ascii_lowercase())
            };
            if matched { 10_000 } else { 0 }
        }
    }
}
