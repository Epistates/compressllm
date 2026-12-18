use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use bytes::Bytes;
use compressllm_core::{
    AtomId, BlobId, BlobKind, BranchId, RedactionReason, RetentionPolicy, RootHash, SourceSpan,
    TenantKey, segment::LogicalAtom, wire::CanonicalEncode, wire::WIRE_VERSION_V1, wire::hash_blob,
};
use regex::Regex;
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};

use crate::crypto::{
    BlobDek, conversation_key_hash, decrypt_blob, decrypt_tenant_bytes, encrypt_blob,
    encrypt_tenant_bytes, tenant_namespace, unwrap_dek, wrap_dek,
};
use crate::error::StoreError;
use crate::memory::score_atom_match;
use crate::traits::{
    BlobStore, BranchHeadRecord, ConversationRecord, ConversationStore, CtxQueryRequest,
    CtxQueryResult, DurabilityMode, FtsIndex, GcStats, QueryMatch, QueryMode, RefStore, StateStats,
    StoredNode,
};

/// Schema version stored in `PRAGMA user_version`. Opening a database with a newer version is refused.
pub const SCHEMA_VERSION: i64 = 2;

/// One migration step: upgrades the schema from version `index` to `index + 1` inside a transaction.
type Migration = fn(&rusqlite::Transaction<'_>) -> Result<(), StoreError>;

/// Ordered migrations. To change the schema, append a step and bump [`SCHEMA_VERSION`]; never edit
/// a released step.
const MIGRATIONS: &[Migration] = &[migrate_0_to_1, migrate_1_to_2];

/// Adds the proxy's conversation table.
fn migrate_1_to_2(tx: &rusqlite::Transaction<'_>) -> Result<(), StoreError> {
    tx.execute_batch(
        "
            CREATE TABLE IF NOT EXISTS conversations (
                tenant_ns     BLOB NOT NULL,
                key_hash      BLOB NOT NULL,
                branch_id     INTEGER NOT NULL,
                last_used_ns  INTEGER NOT NULL,
                state_enc     BLOB NOT NULL,
                PRIMARY KEY (tenant_ns, key_hash)
            );

            CREATE INDEX IF NOT EXISTS idx_conversations_lru
                ON conversations(tenant_ns, last_used_ns);
            ",
    )?;
    Ok(())
}

/// Embedded single-file SQLite + FTS5 persistent backend with per-blob `XChaCha20Poly1305` crypto-shredding.
///
/// What is encrypted at rest: blob payloads (per-blob keys), kernel snapshots, event-log records and
/// the `state_kv` values. What is NOT: the atom text in `atoms_meta` and its FTS5 index, because
/// full-text search needs the plaintext, plus entity keys and embeddings. Anyone who can read the
/// database file can read indexed atom text. Protect the file (disk encryption, file permissions) or
/// skip indexing sensitive content. Redaction removes the indexed text, zeroes freed pages
/// (`secure_delete`), merges the FTS index and truncates the WAL, so a redacted blob's plaintext and
/// wrapped key do not remain in the database file.
#[derive(Clone)]
pub struct SqliteStore {
    conn: Arc<Mutex<Connection>>,
}

/// Baseline schema. A database from before schema versioning may hold an `atom_embeddings` table
/// keyed without the turn; embeddings are derived data (re-created by the embedding backfill), so
/// that table is dropped and rebuilt.
fn migrate_0_to_1(tx: &rusqlite::Transaction<'_>) -> Result<(), StoreError> {
    let old_embeddings: bool = tx
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'atom_embeddings'
             AND sql NOT LIKE '%turn_seq, blob_id, atom_id%'",
            [],
            |_| Ok(true),
        )
        .optional()?
        .unwrap_or(false);
    if old_embeddings {
        tx.execute_batch("DROP TABLE atom_embeddings;")?;
    }
    tx.execute_batch(
        "
            CREATE TABLE IF NOT EXISTS blobs (
                tenant_ns       BLOB NOT NULL,
                blob_id         BLOB NOT NULL,
                wire_version    INTEGER NOT NULL,
                kind_canonical  BLOB NOT NULL,
                payload_enc     BLOB NOT NULL,
                original_len    INTEGER NOT NULL,
                is_redacted     INTEGER NOT NULL DEFAULT 0,
                redaction_json  TEXT,
                created_at_ns   INTEGER NOT NULL,
                PRIMARY KEY (tenant_ns, blob_id)
            );

            CREATE TABLE IF NOT EXISTS blob_keys (
                tenant_ns       BLOB NOT NULL,
                blob_id         BLOB NOT NULL,
                dek             BLOB NOT NULL,
                PRIMARY KEY (tenant_ns, blob_id)
            );

            CREATE TABLE IF NOT EXISTS tree_nodes (
                tenant_ns       BLOB NOT NULL,
                node_hash       BLOB NOT NULL,
                wire_version    INTEGER NOT NULL,
                canonical_bytes BLOB NOT NULL,
                child_hashes    BLOB NOT NULL,
                blob_refs       BLOB NOT NULL,
                PRIMARY KEY (tenant_ns, node_hash)
            );

            CREATE TABLE IF NOT EXISTS event_log (
                tenant_ns       BLOB NOT NULL,
                stream_id       INTEGER NOT NULL,
                seq             INTEGER NOT NULL,
                record_enc      BLOB NOT NULL,
                PRIMARY KEY (tenant_ns, stream_id, seq)
            );

            CREATE TABLE IF NOT EXISTS branch_heads (
                tenant_ns       BLOB NOT NULL,
                branch_id       INTEGER NOT NULL,
                root_hash       BLOB NOT NULL,
                retention_json  TEXT NOT NULL,
                expires_at_ns   INTEGER,
                PRIMARY KEY (tenant_ns, branch_id)
            );

            CREATE TABLE IF NOT EXISTS state_kv (
                tenant_ns       BLOB NOT NULL,
                state_key       TEXT NOT NULL,
                payload_enc     BLOB NOT NULL,
                PRIMARY KEY (tenant_ns, state_key)
            );

            CREATE TABLE IF NOT EXISTS atoms_meta (
                row_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                tenant_ns   BLOB NOT NULL,
                branch_id   INTEGER NOT NULL,
                blob_id     BLOB NOT NULL,
                atom_id     INTEGER NOT NULL,
                turn_seq    INTEGER NOT NULL,
                byte_start  INTEGER NOT NULL,
                byte_end    INTEGER NOT NULL,
                line_start  INTEGER NOT NULL,
                line_end    INTEGER NOT NULL,
                text        TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_atoms_lookup
                ON atoms_meta(tenant_ns, branch_id, blob_id);

            CREATE INDEX IF NOT EXISTS idx_atoms_branch_turn
                ON atoms_meta(tenant_ns, branch_id, turn_seq, atom_id);

            CREATE VIRTUAL TABLE IF NOT EXISTS atoms_fts USING fts5(
                text,
                content='atoms_meta',
                content_rowid='row_id',
                tokenize='porter unicode61'
            );

            CREATE TABLE IF NOT EXISTS atom_embeddings (
                tenant_ns  BLOB NOT NULL,
                branch_id  INTEGER NOT NULL,
                turn_seq   INTEGER NOT NULL,
                blob_id    BLOB NOT NULL,
                atom_id    INTEGER NOT NULL,
                dims       INTEGER NOT NULL,
                vec_f32    BLOB NOT NULL,
                PRIMARY KEY (tenant_ns, branch_id, turn_seq, blob_id, atom_id)
            );

            CREATE INDEX IF NOT EXISTS idx_atom_emb_branch
                ON atom_embeddings(tenant_ns, branch_id);

            CREATE TABLE IF NOT EXISTS turn_entities (
                tenant_ns  BLOB NOT NULL,
                branch_id  INTEGER NOT NULL,
                turn_seq   INTEGER NOT NULL,
                blob_id    BLOB NOT NULL,
                entity_key TEXT NOT NULL,
                PRIMARY KEY (tenant_ns, branch_id, turn_seq, entity_key)
            );

            CREATE INDEX IF NOT EXISTS idx_turn_entities_lookup
                ON turn_entities(tenant_ns, branch_id, entity_key);
            ",
    )?;
    Ok(())
}

impl SqliteStore {
    pub fn open(path: impl AsRef<Path>, durability: DurabilityMode) -> Result<Self, StoreError> {
        let conn = Connection::open(path)?;
        Self::init_conn(conn, durability, true)
    }

    pub fn open_in_memory() -> Result<Self, StoreError> {
        let conn = Connection::open_in_memory()?;
        Self::init_conn(conn, DurabilityMode::Normal, false)
    }

    fn init_conn(
        mut conn: Connection,
        durability: DurabilityMode,
        enable_wal: bool,
    ) -> Result<Self, StoreError> {
        if enable_wal {
            conn.pragma_update(None, "journal_mode", "WAL")?;
        }
        let sync_mode = match durability {
            DurabilityMode::StrictFsync => "FULL",
            DurabilityMode::Normal => "NORMAL",
        };
        conn.pragma_update(None, "synchronous", sync_mode)?;
        conn.pragma_update(None, "busy_timeout", 5000)?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        // Overwrite deleted content with zeros so redaction does not leave it in freed pages.
        conn.pragma_update(None, "secure_delete", "ON")?;

        Self::migrate(&mut conn)?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Brings the schema to [`SCHEMA_VERSION`], refusing databases written by a newer build.
    fn migrate(conn: &mut Connection) -> Result<(), StoreError> {
        let found: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if found > SCHEMA_VERSION {
            return Err(StoreError::SchemaTooNew {
                found,
                supported: SCHEMA_VERSION,
            });
        }
        for (idx, step) in MIGRATIONS.iter().enumerate().skip(found as usize) {
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            step(&tx)?;
            // `user_version` cannot be bound as a parameter; the value is a trusted constant.
            tx.execute_batch(&format!("PRAGMA user_version = {};", idx + 1))?;
            tx.commit()?;
        }
        Ok(())
    }

    async fn run_blocking<F, T>(&self, f: F) -> Result<T, StoreError>
    where
        F: FnOnce(&mut Connection) -> Result<T, StoreError> + Send + 'static,
        T: Send + 'static,
    {
        let conn = Arc::clone(&self.conn);
        tokio::task::spawn_blocking(move || {
            let mut guard = conn
                .lock()
                .map_err(|_| StoreError::Concurrency("sqlite mutex poisoned".into()))?;
            f(&mut guard)
        })
        .await
        .map_err(|e| StoreError::Concurrency(format!("blocking task join error: {e}")))?
    }
}

#[async_trait]
impl BlobStore for SqliteStore {
    async fn put_blob(
        &self,
        tenant: &TenantKey,
        kind: &BlobKind,
        bytes: &[u8],
        created_at_ns: u64,
    ) -> Result<BlobId, StoreError> {
        let ns = tenant_namespace(tenant);
        let kind_bytes = kind.to_canonical_bytes();
        let id = hash_blob(tenant, &kind_bytes, bytes);
        let dek = BlobDek::generate();
        let payload_enc = encrypt_blob(&dek, &ns, &id, bytes)?;
        let wrapped_dek = wrap_dek(tenant, &ns, &id, &dek)?;
        let original_len = i64::try_from(bytes.len()).unwrap_or(i64::MAX);
        let created_i64 = i64::try_from(created_at_ns).unwrap_or(i64::MAX);

        self.run_blocking(move |conn| {
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let exists: Option<i64> = tx
                .query_row(
                    "SELECT 1 FROM blobs WHERE tenant_ns = ?1 AND blob_id = ?2",
                    params![ns.as_slice(), id.0.as_slice()],
                    |row| row.get(0),
                )
                .optional()?;

            if exists.is_none() {
                tx.execute(
                    "INSERT INTO blobs (tenant_ns, blob_id, wire_version, kind_canonical, payload_enc, original_len, is_redacted, redaction_json, created_at_ns)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, 0, NULL, ?7)",
                    params![
                        ns.as_slice(),
                        id.0.as_slice(),
                        i64::from(WIRE_VERSION_V1),
                        kind_bytes,
                        payload_enc,
                        original_len,
                        created_i64,
                    ],
                )?;
                tx.execute(
                    "INSERT INTO blob_keys (tenant_ns, blob_id, dek) VALUES (?1, ?2, ?3)",
                    params![ns.as_slice(), id.0.as_slice(), wrapped_dek],
                )?;
            } else {
                // A repeat put counts as fresh use, so GC's grace period protects it again.
                tx.execute(
                    "UPDATE blobs SET created_at_ns = MAX(created_at_ns, ?3)
                     WHERE tenant_ns = ?1 AND blob_id = ?2",
                    params![ns.as_slice(), id.0.as_slice(), created_i64],
                )?;
            }
            tx.commit()?;
            Ok(id)
        })
        .await
    }

    async fn get_blob(&self, tenant: &TenantKey, id: BlobId) -> Result<Bytes, StoreError> {
        let tenant_clone = tenant.clone();
        let ns = tenant_namespace(tenant);
        self.run_blocking(move |conn| {
            let row: Option<(Vec<u8>, i64, Option<String>)> = conn
                .query_row(
                    "SELECT payload_enc, is_redacted, redaction_json FROM blobs WHERE tenant_ns = ?1 AND blob_id = ?2",
                    params![ns.as_slice(), id.0.as_slice()],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()?;

            let Some((payload_enc, is_redacted, redaction_json)) = row else {
                return Err(StoreError::NotFound(format!("blob {id}")));
            };

            if is_redacted != 0 {
                let reason = redaction_json
                    .as_deref()
                    .and_then(|s| serde_json::from_str::<RedactionReason>(s).ok())
                    .unwrap_or(RedactionReason::Compliance);
                return Err(StoreError::Redacted {
                    blob_id: id,
                    reason,
                });
            }

            let wrapped_dek: Vec<u8> = conn
                .query_row(
                    "SELECT dek FROM blob_keys WHERE tenant_ns = ?1 AND blob_id = ?2",
                    params![ns.as_slice(), id.0.as_slice()],
                    |r| r.get(0),
                )
                .optional()?
                .ok_or_else(|| StoreError::CryptoError(format!("missing DEK for {id}")))?;

            let dek = unwrap_dek(&tenant_clone, &ns, &id, &wrapped_dek)?;
            let plain = decrypt_blob(&dek, &ns, &id, &payload_enc)?;
            Ok(Bytes::from(plain))
        })
        .await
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
        self.run_blocking(move |conn| {
            let flag: Option<i64> = conn
                .query_row(
                    "SELECT is_redacted FROM blobs WHERE tenant_ns = ?1 AND blob_id = ?2",
                    params![ns.as_slice(), id.0.as_slice()],
                    |r| r.get(0),
                )
                .optional()?;
            Ok(flag.unwrap_or(0) != 0)
        })
        .await
    }

    async fn redact_blob(
        &self,
        tenant: &TenantKey,
        id: BlobId,
        reason: RedactionReason,
    ) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let reason_json =
            serde_json::to_string(&reason).map_err(|e| StoreError::Serialization(e.to_string()))?;

        self.run_blocking(move |conn| {
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

            // 1. Delete cryptographic DEK and scrub ciphertext payload
            tx.execute(
                "DELETE FROM blob_keys WHERE tenant_ns = ?1 AND blob_id = ?2",
                params![ns.as_slice(), id.0.as_slice()],
            )?;
            tx.execute(
                "UPDATE blobs SET payload_enc = X'', is_redacted = 1, redaction_json = ?3
                 WHERE tenant_ns = ?1 AND blob_id = ?2",
                params![ns.as_slice(), id.0.as_slice(), reason_json],
            )?;

            // 2. Purge external-content FTS5 index entries cleanly before removing atoms_meta rows
            purge_blob_fts_in_tx(&tx, &ns, &id, None)?;

            tx.commit()?;
            // 3. Make the deletion physical: merge FTS segments and truncate the WAL.
            scrub_deleted_content(conn)?;
            Ok(())
        })
        .await
    }

    async fn put_node(&self, tenant: &TenantKey, node: &StoredNode) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let node = node.clone();
        let children_bytes = encode_hashes(&node.child_hashes);
        let blob_refs_bytes = encode_blob_ids(&node.blob_refs);

        self.run_blocking(move |conn| {
            conn.execute(
                "INSERT OR IGNORE INTO tree_nodes (tenant_ns, node_hash, wire_version, canonical_bytes, child_hashes, blob_refs)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![
                    ns.as_slice(),
                    node.node_hash.as_slice(),
                    i64::from(WIRE_VERSION_V1),
                    node.canonical_bytes,
                    children_bytes,
                    blob_refs_bytes,
                ],
            )?;
            Ok(())
        })
        .await
    }

    async fn delete_node(&self, tenant: &TenantKey, node_hash: [u8; 32]) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        self.run_blocking(move |conn| {
            conn.execute(
                "DELETE FROM tree_nodes WHERE tenant_ns = ?1 AND node_hash = ?2",
                params![ns.as_slice(), node_hash.as_slice()],
            )?;
            Ok(())
        })
        .await
    }

    async fn get_node(
        &self,
        tenant: &TenantKey,
        node_hash: [u8; 32],
    ) -> Result<Option<StoredNode>, StoreError> {
        let ns = tenant_namespace(tenant);
        self.run_blocking(move |conn| {
            let row: Option<(Vec<u8>, Vec<u8>, Vec<u8>)> = conn
                .query_row(
                    "SELECT canonical_bytes, child_hashes, blob_refs FROM tree_nodes WHERE tenant_ns = ?1 AND node_hash = ?2",
                    params![ns.as_slice(), node_hash.as_slice()],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()?;

            row.map(|(canonical_bytes, child_raw, refs_raw)| {
                Ok(StoredNode {
                    node_hash,
                    canonical_bytes,
                    child_hashes: decode_hashes(&child_raw)?,
                    blob_refs: decode_blob_ids(&refs_raw)?,
                })
            })
            .transpose()
        })
        .await
    }
}

#[async_trait]
impl RefStore for SqliteStore {
    async fn get_branch_head(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
    ) -> Result<Option<BranchHeadRecord>, StoreError> {
        let ns = tenant_namespace(tenant);
        let bid_i64 = i64::try_from(branch_id.0).unwrap_or(i64::MAX);
        self.run_blocking(move |conn| {
            let row: Option<(Vec<u8>, String, Option<i64>)> = conn
                .query_row(
                    "SELECT root_hash, retention_json, expires_at_ns FROM branch_heads WHERE tenant_ns = ?1 AND branch_id = ?2",
                    params![ns.as_slice(), bid_i64],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()?;

            row.map(|(root_vec, retention_json, exp)| {
                let root_arr: [u8; 32] = root_vec
                    .try_into()
                    .map_err(|_| StoreError::Serialization("invalid root_hash length".into()))?;
                let retention: RetentionPolicy = serde_json::from_str(&retention_json)
                    .map_err(|e| StoreError::Serialization(e.to_string()))?;
                Ok(BranchHeadRecord {
                    branch_id,
                    root_hash: RootHash(root_arr),
                    retention,
                    expires_at_ns: exp.map(|v| v as u64),
                })
            })
            .transpose()
        })
        .await
    }

    async fn cas_branch_head(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
        expected: Option<RootHash>,
        next: BranchHeadRecord,
    ) -> Result<bool, StoreError> {
        let ns = tenant_namespace(tenant);
        let bid_i64 = i64::try_from(branch_id.0).unwrap_or(i64::MAX);
        let retention_json = serde_json::to_string(&next.retention)
            .map_err(|e| StoreError::Serialization(e.to_string()))?;
        let exp_i64 = next
            .expires_at_ns
            .map(|v| i64::try_from(v).unwrap_or(i64::MAX));

        self.run_blocking(move |conn| {
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let current: Option<Vec<u8>> = tx
                .query_row(
                    "SELECT root_hash FROM branch_heads WHERE tenant_ns = ?1 AND branch_id = ?2",
                    params![ns.as_slice(), bid_i64],
                    |r| r.get(0),
                )
                .optional()?;

            let ok = match (current, expected) {
                (None, None) => {
                    tx.execute(
                        "INSERT INTO branch_heads (tenant_ns, branch_id, root_hash, retention_json, expires_at_ns)
                         VALUES (?1, ?2, ?3, ?4, ?5)",
                        params![
                            ns.as_slice(),
                            bid_i64,
                            next.root_hash.0.as_slice(),
                            retention_json,
                            exp_i64
                        ],
                    )?;
                    true
                }
                (Some(cur), Some(exp)) if cur.as_slice() == exp.0.as_slice() => {
                    let changed = tx.execute(
                        "UPDATE branch_heads
                         SET root_hash = ?3, retention_json = ?4, expires_at_ns = ?5
                         WHERE tenant_ns = ?1 AND branch_id = ?2 AND root_hash = ?6",
                        params![
                            ns.as_slice(),
                            bid_i64,
                            next.root_hash.0.as_slice(),
                            retention_json,
                            exp_i64,
                            exp.0.as_slice(),
                        ],
                    )?;
                    changed == 1
                }
                _ => false,
            };
            tx.commit()?;
            Ok(ok)
        })
        .await
    }

    async fn list_branch_heads(
        &self,
        tenant: &TenantKey,
    ) -> Result<Vec<BranchHeadRecord>, StoreError> {
        let ns = tenant_namespace(tenant);
        self.run_blocking(move |conn| {
            let mut stmt = conn.prepare(
                "SELECT branch_id, root_hash, retention_json, expires_at_ns FROM branch_heads WHERE tenant_ns = ?1 ORDER BY branch_id ASC",
            )?;
            let mut rows = stmt.query(params![ns.as_slice()])?;
            let mut out = Vec::new();
            while let Some(r) = rows.next()? {
                let bid: i64 = r.get(0)?;
                let root_vec: Vec<u8> = r.get(1)?;
                let ret_json: String = r.get(2)?;
                let exp: Option<i64> = r.get(3)?;
                let root_arr: [u8; 32] = root_vec
                    .try_into()
                    .map_err(|_| StoreError::Serialization("invalid root_hash len".into()))?;
                let retention: RetentionPolicy = serde_json::from_str(&ret_json)
                    .map_err(|e| StoreError::Serialization(e.to_string()))?;
                out.push(BranchHeadRecord {
                    branch_id: BranchId(bid as u64),
                    root_hash: RootHash(root_arr),
                    retention,
                    expires_at_ns: exp.map(|v| v as u64),
                });
            }
            Ok(out)
        })
        .await
    }

    async fn gc_sweep_with_grace(
        &self,
        tenant: &TenantKey,
        now_ns: u64,
        grace_ns: u64,
    ) -> Result<GcStats, StoreError> {
        let ns = tenant_namespace(tenant);
        self.run_blocking(move |conn| {
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let mut protected_legal_hold_roots = 0usize;
            let mut expired_branches = Vec::new();
            let mut purged_index_rows = 0usize;
            let mut queue = VecDeque::new();

            {
                let mut stmt = tx.prepare(
                    "SELECT branch_id, root_hash, retention_json, expires_at_ns FROM branch_heads WHERE tenant_ns = ?1",
                )?;
                let mut rows = stmt.query(params![ns.as_slice()])?;
                while let Some(r) = rows.next()? {
                    let bid: i64 = r.get(0)?;
                    let root_vec: Vec<u8> = r.get(1)?;
                    let ret_json: String = r.get(2)?;
                    let exp: Option<i64> = r.get(3)?;
                    let retention: RetentionPolicy = serde_json::from_str(&ret_json)
                        .map_err(|e| StoreError::Serialization(e.to_string()))?;
                    let is_legal_hold = matches!(retention, RetentionPolicy::LegalHold { .. });
                    let is_expired = !is_legal_hold
                        && exp.is_some_and(|e| (e as u64) <= now_ns);

                    if is_expired {
                        expired_branches.push(bid);
                    } else {
                        if is_legal_hold {
                            protected_legal_hold_roots += 1;
                        }
                        if let Ok(arr) = <[u8; 32]>::try_from(root_vec) {
                            queue.push_back(arr);
                        }
                    }
                }
            }

            for bid in expired_branches {
                tx.execute(
                    "DELETE FROM branch_heads WHERE tenant_ns = ?1 AND branch_id = ?2",
                    params![ns.as_slice(), bid],
                )?;
                // The event log belongs to the head's stream and expires with it.
                tx.execute(
                    "DELETE FROM event_log WHERE tenant_ns = ?1 AND stream_id = ?2",
                    params![ns.as_slice(), bid],
                )?;
                purged_index_rows += purge_branch_rows_in_tx(&tx, &ns, bid)?;
            }

            let mut live_nodes: BTreeSet<[u8; 32]> = BTreeSet::new();
            let mut live_blobs: BTreeSet<BlobId> = BTreeSet::new();
            while let Some(nh) = queue.pop_front() {
                if !live_nodes.insert(nh) {
                    continue;
                }
                let node_row: Option<(Vec<u8>, Vec<u8>)> = tx
                    .query_row(
                        "SELECT child_hashes, blob_refs FROM tree_nodes WHERE tenant_ns = ?1 AND node_hash = ?2",
                        params![ns.as_slice(), nh.as_slice()],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    )
                    .optional()?;
                if let Some((children_raw, refs_raw)) = node_row {
                    for b in decode_blob_ids(&refs_raw)? {
                        live_blobs.insert(b);
                    }
                    for ch in decode_hashes(&children_raw)? {
                        queue.push_back(ch);
                    }
                }
            }

            // Sweep dead blobs. A blob younger than the grace period is kept even if no head
            // reaches it yet: the runtime stores blobs before the checkpoint that references them.
            let young_after = i64::try_from(now_ns.saturating_sub(grace_ns)).unwrap_or(i64::MAX);
            let mut all_blobs = Vec::new();
            {
                let mut stmt = tx.prepare(
                    "SELECT blob_id FROM blobs WHERE tenant_ns = ?1 AND created_at_ns <= ?2",
                )?;
                let mut rows = stmt.query(params![ns.as_slice(), young_after])?;
                while let Some(r) = rows.next()? {
                    let bvec: Vec<u8> = r.get(0)?;
                    if let Ok(arr) = <[u8; 32]>::try_from(bvec) {
                        all_blobs.push(BlobId(arr));
                    }
                }
            }
            let mut swept_blobs = 0usize;
            for bid in all_blobs {
                if !live_blobs.contains(&bid) {
                    purge_blob_fts_in_tx(&tx, &ns, &bid, None)?;
                    tx.execute(
                        "DELETE FROM blob_keys WHERE tenant_ns = ?1 AND blob_id = ?2",
                        params![ns.as_slice(), bid.0.as_slice()],
                    )?;
                    tx.execute(
                        "DELETE FROM blobs WHERE tenant_ns = ?1 AND blob_id = ?2",
                        params![ns.as_slice(), bid.0.as_slice()],
                    )?;
                    swept_blobs += 1;
                }
            }

            // Sweep dead nodes
            let mut all_nodes = Vec::new();
            {
                let mut stmt =
                    tx.prepare("SELECT node_hash FROM tree_nodes WHERE tenant_ns = ?1")?;
                let mut rows = stmt.query(params![ns.as_slice()])?;
                while let Some(r) = rows.next()? {
                    let nvec: Vec<u8> = r.get(0)?;
                    if let Ok(arr) = <[u8; 32]>::try_from(nvec) {
                        all_nodes.push(arr);
                    }
                }
            }
            let mut swept_nodes = 0usize;
            for nh in all_nodes {
                if !live_nodes.contains(&nh) {
                    tx.execute(
                        "DELETE FROM tree_nodes WHERE tenant_ns = ?1 AND node_hash = ?2",
                        params![ns.as_slice(), nh.as_slice()],
                    )?;
                    swept_nodes += 1;
                }
            }

            tx.commit()?;
            if swept_blobs > 0 || swept_nodes > 0 || purged_index_rows > 0 {
                scrub_deleted_content(conn)?;
            }
            Ok(GcStats {
                swept_blobs,
                swept_nodes,
                protected_legal_hold_roots,
            })
        })
        .await
    }

    async fn append_log(
        &self,
        tenant: &TenantKey,
        stream: BranchId,
        seq: u64,
        record: &[u8],
    ) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let stream_i64 = i64::try_from(stream.0).unwrap_or(i64::MAX);
        let seq_i64 = i64::try_from(seq).unwrap_or(i64::MAX);
        let record = record.to_vec();
        self.run_blocking(move |conn| {
            conn.execute(
                "INSERT INTO event_log (tenant_ns, stream_id, seq, record_enc)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(tenant_ns, stream_id, seq) DO UPDATE SET record_enc = excluded.record_enc",
                params![ns.as_slice(), stream_i64, seq_i64, record],
            )?;
            Ok(())
        })
        .await
    }

    async fn read_log(
        &self,
        tenant: &TenantKey,
        stream: BranchId,
        after_seq: u64,
    ) -> Result<Vec<(u64, Vec<u8>)>, StoreError> {
        let ns = tenant_namespace(tenant);
        let stream_i64 = i64::try_from(stream.0).unwrap_or(i64::MAX);
        let after_i64 = i64::try_from(after_seq).unwrap_or(i64::MAX);
        self.run_blocking(move |conn| {
            let mut stmt = conn.prepare(
                "SELECT seq, record_enc FROM event_log
                 WHERE tenant_ns = ?1 AND stream_id = ?2 AND seq > ?3 ORDER BY seq ASC",
            )?;
            let mut rows = stmt.query(params![ns.as_slice(), stream_i64, after_i64])?;
            let mut out = Vec::new();
            while let Some(r) = rows.next()? {
                out.push((r.get::<_, i64>(0)? as u64, r.get::<_, Vec<u8>>(1)?));
            }
            Ok(out)
        })
        .await
    }

    async fn prune_log(
        &self,
        tenant: &TenantKey,
        stream: BranchId,
        through_seq: u64,
    ) -> Result<usize, StoreError> {
        let ns = tenant_namespace(tenant);
        let stream_i64 = i64::try_from(stream.0).unwrap_or(i64::MAX);
        let through_i64 = i64::try_from(through_seq).unwrap_or(i64::MAX);
        self.run_blocking(move |conn| {
            Ok(conn.execute(
                "DELETE FROM event_log WHERE tenant_ns = ?1 AND stream_id = ?2 AND seq <= ?3",
                params![ns.as_slice(), stream_i64, through_i64],
            )?)
        })
        .await
    }

    async fn state_stats(&self, tenant: &TenantKey) -> Result<StateStats, StoreError> {
        let ns = tenant_namespace(tenant);
        self.run_blocking(move |conn| {
            let (nodes, node_bytes): (i64, i64) = conn.query_row(
                "SELECT COUNT(*), COALESCE(SUM(LENGTH(canonical_bytes)), 0) FROM tree_nodes WHERE tenant_ns = ?1",
                params![ns.as_slice()],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?;
            let (log_entries, log_bytes): (i64, i64) = conn.query_row(
                "SELECT COUNT(*), COALESCE(SUM(LENGTH(record_enc)), 0) FROM event_log WHERE tenant_ns = ?1",
                params![ns.as_slice()],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )?;
            Ok(StateStats {
                nodes: nodes as u64,
                node_bytes: node_bytes as u64,
                log_entries: log_entries as u64,
                log_bytes: log_bytes as u64,
            })
        })
        .await
    }

    async fn put_state_kv(
        &self,
        tenant: &TenantKey,
        key: &str,
        value: &[u8],
    ) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let key_owned = key.to_owned();
        let enc = encrypt_tenant_bytes(tenant, key.as_bytes(), value)?;
        self.run_blocking(move |conn| {
            conn.execute(
                "INSERT INTO state_kv (tenant_ns, state_key, payload_enc)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(tenant_ns, state_key) DO UPDATE SET payload_enc = excluded.payload_enc",
                params![ns.as_slice(), key_owned, enc],
            )?;
            Ok(())
        })
        .await
    }

    async fn get_state_kv(
        &self,
        tenant: &TenantKey,
        key: &str,
    ) -> Result<Option<Vec<u8>>, StoreError> {
        let ns = tenant_namespace(tenant);
        let tenant_clone = tenant.clone();
        let key_owned = key.to_owned();
        let enc_opt = self
            .run_blocking(move |conn| {
                conn.query_row(
                    "SELECT payload_enc FROM state_kv WHERE tenant_ns = ?1 AND state_key = ?2",
                    params![ns.as_slice(), key_owned],
                    |r| r.get::<_, Vec<u8>>(0),
                )
                .optional()
                .map_err(StoreError::from)
            })
            .await?;

        enc_opt
            .map(|enc| decrypt_tenant_bytes(&tenant_clone, key.as_bytes(), &enc))
            .transpose()
    }
}

#[async_trait]
impl ConversationStore for SqliteStore {
    async fn put_conversation(
        &self,
        tenant: &TenantKey,
        key: &str,
        record: &ConversationRecord,
    ) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let key_hash = conversation_key_hash(tenant, key);
        let enc = encrypt_tenant_bytes(tenant, &key_hash, &record.state)?;
        let branch = i64::try_from(record.branch_id.0)
            .map_err(|_| StoreError::Serialization("branch id out of range".into()))?;
        let last_used = i64::try_from(record.last_used_ns).unwrap_or(i64::MAX);
        self.run_blocking(move |conn| {
            conn.execute(
                "INSERT INTO conversations (tenant_ns, key_hash, branch_id, last_used_ns, state_enc)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(tenant_ns, key_hash) DO UPDATE SET
                    branch_id = excluded.branch_id,
                    last_used_ns = excluded.last_used_ns,
                    state_enc = excluded.state_enc",
                params![ns.as_slice(), key_hash.as_slice(), branch, last_used, enc],
            )?;
            Ok(())
        })
        .await
    }

    async fn get_conversation(
        &self,
        tenant: &TenantKey,
        key: &str,
    ) -> Result<Option<ConversationRecord>, StoreError> {
        let ns = tenant_namespace(tenant);
        let key_hash = conversation_key_hash(tenant, key);
        let row = self
            .run_blocking(move |conn| {
                conn.query_row(
                    "SELECT branch_id, last_used_ns, state_enc FROM conversations
                     WHERE tenant_ns = ?1 AND key_hash = ?2",
                    params![ns.as_slice(), key_hash.as_slice()],
                    |r| {
                        Ok((
                            r.get::<_, i64>(0)?,
                            r.get::<_, i64>(1)?,
                            r.get::<_, Vec<u8>>(2)?,
                        ))
                    },
                )
                .optional()
                .map_err(StoreError::from)
            })
            .await?;
        row.map(|(branch, last_used, enc)| {
            Ok(ConversationRecord {
                branch_id: BranchId(u64::try_from(branch).map_err(|_| {
                    StoreError::Serialization("stored branch id is negative".into())
                })?),
                last_used_ns: u64::try_from(last_used).unwrap_or(0),
                state: decrypt_tenant_bytes(tenant, &key_hash, &enc)?,
            })
        })
        .transpose()
    }

    async fn delete_conversation(&self, tenant: &TenantKey, key: &str) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let key_hash = conversation_key_hash(tenant, key);
        self.run_blocking(move |conn| {
            conn.execute(
                "DELETE FROM conversations WHERE tenant_ns = ?1 AND key_hash = ?2",
                params![ns.as_slice(), key_hash.as_slice()],
            )?;
            Ok(())
        })
        .await
    }

    async fn count_conversations(&self, tenant: &TenantKey) -> Result<usize, StoreError> {
        let ns = tenant_namespace(tenant);
        self.run_blocking(move |conn| {
            let n: i64 = conn.query_row(
                "SELECT COUNT(*) FROM conversations WHERE tenant_ns = ?1",
                params![ns.as_slice()],
                |r| r.get(0),
            )?;
            Ok(usize::try_from(n).unwrap_or(0))
        })
        .await
    }

    async fn conversation_branches(&self, tenant: &TenantKey) -> Result<Vec<BranchId>, StoreError> {
        let ns = tenant_namespace(tenant);
        self.run_blocking(move |conn| {
            let mut stmt = conn.prepare(
                "SELECT DISTINCT branch_id FROM conversations WHERE tenant_ns = ?1
                 ORDER BY branch_id",
            )?;
            let rows = stmt.query_map(params![ns.as_slice()], |r| r.get::<_, i64>(0))?;
            let mut out = Vec::new();
            for row in rows {
                let id = u64::try_from(row?).map_err(|_| {
                    StoreError::Serialization("stored branch id is negative".into())
                })?;
                out.push(BranchId(id));
            }
            Ok(out)
        })
        .await
    }

    async fn prune_conversations(
        &self,
        tenant: &TenantKey,
        max_rows: usize,
        older_than_ns: u64,
    ) -> Result<Vec<BranchId>, StoreError> {
        let ns = tenant_namespace(tenant);
        let cutoff = i64::try_from(older_than_ns).unwrap_or(i64::MAX);
        let max_rows = i64::try_from(max_rows).unwrap_or(i64::MAX);
        self.run_blocking(move |conn| {
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let mut removed: Vec<i64> = Vec::new();
            {
                let mut stmt = tx.prepare(
                    "DELETE FROM conversations WHERE tenant_ns = ?1 AND last_used_ns < ?2
                     RETURNING branch_id",
                )?;
                let rows = stmt.query_map(params![ns.as_slice(), cutoff], |r| r.get(0))?;
                for row in rows {
                    removed.push(row?);
                }
            }
            // Keep the `max_rows` most recently used; ties break on the key hash so the choice is
            // stable.
            {
                let mut stmt = tx.prepare(
                    "DELETE FROM conversations WHERE tenant_ns = ?1 AND key_hash IN (
                         SELECT key_hash FROM conversations WHERE tenant_ns = ?1
                         ORDER BY last_used_ns DESC, key_hash DESC LIMIT -1 OFFSET ?2)
                     RETURNING branch_id",
                )?;
                let rows = stmt.query_map(params![ns.as_slice(), max_rows], |r| r.get(0))?;
                for row in rows {
                    removed.push(row?);
                }
            }
            tx.commit()?;
            Ok(removed
                .into_iter()
                .filter_map(|b| u64::try_from(b).ok().map(BranchId))
                .collect())
        })
        .await
    }
}

#[async_trait]
impl FtsIndex for SqliteStore {
    async fn index_atoms(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
        turn_seq: u64,
        blob_id: BlobId,
        atoms: &[LogicalAtom],
    ) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let bid_i64 = i64::try_from(branch_id.0).unwrap_or(i64::MAX);
        let turn_i64 = i64::try_from(turn_seq).unwrap_or(i64::MAX);
        let atoms = atoms.to_vec();

        self.run_blocking(move |conn| {
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let is_redacted: Option<i64> = tx
                .query_row(
                    "SELECT is_redacted FROM blobs WHERE tenant_ns = ?1 AND blob_id = ?2",
                    params![ns.as_slice(), blob_id.0.as_slice()],
                    |r| r.get(0),
                )
                .optional()?;
            if is_redacted.unwrap_or(0) != 0 {
                tx.commit()?;
                return Ok(());
            }

            // Re-indexing is idempotent per (branch, turn, blob); other turns that hold the same
            // content keep their rows.
            purge_blob_fts_in_tx(&tx, &ns, &blob_id, Some((bid_i64, turn_i64)))?;

            for atom in &atoms {
                tx.execute(
                    "INSERT INTO atoms_meta (tenant_ns, branch_id, blob_id, atom_id, turn_seq, byte_start, byte_end, line_start, line_end, text)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                    params![
                        ns.as_slice(),
                        bid_i64,
                        blob_id.0.as_slice(),
                        atom.atom_id.0 as i64,
                        turn_i64,
                        atom.span.byte_range.start as i64,
                        atom.span.byte_range.end as i64,
                        i64::from(atom.span.line_range.start),
                        i64::from(atom.span.line_range.end),
                        &atom.text,
                    ],
                )?;
                let rowid = tx.last_insert_rowid();
                tx.execute(
                    "INSERT INTO atoms_fts(rowid, text) VALUES(?1, ?2)",
                    params![rowid, &atom.text],
                )?;
            }

            let turn_entities = extract_indexable_turn_entities(&atoms);
            for ent in &turn_entities {
                tx.execute(
                    "INSERT OR IGNORE INTO turn_entities (tenant_ns, branch_id, turn_seq, blob_id, entity_key)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![
                        ns.as_slice(),
                        bid_i64,
                        turn_i64,
                        blob_id.0.as_slice(),
                        ent.as_str(),
                    ],
                )?;
            }

            tx.commit()?;
            Ok(())
        })
        .await
    }

    async fn purge_blob_atoms(
        &self,
        tenant: &TenantKey,
        blob_id: BlobId,
    ) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        self.run_blocking(move |conn| {
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            purge_blob_fts_in_tx(&tx, &ns, &blob_id, None)?;
            tx.commit()?;
            scrub_deleted_content(conn)?;
            Ok(())
        })
        .await
    }

    async fn purge_branch_index(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
    ) -> Result<(), StoreError> {
        let ns = tenant_namespace(tenant);
        let bid = i64::try_from(branch_id.0).unwrap_or(i64::MAX);
        self.run_blocking(move |conn| {
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let removed = purge_branch_rows_in_tx(&tx, &ns, bid)?;
            tx.commit()?;
            if removed > 0 {
                scrub_deleted_content(conn)?;
            }
            Ok(())
        })
        .await
    }

    async fn ctx_query(
        &self,
        tenant: &TenantKey,
        req: &CtxQueryRequest,
    ) -> Result<CtxQueryResult, StoreError> {
        let ns = tenant_namespace(tenant);
        let req = req.clone();
        let compiled_regex = match &req.mode {
            QueryMode::Regex { pattern } => Some(Regex::new(pattern)?),
            _ => None,
        };

        self.run_blocking(move |conn| {
            let bid_i64 = i64::try_from(req.branch_id.0).unwrap_or(i64::MAX);
            let max_samples = req.max_samples.max(1);

            match &req.mode {
                QueryMode::Bm25 { text } => {
                    let Some(and_expr) = build_fts5_match_expr(text) else {
                        return Ok(CtxQueryResult::default());
                    };
                    let sql = "SELECT m.blob_id, m.atom_id, m.turn_seq, m.byte_start, m.byte_end,
                                      m.line_start, m.line_end, m.text, bm25(atoms_fts) AS rank
                               FROM atoms_fts
                               JOIN atoms_meta m ON atoms_fts.rowid = m.row_id
                               WHERE atoms_fts MATCH ?1 AND m.tenant_ns = ?2 AND m.branch_id = ?3
                               ORDER BY rank ASC, m.turn_seq ASC";
                    let res = {
                        let mut stmt = conn.prepare(sql)?;
                        let mut rows = stmt.query(params![and_expr, ns.as_slice(), bid_i64])?;
                        collect_sqlite_matches(
                            &mut rows,
                            max_samples,
                            None,
                            None,
                            Some(text.as_str()),
                        )?
                    };
                    if res.total_matches > 0 {
                        return Ok(res);
                    }
                    if let Some(or_expr) = build_fts5_bm25_or_expr(text)
                        && or_expr != and_expr
                    {
                        let mut stmt = conn.prepare(sql)?;
                        let mut rows = stmt.query(params![or_expr, ns.as_slice(), bid_i64])?;
                        return collect_sqlite_matches(
                            &mut rows,
                            max_samples,
                            None,
                            None,
                            Some(text.as_str()),
                        );
                    }
                    Ok(res)
                }
                QueryMode::Regex { .. } | QueryMode::ExactSubstring { .. } => {
                    let mut stmt = conn.prepare(
                        "SELECT blob_id, atom_id, turn_seq, byte_start, byte_end,
                                line_start, line_end, text, 0.0
                         FROM atoms_meta
                         WHERE tenant_ns = ?1 AND branch_id = ?2
                         ORDER BY turn_seq ASC",
                    )?;
                    let mut rows = stmt.query(params![ns.as_slice(), bid_i64])?;
                    let query_hint = match &req.mode {
                        QueryMode::ExactSubstring { needle, .. } => Some(needle.as_str()),
                        _ => None,
                    };
                    collect_sqlite_matches(
                        &mut rows,
                        max_samples,
                        Some(&req.mode),
                        compiled_regex.as_ref(),
                        query_hint,
                    )
                }
            }
        })
        .await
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
        let bid_i64 = i64::try_from(branch_id.0).unwrap_or(i64::MAX);
        let mut unique_turns: Vec<u64> = turn_seqs.to_vec();
        unique_turns.sort_unstable();
        unique_turns.dedup();

        self.run_blocking(move |conn| {
            let mut out = Vec::new();
            for chunk in unique_turns.chunks(64) {
                let placeholders = (0..chunk.len())
                    .map(|idx| format!("?{}", idx + 3))
                    .collect::<Vec<_>>()
                    .join(", ");
                let sql = format!(
                    "SELECT m.blob_id, m.atom_id, m.turn_seq, m.byte_start, m.byte_end,
                            m.line_start, m.line_end, m.text
                     FROM atoms_meta m
                     LEFT JOIN blobs b
                       ON b.tenant_ns = m.tenant_ns AND b.blob_id = m.blob_id
                     WHERE m.tenant_ns = ?1
                       AND m.branch_id = ?2
                       AND m.turn_seq IN ({placeholders})
                       AND COALESCE(b.is_redacted, 0) = 0
                     ORDER BY m.turn_seq ASC, m.atom_id ASC"
                );
                let mut bind_vals: Vec<rusqlite::types::Value> =
                    Vec::with_capacity(chunk.len() + 2);
                bind_vals.push(rusqlite::types::Value::Blob(ns.to_vec()));
                bind_vals.push(rusqlite::types::Value::Integer(bid_i64));
                for &t in chunk {
                    bind_vals.push(rusqlite::types::Value::Integer(
                        i64::try_from(t).unwrap_or(i64::MAX),
                    ));
                }

                let mut stmt = conn.prepare(&sql)?;
                let mut rows = stmt.query(rusqlite::params_from_iter(bind_vals))?;
                while let Some(r) = rows.next()? {
                    let bid_vec: Vec<u8> = r.get(0)?;
                    let bid_arr: [u8; 32] = bid_vec
                        .try_into()
                        .map_err(|_| StoreError::Serialization("invalid blob_id length".into()))?;
                    let blob_id = BlobId(bid_arr);
                    let atom_id = AtomId(r.get::<_, i64>(1)? as u64);
                    let turn_seq = r.get::<_, i64>(2)? as u64;
                    let byte_start = r.get::<_, i64>(3)? as u64;
                    let byte_end = r.get::<_, i64>(4)? as u64;
                    let line_start = r.get::<_, i64>(5)? as u32;
                    let line_end = r.get::<_, i64>(6)? as u32;
                    let text: String = r.get(7)?;
                    let span = SourceSpan::new(
                        blob_id,
                        byte_start..byte_end,
                        line_start..line_end,
                        Some(atom_id),
                    )?;
                    out.push(QueryMatch {
                        blob_id,
                        atom_id,
                        turn_seq,
                        span,
                        excerpt: build_query_excerpt(&text, None, 2_400),
                        score_bps: 0,
                    });
                }
            }
            out.sort_by_key(|m| (m.turn_seq, m.atom_id.0));
            Ok(out)
        })
        .await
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
        let bid_i64 = i64::try_from(branch_id.0).unwrap_or(i64::MAX);
        let turn_i64 = i64::try_from(turn_seq).unwrap_or(i64::MAX);
        let mut prepared = Vec::with_capacity(embeddings.len());
        for (aid, vec) in embeddings {
            if let Some(normed) = normalize_l2(vec) {
                let mut bytes = Vec::with_capacity(normed.len().saturating_mul(4));
                for v in &normed {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                prepared.push((aid.0 as i64, normed.len() as i64, bytes));
            }
        }
        if prepared.is_empty() {
            return Ok(());
        }

        self.run_blocking(move |conn| {
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let is_redacted: Option<i64> = tx
                .query_row(
                    "SELECT is_redacted FROM blobs WHERE tenant_ns = ?1 AND blob_id = ?2",
                    params![ns.as_slice(), blob_id.0.as_slice()],
                    |r| r.get(0),
                )
                .optional()?;
            if is_redacted.unwrap_or(0) != 0 {
                tx.commit()?;
                return Ok(());
            }

            let mut stmt = tx.prepare(
                "INSERT INTO atom_embeddings (tenant_ns, branch_id, blob_id, atom_id, turn_seq, dims, vec_f32)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                 ON CONFLICT(tenant_ns, branch_id, turn_seq, blob_id, atom_id) DO UPDATE SET
                   dims = excluded.dims,
                   vec_f32 = excluded.vec_f32",
            )?;
            for (aid_i64, dims_i64, bytes) in prepared {
                stmt.execute(params![
                    ns.as_slice(),
                    bid_i64,
                    blob_id.0.as_slice(),
                    aid_i64,
                    turn_i64,
                    dims_i64,
                    bytes,
                ])?;
            }
            drop(stmt);
            tx.commit()?;
            Ok(())
        })
        .await
    }

    async fn list_unindexed_embedding_atoms(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
        limit: usize,
    ) -> Result<Vec<(u64, BlobId, AtomId, String)>, StoreError> {
        let ns = tenant_namespace(tenant);
        let bid_i64 = i64::try_from(branch_id.0).unwrap_or(i64::MAX);
        let lim = i64::try_from(limit.max(1)).unwrap_or(64);
        self.run_blocking(move |conn| {
            let mut stmt = conn.prepare(
                "SELECT m.turn_seq, m.blob_id, m.atom_id, m.text
                 FROM atoms_meta m
                 LEFT JOIN blobs b
                   ON b.tenant_ns = m.tenant_ns AND b.blob_id = m.blob_id
                 LEFT JOIN atom_embeddings e
                   ON e.tenant_ns = m.tenant_ns
                  AND e.branch_id = m.branch_id
                  AND e.turn_seq = m.turn_seq
                  AND e.blob_id = m.blob_id
                  AND e.atom_id = m.atom_id
                 WHERE m.tenant_ns = ?1
                   AND m.branch_id = ?2
                   AND COALESCE(b.is_redacted, 0) = 0
                   AND e.atom_id IS NULL
                 ORDER BY m.turn_seq ASC, m.atom_id ASC
                 LIMIT ?3",
            )?;
            let mut rows = stmt.query(params![ns.as_slice(), bid_i64, lim])?;
            let mut out = Vec::new();
            while let Some(r) = rows.next()? {
                let turn_seq = r.get::<_, i64>(0)? as u64;
                let bid_vec: Vec<u8> = r.get(1)?;
                let bid_arr: [u8; 32] = bid_vec
                    .try_into()
                    .map_err(|_| StoreError::Serialization("invalid blob_id length".into()))?;
                let atom_id = AtomId(r.get::<_, i64>(2)? as u64);
                let text: String = r.get(3)?;
                out.push((turn_seq, BlobId(bid_arr), atom_id, text));
            }
            Ok(out)
        })
        .await
    }

    async fn vector_query(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
        query_embedding: &[f32],
        query_text: Option<&str>,
        max_samples: usize,
    ) -> Result<Vec<QueryMatch>, StoreError> {
        let Some(unit_query) = normalize_l2(query_embedding) else {
            return Ok(Vec::new());
        };
        let ns = tenant_namespace(tenant);
        let bid_i64 = i64::try_from(branch_id.0).unwrap_or(i64::MAX);
        let dims_i64 = unit_query.len() as i64;
        let query_hint = query_text.map(str::to_owned);
        let limit = max_samples.max(1);

        self.run_blocking(move |conn| {
            let mut stmt = conn.prepare(
                "SELECT m.blob_id, m.atom_id, m.turn_seq, m.byte_start, m.byte_end,
                        m.line_start, m.line_end, m.text, e.vec_f32
                 FROM atom_embeddings e
                 JOIN atoms_meta m
                   ON m.tenant_ns = e.tenant_ns
                  AND m.branch_id = e.branch_id
                  AND m.turn_seq = e.turn_seq
                  AND m.blob_id = e.blob_id
                  AND m.atom_id = e.atom_id
                 LEFT JOIN blobs b
                   ON b.tenant_ns = m.tenant_ns AND b.blob_id = m.blob_id
                 WHERE e.tenant_ns = ?1
                   AND e.branch_id = ?2
                   AND e.dims = ?3
                   AND COALESCE(b.is_redacted, 0) = 0",
            )?;
            let mut rows = stmt.query(params![ns.as_slice(), bid_i64, dims_i64])?;
            let mut scored = Vec::new();
            while let Some(r) = rows.next()? {
                let vec_blob: Vec<u8> = r.get(8)?;
                let sim = dot_product_bytes(&unit_query, &vec_blob);
                if sim <= 0.0 {
                    continue;
                }
                let score_bps = ((sim.clamp(0.0, 1.0) * 10_000.0) as u32).max(1);
                let bid_vec: Vec<u8> = r.get(0)?;
                let bid_arr: [u8; 32] = bid_vec
                    .try_into()
                    .map_err(|_| StoreError::Serialization("invalid blob_id length".into()))?;
                let blob_id = BlobId(bid_arr);
                let atom_id = AtomId(r.get::<_, i64>(1)? as u64);
                let turn_seq = r.get::<_, i64>(2)? as u64;
                let byte_start = r.get::<_, i64>(3)? as u64;
                let byte_end = r.get::<_, i64>(4)? as u64;
                let line_start = r.get::<_, i64>(5)? as u32;
                let line_end = r.get::<_, i64>(6)? as u32;
                let text: String = r.get(7)?;
                let span = SourceSpan::new(
                    blob_id,
                    byte_start..byte_end,
                    line_start..line_end,
                    Some(atom_id),
                )?;
                scored.push(QueryMatch {
                    blob_id,
                    atom_id,
                    turn_seq,
                    span,
                    excerpt: build_query_excerpt(&text, query_hint.as_deref(), 420),
                    score_bps,
                });
            }
            scored.sort_by(|a, b| {
                b.score_bps
                    .cmp(&a.score_bps)
                    .then_with(|| a.turn_seq.cmp(&b.turn_seq))
                    .then_with(|| a.atom_id.0.cmp(&b.atom_id.0))
            });
            Ok(diversify_matches_by_turn(scored, limit))
        })
        .await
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
        let bid_i64 = i64::try_from(branch_id.0).unwrap_or(i64::MAX);
        let seeds_t = seed_turns.to_vec();
        let seeds_e = seed_entities.to_vec();
        let query_hint = query_text.map(str::to_owned);
        let limit = max_samples.clamp(1, 32);

        self.run_blocking(move |conn| {
            let mut edges = Vec::new();
            {
                let mut stmt = conn.prepare(
                    "SELECT te.turn_seq, te.entity_key
                     FROM turn_entities te
                     LEFT JOIN blobs b
                       ON b.tenant_ns = te.tenant_ns AND b.blob_id = te.blob_id
                     WHERE te.tenant_ns = ?1
                       AND te.branch_id = ?2
                       AND COALESCE(b.is_redacted, 0) = 0",
                )?;
                let mut rows = stmt.query(params![ns.as_slice(), bid_i64])?;
                while let Some(r) = rows.next()? {
                    let turn_seq = r.get::<_, i64>(0)? as u64;
                    let ent: String = r.get(1)?;
                    edges.push((turn_seq, ent));
                }
            }

            let ranked = compute_bipartite_ppr(&edges, &seeds_t, &seeds_e, limit);
            if ranked.is_empty() {
                return Ok(Vec::new());
            }

            let score_map: BTreeMap<u64, u32> = ranked.iter().copied().collect();
            let target_turns: Vec<u64> = ranked.iter().map(|(t, _)| *t).collect();
            let placeholders = (0..target_turns.len())
                .map(|idx| format!("?{}", idx + 3))
                .collect::<Vec<_>>()
                .join(", ");
            let sql = format!(
                "SELECT m.blob_id, m.atom_id, m.turn_seq, m.byte_start, m.byte_end,
                        m.line_start, m.line_end, m.text
                 FROM atoms_meta m
                 LEFT JOIN blobs b
                   ON b.tenant_ns = m.tenant_ns AND b.blob_id = m.blob_id
                 WHERE m.tenant_ns = ?1
                   AND m.branch_id = ?2
                   AND m.turn_seq IN ({placeholders})
                   AND COALESCE(b.is_redacted, 0) = 0
                 ORDER BY m.turn_seq ASC, m.atom_id ASC"
            );
            let mut bind_vals: Vec<rusqlite::types::Value> =
                Vec::with_capacity(target_turns.len() + 2);
            bind_vals.push(rusqlite::types::Value::Blob(ns.to_vec()));
            bind_vals.push(rusqlite::types::Value::Integer(bid_i64));
            for &t in &target_turns {
                bind_vals.push(rusqlite::types::Value::Integer(
                    i64::try_from(t).unwrap_or(i64::MAX),
                ));
            }

            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(rusqlite::params_from_iter(bind_vals))?;
            let mut by_turn: BTreeMap<u64, QueryMatch> = BTreeMap::new();
            while let Some(r) = rows.next()? {
                let turn_seq = r.get::<_, i64>(2)? as u64;
                if by_turn.contains_key(&turn_seq) {
                    continue;
                }
                let bid_vec: Vec<u8> = r.get(0)?;
                let bid_arr: [u8; 32] = bid_vec
                    .try_into()
                    .map_err(|_| StoreError::Serialization("invalid blob_id length".into()))?;
                let blob_id = BlobId(bid_arr);
                let atom_id = AtomId(r.get::<_, i64>(1)? as u64);
                let byte_start = r.get::<_, i64>(3)? as u64;
                let byte_end = r.get::<_, i64>(4)? as u64;
                let line_start = r.get::<_, i64>(5)? as u32;
                let line_end = r.get::<_, i64>(6)? as u32;
                let text: String = r.get(7)?;
                let span = SourceSpan::new(
                    blob_id,
                    byte_start..byte_end,
                    line_start..line_end,
                    Some(atom_id),
                )?;
                by_turn.insert(
                    turn_seq,
                    QueryMatch {
                        blob_id,
                        atom_id,
                        turn_seq,
                        span,
                        excerpt: build_query_excerpt(&text, query_hint.as_deref(), 420),
                        score_bps: score_map.get(&turn_seq).copied().unwrap_or(1),
                    },
                );
            }

            let mut out = Vec::with_capacity(target_turns.len());
            for (t, _) in ranked {
                if let Some(m) = by_turn.remove(&t) {
                    out.push(m);
                }
            }
            Ok(out)
        })
        .await
    }
}

fn collect_sqlite_matches(
    rows: &mut rusqlite::Rows<'_>,
    max_samples: usize,
    filter_mode: Option<&QueryMode>,
    compiled_regex: Option<&Regex>,
    query_text: Option<&str>,
) -> Result<CtxQueryResult, StoreError> {
    let mut total_matches = 0usize;
    let mut unique_blobs = BTreeSet::new();
    let mut per_turn_counts: BTreeMap<u64, u32> = BTreeMap::new();
    let mut primary = Vec::with_capacity(max_samples);
    let mut overflow = Vec::with_capacity(max_samples);
    let mut seen_turns = BTreeSet::new();

    while let Some(r) = rows.next()? {
        let text: String = r.get(7)?;
        let score_bps = if let Some(mode) = filter_mode {
            let s = score_atom_match(&text, mode, compiled_regex);
            if s == 0 {
                continue;
            }
            s
        } else {
            let rank: f64 = r.get(8)?;
            // FTS5 bm25() returns negative scores; smaller (more negative) = stronger match.
            let mag = (-rank).clamp(0.01, 100.0);
            (mag * 100.0) as u32
        };

        let bid_vec: Vec<u8> = r.get(0)?;
        let bid_arr: [u8; 32] = bid_vec
            .try_into()
            .map_err(|_| StoreError::Serialization("invalid blob_id length".into()))?;
        let blob_id = BlobId(bid_arr);
        let atom_id = AtomId(r.get::<_, i64>(1)? as u64);
        let turn_seq = r.get::<_, i64>(2)? as u64;
        let byte_start = r.get::<_, i64>(3)? as u64;
        let byte_end = r.get::<_, i64>(4)? as u64;
        let line_start = r.get::<_, i64>(5)? as u32;
        let line_end = r.get::<_, i64>(6)? as u32;

        total_matches += 1;
        unique_blobs.insert(blob_id);
        *per_turn_counts.entry(turn_seq).or_insert(0) += 1;

        let take_primary = primary.len() < max_samples && seen_turns.insert(turn_seq);
        let take_overflow = !take_primary && overflow.len() < max_samples;
        if take_primary || take_overflow {
            let span = SourceSpan::new(
                blob_id,
                byte_start..byte_end,
                line_start..line_end,
                Some(atom_id),
            )?;
            let matched = QueryMatch {
                blob_id,
                atom_id,
                turn_seq,
                span,
                excerpt: build_query_excerpt(&text, query_text, 420),
                score_bps,
            };
            if take_primary {
                primary.push(matched);
            } else {
                overflow.push(matched);
            }
        }
    }

    let need = max_samples.saturating_sub(primary.len());
    primary.extend(overflow.into_iter().take(need));

    let truncated = total_matches > primary.len();
    Ok(CtxQueryResult {
        total_matches,
        matched_blobs: unique_blobs.len(),
        per_turn_counts,
        samples: primary,
        truncated,
    })
}

pub(crate) fn diversify_matches_by_turn(
    matches: Vec<QueryMatch>,
    max_samples: usize,
) -> Vec<QueryMatch> {
    let mut primary = Vec::with_capacity(max_samples);
    let mut overflow = Vec::with_capacity(max_samples);
    let mut seen_turns = BTreeSet::new();
    for m in matches {
        if primary.len() < max_samples && seen_turns.insert(m.turn_seq) {
            primary.push(m);
        } else if overflow.len() < max_samples {
            overflow.push(m);
        }
    }
    let need = max_samples.saturating_sub(primary.len());
    primary.extend(overflow.into_iter().take(need));
    primary
}

/// Removes indexed atoms, embeddings and entity rows for a blob.
///
/// With `scope = Some((branch, turn))` only that turn's rows go (re-indexing one turn); with `None`
/// every row of the blob goes (redaction, GC, explicit purge).
fn purge_blob_fts_in_tx(
    tx: &rusqlite::Transaction<'_>,
    ns: &[u8; 32],
    blob_id: &BlobId,
    scope: Option<(i64, i64)>,
) -> Result<(), StoreError> {
    let (branch, turn) = scope.map_or((None, None), |(b, t)| (Some(b), Some(t)));
    let mut to_delete = Vec::new();
    {
        let mut stmt = tx.prepare(
            "SELECT row_id, text FROM atoms_meta
             WHERE tenant_ns = ?1 AND blob_id = ?2
               AND (?3 IS NULL OR branch_id = ?3) AND (?4 IS NULL OR turn_seq = ?4)",
        )?;
        let mut rows = stmt.query(params![ns.as_slice(), blob_id.0.as_slice(), branch, turn])?;
        while let Some(r) = rows.next()? {
            let rowid: i64 = r.get(0)?;
            let text: String = r.get(1)?;
            to_delete.push((rowid, text));
        }
    }
    for (rowid, text) in to_delete {
        tx.execute(
            "INSERT INTO atoms_fts(atoms_fts, rowid, text) VALUES('delete', ?1, ?2)",
            params![rowid, text],
        )?;
        tx.execute("DELETE FROM atoms_meta WHERE row_id = ?1", params![rowid])?;
    }
    tx.execute(
        "DELETE FROM atom_embeddings WHERE tenant_ns = ?1 AND blob_id = ?2
           AND (?3 IS NULL OR branch_id = ?3) AND (?4 IS NULL OR turn_seq = ?4)",
        params![ns.as_slice(), blob_id.0.as_slice(), branch, turn],
    )?;
    tx.execute(
        "DELETE FROM turn_entities WHERE tenant_ns = ?1 AND blob_id = ?2
           AND (?3 IS NULL OR branch_id = ?3) AND (?4 IS NULL OR turn_seq = ?4)",
        params![ns.as_slice(), blob_id.0.as_slice(), branch, turn],
    )?;
    Ok(())
}

/// Removes every indexed atom, embedding and entity row of one branch. Returns how many atom rows
/// went.
fn purge_branch_rows_in_tx(
    tx: &rusqlite::Transaction<'_>,
    ns: &[u8; 32],
    branch: i64,
) -> Result<usize, StoreError> {
    let mut to_delete = Vec::new();
    {
        let mut stmt = tx.prepare(
            "SELECT row_id, text FROM atoms_meta WHERE tenant_ns = ?1 AND branch_id = ?2",
        )?;
        let mut rows = stmt.query(params![ns.as_slice(), branch])?;
        while let Some(r) = rows.next()? {
            to_delete.push((r.get::<_, i64>(0)?, r.get::<_, String>(1)?));
        }
    }
    for (rowid, text) in &to_delete {
        tx.execute(
            "INSERT INTO atoms_fts(atoms_fts, rowid, text) VALUES('delete', ?1, ?2)",
            params![rowid, text],
        )?;
        tx.execute("DELETE FROM atoms_meta WHERE row_id = ?1", params![rowid])?;
    }
    tx.execute(
        "DELETE FROM atom_embeddings WHERE tenant_ns = ?1 AND branch_id = ?2",
        params![ns.as_slice(), branch],
    )?;
    tx.execute(
        "DELETE FROM turn_entities WHERE tenant_ns = ?1 AND branch_id = ?2",
        params![ns.as_slice(), branch],
    )?;
    Ok(to_delete.len())
}

/// Makes prior deletes physical: merges FTS5 segments so deleted terms leave the index, then
/// truncates the WAL. Freed pages are already zeroed by `secure_delete`.
fn scrub_deleted_content(conn: &Connection) -> Result<(), StoreError> {
    conn.execute("INSERT INTO atoms_fts(atoms_fts) VALUES('optimize')", [])?;
    // Returns a row in WAL mode and in rollback mode alike.
    conn.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(()))?;
    Ok(())
}

/// Extracts up to `12` unique lowercased entity keys per turn for bipartite entity-turn indexing.
pub(crate) fn extract_indexable_turn_entities(atoms: &[LogicalAtom]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for atom in atoms {
        for noun in compressllm_core::kernel::extract_salient_proper_nouns(&atom.text) {
            let low = noun.to_ascii_lowercase();
            if seen.insert(low.clone()) {
                out.push(low);
                if out.len() >= 12 {
                    return out;
                }
            }
        }
        for ent in compressllm_core::kernel::extract_deterministic_entities(
            &atom.text,
            &BlobKind::TurnText,
        ) {
            let low = ent.label().to_ascii_lowercase();
            if seen.insert(low.clone()) {
                out.push(low);
                if out.len() >= 12 {
                    return out;
                }
            }
        }
    }
    out
}

/// Pure-Rust 2-iteration IDF-weighted bipartite Personalized PageRank over `(turn_seq, entity_key)` edges.
pub(crate) fn compute_bipartite_ppr(
    edges: &[(u64, String)],
    seed_turns: &[u64],
    seed_entities: &[String],
    max_results: usize,
) -> Vec<(u64, u32)> {
    if edges.is_empty() || max_results == 0 {
        return Vec::new();
    }

    let mut turn_to_ents: BTreeMap<u64, Vec<&str>> = BTreeMap::new();
    let mut ent_to_turns: BTreeMap<&str, Vec<u64>> = BTreeMap::new();
    for (t, e) in edges {
        turn_to_ents.entry(*t).or_default().push(e.as_str());
        ent_to_turns.entry(e.as_str()).or_default().push(*t);
    }
    for ents in turn_to_ents.values_mut() {
        ents.sort_unstable();
        ents.dedup();
    }
    for turns in ent_to_turns.values_mut() {
        turns.sort_unstable();
        turns.dedup();
    }

    let seed_turn_set: BTreeSet<u64> = seed_turns.iter().copied().collect();
    let mut seed_ent_set: BTreeSet<String> = BTreeSet::new();
    for e in seed_entities {
        let low = e.trim().to_ascii_lowercase();
        if low.len() >= 3 {
            seed_ent_set.insert(low);
        }
    }

    let mut t_score: BTreeMap<u64, f64> = BTreeMap::new();
    if !seed_turn_set.is_empty() {
        let w = 1.0 / seed_turn_set.len() as f64;
        for &t in &seed_turn_set {
            t_score.insert(t, w);
        }
    }

    let mut e_seed_w: BTreeMap<&str, f64> = BTreeMap::new();
    if !seed_ent_set.is_empty() {
        let w = 1.0 / seed_ent_set.len() as f64;
        for se in &seed_ent_set {
            if let Some((k, _)) = ent_to_turns.get_key_value(se.as_str()) {
                e_seed_w.insert(*k, w);
            }
        }
    }

    if t_score.is_empty() && e_seed_w.is_empty() {
        return Vec::new();
    }

    for _iter in 0..2 {
        let mut e_score: BTreeMap<&str, f64> = e_seed_w.clone();
        for (&t, &ts) in &t_score {
            if let Some(ents) = turn_to_ents.get(&t) {
                let deg = ents.len().max(1) as f64;
                let share = ts / deg;
                for &e in ents {
                    *e_score.entry(e).or_insert(0.0) += share;
                }
            }
        }

        let mut next_t: BTreeMap<u64, f64> = BTreeMap::new();
        for (&t, &seed_val) in &t_score {
            if seed_turn_set.contains(&t) {
                next_t.insert(t, 0.25 * seed_val);
            }
        }
        for (e, es) in e_score {
            if let Some(turns) = ent_to_turns.get(e) {
                let df = turns.len().max(1) as f64;
                let idf = 1.0 / (1.0 + df).ln().max(0.25);
                let delta = 0.75 * es * idf / df;
                for &t in turns {
                    *next_t.entry(t).or_insert(0.0) += delta;
                }
            }
        }
        t_score = next_t;
    }

    let mut ranked: Vec<(u64, f64)> = t_score
        .into_iter()
        .filter(|(t, s)| !seed_turn_set.contains(t) && *s > 0.0)
        .collect();
    if ranked.is_empty() {
        return Vec::new();
    }
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let max_s = ranked[0].1.max(1e-12);
    ranked
        .into_iter()
        .take(max_results)
        .map(|(t, s)| {
            let bps = ((s / max_s) * 10_000.0).clamp(1.0, 10_000.0) as u32;
            (t, bps)
        })
        .collect()
}

/// Sanitizes arbitrary user queries into safe quoted FTS5 `AND` terms (preventing operator/punctuation syntax errors).
pub fn build_fts5_match_expr(raw: &str) -> Option<String> {
    let terms: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|t| !t.is_empty())
        .map(|t| format!("\"{}\"", t.replace('"', "\"\"")))
        .collect();
    if terms.is_empty() {
        None
    } else {
        Some(terms.join(" "))
    }
}

pub(crate) fn is_english_stopword(lower: &str) -> bool {
    matches!(
        lower,
        "a" | "an"
            | "the"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "am"
            | "do"
            | "does"
            | "did"
            | "how"
            | "what"
            | "when"
            | "where"
            | "who"
            | "whom"
            | "whose"
            | "which"
            | "why"
            | "about"
            | "before"
            | "after"
            | "during"
            | "many"
            | "much"
            | "more"
            | "most"
            | "some"
            | "any"
            | "just"
            | "very"
            | "really"
            | "also"
            | "there"
            | "here"
            | "between"
            | "other"
            | "over"
            | "under"
            | "again"
            | "further"
            | "once"
            | "only"
            | "same"
            | "such"
            | "both"
            | "each"
            | "while"
            | "will"
            | "shall"
            | "may"
            | "might"
            | "must"
            | "her"
            | "his"
            | "their"
            | "our"
            | "your"
            | "my"
            | "me"
            | "us"
            | "him"
            | "mine"
            | "yours"
            | "ours"
            | "theirs"
            | "myself"
            | "yourself"
            | "in"
            | "on"
            | "at"
            | "to"
            | "for"
            | "of"
            | "with"
            | "by"
            | "from"
            | "and"
            | "or"
            | "but"
            | "if"
            | "that"
            | "this"
            | "these"
            | "those"
            | "it"
            | "its"
            | "they"
            | "them"
            | "she"
            | "he"
            | "we"
            | "you"
            | "i"
            | "can"
            | "could"
            | "would"
            | "should"
            | "has"
            | "have"
            | "had"
            | "not"
            | "into"
            | "as"
            | "than"
            | "then"
    )
}

fn extract_quoted_phrases(raw: &str) -> Vec<String> {
    let chars: Vec<(usize, char)> = raw.char_indices().collect();
    let mut phrases = Vec::new();
    let mut idx = 0usize;
    while idx < chars.len() {
        let (start_byte, q) = chars[idx];
        if q == '\'' || q == '"' {
            let prev_is_alnum = idx > 0 && chars[idx - 1].1.is_alphanumeric();
            if q == '\'' && prev_is_alnum {
                idx += 1;
                continue;
            }
            if let Some(rel_end) = chars[idx + 1..].iter().position(|(_, ch)| *ch == q) {
                let end_idx = idx + 1 + rel_end;
                let next_is_alnum =
                    end_idx + 1 < chars.len() && chars[end_idx + 1].1.is_alphanumeric();
                if q == '\'' && next_is_alnum {
                    idx += 1;
                    continue;
                }
                let inner_start = start_byte + q.len_utf8();
                let inner_end = chars[end_idx].0;
                let inner = &raw[inner_start..inner_end];
                let words: Vec<&str> = inner
                    .split(|c: char| !c.is_alphanumeric() && c != '_')
                    .filter(|w| !w.is_empty())
                    .collect();
                if words.len() >= 2 {
                    phrases.push(words.join(" "));
                }
                idx = end_idx + 1;
                continue;
            }
        }
        idx += 1;
    }
    phrases
}

/// Builds a stopword-filtered FTS5 `OR` expression (preserving quoted phrases) when strict `AND` yields 0 matches.
pub fn build_fts5_bm25_or_expr(raw: &str) -> Option<String> {
    let mut seen = BTreeSet::new();
    let mut terms = Vec::new();
    for phrase in extract_quoted_phrases(raw) {
        let key = phrase.to_ascii_lowercase();
        if seen.insert(key) {
            terms.push(format!("\"{}\"", phrase.replace('"', "\"\"")));
        }
    }
    for tok in raw.split(|c: char| !c.is_alphanumeric() && c != '_') {
        let lower = tok.to_ascii_lowercase();
        if lower.len() < 2 || is_english_stopword(&lower) {
            continue;
        }
        if seen.insert(lower) {
            terms.push(format!("\"{}\"", tok.replace('"', "\"\"")));
        }
    }
    if terms.is_empty() {
        None
    } else {
        Some(terms.join(" OR "))
    }
}

/// Reciprocal Rank Fusion (`K = 60`) combining arbitrary sparse/dense/sub-query match lists,
/// preserving turn diversification across up to `max_samples` distinct results.
pub fn fuse_rrf_lists(lists: &[&[QueryMatch]], max_samples: usize) -> Vec<QueryMatch> {
    let non_empty: Vec<&[QueryMatch]> = lists.iter().copied().filter(|l| !l.is_empty()).collect();
    if non_empty.is_empty() {
        return Vec::new();
    }
    if non_empty.len() == 1 {
        return diversify_matches_by_turn(non_empty[0].to_vec(), max_samples.max(1));
    }

    const K: f64 = 60.0;
    let mut fused: BTreeMap<(BlobId, AtomId), (f64, QueryMatch)> = BTreeMap::new();

    for list in non_empty {
        for (rank, m) in list.iter().enumerate() {
            let contrib = 1.0 / (K + rank as f64 + 1.0);
            fused
                .entry((m.blob_id, m.atom_id))
                .and_modify(|(score, existing)| {
                    *score += contrib;
                    if m.excerpt.len() > existing.excerpt.len() {
                        existing.excerpt = m.excerpt.clone();
                    }
                })
                .or_insert_with(|| (contrib, m.clone()));
        }
    }

    let mut ranked: Vec<(f64, QueryMatch)> = fused
        .into_values()
        .map(|(rrf_score, mut m)| {
            m.score_bps = ((rrf_score * 300_000.0).min(10_000.0) as u32).max(1);
            (rrf_score, m)
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.turn_seq.cmp(&b.1.turn_seq))
            .then_with(|| a.1.atom_id.0.cmp(&b.1.atom_id.0))
    });

    let ordered: Vec<QueryMatch> = ranked.into_iter().map(|(_, m)| m).collect();
    diversify_matches_by_turn(ordered, max_samples.max(1))
}

/// Reciprocal Rank Fusion (`K = 60`) combining sparse BM25 and dense vector matches,
/// preserving turn diversification across up to `max_samples` distinct results.
pub fn fuse_rrf_matches(
    bm25: &[QueryMatch],
    dense: &[QueryMatch],
    max_samples: usize,
) -> Vec<QueryMatch> {
    fuse_rrf_lists(&[bm25, dense], max_samples)
}

pub(crate) fn normalize_l2(vec: &[f32]) -> Option<Vec<f32>> {
    let sq_sum: f32 = vec
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .map(|x| x * x)
        .sum();
    if sq_sum <= 1e-12 {
        return None;
    }
    let norm = sq_sum.sqrt();
    Some(
        vec.iter()
            .map(|&x| if x.is_finite() { x / norm } else { 0.0 })
            .collect(),
    )
}

fn dot_product_bytes(unit_query: &[f32], blob_le: &[u8]) -> f32 {
    if blob_le.len() != unit_query.len().saturating_mul(4) {
        return 0.0;
    }
    let mut acc = 0.0f32;
    for (&q, chunk) in unit_query.iter().zip(blob_le.as_chunks::<4>().0) {
        acc += q * f32::from_le_bytes(*chunk);
    }
    acc
}

fn is_excerpt_framing_word(lower: &str) -> bool {
    is_english_stopword(lower)
        || matches!(
            lower,
            "previous"
                | "conversation"
                | "remember"
                | "remind"
                | "checking"
                | "chat"
                | "mentioned"
                | "earlier"
                | "please"
                | "currently"
                | "going"
                | "back"
                | "tell"
        )
}

fn query_keywords_for_excerpt(query: Option<&str>) -> Vec<String> {
    let Some(q) = query else {
        return Vec::new();
    };
    let mut scored: Vec<(bool, String)> = Vec::new();
    for (idx, tok) in q
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .enumerate()
    {
        let lower = tok.to_ascii_lowercase();
        if lower.len() < 2 || is_excerpt_framing_word(&lower) {
            continue;
        }
        let is_all_caps = tok.len() >= 2
            && tok.chars().any(|c| c.is_alphabetic())
            && tok.chars().all(|c| !c.is_alphabetic() || c.is_uppercase());
        let has_digit = tok.chars().any(|c| c.is_ascii_digit());
        let starts_upper_mid = idx > 0 && tok.chars().next().is_some_and(|c| c.is_uppercase());
        scored.push((is_all_caps || has_digit || starts_upper_mid, lower));
    }
    scored.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.len().cmp(&a.1.len()))
            .then_with(|| a.1.cmp(&b.1))
    });
    let mut seen = BTreeSet::new();
    let mut tokens = Vec::with_capacity(scored.len());
    for (_, tok) in scored {
        if seen.insert(tok.clone()) {
            tokens.push(tok);
        }
    }
    tokens
}

fn try_build_markdown_table_excerpt(
    header: &str,
    body: &str,
    query: Option<&str>,
    max_chars: usize,
) -> Option<String> {
    let lines: Vec<&str> = body.lines().collect();
    let table_indices: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| l.trim_start().starts_with('|'))
        .map(|(i, _)| i)
        .collect();
    if table_indices.len() < 2 {
        return None;
    }

    let first_tbl = table_indices[0];
    let mut parts: Vec<String> = Vec::new();
    let mut used = header.chars().count();
    let table_budget = max_chars.max(1_200);

    if let Some(prev_line) = lines[..first_tbl]
        .iter()
        .rev()
        .map(|l| l.trim())
        .find(|l| !l.is_empty())
    {
        let snippet: String = prev_line.chars().take(180).collect();
        used = used.saturating_add(snippet.chars().count() + 1);
        parts.push(snippet);
    }

    let header_line = lines[first_tbl].trim();
    parts.push(header_line.to_owned());
    used = used.saturating_add(header_line.chars().count() + 1);

    let mut data_start_pos = 1usize;
    if table_indices.len() >= 2 {
        let second_line = lines[table_indices[1]].trim();
        if second_line.contains("---") {
            parts.push(second_line.to_owned());
            used = used.saturating_add(second_line.chars().count() + 1);
            data_start_pos = 2;
        }
    }

    let keywords = query_keywords_for_excerpt(query);
    let data_lines: Vec<&str> = table_indices[data_start_pos..]
        .iter()
        .map(|&idx| lines[idx].trim())
        .collect();

    let matching_rows: Vec<&str> = if keywords.is_empty() {
        Vec::new()
    } else {
        data_lines
            .iter()
            .copied()
            .filter(|row| {
                let lower = row.to_ascii_lowercase();
                keywords.iter().any(|k| lower.contains(k.as_str()))
            })
            .collect()
    };

    let selected = if matching_rows.is_empty() {
        data_lines
    } else {
        matching_rows
    };

    for row in selected {
        let len = row.chars().count() + 1;
        if used.saturating_add(len) > table_budget {
            break;
        }
        parts.push(row.to_owned());
        used = used.saturating_add(len);
    }

    Some(format!("{header}{}", parts.join("\n")))
}

/// Builds a bounded UTF-8 excerpt preserving any leading `[...]` session header, Markdown table headers/rows,
/// and centering non-table text on the best query token match.
pub fn build_query_excerpt(text: &str, query: Option<&str>, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }

    let (header, body) = if text.starts_with('[') {
        if let Some(close_idx) = text.find(']') {
            let after_bracket = &text[close_idx + 1..];
            let ws_len = after_bracket.len() - after_bracket.trim_start().len();
            let split_at = close_idx + 1 + ws_len;
            if text[..split_at].chars().count() <= 80 {
                (&text[..split_at], &text[split_at..])
            } else {
                ("", text)
            }
        } else {
            ("", text)
        }
    } else {
        ("", text)
    };

    if let Some(table_excerpt) = try_build_markdown_table_excerpt(header, body, query, max_chars) {
        return table_excerpt;
    }

    if text.chars().count() <= max_chars {
        return text.to_owned();
    }

    let header_chars = header.chars().count();
    let rem = max_chars.saturating_sub(header_chars);
    if rem == 0 {
        return text.chars().take(max_chars).collect();
    }

    let body_indices: Vec<(usize, char)> = body.char_indices().collect();
    if body_indices.len() <= rem {
        return format!("{header}{body}");
    }

    let mut target_char_pos: Option<usize> = None;
    let tokens = query_keywords_for_excerpt(query);
    if !tokens.is_empty() {
        let body_lower = body.to_ascii_lowercase();
        for tok in &tokens {
            if let Some(byte_pos) = body_lower.find(tok.as_str()) {
                let char_pos = body_indices
                    .binary_search_by_key(&byte_pos, |(b, _)| *b)
                    .unwrap_or_else(|i| i.saturating_sub(1));
                target_char_pos = Some(char_pos);
                break;
            }
        }
    }

    let mut out = String::from(header);
    match target_char_pos {
        Some(pos) if pos > rem / 3 => {
            let half = rem / 2;
            let max_start = body_indices.len().saturating_sub(rem);
            let start_char = pos.saturating_sub(half).min(max_start);
            let end_char = (start_char + rem).min(body_indices.len());
            let start_byte = body_indices[start_char].0;
            let end_byte = if end_char < body_indices.len() {
                body_indices[end_char].0
            } else {
                body.len()
            };
            if start_char > 0 {
                out.push_str("...");
            }
            out.push_str(&body[start_byte..end_byte]);
            if end_char < body_indices.len() {
                out.push_str("...");
            }
        }
        _ => {
            let end_byte = if rem < body_indices.len() {
                body_indices[rem].0
            } else {
                body.len()
            };
            out.push_str(&body[..end_byte]);
            out.push_str("...");
        }
    }
    out
}

fn encode_hashes(hashes: &[[u8; 32]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + hashes.len() * 32);
    out.extend_from_slice(&u32::try_from(hashes.len()).unwrap_or(0).to_le_bytes());
    for h in hashes {
        out.extend_from_slice(h);
    }
    out
}

fn decode_hashes(bytes: &[u8]) -> Result<Vec<[u8; 32]>, StoreError> {
    if bytes.len() < 4 {
        return Err(StoreError::Serialization("truncated hash list".into()));
    }
    let len_bytes: [u8; 4] = bytes[..4]
        .try_into()
        .map_err(|_| StoreError::Serialization("corrupt hash list header".into()))?;
    let count = u32::from_le_bytes(len_bytes) as usize;
    let expected_body = count
        .checked_mul(32)
        .ok_or_else(|| StoreError::Serialization("hash list count overflow".into()))?;
    let body = &bytes[4..];
    if body.len() != expected_body {
        return Err(StoreError::Serialization("corrupt hash list length".into()));
    }
    let mut out = Vec::with_capacity(count);
    out.extend_from_slice(body.as_chunks::<32>().0);
    Ok(out)
}

fn encode_blob_ids(ids: &[BlobId]) -> Vec<u8> {
    let raw: Vec<[u8; 32]> = ids.iter().map(|b| b.0).collect();
    encode_hashes(&raw)
}

fn decode_blob_ids(bytes: &[u8]) -> Result<Vec<BlobId>, StoreError> {
    Ok(decode_hashes(bytes)?.into_iter().map(BlobId).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fts5_sanitizer_escapes_punctuation_and_operators() {
        assert_eq!(
            build_fts5_match_expr("src/auth.rs:42 NOT \"hello\""),
            Some("\"src\" \"auth\" \"rs\" \"42\" \"NOT\" \"hello\"".into())
        );
        assert_eq!(build_fts5_match_expr("...---///"), None);
    }

    #[test]
    fn decode_hashes_rejects_corrupt_or_overflowing_inputs() {
        assert!(matches!(
            decode_hashes(&[1, 2]),
            Err(StoreError::Serialization(_))
        ));
        let mut overflow = Vec::new();
        overflow.extend_from_slice(&u32::MAX.to_le_bytes());
        overflow.extend_from_slice(&[0u8; 32]);
        assert!(matches!(
            decode_hashes(&overflow),
            Err(StoreError::Serialization(_))
        ));
    }

    #[tokio::test]
    async fn sqlite_dek_column_is_kek_wrapped_and_opaque() {
        let store = SqliteStore::open_in_memory().unwrap();
        let t1 = TenantKey::from_bytes([9u8; 32]);
        let t2 = TenantKey::from_bytes([10u8; 32]);
        let ns1 = tenant_namespace(&t1);
        let plain = b"envelope-protected payload secret";
        let bid = store
            .put_blob(&t1, &BlobKind::TurnText, plain, 123)
            .await
            .unwrap();

        let (raw_dek, raw_enc): (Vec<u8>, Vec<u8>) = {
            let conn = store.conn.lock().unwrap();
            let dek_col: Vec<u8> = conn
                .query_row(
                    "SELECT dek FROM blob_keys WHERE tenant_ns = ?1 AND blob_id = ?2",
                    params![ns1.as_slice(), bid.0.as_slice()],
                    |r| r.get(0),
                )
                .unwrap();
            let enc_col: Vec<u8> = conn
                .query_row(
                    "SELECT payload_enc FROM blobs WHERE tenant_ns = ?1 AND blob_id = ?2",
                    params![ns1.as_slice(), bid.0.as_slice()],
                    |r| r.get(0),
                )
                .unwrap();
            (dek_col, enc_col)
        };

        // Wrapped DEK is 24B nonce + 32B key + 16B Poly1305 tag = 72 bytes (not raw 32B key).
        assert_eq!(raw_dek.len(), 72);
        // Using the wrapped column directly as an unwrapped DEK must fail AEAD verification.
        assert!(decrypt_blob(&BlobDek([0u8; 32]), &ns1, &bid, &raw_enc).is_err());
        // Unwrapping with a wrong tenant key must fail.
        assert!(unwrap_dek(&t2, &ns1, &bid, &raw_dek).is_err());
        // Unwrapping with the owning tenant key and decrypting succeeds.
        let dek = unwrap_dek(&t1, &ns1, &bid, &raw_dek).unwrap();
        assert_eq!(decrypt_blob(&dek, &ns1, &bid, &raw_enc).unwrap(), plain);
    }

    #[tokio::test]
    async fn sqlite_bm25_natural_language_question_falls_back_to_or_ranking() {
        let store = SqliteStore::open_in_memory().unwrap();
        let tenant = TenantKey::from_bytes([0x11; 32]);
        let seg = compressllm_core::segment::DefaultLogicalSegmenter;
        let est = compressllm_core::DefaultHeuristicEstimator;

        let t1 = b"Jolene enjoyed yoga in nature and practiced gratitude at the retreat.";
        let t2 = b"Alice talked about adopting a cat next spring.";
        for (idx, payload) in [t1.as_slice(), t2.as_slice()].into_iter().enumerate() {
            let bid = store
                .put_blob(&tenant, &BlobKind::TurnText, payload, (idx as u64 + 1) * 10)
                .await
                .unwrap();
            let atoms = compressllm_core::segment::Segmenter::segment(
                &seg,
                bid,
                &BlobKind::TurnText,
                payload,
                500,
                &est,
            );
            store
                .index_atoms(&tenant, BranchId::MAIN, idx as u64 + 1, bid, &atoms)
                .await
                .unwrap();
        }

        let res = store
            .ctx_query(
                &tenant,
                &CtxQueryRequest {
                    branch_id: BranchId::MAIN,
                    mode: QueryMode::Bm25 {
                        text: "How does Jolene feel about her mindfulness and gratitude retreat?"
                            .into(),
                    },
                    max_samples: 5,
                    page_token_limit: 500,
                },
            )
            .await
            .unwrap();
        assert!(res.total_matches >= 1);
        assert!(res.samples[0].excerpt.contains("Jolene"));
    }

    #[tokio::test]
    async fn fts5_bm25_or_expr_preserves_quoted_phrases_and_ranks_named_events_first() {
        let expr = build_fts5_bm25_or_expr(
            "Which event did I attend first, the 'Effective Time Management' workshop or the 'Data Analysis using Python' webinar?",
        )
        .expect("non-empty OR expr");
        assert!(expr.contains("\"Effective Time Management\""));
        assert!(expr.contains("\"Data Analysis using Python\""));
        assert!(!expr.contains("\"did\""));

        let store = SqliteStore::open_in_memory().unwrap();
        let tenant = TenantKey::from_bytes([0x11; 32]);
        let seg = compressllm_core::segment::DefaultLogicalSegmenter;
        let est = compressllm_core::DefaultHeuristicEstimator;

        let turns = [
            b"I attended a local networking event last month before my trip.".as_slice(),
            b"[Session 2 | 2023/05/28] I really liked the Data Analysis using Python webinar two months ago.".as_slice(),
        ];
        for (idx, payload) in turns.into_iter().enumerate() {
            let bid = store
                .put_blob(&tenant, &BlobKind::TurnText, payload, (idx as u64 + 1) * 10)
                .await
                .unwrap();
            let atoms = compressllm_core::segment::Segmenter::segment(
                &seg,
                bid,
                &BlobKind::TurnText,
                payload,
                500,
                &est,
            );
            store
                .index_atoms(&tenant, BranchId::MAIN, idx as u64 + 1, bid, &atoms)
                .await
                .unwrap();
        }

        let res = store
            .ctx_query(
                &tenant,
                &CtxQueryRequest {
                    branch_id: BranchId::MAIN,
                    mode: QueryMode::Bm25 {
                        text: "Which event did I attend first, the 'Data Analysis using Python' webinar?".into(),
                    },
                    max_samples: 5,
                    page_token_limit: 500,
                },
            )
            .await
            .unwrap();
        assert!(res.total_matches >= 1);
        assert!(
            res.samples[0]
                .excerpt
                .contains("Data Analysis using Python")
        );
    }

    #[test]
    fn build_query_excerpt_keeps_session_header_and_centers_on_match() {
        let filler = "we discussed routine errands and grocery shopping lists ".repeat(10);
        let full = format!(
            "[Session 2 | 2023/03/22 (Wed) 09:15] {filler}and the GPS system stopped functioning correctly after the first service."
        );
        let excerpt = build_query_excerpt(
            &full,
            Some("What was the first issue with my car? GPS system service"),
            180,
        );
        assert!(excerpt.starts_with("[Session 2 | 2023/03/22 (Wed) 09:15] "));
        assert!(excerpt.contains("GPS system"));
        assert!(excerpt.chars().count() <= 190);

        let dino_body = format!(
            "[Session 1 | 2023/05/01] We talked about a previous conversation book illustration. {} The Plesiosaur had a blue scaly body in the picture.",
            "Here is general commentary about dinosaurs and bedtime stories. ".repeat(8)
        );
        let dino_excerpt = build_query_excerpt(
            &dino_body,
            Some("In our previous conversation, what color was the Plesiosaur body?"),
            160,
        );
        assert!(
            dino_excerpt.contains("blue scaly body"),
            "dino_excerpt={dino_excerpt}"
        );
    }

    /// A database written at schema version 1 (before the conversation table) opens at the
    /// current version with its data intact, and the new table works.
    #[tokio::test]
    async fn version_one_database_migrates_to_the_conversation_table() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join("v1.sqlite");
        let tenant = TenantKey::from_bytes([0x21; 32]);
        {
            let mut conn = Connection::open(&db).unwrap();
            let tx = conn.transaction().unwrap();
            migrate_0_to_1(&tx).unwrap();
            tx.execute_batch("PRAGMA user_version = 1;").unwrap();
            tx.commit().unwrap();
            let ns = tenant_namespace(&tenant);
            let enc = encrypt_tenant_bytes(&tenant, b"old-key", b"old value").unwrap();
            conn.execute(
                "INSERT INTO state_kv (tenant_ns, state_key, payload_enc) VALUES (?1, 'old-key', ?2)",
                params![ns.as_slice(), enc],
            )
            .unwrap();
            let has_table: bool = conn
                .query_row(
                    "SELECT 1 FROM sqlite_master WHERE name = 'conversations'",
                    [],
                    |_| Ok(true),
                )
                .optional()
                .unwrap()
                .unwrap_or(false);
            assert!(!has_table, "version 1 has no conversation table");
        }

        let store = SqliteStore::open(&db, DurabilityMode::Normal).unwrap();
        let version: i64 = Connection::open(&db)
            .unwrap()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(version, SCHEMA_VERSION);
        assert_eq!(
            store.get_state_kv(&tenant, "old-key").await.unwrap(),
            Some(b"old value".to_vec())
        );
        let rec = ConversationRecord {
            branch_id: BranchId(4),
            last_used_ns: 9,
            state: b"s".to_vec(),
        };
        store.put_conversation(&tenant, "k", &rec).await.unwrap();
        assert_eq!(
            store.get_conversation(&tenant, "k").await.unwrap(),
            Some(rec)
        );
    }

    #[tokio::test]
    async fn sqlite_bm25_diversifies_across_turns_before_repeating_same_turn() {
        let store = SqliteStore::open_in_memory().unwrap();
        let tenant = TenantKey::from_bytes([0x11; 32]);
        let seg = compressllm_core::segment::DefaultLogicalSegmenter;
        let est = compressllm_core::DefaultHeuristicEstimator;

        let long_turn_1 = [
            "Model kit hobby note 1: bought a simple Revell F-15 Eagle model kit.\n\n",
            "Model kit paint tools note 2: model kit brushes and glue.\n\n",
            "Model kit storage shelf note 3: model kit boxes in closet.\n\n",
            "Model kit club meeting note 4: discussed model kit kits.\n\n",
            "Model kit decal sheet note 5: extra model kit decals.",
        ]
        .concat();
        let turns = [
            long_turn_1.as_bytes().to_vec(),
            b"Finished a Tamiya 1/48 scale Spitfire Mk.V model kit in May.".to_vec(),
            b"Started a 1/16 scale German Tiger I tank model kit last fall.".to_vec(),
            b"Found a 1/72 scale B-29 bomber model kit at the hobby show.".to_vec(),
            b"Bought a 1/24 scale '69 Camaro model kit for the weekend.".to_vec(),
        ];

        for (idx, payload) in turns.iter().enumerate() {
            let bid = store
                .put_blob(&tenant, &BlobKind::TurnText, payload, (idx as u64 + 1) * 10)
                .await
                .unwrap();
            let atoms = compressllm_core::segment::Segmenter::segment(
                &seg,
                bid,
                &BlobKind::TurnText,
                payload,
                12,
                &est,
            );
            store
                .index_atoms(&tenant, BranchId::MAIN, idx as u64 + 1, bid, &atoms)
                .await
                .unwrap();
        }

        let res = store
            .ctx_query(
                &tenant,
                &CtxQueryRequest {
                    branch_id: BranchId::MAIN,
                    mode: QueryMode::Bm25 {
                        text: "How many model kit builds have I worked on?".into(),
                    },
                    max_samples: 5,
                    page_token_limit: 500,
                },
            )
            .await
            .unwrap();
        let distinct_turns: BTreeSet<u64> = res.samples.iter().map(|s| s.turn_seq).collect();
        assert_eq!(distinct_turns.len(), 5, "samples={:?}", res.samples);
    }

    #[tokio::test]
    async fn sqlite_fts_porter_stemming_matches_morphological_variants() {
        let store = SqliteStore::open_in_memory().unwrap();
        let tenant = TenantKey::from_bytes([0x11; 32]);
        let seg = compressllm_core::segment::DefaultLogicalSegmenter;
        let est = compressllm_core::DefaultHeuristicEstimator;

        let turns = [
            b"I led a data analysis project for the marketing research team last semester."
                .as_slice(),
            b"Separate discussion about baking sourdough bread on weekends.".as_slice(),
        ];
        for (idx, payload) in turns.iter().enumerate() {
            let bid = store
                .put_blob(&tenant, &BlobKind::TurnText, payload, (idx as u64 + 1) * 10)
                .await
                .unwrap();
            let atoms = compressllm_core::segment::Segmenter::segment(
                &seg,
                bid,
                &BlobKind::TurnText,
                payload,
                500,
                &est,
            );
            store
                .index_atoms(&tenant, BranchId::MAIN, idx as u64 + 1, bid, &atoms)
                .await
                .unwrap();
        }

        let res = store
            .ctx_query(
                &tenant,
                &CtxQueryRequest {
                    branch_id: BranchId::MAIN,
                    mode: QueryMode::Bm25 {
                        text: "Which projects am I leading?".into(),
                    },
                    max_samples: 5,
                    page_token_limit: 500,
                },
            )
            .await
            .unwrap();
        assert!(
            res.total_matches >= 1,
            "expected Porter stem match on project/projects and leading/led"
        );
        assert!(res.samples[0].excerpt.contains("project"));
    }

    #[tokio::test]
    async fn sqlite_and_memory_get_turn_atoms_fetch_adjacent_turns_and_skip_redacted() {
        let sql = SqliteStore::open_in_memory().unwrap();
        let mem = crate::InMemoryStore::new();
        let tenant = TenantKey::from_bytes([0x11; 32]);
        let seg = compressllm_core::segment::DefaultLogicalSegmenter;
        let est = compressllm_core::DefaultHeuristicEstimator;

        let turns = [
            b"Turn 1 setup.".as_slice(),
            b"Turn 2 Cartwheel works at Target.".as_slice(),
            b"Turn 3 Secret coupon redeemed last Sunday.".as_slice(),
            b"Turn 4 Redacted sensitive note.".as_slice(),
        ];
        let mut blob4 = None;
        for (idx, payload) in turns.iter().enumerate() {
            let turn_seq = idx as u64 + 1;
            let b_sql = sql
                .put_blob(&tenant, &BlobKind::TurnText, payload, turn_seq * 10)
                .await
                .unwrap();
            let atoms_sql = compressllm_core::segment::Segmenter::segment(
                &seg,
                b_sql,
                &BlobKind::TurnText,
                payload,
                500,
                &est,
            );
            sql.index_atoms(&tenant, BranchId::MAIN, turn_seq, b_sql, &atoms_sql)
                .await
                .unwrap();

            let b_mem = mem
                .put_blob(&tenant, &BlobKind::TurnText, payload, turn_seq * 10)
                .await
                .unwrap();
            let atoms_mem = compressllm_core::segment::Segmenter::segment(
                &seg,
                b_mem,
                &BlobKind::TurnText,
                payload,
                500,
                &est,
            );
            mem.index_atoms(&tenant, BranchId::MAIN, turn_seq, b_mem, &atoms_mem)
                .await
                .unwrap();
            if turn_seq == 4 {
                blob4 = Some((b_sql, b_mem));
            }
        }
        let (b4_sql, b4_mem) = blob4.unwrap();
        sql.redact_blob(&tenant, b4_sql, compressllm_core::RedactionReason::Secret)
            .await
            .unwrap();
        mem.redact_blob(&tenant, b4_mem, compressllm_core::RedactionReason::Secret)
            .await
            .unwrap();

        let sql_hits = sql
            .get_turn_atoms(&tenant, BranchId::MAIN, &[4, 2, 2])
            .await
            .unwrap();
        let mem_hits = mem
            .get_turn_atoms(&tenant, BranchId::MAIN, &[4, 2, 2])
            .await
            .unwrap();
        assert_eq!(sql_hits.len(), 1);
        assert_eq!(sql_hits[0].turn_seq, 2);
        assert!(sql_hits[0].excerpt.contains("Target"));
        assert_eq!(mem_hits.len(), 1);
        assert_eq!(mem_hits[0].turn_seq, 2);
        assert!(mem_hits[0].excerpt.contains("Target"));
    }

    #[test]
    fn build_query_excerpt_preserves_markdown_table_headers_and_matching_row() {
        let table = "[Session 4 | 2023/05/20] assistant: Shift Rotation Sheet:\n\
                     | Day | 8 am - 4 pm (Day Shift) | 12 pm - 8 pm (Afternoon) | 12 am - 8 am (Night) |\n\
                     | --- | --- | --- | --- |\n\
                     | Monday | Mostafa | Nemr | Admon |\n\
                     | Tuesday | Magdy | Ehab | Mostafa |\n\
                     | Wednesday | Nemr | Adam | Magdy |\n\
                     | Thursday | Ehab | Sara | Nemr |\n\
                     | Friday | Admon | Magdy | Sara |\n\
                     | Saturday | Adam | Mostafa | Admon |\n\
                     | Sunday | Admon | Magdy | Sara |\n\
                     Extra long note repeating footer text ".to_owned()
            + &"filler words ".repeat(40);
        let excerpt = build_query_excerpt(
            &table,
            Some("What was the rotation for Admon on a Sunday?"),
            320,
        );
        assert!(excerpt.starts_with("[Session 4 | 2023/05/20] "));
        assert!(excerpt.contains("| Day | 8 am - 4 pm (Day Shift) |"));
        assert!(excerpt.contains("| Sunday | Admon |"));
    }

    #[tokio::test]
    async fn sqlite_and_memory_vector_query_and_rrf_fusion_respect_redaction() {
        let sql = SqliteStore::open_in_memory().unwrap();
        let mem = crate::InMemoryStore::new();
        let tenant = TenantKey::from_bytes([0x11; 32]);
        let seg = compressllm_core::segment::DefaultLogicalSegmenter;
        let est = compressllm_core::DefaultHeuristicEstimator;

        let docs = [
            b"I need to pick up my dry cleaning for the navy blue blazer.".as_slice(),
            b"Let's check the store return policy on winter boots.".as_slice(),
            b"Redacted private medical appointment record.".as_slice(),
        ];
        let vecs = [
            vec![0.95f32, 0.31, 0.0],
            vec![0.10f32, 0.99, 0.0],
            vec![0.99f32, 0.10, 0.0],
        ];
        let mut blobs_sql = Vec::new();
        let mut blobs_mem = Vec::new();
        for (idx, payload) in docs.iter().enumerate() {
            let turn = idx as u64 + 1;
            let bs = sql
                .put_blob(&tenant, &BlobKind::TurnText, payload, turn * 10)
                .await
                .unwrap();
            let as_ = compressllm_core::segment::Segmenter::segment(
                &seg,
                bs,
                &BlobKind::TurnText,
                payload,
                500,
                &est,
            );
            sql.index_atoms(&tenant, BranchId::MAIN, turn, bs, &as_)
                .await
                .unwrap();
            sql.index_atom_embeddings(
                &tenant,
                BranchId::MAIN,
                turn,
                bs,
                &[(as_[0].atom_id, vecs[idx].clone())],
            )
            .await
            .unwrap();
            blobs_sql.push(bs);

            let bm = mem
                .put_blob(&tenant, &BlobKind::TurnText, payload, turn * 10)
                .await
                .unwrap();
            let am = compressllm_core::segment::Segmenter::segment(
                &seg,
                bm,
                &BlobKind::TurnText,
                payload,
                500,
                &est,
            );
            mem.index_atoms(&tenant, BranchId::MAIN, turn, bm, &am)
                .await
                .unwrap();
            mem.index_atom_embeddings(
                &tenant,
                BranchId::MAIN,
                turn,
                bm,
                &[(am[0].atom_id, vecs[idx].clone())],
            )
            .await
            .unwrap();
            blobs_mem.push(bm);
        }

        sql.redact_blob(
            &tenant,
            blobs_sql[2],
            compressllm_core::RedactionReason::Secret,
        )
        .await
        .unwrap();
        mem.redact_blob(
            &tenant,
            blobs_mem[2],
            compressllm_core::RedactionReason::Secret,
        )
        .await
        .unwrap();
        assert!(
            sql.list_unindexed_embedding_atoms(&tenant, BranchId::MAIN, 10)
                .await
                .unwrap()
                .is_empty()
        );

        let q_vec = [1.0f32, 0.0, 0.0];
        let sql_dense = sql
            .vector_query(&tenant, BranchId::MAIN, &q_vec, Some("clothing store"), 5)
            .await
            .unwrap();
        let mem_dense = mem
            .vector_query(&tenant, BranchId::MAIN, &q_vec, Some("clothing store"), 5)
            .await
            .unwrap();
        assert_eq!(sql_dense.len(), 2);
        assert_eq!(sql_dense[0].turn_seq, 1);
        assert!(sql_dense[0].excerpt.contains("blazer"));
        assert_eq!(mem_dense.len(), 2);
        assert_eq!(mem_dense[0].turn_seq, 1);

        let bm25_res = sql
            .ctx_query(
                &tenant,
                &CtxQueryRequest {
                    branch_id: BranchId::MAIN,
                    mode: QueryMode::Bm25 {
                        text: "store".into(),
                    },
                    max_samples: 5,
                    page_token_limit: 500,
                },
            )
            .await
            .unwrap();
        let fused = fuse_rrf_matches(&bm25_res.samples, &sql_dense, 5);
        assert_eq!(fused.len(), 2);
        let turns: BTreeSet<u64> = fused.iter().map(|m| m.turn_seq).collect();
        assert_eq!(turns, BTreeSet::from([1, 2]));
    }

    #[tokio::test]
    async fn fuse_rrf_lists_and_get_turn_atoms_preserve_table_for_hydration() {
        let sql = SqliteStore::open_in_memory().unwrap();
        let mem = crate::InMemoryStore::new();
        let tenant = TenantKey::from_bytes([0x11; 32]);
        let seg = compressllm_core::segment::DefaultLogicalSegmenter;
        let est = compressllm_core::DefaultHeuristicEstimator;

        let table_turn = concat!(
            "Here is the shift rotation sheet for GM social media agents:\n\n",
            "| Day | 8 am - 4 pm (Day Shift) | 12 pm - 8 pm (Afternoon) |\n",
            "| --- | --- | --- |\n",
            "| Sunday | Admon | Magdy |\n",
            "| Monday | Mostafa | Nemr |\n",
            "| Tuesday | Magdy | Ehab |"
        );
        // Small page limit splits title atom from table atom; hydration should recover full table up to 2400 chars.
        let b_sql = sql
            .put_blob(&tenant, &BlobKind::TurnText, table_turn.as_bytes(), 10)
            .await
            .unwrap();
        let a_sql = compressllm_core::segment::Segmenter::segment(
            &seg,
            b_sql,
            &BlobKind::TurnText,
            table_turn.as_bytes(),
            32,
            &est,
        );
        assert!(a_sql.len() >= 2);
        sql.index_atoms(&tenant, BranchId::MAIN, 1, b_sql, &a_sql)
            .await
            .unwrap();

        let b_mem = mem
            .put_blob(&tenant, &BlobKind::TurnText, table_turn.as_bytes(), 10)
            .await
            .unwrap();
        let a_mem = compressllm_core::segment::Segmenter::segment(
            &seg,
            b_mem,
            &BlobKind::TurnText,
            table_turn.as_bytes(),
            32,
            &est,
        );
        mem.index_atoms(&tenant, BranchId::MAIN, 1, b_mem, &a_mem)
            .await
            .unwrap();

        let sql_atoms = sql
            .get_turn_atoms(&tenant, BranchId::MAIN, &[1])
            .await
            .unwrap();
        let mem_atoms = mem
            .get_turn_atoms(&tenant, BranchId::MAIN, &[1])
            .await
            .unwrap();
        let sql_joined = sql_atoms
            .iter()
            .map(|m| m.excerpt.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let mem_joined = mem_atoms
            .iter()
            .map(|m| m.excerpt.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(sql_joined.contains("| Sunday | Admon | Magdy |"));
        assert!(mem_joined.contains("| Sunday | Admon | Magdy |"));

        let q1 = sql
            .ctx_query(
                &tenant,
                &CtxQueryRequest {
                    branch_id: BranchId::MAIN,
                    mode: QueryMode::Bm25 {
                        text: "shift rotation sheet".into(),
                    },
                    max_samples: 5,
                    page_token_limit: 500,
                },
            )
            .await
            .unwrap();
        let q2 = sql
            .ctx_query(
                &tenant,
                &CtxQueryRequest {
                    branch_id: BranchId::MAIN,
                    mode: QueryMode::Bm25 {
                        text: "Admon Sunday".into(),
                    },
                    max_samples: 5,
                    page_token_limit: 500,
                },
            )
            .await
            .unwrap();
        let fused = fuse_rrf_lists(&[&q1.samples, &q2.samples, &[]], 5);
        assert!(!fused.is_empty());
        assert_eq!(fused[0].turn_seq, 1);
    }

    #[tokio::test]
    async fn sqlite_and_memory_ppr_related_turns_bridges_two_hop_entity_and_respects_redaction() {
        let sql = SqliteStore::open_in_memory().unwrap();
        let mem = crate::InMemoryStore::new();
        let tenant = TenantKey::from_bytes([0x11; 32]);
        let seg = compressllm_core::segment::DefaultLogicalSegmenter;
        let est = compressllm_core::DefaultHeuristicEstimator;

        let t1 = "Caroline moved from her home country with Aurora four years ago.";
        let t2 = "Aurora gifted Caroline a handcrafted necklace from Sweden.";
        let t3 = "Unrelated grocery list: milk and eggs.";

        for (seq, txt) in [(1u64, t1), (2, t2), (3, t3)] {
            let b_s = sql
                .put_blob(&tenant, &BlobKind::TurnText, txt.as_bytes(), seq * 10)
                .await
                .unwrap();
            let a_s = compressllm_core::segment::Segmenter::segment(
                &seg,
                b_s,
                &BlobKind::TurnText,
                txt.as_bytes(),
                256,
                &est,
            );
            sql.index_atoms(&tenant, BranchId::MAIN, seq, b_s, &a_s)
                .await
                .unwrap();

            let b_m = mem
                .put_blob(&tenant, &BlobKind::TurnText, txt.as_bytes(), seq * 10)
                .await
                .unwrap();
            let a_m = compressllm_core::segment::Segmenter::segment(
                &seg,
                b_m,
                &BlobKind::TurnText,
                txt.as_bytes(),
                256,
                &est,
            );
            mem.index_atoms(&tenant, BranchId::MAIN, seq, b_m, &a_m)
                .await
                .unwrap();
        }

        let sql_ppr = sql
            .ppr_related_turns(
                &tenant,
                BranchId::MAIN,
                &[1],
                &["Caroline".into()],
                Some("Where did Caroline move from?"),
                5,
            )
            .await
            .unwrap();
        assert_eq!(sql_ppr.len(), 1);
        assert_eq!(sql_ppr[0].turn_seq, 2);
        assert!(sql_ppr[0].excerpt.contains("Sweden"));

        let mem_ppr = mem
            .ppr_related_turns(
                &tenant,
                BranchId::MAIN,
                &[1],
                &["Caroline".into()],
                Some("Where did Caroline move from?"),
                5,
            )
            .await
            .unwrap();
        assert_eq!(mem_ppr.len(), 1);
        assert_eq!(mem_ppr[0].turn_seq, 2);

        // Redacting Turn 2 removes it cleanly from both SQLite and InMemory PPR results.
        sql.redact_blob(
            &tenant,
            sql_ppr[0].blob_id,
            RedactionReason::UserRequest("test".into()),
        )
        .await
        .unwrap();
        mem.redact_blob(
            &tenant,
            mem_ppr[0].blob_id,
            RedactionReason::UserRequest("test".into()),
        )
        .await
        .unwrap();
        assert!(
            sql.ppr_related_turns(&tenant, BranchId::MAIN, &[1], &["Caroline".into()], None, 5)
                .await
                .unwrap()
                .is_empty()
        );
        assert!(
            mem.ppr_related_turns(&tenant, BranchId::MAIN, &[1], &["Caroline".into()], None, 5)
                .await
                .unwrap()
                .is_empty()
        );
    }
}
