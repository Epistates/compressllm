//! Store hardening: scoped re-indexing, physical redaction, schema versioning, GC grace and the
//! append-only event log.

use compressllm_core::{
    BlobKind, BranchId, DefaultHeuristicEstimator, RedactionReason, RetentionPolicy, RootHash,
    TenantKey, segment::DefaultLogicalSegmenter, segment::LogicalAtom, segment::Segmenter,
};
use compressllm_store::{
    BlobStore, BranchHeadRecord, CtxQueryRequest, DurabilityMode, FtsIndex, InMemoryStore,
    QueryMode, RefStore, SqliteStore, StoreError, StoredNode,
};
use tempfile::TempDir;

fn tenant() -> TenantKey {
    TenantKey::from_bytes([0x42; 32])
}

fn atoms_for(blob: compressllm_core::BlobId, text: &str) -> Vec<LogicalAtom> {
    DefaultLogicalSegmenter.segment(
        blob,
        &BlobKind::TurnText,
        text.as_bytes(),
        500,
        &DefaultHeuristicEstimator,
    )
}

async fn search_turns<S: FtsIndex + ?Sized>(store: &S, branch: BranchId, word: &str) -> Vec<u64> {
    let res = store
        .ctx_query(
            &tenant(),
            &CtxQueryRequest {
                branch_id: branch,
                mode: QueryMode::Bm25 { text: word.into() },
                max_samples: 50,
                page_token_limit: 500,
            },
        )
        .await
        .unwrap();
    let mut turns: Vec<u64> = res.samples.iter().map(|m| m.turn_seq).collect();
    turns.sort_unstable();
    turns.dedup();
    turns
}

/// STORE-1: the same bytes ingested in two turns, and again on a forked branch, stay searchable
/// everywhere. Re-indexing one turn must not delete the rows of another.
async fn same_blob_in_many_turns_and_branches_stays_searchable<S>(store: &S)
where
    S: BlobStore + FtsIndex + ?Sized,
{
    let t = tenant();
    let text = "the quokka report is ready";
    let blob = store
        .put_blob(&t, &BlobKind::TurnText, text.as_bytes(), 1)
        .await
        .unwrap();
    let atoms = atoms_for(blob, text);

    store
        .index_atoms(&t, BranchId::MAIN, 1, blob, &atoms)
        .await
        .unwrap();
    store
        .index_atoms(&t, BranchId::MAIN, 5, blob, &atoms)
        .await
        .unwrap();
    assert_eq!(search_turns(store, BranchId::MAIN, "quokka").await, [1, 5]);

    // A fork indexes the same blob on its own branch.
    store
        .index_atoms(&t, BranchId(1), 5, blob, &atoms)
        .await
        .unwrap();
    assert_eq!(search_turns(store, BranchId::MAIN, "quokka").await, [1, 5]);
    assert_eq!(search_turns(store, BranchId(1), "quokka").await, [5]);

    // Re-indexing the same (branch, turn, blob) is idempotent, not additive.
    store
        .index_atoms(&t, BranchId::MAIN, 5, blob, &atoms)
        .await
        .unwrap();
    let res = store
        .ctx_query(
            &t,
            &CtxQueryRequest {
                branch_id: BranchId::MAIN,
                mode: QueryMode::Bm25 {
                    text: "quokka".into(),
                },
                max_samples: 50,
                page_token_limit: 500,
            },
        )
        .await
        .unwrap();
    assert_eq!(res.total_matches, 2);

    // Embeddings follow the same scoping: the second turn keeps its own row.
    store
        .index_atom_embeddings(
            &t,
            BranchId::MAIN,
            1,
            blob,
            &[(atoms[0].atom_id, vec![1.0, 0.0])],
        )
        .await
        .unwrap();
    store
        .index_atom_embeddings(
            &t,
            BranchId::MAIN,
            5,
            blob,
            &[(atoms[0].atom_id, vec![1.0, 0.0])],
        )
        .await
        .unwrap();
    let hits = store
        .vector_query(&t, BranchId::MAIN, &[1.0, 0.0], None, 10)
        .await
        .unwrap();
    let mut turns: Vec<u64> = hits.iter().map(|m| m.turn_seq).collect();
    turns.sort_unstable();
    assert_eq!(turns, [1, 5]);
}

#[tokio::test]
async fn sqlite_same_blob_in_many_turns_and_branches_stays_searchable() {
    let store = SqliteStore::open_in_memory().unwrap();
    same_blob_in_many_turns_and_branches_stays_searchable(&store).await;
}

#[tokio::test]
async fn memory_same_blob_in_many_turns_and_branches_stays_searchable() {
    let store = InMemoryStore::new();
    same_blob_in_many_turns_and_branches_stays_searchable(&store).await;
}

fn file_bytes(db: &std::path::Path) -> Vec<u8> {
    let mut all = std::fs::read(db).unwrap();
    let mut wal = db.as_os_str().to_owned();
    wal.push("-wal");
    if let Ok(w) = std::fs::read(std::path::PathBuf::from(wal)) {
        all.extend(w);
    }
    all
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// STORE-2: after redaction neither the indexed plaintext nor the wrapped key is in the file.
#[tokio::test]
async fn redaction_leaves_no_plaintext_or_wrapped_key_in_the_database_file() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("ctx.sqlite");
    let store = SqliteStore::open(&db, DurabilityMode::Normal).unwrap();
    let t = tenant();

    let secret = "zorblax-confidential-merger-codename and some filler words";
    let keep = "ordinary survivor text that stays indexed";
    let blob = store
        .put_blob(&t, &BlobKind::TurnText, secret.as_bytes(), 1)
        .await
        .unwrap();
    let other = store
        .put_blob(&t, &BlobKind::TurnText, keep.as_bytes(), 1)
        .await
        .unwrap();
    store
        .index_atoms(&t, BranchId::MAIN, 1, blob, &atoms_for(blob, secret))
        .await
        .unwrap();
    store
        .index_atoms(&t, BranchId::MAIN, 2, other, &atoms_for(other, keep))
        .await
        .unwrap();

    // Read the wrapped key through a second connection.
    let wrapped: Vec<u8> = rusqlite::Connection::open(&db)
        .unwrap()
        .query_row(
            "SELECT dek FROM blob_keys WHERE blob_id = ?1",
            [blob.0.as_slice()],
            |r| r.get(0),
        )
        .unwrap();
    let before = file_bytes(&db);
    assert!(
        contains(&before, b"zorblax-confidential"),
        "plaintext index is expected at rest"
    );
    assert!(contains(&before, &wrapped));

    store
        .redact_blob(&t, blob, RedactionReason::Compliance)
        .await
        .unwrap();

    let after = file_bytes(&db);
    assert!(
        !contains(&after, b"zorblax"),
        "indexed plaintext survived redaction"
    );
    assert!(
        !contains(&after, &wrapped),
        "wrapped DEK survived redaction"
    );
    assert!(
        contains(&after, b"ordinary survivor"),
        "unrelated rows must remain"
    );
    assert!(
        search_turns(&store, BranchId::MAIN, "zorblax")
            .await
            .is_empty()
    );
    assert_eq!(search_turns(&store, BranchId::MAIN, "survivor").await, [2]);
}

/// STORE-3: databases carry a schema version; newer ones are refused; old ones migrate.
#[tokio::test]
async fn schema_version_is_set_and_newer_databases_are_refused() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("ctx.sqlite");
    drop(SqliteStore::open(&db, DurabilityMode::Normal).unwrap());
    let version: i64 = rusqlite::Connection::open(&db)
        .unwrap()
        .query_row("PRAGMA user_version", [], |r| r.get(0))
        .unwrap();
    assert_eq!(version, compressllm_store::sqlite::SCHEMA_VERSION);

    // Reopening is fine and keeps the version.
    drop(SqliteStore::open(&db, DurabilityMode::Normal).unwrap());

    rusqlite::Connection::open(&db)
        .unwrap()
        .execute_batch(&format!(
            "PRAGMA user_version = {};",
            compressllm_store::sqlite::SCHEMA_VERSION + 1
        ))
        .unwrap();
    match SqliteStore::open(&db, DurabilityMode::Normal) {
        Err(StoreError::SchemaTooNew { found, supported }) => {
            assert_eq!(found, compressllm_store::sqlite::SCHEMA_VERSION + 1);
            assert_eq!(supported, compressllm_store::sqlite::SCHEMA_VERSION);
        }
        Err(other) => panic!("wrong error: {other}"),
        Ok(_) => panic!("a newer schema must be refused"),
    }
}

#[tokio::test]
async fn unversioned_database_with_old_embedding_table_migrates_to_current() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("old.sqlite");
    {
        let c = rusqlite::Connection::open(&db).unwrap();
        c.execute_batch(
            "CREATE TABLE atom_embeddings (
                tenant_ns BLOB NOT NULL, branch_id INTEGER NOT NULL, blob_id BLOB NOT NULL,
                atom_id INTEGER NOT NULL, turn_seq INTEGER NOT NULL, dims INTEGER NOT NULL,
                vec_f32 BLOB NOT NULL,
                PRIMARY KEY (tenant_ns, branch_id, blob_id, atom_id));",
        )
        .unwrap();
    }
    let store = SqliteStore::open(&db, DurabilityMode::Normal).unwrap();
    let t = tenant();
    let blob = store
        .put_blob(&t, &BlobKind::TurnText, b"hello migrated world", 1)
        .await
        .unwrap();
    let atoms = atoms_for(blob, "hello migrated world");
    store
        .index_atoms(&t, BranchId::MAIN, 1, blob, &atoms)
        .await
        .unwrap();
    store
        .index_atoms(&t, BranchId::MAIN, 2, blob, &atoms)
        .await
        .unwrap();
    store
        .index_atom_embeddings(
            &t,
            BranchId::MAIN,
            1,
            blob,
            &[(atoms[0].atom_id, vec![1.0])],
        )
        .await
        .unwrap();
    store
        .index_atom_embeddings(
            &t,
            BranchId::MAIN,
            2,
            blob,
            &[(atoms[0].atom_id, vec![1.0])],
        )
        .await
        .unwrap();
    assert_eq!(
        store
            .vector_query(&t, BranchId::MAIN, &[1.0], None, 10)
            .await
            .unwrap()
            .len(),
        2
    );
}

/// GC-1 (store side): a blob inside the grace period survives a sweep; an old one does not.
async fn gc_grace_protects_young_unreferenced_blobs<S>(store: &S)
where
    S: BlobStore + RefStore + ?Sized,
{
    let t = tenant();
    let old = store
        .put_blob(&t, &BlobKind::TurnText, b"old unreferenced", 100)
        .await
        .unwrap();
    let young = store
        .put_blob(&t, &BlobKind::TurnText, b"young unreferenced", 990)
        .await
        .unwrap();

    let stats = store.gc_sweep_with_grace(&t, 1_000, 50).await.unwrap();
    assert_eq!(stats.swept_blobs, 1);
    assert!(matches!(
        store.get_blob(&t, old).await,
        Err(StoreError::NotFound(_))
    ));
    assert!(store.get_blob(&t, young).await.is_ok());

    // Re-putting the same bytes refreshes the clock, so the blob is protected again.
    store
        .put_blob(&t, &BlobKind::TurnText, b"young unreferenced", 2_000)
        .await
        .unwrap();
    let stats = store.gc_sweep_with_grace(&t, 2_010, 50).await.unwrap();
    assert_eq!(stats.swept_blobs, 0);
    assert!(store.get_blob(&t, young).await.is_ok());

    // Once the grace period has passed it goes.
    let stats = store.gc_sweep_with_grace(&t, 3_000, 50).await.unwrap();
    assert_eq!(stats.swept_blobs, 1);
}

#[tokio::test]
async fn sqlite_gc_grace_protects_young_unreferenced_blobs() {
    gc_grace_protects_young_unreferenced_blobs(&SqliteStore::open_in_memory().unwrap()).await;
}

#[tokio::test]
async fn memory_gc_grace_protects_young_unreferenced_blobs() {
    gc_grace_protects_young_unreferenced_blobs(&InMemoryStore::new()).await;
}

/// The event log is ordered, resumable and prunable, and it expires with its head.
async fn event_log_orders_prunes_and_expires<S>(store: &S)
where
    S: BlobStore + RefStore + ?Sized,
{
    let t = tenant();
    let stream = BranchId(7);
    for seq in [3u64, 1, 2, 4] {
        store
            .append_log(&t, stream, seq, format!("rec{seq}").as_bytes())
            .await
            .unwrap();
    }
    let all = store.read_log(&t, stream, 0).await.unwrap();
    assert_eq!(
        all.iter().map(|(s, _)| *s).collect::<Vec<_>>(),
        [1, 2, 3, 4]
    );
    let tail = store.read_log(&t, stream, 2).await.unwrap();
    assert_eq!(tail.iter().map(|(s, _)| *s).collect::<Vec<_>>(), [3, 4]);
    assert_eq!(tail[0].1, b"rec3");
    assert_eq!(store.read_log(&t, BranchId(8), 0).await.unwrap().len(), 0);

    assert_eq!(store.prune_log(&t, stream, 2).await.unwrap(), 2);
    assert_eq!(store.state_stats(&t).await.unwrap().log_entries, 2);

    // An expired head takes its log with it.
    let root = [9u8; 32];
    store
        .put_node(
            &t,
            &StoredNode {
                node_hash: root,
                canonical_bytes: vec![1],
                child_hashes: vec![],
                blob_refs: vec![],
            },
        )
        .await
        .unwrap();
    store
        .cas_branch_head(
            &t,
            stream,
            None,
            BranchHeadRecord {
                branch_id: stream,
                root_hash: RootHash(root),
                retention: RetentionPolicy::TtlSecs(1),
                expires_at_ns: Some(10),
            },
        )
        .await
        .unwrap();
    store.gc_sweep(&t, 100).await.unwrap();
    assert!(store.get_branch_head(&t, stream).await.unwrap().is_none());
    assert_eq!(store.state_stats(&t).await.unwrap().log_entries, 0);
}

#[tokio::test]
async fn sqlite_event_log_orders_prunes_and_expires() {
    event_log_orders_prunes_and_expires(&SqliteStore::open_in_memory().unwrap()).await;
}

#[tokio::test]
async fn memory_event_log_orders_prunes_and_expires() {
    event_log_orders_prunes_and_expires(&InMemoryStore::new()).await;
}
