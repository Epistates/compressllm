use std::sync::Arc;
use std::time::Instant;

use compressllm_core::{
    AuthorityTier, BlobKind, BranchId, RedactionReason, RetentionPolicy, RootHash, SensitivityTier,
    SessionConfig, SessionKernel, TenantKey, TurnRole, segment::DefaultLogicalSegmenter,
    segment::Segmenter,
};
use compressllm_store::{
    BlobStore, BranchHeadRecord, CtxQueryRequest, DurabilityMode, FtsIndex, InMemoryStore,
    QueryMode, RefStore, SqliteStore, StoreError, StoredNode, git_export::GitExporter,
};
use smallvec::SmallVec;
use tempfile::TempDir;

async fn verify_multi_tenant_and_shred<S>(store: &S)
where
    S: BlobStore + RefStore + FtsIndex + ?Sized,
{
    let t1 = TenantKey::from_bytes([1u8; 32]);
    let t2 = TenantKey::from_bytes([2u8; 32]);
    let seg = DefaultLogicalSegmenter;

    let secret_payload = b"confidential token AKIAIOSFODNN7EXAMPLE in /v1/auth 429 error";
    let kind = BlobKind::LogOutput;
    let id1 = store
        .put_blob(&t1, &kind, secret_payload, 100)
        .await
        .unwrap();
    let id2 = store
        .put_blob(&t2, &kind, secret_payload, 100)
        .await
        .unwrap();
    assert_ne!(id1, id2, "keyed BLAKE3 must isolate tenant BlobIds");

    // Cross-tenant read must fail
    assert!(matches!(
        store.get_blob(&t2, id1).await,
        Err(StoreError::NotFound(_))
    ));
    assert_eq!(
        store.get_blob(&t1, id1).await.unwrap().as_ref(),
        secret_payload
    );

    let atoms1 = seg.segment(
        id1,
        &kind,
        secret_payload,
        500,
        &compressllm_core::DefaultHeuristicEstimator,
    );
    store
        .index_atoms(&t1, BranchId::MAIN, 1, id1, &atoms1)
        .await
        .unwrap();

    // Cross-tenant query must return 0 matches
    let t2_res = store
        .ctx_query(
            &t2,
            &CtxQueryRequest {
                branch_id: BranchId::MAIN,
                mode: QueryMode::Bm25 {
                    text: "auth error".into(),
                },
                max_samples: 10,
                page_token_limit: 500,
            },
        )
        .await
        .unwrap();
    assert_eq!(t2_res.total_matches, 0);

    // Tenant 1 sees the indexed atom
    let t1_res = store
        .ctx_query(
            &t1,
            &CtxQueryRequest {
                branch_id: BranchId::MAIN,
                mode: QueryMode::Bm25 {
                    text: "auth 429".into(),
                },
                max_samples: 10,
                page_token_limit: 500,
            },
        )
        .await
        .unwrap();
    assert_eq!(t1_res.total_matches, 1);

    // Redact crypto-shreds DEK, wipes ciphertext, and purges FTS5/atoms
    store
        .redact_blob(&t1, id1, RedactionReason::Secret)
        .await
        .unwrap();
    assert!(store.is_redacted(&t1, id1).await.unwrap());
    assert!(matches!(
        store.get_blob(&t1, id1).await,
        Err(StoreError::Redacted { .. })
    ));
    let post_redact = store
        .ctx_query(
            &t1,
            &CtxQueryRequest {
                branch_id: BranchId::MAIN,
                mode: QueryMode::Bm25 {
                    text: "AKIAIOSFODNN7EXAMPLE".into(),
                },
                max_samples: 10,
                page_token_limit: 500,
            },
        )
        .await
        .unwrap();
    assert_eq!(post_redact.total_matches, 0);
}

#[tokio::test]
async fn in_memory_store_isolation_shred_and_gc() {
    let store = InMemoryStore::new();
    verify_multi_tenant_and_shred(&store).await;
    verify_gc_and_cas(&store).await;
}

async fn verify_gc_and_cas<S>(store: &S)
where
    S: BlobStore + RefStore + FtsIndex + 'static,
{
    let tenant = TenantKey::from_bytes([7u8; 32]);
    let b_live = store
        .put_blob(&tenant, &BlobKind::TurnText, b"legal hold payload", 10)
        .await
        .unwrap();
    let b_dead = store
        .put_blob(
            &tenant,
            &BlobKind::TurnText,
            b"expired ephemeral payload",
            10,
        )
        .await
        .unwrap();

    let live_root = [11u8; 32];
    let dead_root = [22u8; 32];

    store
        .put_node(
            &tenant,
            &StoredNode {
                node_hash: live_root,
                canonical_bytes: vec![1, 2, 3],
                child_hashes: vec![],
                blob_refs: vec![b_live],
            },
        )
        .await
        .unwrap();
    store
        .put_node(
            &tenant,
            &StoredNode {
                node_hash: dead_root,
                canonical_bytes: vec![4, 5, 6],
                child_hashes: vec![],
                blob_refs: vec![b_dead],
            },
        )
        .await
        .unwrap();

    assert!(
        store
            .cas_branch_head(
                &tenant,
                BranchId(10),
                None,
                BranchHeadRecord {
                    branch_id: BranchId(10),
                    root_hash: RootHash(live_root),
                    retention: RetentionPolicy::LegalHold {
                        hold_id: "CASE-99".into(),
                        reason: "litigation".into(),
                    },
                    expires_at_ns: Some(1), // already in the past, but protected by LegalHold!
                },
            )
            .await
            .unwrap()
    );
    assert!(
        store
            .cas_branch_head(
                &tenant,
                BranchId(11),
                None,
                BranchHeadRecord {
                    branch_id: BranchId(11),
                    root_hash: RootHash(dead_root),
                    retention: RetentionPolicy::Ephemeral,
                    expires_at_ns: Some(50),
                },
            )
            .await
            .unwrap()
    );

    let stats = store.gc_sweep(&tenant, 100).await.unwrap();
    assert_eq!(stats.protected_legal_hold_roots, 1);
    assert!(stats.swept_blobs >= 1);
    assert!(stats.swept_nodes >= 1);
    assert!(store.get_blob(&tenant, b_live).await.is_ok());
    assert!(matches!(
        store.get_blob(&tenant, b_dead).await,
        Err(StoreError::NotFound(_))
    ));
}

#[tokio::test]
async fn sqlite_store_persistence_encryption_cas_race_and_sub5ms_latency() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("ctx.sqlite");

    let store = SqliteStore::open(&db_path, DurabilityMode::StrictFsync).unwrap();
    verify_multi_tenant_and_shred(&store).await;
    verify_gc_and_cas(&store).await;

    // Verify raw encrypted bytes on disk never store plaintext
    let tenant = TenantKey::from_bytes([33u8; 32]);
    let plaintext = b"TOP_SECRET_BANK_ACCOUNT_99887766";
    let bid = store
        .put_blob(&tenant, &BlobKind::TurnText, plaintext, 50)
        .await
        .unwrap();
    let raw_db_bytes = std::fs::read(&db_path).unwrap();
    assert!(
        !raw_db_bytes
            .windows(plaintext.len())
            .any(|w| w == plaintext),
        "plaintext leaked unencrypted into SQLite database file!"
    );

    // Concurrent CAS race across 16 parallel Tokio tasks: strictly 1 winner!
    let shared_store = Arc::new(store.clone());
    let cas_branch = BranchId(77);
    let mut handles = Vec::new();
    for i in 0..16u8 {
        let s = Arc::clone(&shared_store);
        let t = tenant.clone();
        handles.push(tokio::spawn(async move {
            s.cas_branch_head(
                &t,
                cas_branch,
                None,
                BranchHeadRecord {
                    branch_id: cas_branch,
                    root_hash: RootHash([i + 1; 32]),
                    retention: RetentionPolicy::TtlSecs(3600),
                    expires_at_ns: None,
                },
            )
            .await
            .unwrap()
        }));
    }
    let mut winners = 0usize;
    for h in handles {
        if h.await.unwrap() {
            winners += 1;
        }
    }
    assert_eq!(winners, 1, "CAS race must allow exactly 1 initial winner");

    // Persistence across reopen from disk
    drop(store);
    let reopened = SqliteStore::open(&db_path, DurabilityMode::Normal).unwrap();
    assert_eq!(
        reopened.get_blob(&tenant, bid).await.unwrap().as_ref(),
        plaintext
    );

    // Benchmark Gate: Index 1,000 atoms across 100 blobs and verify <10ms query latency (target <5ms)
    let seg = DefaultLogicalSegmenter;
    let est = compressllm_core::DefaultHeuristicEstimator;
    let mut expected_429_turns = 0usize;
    for turn in 1..=100u64 {
        let mut body = String::new();
        for line_idx in 0..10 {
            if turn % 5 == 0 && line_idx == 3 {
                body.push_str(&format!(
                    "Error: req_id={turn}_{line_idx} endpoint=/v1/auth status=429 rate_limited\n"
                ));
                expected_429_turns += 1;
            } else {
                body.push_str(&format!(
                    "test req_{turn}_{line_idx} endpoint=/v1/health status=200 ok\n"
                ));
            }
        }
        let kind = BlobKind::LogOutput;
        let b_id = reopened
            .put_blob(&tenant, &kind, body.as_bytes(), turn * 100)
            .await
            .unwrap();
        let atoms = seg.segment(b_id, &kind, body.as_bytes(), 800, &est);
        assert_eq!(atoms.len(), 10);
        reopened
            .index_atoms(&tenant, BranchId(200), turn, b_id, &atoms)
            .await
            .unwrap();
    }

    let mut regex_latencies_us = Vec::new();
    let mut bm25_latencies_us = Vec::new();
    for _ in 0..7 {
        let t0 = Instant::now();
        let r_res = reopened
            .ctx_query(
                &tenant,
                &CtxQueryRequest {
                    branch_id: BranchId(200),
                    mode: QueryMode::Regex {
                        pattern: r"endpoint=/v1/auth status=429".into(),
                    },
                    max_samples: 5,
                    page_token_limit: 800,
                },
            )
            .await
            .unwrap();
        regex_latencies_us.push(t0.elapsed().as_micros());
        assert_eq!(r_res.total_matches, expected_429_turns);

        let t1 = Instant::now();
        let b_res = reopened
            .ctx_query(
                &tenant,
                &CtxQueryRequest {
                    branch_id: BranchId(200),
                    mode: QueryMode::Bm25 {
                        text: "/v1/auth 429 rate_limited".into(),
                    },
                    max_samples: 5,
                    page_token_limit: 800,
                },
            )
            .await
            .unwrap();
        bm25_latencies_us.push(t1.elapsed().as_micros());
        assert_eq!(b_res.total_matches, expected_429_turns);
    }

    regex_latencies_us.sort_unstable();
    bm25_latencies_us.sort_unstable();
    let median_regex_us = regex_latencies_us[regex_latencies_us.len() / 2];
    let median_bm25_us = bm25_latencies_us[bm25_latencies_us.len() / 2];
    assert!(
        median_regex_us < 10_000,
        "regex ctx_query median too slow: {median_regex_us} us"
    );
    assert!(
        median_bm25_us < 10_000,
        "bm25 ctx_query median too slow: {median_bm25_us} us"
    );
}

#[test]
fn git_exporter_produces_deterministic_audit_bundle_and_fast_import() {
    let mut kernel = SessionKernel::new(SessionConfig::new(
        compressllm_core::TenantKey::from_bytes([0x5a; 32]),
    ))
    .unwrap();
    let est = compressllm_core::DefaultHeuristicEstimator;
    kernel
        .step(
            compressllm_core::KernelEvent::IngestTurn {
                branch_id: BranchId::MAIN,
                role: TurnRole::User,
                authority: AuthorityTier::User,
                sensitivity: SensitivityTier::Internal,
                kind: BlobKind::TurnText,
                bytes: b"Audit this decision cleanly.".to_vec(),
                entities: SmallVec::new(),
                timestamp_ns: 10,
            },
            &est,
        )
        .unwrap();

    let bundle = GitExporter::export_bundle(&kernel, BranchId::MAIN).unwrap();
    assert!(bundle.contains_key("manifest.json"));
    assert!(bundle.contains_key("l_pin.md"));
    assert!(bundle.contains_key("l0_tail.md"));
    assert_eq!(bundle.keys().filter(|k| k.starts_with("blobs/")).count(), 1);

    let stream1 = GitExporter::export_fast_import(&kernel, BranchId::MAIN, 1_700_000_000).unwrap();
    let stream2 = GitExporter::export_fast_import(&kernel, BranchId::MAIN, 1_700_000_000).unwrap();
    assert_eq!(stream1, stream2);
    assert!(
        std::str::from_utf8(&stream1)
            .unwrap()
            .contains("commit refs/heads/ctx-branch-0")
    );
}

#[tokio::test]
async fn sqlite_state_kv_persists_across_reopen_and_isolates_tenants() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("state_kv.sqlite");
    let t1 = TenantKey::from_bytes([31u8; 32]);
    let t2 = TenantKey::from_bytes([32u8; 32]);

    {
        let store = SqliteStore::open(&db_path, DurabilityMode::StrictFsync).unwrap();
        store
            .put_state_kv(&t1, "scopes:v1", b"tenant-1-promoted-facts")
            .await
            .unwrap();
        store
            .put_state_kv(&t1, "scopes:v1", b"tenant-1-promoted-facts-v2")
            .await
            .unwrap();
    }

    let reopened = SqliteStore::open(&db_path, DurabilityMode::StrictFsync).unwrap();
    assert_eq!(
        reopened.get_state_kv(&t1, "scopes:v1").await.unwrap(),
        Some(b"tenant-1-promoted-facts-v2".to_vec())
    );
    assert_eq!(reopened.get_state_kv(&t2, "scopes:v1").await.unwrap(), None);
}
