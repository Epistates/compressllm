//! Integration tests for CompressLLM v0.4 scalable retrieval:
//! - Concurrent WAL read pool alongside active writer tasks
//! - 5,000-turn bounded 2-hop PPR with thin-tree cut-preserving sparsification
//! - 2,000-vector deterministic multi-probe LSH recall & incremental/purge/redaction consistency
//! - Graded BM25 OR-fusion when strict AND returns fewer than `max_samples` matches
//! - Redaction invisibility across `ctx_query`, `list_blob_atoms`, and `list_branch_atoms_for_map`

use std::collections::BTreeSet;
use std::time::Instant;

use compressllm_core::{
    AtomId, BlobKind, BranchId, DefaultHeuristicEstimator, RedactionReason, TenantKey,
    segment::{DefaultLogicalSegmenter, Segmenter},
};
use compressllm_store::{
    BlobStore, BranchVectorIndex, CtxQueryRequest, DurabilityMode, FtsIndex, InMemoryStore,
    QueryMode, RefStore, SparsifyConfig, SqliteStore, StoredNode, VectorEntryKey,
    sparsify_entity_graph,
};
use tempfile::TempDir;

fn tenant() -> TenantKey {
    TenantKey::from_bytes([0x42; 32])
}

fn deterministic_unit_vec(seed: u64, dims: usize) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut v = Vec::with_capacity(dims);
    for _ in 0..dims {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let x = (((z >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        v.push(x);
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    for x in &mut v {
        *x /= norm;
    }
    v
}

fn perturb_unit_vec(base: &[f32], seed: u64, noise_scale: f32) -> Vec<f32> {
    let noise = deterministic_unit_vec(seed, base.len());
    let mut out: Vec<f32> = base
        .iter()
        .zip(noise.iter())
        .map(|(&b, &n)| b + noise_scale * n)
        .collect();
    let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
    for x in &mut out {
        *x /= norm;
    }
    out
}

#[tokio::test]
async fn concurrent_wal_reads_and_writes_stay_consistent() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("wal_pool.sqlite");
    let store = SqliteStore::open(&db_path, DurabilityMode::Normal).unwrap();
    assert_eq!(store.read_pool_size(), 4);

    let t = tenant();
    let seg = DefaultLogicalSegmenter;
    let est = DefaultHeuristicEstimator;

    // Seed an initial readable blob, node, and indexed turn.
    let seed_text = b"Initial AnchorTurn mentions LighthouseKeeper and HarborBell.";
    let seed_blob = store
        .put_blob(&t, &BlobKind::TurnText, seed_text, 1)
        .await
        .unwrap();
    let seed_atoms = seg.segment(seed_blob, &BlobKind::TurnText, seed_text, 256, &est);
    store
        .index_atoms(&t, BranchId::MAIN, 1, seed_blob, &seed_atoms)
        .await
        .unwrap();
    store
        .index_atom_embeddings(
            &t,
            BranchId::MAIN,
            1,
            seed_blob,
            &[(seed_atoms[0].atom_id, deterministic_unit_vec(1, 16))],
        )
        .await
        .unwrap();
    let node_hash = [7u8; 32];
    store
        .put_node(
            &t,
            &StoredNode {
                node_hash,
                canonical_bytes: vec![1, 2, 3],
                child_hashes: vec![],
                blob_refs: vec![seed_blob],
            },
        )
        .await
        .unwrap();

    let writer_store = store.clone();
    let writer_t = t.clone();
    let writer = tokio::spawn(async move {
        let seg = DefaultLogicalSegmenter;
        let est = DefaultHeuristicEstimator;
        for i in 2u64..=60 {
            let text = format!("Concurrent turn {i} mentions LighthouseKeeper and Beacon{i}.");
            let bid = writer_store
                .put_blob(&writer_t, &BlobKind::TurnText, text.as_bytes(), i * 10)
                .await
                .unwrap();
            let atoms = seg.segment(bid, &BlobKind::TurnText, text.as_bytes(), 256, &est);
            writer_store
                .index_atoms(&writer_t, BranchId::MAIN, i, bid, &atoms)
                .await
                .unwrap();
            writer_store
                .append_log(&writer_t, BranchId::MAIN, i, text.as_bytes())
                .await
                .unwrap();
        }
    });

    let mut readers = Vec::new();
    for worker_id in 0..6u64 {
        let rs = store.clone();
        let rt = t.clone();
        let query_vec = deterministic_unit_vec(1, 16);
        readers.push(tokio::spawn(async move {
            for _ in 0..15 {
                let b = rs.get_blob(&rt, seed_blob).await.unwrap();
                assert_eq!(b.as_ref(), seed_text);
                let slice = rs.get_blob_range(&rt, seed_blob, 0..7).await.unwrap();
                assert_eq!(slice.as_ref(), b"Initial");
                assert!(!rs.is_redacted(&rt, seed_blob).await.unwrap());
                assert!(rs.get_node(&rt, node_hash).await.unwrap().is_some());
                let q = rs
                    .ctx_query(
                        &rt,
                        &CtxQueryRequest {
                            branch_id: BranchId::MAIN,
                            mode: QueryMode::Bm25 {
                                text: "LighthouseKeeper".into(),
                            },
                            max_samples: 5,
                            page_token_limit: 256,
                        },
                    )
                    .await
                    .unwrap();
                assert!(q.total_matches >= 1);
                let ta = rs.get_turn_atoms(&rt, BranchId::MAIN, &[1]).await.unwrap();
                assert!(!ta.is_empty());
                let vq = rs
                    .vector_query(&rt, BranchId::MAIN, &query_vec, None, 3)
                    .await
                    .unwrap();
                assert!(!vq.is_empty());
                let _ppr = rs
                    .ppr_related_turns(
                        &rt,
                        BranchId::MAIN,
                        &[1],
                        &[format!("Beacon{}", worker_id + 2)],
                        None,
                        5,
                    )
                    .await
                    .unwrap();
            }
        }));
    }

    writer.await.unwrap();
    for r in readers {
        r.await.unwrap();
    }

    // After redaction + WAL checkpoint, every read pool connection must see the redaction.
    store
        .redact_blob(
            &t,
            seed_blob,
            RedactionReason::UserRequest("wal-test".into()),
        )
        .await
        .unwrap();
    for _ in 0..8 {
        assert!(store.is_redacted(&t, seed_blob).await.unwrap());
        assert!(store.get_blob(&t, seed_blob).await.is_err());
        assert!(
            store
                .list_blob_atoms(&t, BranchId::MAIN, seed_blob)
                .await
                .unwrap()
                .is_empty()
        );
        assert!(
            store
                .vector_query(
                    &t,
                    BranchId::MAIN,
                    &deterministic_unit_vec(1, 16),
                    None,
                    5
                )
                .await
                .unwrap()
                .is_empty()
        );
    }
}

#[tokio::test]
async fn five_thousand_turn_bounded_ppr_is_fast_and_preserves_rare_bridge() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("ppr_5k.sqlite");
    let store = SqliteStore::open(&db_path, DurabilityMode::Normal).unwrap();
    let t = tenant();
    let seg = DefaultLogicalSegmenter;
    let est = DefaultHeuristicEstimator;

    // Populate 5,000 turns directly in a single SQLite batch transaction for fast test setup,
    // all connected to a noisy hub entity ("PlatformHub"), plus one rare 2-hop bridge linking
    // Turn 1 <-> "ZirconBridge" <-> Turn 4,999.
    let mut blob_ids = Vec::with_capacity(5);
    for (seq, txt) in [
        (1u64, "Seed turn discusses ZirconBridge and PlatformHub."),
        (2, "Noise turn mentions PlatformHub and RoutineCheck."),
        (
            2_500,
            "Mid turn connects ZirconBridge to QuartzRelay and PlatformHub.",
        ),
        (
            4_999,
            "Target turn resolves QuartzRelay incident on PlatformHub.",
        ),
    ] {
        let bid = store
            .put_blob(&t, &BlobKind::TurnText, txt.as_bytes(), seq)
            .await
            .unwrap();
        let atoms = seg.segment(bid, &BlobKind::TurnText, txt.as_bytes(), 256, &est);
        store
            .index_atoms(&t, BranchId::MAIN, seq, bid, &atoms)
            .await
            .unwrap();
        blob_ids.push(bid);
    }

    // Insert 5,000 synthetic turn_entities rows via rusqlite directly so the test finishes rapidly.
    let ns = compressllm_store::crypto::tenant_namespace(&t);
    let hub_blob = blob_ids[1];
    {
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        let tx = conn.unchecked_transaction().unwrap();
        {
            let mut stmt = tx
                .prepare(
                    "INSERT OR IGNORE INTO turn_entities (tenant_ns, branch_id, turn_seq, blob_id, entity_key)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                )
                .unwrap();
            for seq in 1u64..=5_000 {
                if seq == 1 || seq == 2_500 || seq == 4_999 {
                    continue;
                }
                stmt.execute(rusqlite::params![
                    ns.as_slice(),
                    BranchId::MAIN.0 as i64,
                    seq as i64,
                    hub_blob.0.as_slice(),
                    "platformhub",
                ])
                .unwrap();
                stmt.execute(rusqlite::params![
                    ns.as_slice(),
                    BranchId::MAIN.0 as i64,
                    seq as i64,
                    hub_blob.0.as_slice(),
                    "routinecheck",
                ])
                .unwrap();
            }
        }
        tx.commit().unwrap();
    }

    let start = Instant::now();
    let hits = store
        .ppr_related_turns(
            &t,
            BranchId::MAIN,
            &[1],
            &["ZirconBridge".into()],
            Some("ZirconBridge"),
            8,
        )
        .await
        .unwrap();
    let elapsed = start.elapsed();

    assert!(
        elapsed.as_millis() < 500,
        "bounded 2-hop PPR took too long: {elapsed:?}"
    );
    assert!(
        hits.iter().any(|m| m.turn_seq == 2_500),
        "expected rare bridge turn 2500 in hits={hits:?}"
    );
    assert_eq!(hits[0].turn_seq, 2_500);

    // Verify thin-tree sparsifier preserves cut connectivity on a dense synthetic graph.
    let mut graph_edges = Vec::new();
    for seq in 1u64..=100 {
        graph_edges.push((seq, "mega_hub".to_owned()));
        graph_edges.push((seq, format!("topic_{}", seq % 5)));
    }
    graph_edges.push((10, "cross_cut".to_owned()));
    graph_edges.push((200, "cross_cut".to_owned()));
    graph_edges.push((200, "island_tail".to_owned()));
    graph_edges.push((201, "island_tail".to_owned()));

    let (sparse, stats) = sparsify_entity_graph(
        &graph_edges,
        &[10],
        &SparsifyConfig {
            max_edges: 150,
            bridge_budget: 40,
            min_edge_cost: 1.0,
        },
    );
    assert_eq!(stats.input_components, stats.output_components);
    assert!(stats.output_edges <= 150);
    assert!(sparse.iter().any(|(s, e)| *s == 200 && e == "cross_cut"));
}

#[tokio::test]
async fn two_thousand_vector_ann_recall_and_sqlite_lifecycle_consistency() {
    const N: usize = 2_000;
    const DIMS: usize = 32;
    const QUERIES: usize = 25;

    let mut idx = BranchVectorIndex::new(DIMS);
    let mut corpus: Vec<(VectorEntryKey, Vec<f32>)> = Vec::with_capacity(N);

    // Create 40 semantic clusters of 50 vectors each so top-10 neighbors have high cosine similarity.
    for cluster in 0..40usize {
        let center = deterministic_unit_vec(10_000 + cluster as u64, DIMS);
        for member in 0..50usize {
            let id = (cluster * 50 + member) as u64;
            let vec = perturb_unit_vec(&center, 50_000 + id, 0.22);
            let mut bid = [0u8; 32];
            bid[..8].copy_from_slice(&id.to_le_bytes());
            let key = VectorEntryKey {
                turn_seq: id + 1,
                blob_id: compressllm_core::BlobId(bid),
                atom_id: AtomId(1),
            };
            idx.upsert(key, vec.clone());
            corpus.push((key, vec));
        }
    }

    let mut total_hits = 0usize;
    let mut total_expected = 0usize;
    let mut sublinear_queries = 0usize;
    for q_idx in 0..QUERIES {
        let center = deterministic_unit_vec(10_000 + (q_idx % 40) as u64, DIMS);
        let q = perturb_unit_vec(&center, 900_000 + q_idx as u64, 0.12);

        let mut exact: Vec<(VectorEntryKey, f32)> = corpus
            .iter()
            .map(|(k, v)| {
                let sim: f32 = q.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
                (*k, sim)
            })
            .collect();
        exact.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.0.turn_seq.cmp(&b.0.turn_seq))
                .then_with(|| a.0.atom_id.0.cmp(&b.0.atom_id.0))
        });
        let exact_top10: BTreeSet<VectorEntryKey> = exact.iter().take(10).map(|(k, _)| *k).collect();

        let (ann, stats) = idx.query_with_stats(&q, 10);
        assert!(!stats.used_brute_force);
        if stats.candidates_scored < stats.live_vectors {
            sublinear_queries += 1;
        }
        let ann_top10: BTreeSet<VectorEntryKey> = ann.iter().map(|(k, _)| *k).collect();
        total_hits += exact_top10.intersection(&ann_top10).count();
        total_expected += exact_top10.len();
    }
    let recall = total_hits as f64 / total_expected as f64;
    assert!(
        recall >= 0.90,
        "expected >= 0.90 top-10 recall on 2,000 vectors, got {recall:.3}"
    );
    assert_eq!(sublinear_queries, QUERIES);

    // SQLite end-to-end cache hydration, incremental insert, purge_blob_atoms, redact_blob,
    // and purge_branch_index consistency.
    let dir = TempDir::new().unwrap();
    let store = SqliteStore::open(dir.path().join("vec.sqlite"), DurabilityMode::Normal).unwrap();
    let t = tenant();
    let seg = DefaultLogicalSegmenter;
    let est = DefaultHeuristicEstimator;

    let mut blobs = Vec::new();
    for i in 0..4u64 {
        let text = format!("Vector document number {i} with semantic marker alpha.");
        let bid = store
            .put_blob(&t, &BlobKind::TurnText, text.as_bytes(), i + 1)
            .await
            .unwrap();
        let atoms = seg.segment(bid, &BlobKind::TurnText, text.as_bytes(), 256, &est);
        store
            .index_atoms(&t, BranchId::MAIN, i + 1, bid, &atoms)
            .await
            .unwrap();
        store
            .index_atom_embeddings(
                &t,
                BranchId::MAIN,
                i + 1,
                bid,
                &[(atoms[0].atom_id, deterministic_unit_vec(i + 10, DIMS))],
            )
            .await
            .unwrap();
        blobs.push((bid, atoms[0].atom_id));
    }

    // First query hydrates the cache.
    let q0 = deterministic_unit_vec(10, DIMS);
    let hits0 = store
        .vector_query(&t, BranchId::MAIN, &q0, None, 4)
        .await
        .unwrap();
    assert_eq!(hits0[0].blob_id, blobs[0].0);

    // Incremental insert after hydration must appear immediately.
    let new_text = b"Fresh incremental vector doc inserted after cache hydration.";
    let new_blob = store
        .put_blob(&t, &BlobKind::TurnText, new_text, 99)
        .await
        .unwrap();
    let new_atoms = seg.segment(new_blob, &BlobKind::TurnText, new_text, 256, &est);
    store
        .index_atoms(&t, BranchId::MAIN, 99, new_blob, &new_atoms)
        .await
        .unwrap();
    let q_new = perturb_unit_vec(&q0, 777, 0.01);
    store
        .index_atom_embeddings(
            &t,
            BranchId::MAIN,
            99,
            new_blob,
            &[(new_atoms[0].atom_id, q_new.clone())],
        )
        .await
        .unwrap();
    let hits_after_insert = store
        .vector_query(&t, BranchId::MAIN, &q_new, None, 4)
        .await
        .unwrap();
    assert_eq!(hits_after_insert[0].blob_id, new_blob);

    // purge_blob_atoms removes the entry from the live cache.
    store.purge_blob_atoms(&t, new_blob).await.unwrap();
    let hits_after_purge = store
        .vector_query(&t, BranchId::MAIN, &q_new, None, 5)
        .await
        .unwrap();
    assert!(hits_after_purge.iter().all(|m| m.blob_id != new_blob));

    // redact_blob removes the entry from both DB and cache.
    store
        .redact_blob(
            &t,
            blobs[0].0,
            RedactionReason::UserRequest("vec-redact".into()),
        )
        .await
        .unwrap();
    let hits_after_redact = store
        .vector_query(&t, BranchId::MAIN, &q0, None, 5)
        .await
        .unwrap();
    assert!(hits_after_redact.iter().all(|m| m.blob_id != blobs[0].0));

    // purge_branch_index clears the entire branch cache.
    store.purge_branch_index(&t, BranchId::MAIN).await.unwrap();
    assert!(
        store
            .vector_query(&t, BranchId::MAIN, &q0, None, 5)
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn graded_bm25_or_fusion_surfaces_partial_matches_behind_and_hit() {
    async fn run_case<S: BlobStore + FtsIndex>(store: &S) {
        let t = tenant();
        let seg = DefaultLogicalSegmenter;
        let est = DefaultHeuristicEstimator;

        let turns = [
            "Aurora deployed quantum telemetry yesterday.",
            "Aurora inspected unrelated billing spreadsheets.",
            "Telemetry collector restarted after timeout.",
            "Quantum hardware lab scheduled calibration.",
        ];
        for (idx, txt) in turns.iter().enumerate() {
            let seq = idx as u64 + 1;
            let bid = store
                .put_blob(&t, &BlobKind::TurnText, txt.as_bytes(), seq * 10)
                .await
                .unwrap();
            let atoms = seg.segment(bid, &BlobKind::TurnText, txt.as_bytes(), 256, &est);
            store
                .index_atoms(&t, BranchId::MAIN, seq, bid, &atoms)
                .await
                .unwrap();
        }

        let res = store
            .ctx_query(
                &t,
                &CtxQueryRequest {
                    branch_id: BranchId::MAIN,
                    mode: QueryMode::Bm25 {
                        text: "Aurora quantum telemetry".into(),
                    },
                    max_samples: 4,
                    page_token_limit: 256,
                },
            )
            .await
            .unwrap();

        assert_eq!(res.samples.len(), 4, "samples={:?}", res.samples);
        assert_eq!(res.samples[0].turn_seq, 1, "AND hit must stay ranked #1");
        let unique_turns: BTreeSet<u64> = res.samples.iter().map(|m| m.turn_seq).collect();
        assert_eq!(unique_turns, BTreeSet::from([1, 2, 3, 4]));
        assert_eq!(res.total_matches, 4);
    }

    let sql = SqliteStore::open_in_memory().unwrap();
    let mem = InMemoryStore::new();
    run_case(&sql).await;
    run_case(&mem).await;
}

#[tokio::test]
async fn redaction_is_invisible_in_ctx_query_list_blob_atoms_and_map_batch() {
    async fn run_case<S: BlobStore + FtsIndex>(store: &S) {
        let t = tenant();
        let seg = DefaultLogicalSegmenter;
        let est = DefaultHeuristicEstimator;

        let b1 = store
            .put_blob(&t, &BlobKind::TurnText, b"First visible atom alpha.", 1)
            .await
            .unwrap();
        let a1 = seg.segment(
            b1,
            &BlobKind::TurnText,
            b"First visible atom alpha.",
            256,
            &est,
        );
        store
            .index_atoms(&t, BranchId::MAIN, 1, b1, &a1)
            .await
            .unwrap();

        let b2 = store
            .put_blob(
                &t,
                &BlobKind::TurnText,
                b"Confidential secret_token_xyz payload alpha.",
                2,
            )
            .await
            .unwrap();
        let a2 = seg.segment(
            b2,
            &BlobKind::TurnText,
            b"Confidential secret_token_xyz payload alpha.",
            256,
            &est,
        );
        store
            .index_atoms(&t, BranchId::MAIN, 2, b2, &a2)
            .await
            .unwrap();

        let b3 = store
            .put_blob(&t, &BlobKind::TurnText, b"Third visible atom alpha.", 3)
            .await
            .unwrap();
        let a3 = seg.segment(
            b3,
            &BlobKind::TurnText,
            b"Third visible atom alpha.",
            256,
            &est,
        );
        store
            .index_atoms(&t, BranchId::MAIN, 3, b3, &a3)
            .await
            .unwrap();

        // Pre-redaction batch listing returns all three in deterministic order.
        let before_map = store
            .list_branch_atoms_for_map(&t, BranchId::MAIN, 10)
            .await
            .unwrap();
        assert_eq!(
            before_map.iter().map(|m| m.turn_seq).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert_eq!(
            store
                .list_blob_atoms(&t, BranchId::MAIN, b2)
                .await
                .unwrap()
                .len(),
            1
        );

        // Redact blob 2.
        store
            .redact_blob(&t, b2, RedactionReason::Secret)
            .await
            .unwrap();

        // Invisible in Bm25, Regex, and ExactSubstring ctx_query modes.
        for mode in [
            QueryMode::Bm25 {
                text: "secret_token_xyz".into(),
            },
            QueryMode::Regex {
                pattern: "secret_token_.*".into(),
            },
            QueryMode::ExactSubstring {
                needle: "secret_token_xyz".into(),
                case_sensitive: true,
            },
        ] {
            let res = store
                .ctx_query(
                    &t,
                    &CtxQueryRequest {
                        branch_id: BranchId::MAIN,
                        mode,
                        max_samples: 10,
                        page_token_limit: 256,
                    },
                )
                .await
                .unwrap();
            assert_eq!(res.total_matches, 0);
            assert!(res.samples.is_empty());
        }

        // Invisible in list_blob_atoms and list_branch_atoms_for_map.
        assert!(
            store
                .list_blob_atoms(&t, BranchId::MAIN, b2)
                .await
                .unwrap()
                .is_empty()
        );
        let after_map = store
            .list_branch_atoms_for_map(&t, BranchId::MAIN, 10)
            .await
            .unwrap();
        assert_eq!(
            after_map.iter().map(|m| m.turn_seq).collect::<Vec<_>>(),
            vec![1, 3]
        );
        assert!(after_map.iter().all(|m| m.blob_id != b2));

        // max_atoms limit is respected.
        let capped = store
            .list_branch_atoms_for_map(&t, BranchId::MAIN, 1)
            .await
            .unwrap();
        assert_eq!(capped.len(), 1);
        assert_eq!(capped[0].turn_seq, 1);
    }

    let sql = SqliteStore::open_in_memory().unwrap();
    let mem = InMemoryStore::new();
    run_case(&sql).await;
    run_case(&mem).await;
}
