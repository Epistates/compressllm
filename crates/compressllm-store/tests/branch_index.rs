//! Dropping a kernel branch: its index rows go in both stores, rows of other branches stay, and
//! the store's GC sweeps a blob once no snapshot lists it.

use compressllm_core::{
    BlobKind, BranchId, DefaultHeuristicEstimator, RetentionPolicy, RootHash, TenantKey,
    segment::{DefaultLogicalSegmenter, Segmenter},
};
use compressllm_store::{
    BlobStore, BranchHeadRecord, CtxQueryRequest, FtsIndex, InMemoryStore, QueryMode, RefStore,
    SqliteStore, StoredNode,
};

async fn matches<S: FtsIndex>(store: &S, t: &TenantKey, branch: BranchId, word: &str) -> usize {
    store
        .ctx_query(
            t,
            &CtxQueryRequest {
                branch_id: branch,
                mode: QueryMode::Bm25 { text: word.into() },
                max_samples: 10,
                page_token_limit: 500,
            },
        )
        .await
        .unwrap()
        .total_matches
}

async fn purges_one_branch_only<S: BlobStore + FtsIndex>(store: &S) {
    let t = TenantKey::from_bytes([1u8; 32]);
    let seg = DefaultLogicalSegmenter;
    let kind = BlobKind::TurnText;
    let text = b"the quarterly zeppelin audit finished";
    let blob = store.put_blob(&t, &kind, text, 10).await.unwrap();
    let atoms = seg.segment(blob, &kind, text, 500, &DefaultHeuristicEstimator);
    for branch in [BranchId(5), BranchId(6)] {
        store
            .index_atoms(&t, branch, 1, blob, &atoms)
            .await
            .unwrap();
        let pairs: Vec<_> = atoms
            .iter()
            .map(|a| (a.atom_id, vec![0.5f32, 0.5]))
            .collect();
        store
            .index_atom_embeddings(&t, branch, 1, blob, &pairs)
            .await
            .unwrap();
    }
    assert_eq!(matches(store, &t, BranchId(5), "zeppelin").await, 1);

    store.purge_branch_index(&t, BranchId(5)).await.unwrap();
    assert_eq!(matches(store, &t, BranchId(5), "zeppelin").await, 0);
    assert!(
        store
            .get_turn_atoms(&t, BranchId(5), &[1])
            .await
            .unwrap()
            .is_empty()
    );
    assert!(
        store
            .vector_query(&t, BranchId(5), &[0.5, 0.5], None, 5)
            .await
            .unwrap()
            .is_empty()
    );
    // The other branch indexed the same blob and keeps every row.
    assert_eq!(matches(store, &t, BranchId(6), "zeppelin").await, 1);
    assert!(
        !store
            .get_turn_atoms(&t, BranchId(6), &[1])
            .await
            .unwrap()
            .is_empty()
    );
    assert!(
        !store
            .vector_query(&t, BranchId(6), &[0.5, 0.5], None, 5)
            .await
            .unwrap()
            .is_empty()
    );
    // Purging a branch with no rows is a no-op.
    store.purge_branch_index(&t, BranchId(99)).await.unwrap();
}

async fn gc_sweeps_the_blob_only_the_old_snapshot_listed<S: BlobStore + RefStore>(store: &S) {
    let t = TenantKey::from_bytes([2u8; 32]);
    let shared = store
        .put_blob(&t, &BlobKind::TurnText, b"shared", 10)
        .await
        .unwrap();
    let doomed = store
        .put_blob(&t, &BlobKind::TurnText, b"only the dropped branch", 10)
        .await
        .unwrap();
    let head = |root: [u8; 32]| BranchHeadRecord {
        branch_id: BranchId::MAIN,
        root_hash: RootHash(root),
        retention: RetentionPolicy::Ephemeral,
        expires_at_ns: None,
    };
    let node = |hash: [u8; 32], refs| StoredNode {
        node_hash: hash,
        canonical_bytes: vec![1],
        child_hashes: vec![],
        blob_refs: refs,
    };
    store
        .put_node(&t, &node([1; 32], vec![shared, doomed]))
        .await
        .unwrap();
    assert!(
        store
            .cas_branch_head(&t, BranchId::MAIN, None, head([1; 32]))
            .await
            .unwrap()
    );
    // Before the drop both survive a sweep.
    store.gc_sweep(&t, 1_000).await.unwrap();
    assert!(store.get_blob(&t, doomed).await.is_ok());

    // The next snapshot, taken after the drop, lists only the surviving blob.
    store
        .put_node(&t, &node([2; 32], vec![shared]))
        .await
        .unwrap();
    assert!(
        store
            .cas_branch_head(&t, BranchId::MAIN, Some(RootHash([1; 32])), head([2; 32]))
            .await
            .unwrap()
    );
    store.delete_node(&t, [1; 32]).await.unwrap();
    let stats = store.gc_sweep(&t, 1_000).await.unwrap();
    assert_eq!(stats.swept_blobs, 1);
    assert!(store.get_blob(&t, doomed).await.is_err());
    assert!(store.get_blob(&t, shared).await.is_ok());
}

#[tokio::test]
async fn both_stores_purge_one_branchs_index() {
    purges_one_branch_only(&InMemoryStore::new()).await;
    purges_one_branch_only(&SqliteStore::open_in_memory().unwrap()).await;
}

#[tokio::test]
async fn both_stores_sweep_a_blob_once_no_snapshot_lists_it() {
    gc_sweeps_the_blob_only_the_old_snapshot_listed(&InMemoryStore::new()).await;
    gc_sweeps_the_blob_only_the_old_snapshot_listed(&SqliteStore::open_in_memory().unwrap()).await;
}

/// Expiring a head takes the index rows keyed by that branch with it, as it does its event log.
async fn gc_clears_the_index_of_an_expired_head<S: BlobStore + RefStore + FtsIndex>(store: &S) {
    let t = TenantKey::from_bytes([3u8; 32]);
    let seg = DefaultLogicalSegmenter;
    let kind = BlobKind::TurnText;
    let text = b"the expiring zeppelin ledger";
    let blob = store.put_blob(&t, &kind, text, 10).await.unwrap();
    let atoms = seg.segment(blob, &kind, text, 500, &DefaultHeuristicEstimator);
    for branch in [BranchId(20), BranchId(21)] {
        store
            .index_atoms(&t, branch, 1, blob, &atoms)
            .await
            .unwrap();
        let pairs: Vec<_> = atoms
            .iter()
            .map(|a| (a.atom_id, vec![0.5f32, 0.5]))
            .collect();
        store
            .index_atom_embeddings(&t, branch, 1, blob, &pairs)
            .await
            .unwrap();
    }
    store
        .put_node(
            &t,
            &StoredNode {
                node_hash: [9; 32],
                canonical_bytes: vec![1],
                child_hashes: vec![],
                blob_refs: vec![blob],
            },
        )
        .await
        .unwrap();
    for (branch, expires) in [(BranchId(20), Some(50)), (BranchId(21), None)] {
        assert!(
            store
                .cas_branch_head(
                    &t,
                    branch,
                    None,
                    BranchHeadRecord {
                        branch_id: branch,
                        root_hash: RootHash([9; 32]),
                        retention: RetentionPolicy::Ephemeral,
                        expires_at_ns: expires,
                    },
                )
                .await
                .unwrap()
        );
    }
    store.gc_sweep(&t, 100).await.unwrap();
    assert_eq!(matches(store, &t, BranchId(20), "zeppelin").await, 0);
    assert!(
        store
            .get_turn_atoms(&t, BranchId(20), &[1])
            .await
            .unwrap()
            .is_empty()
    );
    assert!(
        store
            .vector_query(&t, BranchId(20), &[0.5, 0.5], None, 5)
            .await
            .unwrap()
            .is_empty()
    );
    assert_eq!(matches(store, &t, BranchId(21), "zeppelin").await, 1);
    assert!(
        !store
            .vector_query(&t, BranchId(21), &[0.5, 0.5], None, 5)
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn both_stores_clear_an_expired_heads_index_rows_on_gc() {
    gc_clears_the_index_of_an_expired_head(&InMemoryStore::new()).await;
    gc_clears_the_index_of_an_expired_head(&SqliteStore::open_in_memory().unwrap()).await;
}
