//! Dropping a branch through the session: the kernel forgets it, its index rows go, the store's GC
//! sweeps the blobs only it used, and a resume does not bring it back.

use std::sync::Arc;

use compressllm_core::{
    AuthorityTier, BlobKind, BranchId, KernelError, ManualClock, SensitivityTier, TenantKey,
    TurnRole,
};
use compressllm_runtime::{
    ContextSession, ContextSessionBuilder, PersistencePolicy, PersonaPreset, RuntimeConfig,
    RuntimeError,
};
use compressllm_store::{
    BlobStore, CtxQueryRequest, DurabilityMode, FtsIndex, QueryMode, SqliteStore,
};
use smallvec::SmallVec;
use tempfile::TempDir;

fn tenant() -> TenantKey {
    TenantKey::from_bytes([0x62; 32])
}

async fn open(store: Arc<SqliteStore>, clock: Arc<ManualClock>) -> ContextSession<SqliteStore> {
    let (config, mut policy) =
        RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant(), "drop");
    policy.auto_embed_on_ingest = false;
    policy.persistence = {
        let mut p = PersistencePolicy::default();
        p.gc_grace_secs = 100;
        p.checkpoint_every_turns = 10_000;
        p
    };
    ContextSessionBuilder::new(store, config, policy)
        .with_clock(clock)
        .open_or_create(BranchId::MAIN)
        .await
        .unwrap()
}

async fn ingest(session: &ContextSession<SqliteStore>, branch: BranchId, i: u64, text: &str) {
    session
        .ingest_turn(
            branch,
            TurnRole::User,
            AuthorityTier::User,
            SensitivityTier::Internal,
            BlobKind::TurnText,
            text.as_bytes().to_vec(),
            SmallVec::new(),
            i * 100,
        )
        .await
        .unwrap();
}

async fn fork(session: &ContextSession<SqliteStore>) -> BranchId {
    session
        .kernel
        .lock()
        .await
        .fork_branch(BranchId::MAIN, None)
        .unwrap()
}

async fn hits(store: &SqliteStore, branch: BranchId, word: &str) -> usize {
    store
        .ctx_query(
            &tenant(),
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

#[tokio::test]
async fn a_dropped_branch_leaves_the_kernel_the_index_and_the_store() {
    let store = Arc::new(SqliteStore::open_in_memory().unwrap());
    let clock = Arc::new(ManualClock::new(10_000_000_000_000));
    let session = open(store.clone(), clock.clone()).await;

    ingest(&session, BranchId::MAIN, 1, "shared opening about gazebos").await;
    let doomed = fork(&session).await;
    let keeper = fork(&session).await;
    ingest(&session, doomed, 2, "doomed branch mentions the zeppelin").await;
    ingest(&session, keeper, 3, "keeper branch mentions the cathedral").await;
    let (shared_blob, doomed_blob, keeper_blob) = {
        let k = session.kernel.lock().await;
        (
            k.branch(BranchId::MAIN).unwrap().ingested_order()[0],
            *k.branch(doomed).unwrap().ingested_order().last().unwrap(),
            *k.branch(keeper).unwrap().ingested_order().last().unwrap(),
        )
    };
    session.snapshot_now().await.unwrap();
    assert_eq!(hits(&store, doomed, "zeppelin").await, 1);

    let dropped = session.drop_branch(doomed).await.unwrap();
    assert_eq!(dropped.released_blobs, vec![doomed_blob]);
    assert!(session.kernel.lock().await.branch(doomed).is_err());
    assert_eq!(hits(&store, doomed, "zeppelin").await, 0);
    assert_eq!(hits(&store, keeper, "cathedral").await, 1);

    // The blob leaves the store only after a snapshot without it, once the grace has passed.
    session.run_gc().await.unwrap();
    assert!(
        store.get_blob(&tenant(), doomed_blob).await.is_ok(),
        "inside grace"
    );
    clock.advance(101_000_000_000);
    let stats = session.run_gc().await.unwrap();
    assert_eq!(stats.swept_blobs, 1);
    assert!(store.get_blob(&tenant(), doomed_blob).await.is_err());
    assert!(store.get_blob(&tenant(), shared_blob).await.is_ok());
    assert!(store.get_blob(&tenant(), keeper_blob).await.is_ok());

    // The session keeps working on what is left.
    ingest(&session, keeper, 4, "keeper carries on").await;
    session.assemble_for_provider(keeper, None).await.unwrap();
}

#[tokio::test]
async fn drop_refusals_are_kernel_errors_and_change_nothing() {
    let store = Arc::new(SqliteStore::open_in_memory().unwrap());
    let session = open(store, Arc::new(ManualClock::new(1_000_000_000_000))).await;
    ingest(&session, BranchId::MAIN, 1, "main turn").await;

    for branch in [BranchId::MAIN, BranchId(404)] {
        let err = session.drop_branch(branch).await.unwrap_err();
        assert!(
            matches!(
                err,
                RuntimeError::Core(
                    KernelError::BranchNotDroppable(_) | KernelError::UnknownBranch(_)
                )
            ),
            "{err:?}"
        );
    }
    assert!(session.kernel.lock().await.branch(BranchId::MAIN).is_ok());
    assert_eq!(hits_for_main(&session).await, 1);
}

async fn hits_for_main(session: &ContextSession<SqliteStore>) -> usize {
    hits(&session.store, BranchId::MAIN, "main").await
}

/// A drop that only reached the log (crash before the next snapshot) is replayed, and a drop
/// folded into a snapshot stays dropped.
#[tokio::test]
async fn a_resumed_session_does_not_resurrect_a_dropped_branch() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("drop.sqlite");
    let clock = Arc::new(ManualClock::new(10_000_000_000_000));
    let (via_log, via_snapshot, keeper) = {
        let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
        let session = open(store, clock.clone()).await;
        ingest(&session, BranchId::MAIN, 1, "shared opening").await;
        let via_log = fork(&session).await;
        let via_snapshot = fork(&session).await;
        let keeper = fork(&session).await;
        ingest(&session, via_log, 2, "log branch").await;
        ingest(&session, via_snapshot, 3, "snapshot branch").await;
        ingest(&session, keeper, 4, "keeper branch").await;
        session.snapshot_now().await.unwrap();

        session.drop_branch(via_snapshot).await.unwrap();
        session.snapshot_now().await.unwrap();
        session.drop_branch(via_log).await.unwrap();
        session.persist_checkpoint().await.unwrap();
        // Dropped without shutdown: the drop of `via_log` is only in the log.
        (via_log, via_snapshot, keeper)
    };

    let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
    let resumed = open(store, clock).await;
    let k = resumed.kernel.lock().await;
    assert!(k.branch(via_log).is_err());
    assert!(k.branch(via_snapshot).is_err());
    assert!(k.branch(keeper).is_ok());
    assert!(k.branch(BranchId::MAIN).is_ok());
    let blobs = k.to_snapshot(false).blobs;
    assert!(blobs.iter().any(|b| b.preview.contains("keeper branch")));
    assert!(
        !blobs
            .iter()
            .any(|b| b.preview.contains("log branch") || b.preview.contains("snapshot branch")),
        "blobs only the dropped branches used are gone too"
    );
}
