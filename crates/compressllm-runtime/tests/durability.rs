//! Durable persistence: event log plus snapshots, crash resume, bounded growth, per-branch ingest
//! ordering and scheduled GC.

use std::sync::Arc;

use compressllm_core::{
    AuthorityTier, BlobKind, BranchId, Clock, ManualClock, SensitivityTier, TenantKey, TokenBudget,
    TurnRole,
};
use compressllm_runtime::{
    ContextSession, ContextSessionBuilder, PersistencePolicy, PersonaPreset, RuntimeConfig,
};
use compressllm_store::{
    BlobStore, CtxQueryRequest, DurabilityMode, FtsIndex, QueryMode, RefStore, SqliteStore,
};
use smallvec::SmallVec;
use tempfile::TempDir;

fn builder_for(
    store: Arc<SqliteStore>,
    tag: &str,
    every_turns: u64,
) -> ContextSessionBuilder<SqliteStore> {
    builder_with_budget(store, tag, every_turns, 1_400)
}

fn builder_with_budget(
    store: Arc<SqliteStore>,
    tag: &str,
    every_turns: u64,
    max_tokens: u64,
) -> ContextSessionBuilder<SqliteStore> {
    let (mut config, mut policy) = RuntimeConfig::from_persona(
        PersonaPreset::CodingAgentHarness,
        TenantKey::from_bytes([0x61; 32]),
        tag,
    );
    config.budget = TokenBudget::new(max_tokens)
        .with_safety_margin(100, 500)
        .with_page_token_limit(240);
    policy.sync_compaction = true;
    policy.auto_embed_on_ingest = false;
    policy.persistence = {
        let mut p = PersistencePolicy::default();
        p.checkpoint_every_turns = every_turns;
        p
    };
    ContextSessionBuilder::new(store, config, policy)
}

async fn ingest(session: &ContextSession<SqliteStore>, branch: BranchId, i: u64, text: String) {
    session
        .ingest_turn(
            branch,
            TurnRole::User,
            AuthorityTier::User,
            SensitivityTier::Internal,
            BlobKind::TurnText,
            text.into_bytes(),
            SmallVec::new(),
            i * 100,
        )
        .await
        .unwrap();
}

fn turn_text(i: u64) -> String {
    format!(
        "Turn {i}: MARKER_{i:03} reviewing module_{i} with a long diagnostic trace {}",
        "entry ".repeat(20 + (i % 9) as usize)
    )
}

async fn kernel_state(session: &ContextSession<SqliteStore>) -> compressllm_core::KernelSnapshot {
    session.kernel.lock().await.to_snapshot(false)
}

/// RT-1: kill the process after log appends but before the next snapshot. Resume is the last
/// snapshot plus the log, and equals the state before the crash. `max_tokens` picks whether
/// compactions (which snapshot) happen along the way.
async fn crash_and_resume(max_tokens: u64, expect_log_tail: bool) {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("crash.sqlite");

    let before = {
        let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
        let session = builder_with_budget(store.clone(), "crash", 10_000, max_tokens)
            .open_or_create(BranchId::MAIN)
            .await
            .unwrap();
        for i in 1..=12u64 {
            ingest(&session, BranchId::MAIN, i, turn_text(i)).await;
        }
        session.flush_background_tasks().await;
        session.persist_checkpoint().await.unwrap();
        let stats = store.state_stats(&tenant()).await.unwrap();
        if expect_log_tail {
            assert!(
                stats.log_entries > 0,
                "turns after the first snapshot must be in the log, not in a new snapshot"
            );
        }
        kernel_state(&session).await
        // Dropped without shutdown(): the "kill".
    };

    let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
    let resumed = builder_with_budget(store, "crash", 10_000, max_tokens)
        .open_or_create(BranchId::MAIN)
        .await
        .unwrap();
    assert_eq!(kernel_state(&resumed).await, before);

    // The resumed session keeps working and keeps its numbering.
    ingest(&resumed, BranchId::MAIN, 13, turn_text(13)).await;
    let k = resumed.kernel.lock().await;
    assert_eq!(k.branch(BranchId::MAIN).unwrap().turn_seq(), 13);
}

#[tokio::test]
async fn crash_with_only_log_records_after_the_snapshot_resumes_to_the_same_state() {
    crash_and_resume(128_000, true).await;
}

#[tokio::test]
async fn crash_across_compactions_resumes_to_the_same_state() {
    crash_and_resume(1_400, false).await;
}

fn tenant() -> TenantKey {
    TenantKey::from_bytes([0x61; 32])
}

/// A torn or damaged log tail loses only the records after the damage; the session recovers and
/// writes a clean snapshot.
#[tokio::test]
async fn damaged_log_tail_is_cut_off_and_replaced_by_a_clean_snapshot() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("torn.sqlite");
    {
        let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
        let session = builder_with_budget(store, "torn", 10_000, 128_000)
            .open_or_create(BranchId::MAIN)
            .await
            .unwrap();
        for i in 1..=8u64 {
            ingest(&session, BranchId::MAIN, i, turn_text(i)).await;
        }
    }
    // Corrupt the last record of the log.
    let max_seq: i64 = {
        let c = rusqlite::Connection::open(&db).unwrap();
        let max: i64 = c
            .query_row("SELECT MAX(seq) FROM event_log", [], |r| r.get(0))
            .unwrap();
        c.execute(
            "UPDATE event_log SET record_enc = X'00112233' WHERE seq = ?1",
            [max],
        )
        .unwrap();
        max
    };
    assert!(max_seq >= 2);

    let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
    let resumed = builder_with_budget(store.clone(), "torn", 10_000, 128_000)
        .open_or_create(BranchId::MAIN)
        .await
        .unwrap();
    let turns_after_resume = resumed
        .kernel
        .lock()
        .await
        .branch(BranchId::MAIN)
        .unwrap()
        .turn_seq();
    assert!(
        (6..=7).contains(&turns_after_resume),
        "replay must stop before the damaged record, got turn {turns_after_resume}"
    );
    // A clean snapshot replaced the damaged tail.
    assert_eq!(store.state_stats(&tenant()).await.unwrap().log_entries, 0);

    ingest(&resumed, BranchId::MAIN, 9, turn_text(9)).await;
    drop(resumed);
    let again = builder_with_budget(store, "torn", 10_000, 128_000)
        .open_or_create(BranchId::MAIN)
        .await
        .unwrap();
    assert_eq!(
        again
            .kernel
            .lock()
            .await
            .branch(BranchId::MAIN)
            .unwrap()
            .turn_seq(),
        turns_after_resume + 1
    );
}

/// RT-1: disk use and per-turn work stay bounded however many turns run.
#[tokio::test]
async fn disk_use_and_per_turn_writes_stay_bounded_over_many_turns() {
    let store = Arc::new(SqliteStore::open_in_memory().unwrap());
    let session = builder_for(store.clone(), "bounded", 16)
        .open_or_create(BranchId::MAIN)
        .await
        .unwrap();

    let mut max_nodes = 0u64;
    let mut max_log_entries = 0u64;
    let mut snapshot_bytes_at_100 = 0u64;
    let mut log_bytes_per_turn = Vec::new();
    for i in 1..=400u64 {
        let before = store.state_stats(&tenant()).await.unwrap();
        ingest(&session, BranchId::MAIN, i, turn_text(i)).await;
        let after = store.state_stats(&tenant()).await.unwrap();
        max_nodes = max_nodes.max(after.nodes);
        max_log_entries = max_log_entries.max(after.log_entries);
        if after.nodes == before.nodes && after.node_bytes == before.node_bytes && i > 50 {
            // A turn without a snapshot only grew the log.
            log_bytes_per_turn.push(after.log_bytes.saturating_sub(before.log_bytes));
        }
        if i == 100 {
            snapshot_bytes_at_100 = after.node_bytes;
        }
    }
    session.flush_background_tasks().await;

    // One snapshot at a time: superseded ones are deleted.
    assert_eq!(max_nodes, 1, "old snapshots must be pruned");
    // The log holds at most one cadence of turns (plus compaction events), never the history.
    assert!(
        max_log_entries <= 16 * 4,
        "log grew to {max_log_entries} records"
    );
    // A non-snapshot turn writes about one turn of data, the same at turn 60 as at turn 400.
    let early: u64 = log_bytes_per_turn.iter().take(5).sum::<u64>() / 5;
    let late: u64 = log_bytes_per_turn.iter().rev().take(5).sum::<u64>() / 5;
    assert!(early > 0 && late > 0);
    assert!(
        late <= early * 3 && early <= late * 3,
        "per-turn log bytes drifted: early {early}, late {late}"
    );
    // The one live snapshot grows linearly with the session (per-turn metadata), not faster. The
    // old scheme kept every snapshot, so its total was quadratic: about 400/100 * 2.5 times larger.
    let final_bytes = store.state_stats(&tenant()).await.unwrap().node_bytes;
    assert!(
        final_bytes < snapshot_bytes_at_100 * 5,
        "snapshot grew from {snapshot_bytes_at_100} bytes at turn 100 to {final_bytes} at turn 400"
    );
}

/// RT-1: the old behaviour wrote a new snapshot on every ingest. Count head moves directly.
#[tokio::test]
async fn most_turns_append_to_the_log_instead_of_writing_a_snapshot() {
    let store = Arc::new(SqliteStore::open_in_memory().unwrap());
    let session = builder_for(store.clone(), "cadence", 25)
        .open_or_create(BranchId::MAIN)
        .await
        .unwrap();
    let mut head_moves = 0;
    let mut last = None;
    for i in 1..=60u64 {
        ingest(&session, BranchId::MAIN, i, turn_text(i)).await;
        let heads = store.list_branch_heads(&tenant()).await.unwrap();
        assert_eq!(heads.len(), 1);
        let head = Some(heads[0].root_hash);
        if head != last {
            head_moves += 1;
            last = head;
        }
    }
    // First turn, the 25-turn cadence and compactions; far fewer than one per turn.
    assert!(head_moves < 30, "wrote {head_moves} snapshots for 60 turns");
}

/// RT-2: concurrent ingests on one branch are each indexed under the turn the kernel gave them.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_ingests_on_one_branch_index_under_their_own_turn() {
    let store = Arc::new(SqliteStore::open_in_memory().unwrap());
    let session = Arc::new(
        builder_for(store.clone(), "race", 10_000)
            .open_or_create(BranchId::MAIN)
            .await
            .unwrap(),
    );

    let mut tasks = Vec::new();
    for i in 1..=24u64 {
        let s = Arc::clone(&session);
        tasks.push(tokio::spawn(async move {
            ingest(
                &s,
                BranchId::MAIN,
                i,
                format!("uniqueword{i:03} filler text"),
            )
            .await;
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }

    // The turn the kernel assigned to each blob is its position in the branch's ingest order.
    let order: Vec<_> = {
        let k = session.kernel.lock().await;
        k.branch(BranchId::MAIN).unwrap().ingested_order().to_vec()
    };
    assert_eq!(order.len(), 24);
    for i in 1..=24u64 {
        let res = store
            .ctx_query(
                &tenant(),
                &CtxQueryRequest {
                    branch_id: BranchId::MAIN,
                    mode: QueryMode::Bm25 {
                        text: format!("uniqueword{i:03}"),
                    },
                    max_samples: 5,
                    page_token_limit: 500,
                },
            )
            .await
            .unwrap();
        assert_eq!(res.samples.len(), 1, "word {i} must be indexed once");
        let indexed_turn = res.samples[0].turn_seq;
        let kernel_turn = order
            .iter()
            .position(|b| *b == res.samples[0].blob_id)
            .unwrap() as u64
            + 1;
        assert_eq!(
            indexed_turn, kernel_turn,
            "word {i} indexed under turn {indexed_turn} but the kernel ingested it as turn {kernel_turn}"
        );
    }
}

/// GC-1: a scheduled sweep never deletes a blob that was stored before its checkpoint, even with
/// ingests running at the same time; and it does remove dead data once past the grace period.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn scheduled_gc_races_with_ingest_without_losing_blobs() {
    let store = Arc::new(SqliteStore::open_in_memory().unwrap());
    let clock = Arc::new(ManualClock::new(1_000_000_000_000));
    // Sweep as often as snapshots happen, with a short grace.
    let (mut config, mut policy) =
        RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant(), "gc");
    config.budget = TokenBudget::new(1_400)
        .with_safety_margin(100, 500)
        .with_page_token_limit(240);
    policy.sync_compaction = true;
    policy.auto_embed_on_ingest = false;
    policy.persistence = {
        let mut p = PersistencePolicy::default();
        p.checkpoint_every_turns = 4;
        p.gc_interval_secs = 1;
        p.gc_grace_secs = 30;
        p
    };
    let builder =
        ContextSessionBuilder::new(store.clone(), config, policy).with_clock(clock.clone());
    let session = Arc::new(builder.open_or_create(BranchId::MAIN).await.unwrap());

    // An unrelated blob nothing references, stored long ago.
    let orphan = store
        .put_blob(&tenant(), &BlobKind::TurnText, b"nobody references me", 1)
        .await
        .unwrap();

    let mut tasks = Vec::new();
    for lane in 0..3u64 {
        let s = Arc::clone(&session);
        let c = Arc::clone(&clock);
        tasks.push(tokio::spawn(async move {
            for n in 0..14u64 {
                // Time moves on between turns so the sweep schedule keeps firing.
                c.advance(2_000_000_000);
                ingest(
                    &s,
                    BranchId::MAIN,
                    lane * 100 + n,
                    format!("lane{lane} turn {n} unique{lane}x{n} body"),
                )
                .await;
            }
        }));
    }
    for t in tasks {
        t.await.unwrap();
    }

    // Every blob the kernel holds is still in the store.
    let blobs: Vec<_> = session
        .kernel
        .lock()
        .await
        .blobs()
        .keys()
        .copied()
        .collect();
    assert_eq!(blobs.len(), 42);
    for id in &blobs {
        assert!(
            store.get_blob(&tenant(), *id).await.is_ok(),
            "blob {id} was swept while the session still references it"
        );
    }
    // The unreferenced blob is long past its grace period and has been swept by the schedule.
    assert!(store.get_blob(&tenant(), orphan).await.is_err());

    // run_gc on demand is safe too, and snapshots first.
    session.run_gc().await.unwrap();
    for id in &blobs {
        assert!(store.get_blob(&tenant(), *id).await.is_ok());
    }
}

/// GC-1: retention is enforced. A TTL head expires, and the sweep removes it with its blobs.
#[tokio::test]
async fn ttl_retention_expires_a_session_on_sweep() {
    let store = Arc::new(SqliteStore::open_in_memory().unwrap());
    let clock = Arc::new(ManualClock::new(5_000_000_000));
    let (mut config, mut policy) =
        RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant(), "ttl");
    config.retention = compressllm_core::RetentionPolicy::TtlSecs(60);
    policy.sync_compaction = true;
    policy.auto_embed_on_ingest = false;
    policy.persistence = {
        let mut p = PersistencePolicy::default();
        p.gc_grace_secs = 0;
        p
    };
    let session = ContextSessionBuilder::new(store.clone(), config, policy)
        .with_clock(clock.clone())
        .open_or_create(BranchId::MAIN)
        .await
        .unwrap();
    ingest(&session, BranchId::MAIN, 1, "soon to expire".into()).await;
    session.snapshot_now().await.unwrap();
    let blob = *session.kernel.lock().await.blobs().keys().next().unwrap();

    // Within the TTL nothing goes.
    clock.advance(30_000_000_000);
    session.run_gc().await.unwrap();
    assert!(store.get_blob(&tenant(), blob).await.is_ok());

    // Past the TTL since the last snapshot, the head, its snapshot and its blobs are swept.
    clock.advance(120_000_000_000);
    let now = Clock::now_ns(&*clock);
    let stats = store.gc_sweep(&tenant(), now).await.unwrap();
    assert!(stats.swept_blobs >= 1);
    assert!(store.list_branch_heads(&tenant()).await.unwrap().is_empty());
}

/// GC-1: a blob stored but not yet referenced by a checkpoint survives a sweep inside the grace
/// period, measured on the session clock, and is swept once the grace has passed.
#[tokio::test]
async fn gc_grace_is_measured_on_the_session_clock() {
    let store = Arc::new(SqliteStore::open_in_memory().unwrap());
    let clock = Arc::new(ManualClock::new(10_000_000_000_000));
    let (mut config, mut policy) =
        RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant(), "grace");
    config.session_tag = "grace".into();
    policy.auto_embed_on_ingest = false;
    policy.persistence = {
        let mut p = PersistencePolicy::default();
        p.gc_grace_secs = 100;
        p
    };
    let session = ContextSessionBuilder::new(store.clone(), config, policy)
        .with_clock(clock.clone())
        .open_or_create(BranchId::MAIN)
        .await
        .unwrap();
    ingest(&session, BranchId::MAIN, 1, "referenced turn".into()).await;

    // Stored now, in the window before any checkpoint would reference it.
    let in_flight = store
        .put_blob(
            &tenant(),
            &BlobKind::TurnText,
            b"stored, checkpoint pending",
            Clock::now_ns(&*clock),
        )
        .await
        .unwrap();
    session.run_gc().await.unwrap();
    assert!(store.get_blob(&tenant(), in_flight).await.is_ok());

    clock.advance(101_000_000_000);
    session.run_gc().await.unwrap();
    assert!(store.get_blob(&tenant(), in_flight).await.is_err());
    // What the session references is untouched.
    let referenced: Vec<_> = session
        .kernel
        .lock()
        .await
        .blobs()
        .keys()
        .copied()
        .collect();
    assert_eq!(referenced.len(), 1);
    assert!(store.get_blob(&tenant(), referenced[0]).await.is_ok());
}

/// A session whose budget is so large that nothing compacts, so every snapshot grows with the
/// session. This is the worst case for a fixed snapshot interval.
fn growing_builder(
    store: Arc<SqliteStore>,
    tag: &str,
    policy: PersistencePolicy,
) -> ContextSessionBuilder<SqliteStore> {
    let (mut config, mut rt) = RuntimeConfig::from_persona(
        PersonaPreset::CodingAgentHarness,
        TenantKey::from_bytes([0x61; 32]),
        tag,
    );
    config.budget = TokenBudget::new(500_000_000)
        .with_safety_margin(100, 500)
        .with_page_token_limit(240);
    rt.sync_compaction = true;
    rt.auto_embed_on_ingest = false;
    rt.persistence = policy;
    ContextSessionBuilder::new(store, config, rt)
}

async fn grow(session: &ContextSession<SqliteStore>, turns: u64) {
    for i in 1..=turns {
        ingest(session, BranchId::MAIN, i, turn_text(i)).await;
        session.persist_checkpoint().await.unwrap();
    }
}

/// Total snapshot bytes for `turns` turns under `policy`, plus the stats and the kernel state.
async fn snapshot_cost(
    policy: PersistencePolicy,
    turns: u64,
) -> (
    compressllm_runtime::PersistStats,
    compressllm_core::KernelSnapshot,
) {
    let store = Arc::new(SqliteStore::open_in_memory().unwrap());
    let session = growing_builder(store, "amortize", policy)
        .open_or_create(BranchId::MAIN)
        .await
        .unwrap();
    grow(&session, turns).await;
    (session.persist_stats().await, kernel_state(&session).await)
}

fn byte_rule_policy() -> PersistencePolicy {
    PersistencePolicy::default().with_snapshot_cadence(5_000, 2_048, 64 * 1024 * 1024)
}

/// Bytes of the stripped snapshot of a session of `turns` turns: what one more snapshot costs.
async fn final_snapshot_bytes(turns: u64) -> u64 {
    let store = Arc::new(SqliteStore::open_in_memory().unwrap());
    let session = growing_builder(store, "amortize-size", byte_rule_policy())
        .open_or_create(BranchId::MAIN)
        .await
        .unwrap();
    for i in 1..=turns {
        ingest(&session, BranchId::MAIN, i, turn_text(i)).await;
    }
    let snap = session.kernel.lock().await.to_snapshot(true);
    serde_json::to_vec(&snap).unwrap().len() as u64
}

#[tokio::test]
async fn snapshot_work_grows_linearly_with_the_session() {
    // Snapshots at a log-to-snapshot ratio of 1/2 form a geometric series, so everything written
    // over a session is a small constant times the size of its last snapshot. A fixed interval
    // writes about (turns / interval) / 2 times that.
    for turns in [150u64, 300] {
        let (stats, _) = snapshot_cost(byte_rule_policy(), turns).await;
        let last = final_snapshot_bytes(turns).await;
        assert!(
            stats.snapshot_bytes <= last * 7 / 2,
            "{turns} turns: {} snapshot bytes against a {last} byte final snapshot ({} snapshots)",
            stats.snapshot_bytes,
            stats.snapshots
        );
    }

    // The old behaviour, a snapshot every 4 turns, is far costlier on the same session.
    let (amortized, _) = snapshot_cost(byte_rule_policy(), 300).await;
    let fixed = PersistencePolicy::default()
        .with_checkpoint_every_turns(4)
        .with_snapshot_cadence(5_000, u64::MAX, u64::MAX);
    let (fixed_cost, _) = snapshot_cost(fixed, 300).await;
    assert!(
        fixed_cost.snapshot_bytes >= amortized.snapshot_bytes * 8,
        "fixed cadence {} vs proportional {}",
        fixed_cost.snapshot_bytes,
        amortized.snapshot_bytes
    );
}

#[tokio::test]
async fn a_crash_between_proportional_snapshots_resumes_to_the_same_state() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("amortize.sqlite");
    let before = {
        let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
        let session = growing_builder(store.clone(), "amortize-crash", byte_rule_policy())
            .open_or_create(BranchId::MAIN)
            .await
            .unwrap();
        grow(&session, 90).await;
        let stats = store.state_stats(&tenant()).await.unwrap();
        assert!(
            stats.log_entries > 0,
            "the tail since the last snapshot is in the log"
        );
        assert!(session.persist_stats().await.snapshots < 30);
        kernel_state(&session).await
        // Dropped without shutdown(): the crash.
    };
    let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
    let resumed = growing_builder(store, "amortize-crash", byte_rule_policy())
        .open_or_create(BranchId::MAIN)
        .await
        .unwrap();
    assert_eq!(kernel_state(&resumed).await, before);
}

#[test]
fn persistence_policy_rejects_values_that_stall_or_thrash() {
    assert!(PersistencePolicy::default().validate().is_ok());
    let bad = |p: PersistencePolicy| p.validate().unwrap_err().to_string();
    assert!(bad(PersistencePolicy::default().with_snapshot_cadence(0, 1, 2)).contains("fraction"));
    assert!(
        bad(PersistencePolicy::default().with_snapshot_cadence(200_000, 1, 2)).contains("fraction")
    );
    assert!(
        bad(PersistencePolicy::default().with_snapshot_cadence(5_000, 10, 5)).contains("floor")
    );
    assert!(
        bad(PersistencePolicy::default().with_snapshot_cadence(5_000, 0, 0)).contains("ceiling")
    );
}

#[tokio::test]
async fn sessions_default_to_the_tokenizer_and_a_real_strictly_increasing_clock() {
    use compressllm_core::EstimatorChoice;
    let store = Arc::new(SqliteStore::open_in_memory().unwrap());
    let session = growing_builder(store.clone(), "defaults", PersistencePolicy::default())
        .open_or_create(BranchId::MAIN)
        .await
        .unwrap();
    #[cfg(feature = "bpe")]
    assert_eq!(session.estimator.id(), "tiktoken.o200k_base");
    #[cfg(not(feature = "bpe"))]
    assert_eq!(session.estimator.id(), "heuristic.v1");
    let a = session.now_ns();
    let b = session.now_ns();
    assert!(a > 1_750_000_000_000_000_000 && b > a, "{a} {b}");

    // The policy picks the estimator; a builder-supplied one still wins.
    let (config, policy) = RuntimeConfig::from_persona(
        PersonaPreset::CodingAgentHarness,
        TenantKey::from_bytes([0x61; 32]),
        "heuristic",
    );
    let heuristic = ContextSessionBuilder::new(
        store.clone(),
        config,
        policy.with_estimator(EstimatorChoice::Heuristic),
    )
    .open_or_create(BranchId::MAIN)
    .await
    .unwrap();
    assert_eq!(heuristic.estimator.id(), "heuristic.v1");

    // A bad policy fails at build time with a clear error.
    let (config, policy) = RuntimeConfig::from_persona(
        PersonaPreset::CodingAgentHarness,
        TenantKey::from_bytes([0x61; 32]),
        "bad",
    );
    let bad = policy.with_persistence(PersistencePolicy::default().with_snapshot_cadence(0, 1, 2));
    let err = ContextSessionBuilder::new(store, config, bad)
        .open_or_create(BranchId::MAIN)
        .await
        .err()
        .expect("invalid policy is rejected");
    assert!(
        err.to_string().contains("snapshot_log_fraction_bps"),
        "{err}"
    );
}

#[tokio::test]
async fn a_resumed_session_keeps_the_proportional_cadence() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("resume-cadence.sqlite");
    {
        let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
        let session = growing_builder(store, "resume-cadence", byte_rule_policy())
            .open_or_create(BranchId::MAIN)
            .await
            .unwrap();
        grow(&session, 90).await;
        session.snapshot_now().await.unwrap();
    }
    let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
    let session = growing_builder(store, "resume-cadence", byte_rule_policy())
        .open_or_create(BranchId::MAIN)
        .await
        .unwrap();
    assert_eq!(session.persist_stats().await.snapshots, 0);
    // The snapshot is over 100 KB, so a few small turns (about 10 KB of log) are far below half of it. With the size
    // forgotten on resume the 2 KiB floor would have snapshotted after the first turn.
    for i in 91..=104 {
        ingest(&session, BranchId::MAIN, i, turn_text(i)).await;
        session.persist_checkpoint().await.unwrap();
    }
    assert_eq!(session.persist_stats().await.snapshots, 0);
}

#[tokio::test]
async fn inline_corrections_are_bound_to_one_offer_and_survive_a_restart() {
    use compressllm_core::InlineNote;
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("inline.sqlite");
    let b = BranchId::MAIN;
    let open = || {
        let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
        builder_for(store, "inline", 10_000).open_or_create(b)
    };
    let links = || {
        vec![InlineNote {
            key: "atlas/backup".into(),
            passages: vec![1],
            cue: String::new(),
            requires: vec![],
        }]
    };
    {
        let s = open().await.unwrap();
        ingest(&s, b, 1, "Atlas backup uses red.".into()).await;
        let offer = s.note_offer(b).await.unwrap();
        s.curate_inline(b, &offer, links()).await.unwrap();
        assert!(s.curate_inline(b, &offer, links()).await.is_err());
        s.snapshot_now().await.unwrap();
        ingest(&s, b, 2, "Atlas backup now uses blue.".into()).await;
        let next = s.note_offer(b).await.unwrap();
        assert_eq!(next.related, ["atlas/backup"]);
        s.curate_inline(b, &next, links()).await.unwrap();
    }
    let s = open().await.unwrap();
    let result = s.search_history(b, "Atlas backup", 128).await.unwrap();
    assert!(result.text.contains("blue") && !result.text.contains("red"));
}

#[tokio::test]
async fn linked_evidence_survives_log_replay_then_cold_eviction_and_snapshot_restart() {
    use compressllm_core::{NoteEdit, NoteUpdate, ViewOptions};
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("notes.sqlite");
    let open = || {
        let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
        builder_for(store, "notes", 10_000).open_or_create(BranchId::MAIN)
    };
    let b = BranchId::MAIN;
    let evidence = {
        let session = open().await.unwrap();
        ingest(
            &session,
            b,
            1,
            "Release limits.\nDuring maintenance. West uses 42ms. East uses 77ms.".into(),
        )
        .await;
        session.snapshot_now().await.unwrap();
        let offer = session.note_offer(b).await.unwrap();
        assert_eq!(offer.passages[&3], "During maintenance.\nWest uses 42ms.");
        session
            .curate(
                b,
                NoteUpdate {
                    source: offer.source,
                    revision: offer.revision,
                    edits: vec![NoteEdit::Set {
                        key: "limits/west".into(),
                        passages: vec![3],
                        requires: vec![],
                        cue: "wrong value 3ms".into(),
                    }],
                },
            )
            .await
            .unwrap();
        session.note_index(b).await.unwrap()[0].evidence
    };
    {
        let session = open().await.unwrap();
        assert_eq!(session.note_index(b).await.unwrap()[0].evidence, evidence);
        for i in 2..35 {
            ingest(&session, b, i, turn_text(i)).await;
        }
        session.flush_background_tasks().await;
        assert!(
            !session
                .kernel
                .lock()
                .await
                .branch(b)
                .unwrap()
                .l1()
                .is_empty()
        );
        session.evict_cold_blobs().await;
        session.snapshot_now().await.unwrap();
    }
    let session = open().await.unwrap();
    ingest(
        &session,
        b,
        35,
        "What are the west limits during maintenance?".into(),
    )
    .await;
    let compiled = session
        .compile(
            b,
            &TokenBudget::new(384).with_safety_margin(0, 0),
            ViewOptions::default(),
        )
        .await
        .unwrap();
    let block = compiled
        .ephemeral_post_turn_tail
        .iter()
        .find(|x| x.source_handle == Some(evidence))
        .unwrap();
    assert!(block.text.contains("During maintenance.") && block.text.contains("42ms"));
    assert!(!block.text.contains("3ms") && !block.text.contains("77ms"));
    assert_eq!(
        session
            .kernel
            .lock()
            .await
            .handle_text(b, evidence)
            .unwrap(),
        "During maintenance.\nWest uses 42ms."
    );
}

#[tokio::test]
async fn flagged_evidence_survives_log_replay_and_snapshot_resume() {
    use compressllm_core::{NoteEdit, NoteUpdate};
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("flags.sqlite");
    let b = BranchId::MAIN;
    let open = || {
        let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
        builder_for(store, "flags", 10_000).open_or_create(b)
    };
    let evidence = {
        let s = open().await.unwrap();
        ingest(&s, b, 1, "Set queue threshold to 25.".into()).await;
        let o = s.note_offer(b).await.unwrap();
        s.curate(
            b,
            NoteUpdate {
                source: o.source,
                revision: o.revision,
                edits: vec![NoteEdit::Set {
                    key: "queue/limit".into(),
                    passages: vec![1],
                    requires: vec![],
                    cue: String::new(),
                }],
            },
        )
        .await
        .unwrap();
        ingest(&s, b, 2, "Actually cap the queue at 20.".into()).await;
        s.snapshot_now().await.unwrap();
        let offer = s.correction_offer(b).await.unwrap();
        let evidence = offer.ticket.targets[0].evidence;
        s.flag_corrections(b, offer.ticket, vec![1]).await.unwrap();
        evidence
    };
    for _ in 0..2 {
        let s = open().await.unwrap();
        let notes = s.note_index(b).await.unwrap();
        assert!(notes[0].flagged && notes[0].stale);
        assert_eq!(notes[0].evidence, evidence);
        s.snapshot_now().await.unwrap();
    }
}

#[tokio::test]
async fn searchable_turns_survive_log_replay_and_cold_snapshot_resume() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("history.sqlite");
    let b = BranchId::MAIN;
    let open = || {
        let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
        let (mut config, mut policy) =
            RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant(), "history");
        config.index_history = true;
        config.budget = TokenBudget::new(1400).with_page_token_limit(240);
        policy.sync_compaction = true;
        policy.auto_embed_on_ingest = false;
        policy.persistence.checkpoint_every_turns = 10_000;
        ContextSessionBuilder::new(store, config, policy).open_or_create(b)
    };
    let initial = {
        let session = open().await.unwrap();
        session.snapshot_now().await.unwrap();
        ingest(&session, b, 1, "Use indigo for the western route.".into()).await;
        let text = session.search_history(b, "indigo", 128).await.unwrap().text;
        assert!(text.contains("western route"));
        text
    };
    {
        let session = open().await.unwrap();
        assert_eq!(
            session.search_history(b, "indigo", 128).await.unwrap().text,
            initial
        );
        for i in 2..35 {
            ingest(&session, b, i, turn_text(i)).await;
        }
        session.kernel.lock().await.evict_cold_blob_payloads();
        session.snapshot_now().await.unwrap();
    }
    let resumed = open().await.unwrap();
    assert_eq!(
        resumed.search_history(b, "indigo", 128).await.unwrap().text,
        initial
    );
}

#[tokio::test]
async fn workspace_receipts_survive_failed_append_retry_log_replay_and_redaction() {
    use compressllm_core::{CommitKind, EditBatch, FileEdit, KernelError, RedactionReason};
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("receipts.sqlite");
    let main = BranchId::MAIN;
    let open = || {
        let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
        builder_for(store, "edits", 10_000).open_or_create(main)
    };
    let (receipt, end) = {
        let session = open().await.unwrap();
        session.snapshot_now().await.unwrap();
        let base = session.commit_head(main).await.unwrap();
        let mut batch = EditBatch {
            expected: base,
            operation: 1,
            merge: None,
            sensitivity: SensitivityTier::Internal,
            edits: vec![FileEdit::Create {
                path: "a".into(),
                text: "α\r\n".into(),
            }],
        };
        let conn = rusqlite::Connection::open(&db).unwrap();
        conn.execute_batch("CREATE TRIGGER fail_append BEFORE INSERT ON event_log BEGIN SELECT RAISE(FAIL, 'injected'); END;").unwrap();
        assert!(session.commit_edits(batch.clone()).await.is_err());
        conn.execute_batch("DROP TRIGGER fail_append;").unwrap();
        let first = session.commit_edits(batch.clone()).await.unwrap();
        batch.expected = first;
        batch.operation = 2;
        batch.edits = vec![FileEdit::Replace {
            path: "a".into(),
            offset: 2,
            old: "\r\n".into(),
            new: "!".into(),
        }];
        let end = session.commit_edits(batch.clone()).await.unwrap();
        assert_eq!(end.id, 2);
        assert!(
            conn.query_row("SELECT count(*) FROM event_log", [], |r| r.get::<_, i64>(0))
                .unwrap()
                > 0
        );
        (batch, end)
    };
    {
        let session = open().await.unwrap();
        assert_eq!(session.commit_edits(receipt).await.unwrap(), end);
        assert_eq!(
            session.check_anchor(end, "a", "!").await.unwrap(),
            compressllm_core::AnchorMatch::Unique { offset: 2 }
        );
        let delta = session.workspace_delta(main, 0, 1024).await.unwrap();
        assert_eq!(delta.through, end.id);
        assert_eq!(delta.text.lines().count(), 2);
        let blob = {
            let kernel = session.kernel.lock().await;
            assert_eq!(
                kernel.branch(main).unwrap().workspace_file("a").unwrap(),
                Some("α!")
            );
            let CommitKind::Edits { blob, .. } =
                kernel.commits_since(main, 0, 1).unwrap()[0].change
            else {
                panic!()
            };
            blob
        };
        session
            .redact_blob(blob, RedactionReason::Pii)
            .await
            .unwrap();
    }
    let session = open().await.unwrap();
    let k = session.kernel.lock().await;
    assert_eq!(k.branch(main).unwrap().commit_head(), end);
    assert_eq!(k.edits_at(main, end.id), Err(KernelError::HistoryGap));
    assert!(k.to_snapshot(false).journal.batches.is_empty());
}

#[tokio::test]
async fn recovered_exception_survives_log_and_snapshot_restart() {
    use compressllm_core::{InlineNote, Recovery};
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("recover.sqlite");
    let b = BranchId::MAIN;
    let open = || {
        let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
        builder_for(store, "recovery", 10_000).open_or_create(b)
    };
    {
        let session = open().await.unwrap();
        ingest(
            &session,
            b,
            1,
            "Atlas ships weekly.\nSuspend during a freeze.".into(),
        )
        .await;
        let offer = session.note_offer(b).await.unwrap();
        session
            .curate_inline(
                b,
                &offer,
                vec![InlineNote {
                    key: "atlas".into(),
                    passages: vec![1],
                    cue: String::new(),
                    requires: vec![],
                }],
            )
            .await
            .unwrap();
        session.snapshot_now().await.unwrap();
        let offer = session.recovery_offer(b, "freeze", 128).await.unwrap();
        session
            .recover_note(Recovery {
                ticket: offer.tickets[0].clone(),
                key: "atlas".into(),
            })
            .await
            .unwrap();
    }
    {
        let session = open().await.unwrap();
        assert!(
            session
                .search_history(b, "atlas", 128)
                .await
                .unwrap()
                .text
                .contains("freeze")
        );
        session.snapshot_now().await.unwrap();
    }
    let session = open().await.unwrap();
    assert!(
        session
            .search_history(b, "atlas", 128)
            .await
            .unwrap()
            .text
            .contains("freeze")
    );
}

#[tokio::test]
async fn a_cold_assistant_excerpt_expands_after_sqlite_restart_without_becoming_resident() {
    use compressllm_core::{EstimatorChoice, ViewOptions, ranking::EvidenceRanker};
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("recall.sqlite");
    let b = BranchId::MAIN;
    let open = || {
        let store = Arc::new(SqliteStore::open(&db, DurabilityMode::StrictFsync).unwrap());
        let (mut config, mut policy) =
            RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant(), "recall");
        config.budget = TokenBudget::new(8192).with_safety_margin(0, 0);
        config.defer_first_roll = false;
        config.l0_soft_watermark_bps = 100;
        config.l0_hard_cap_bps = 100;
        policy.estimator = EstimatorChoice::Heuristic;
        policy.sync_compaction = true;
        policy.auto_embed_on_ingest = false;
        ContextSessionBuilder::new(store, config, policy).open_or_create(b)
    };
    let draft = format!(
        "Indigo review.\n{}Hold until Friday.",
        "Review ongoing.\n".repeat(40)
    );
    let handle = {
        let session = open().await.unwrap();
        session
            .ingest_turn(
                b,
                TurnRole::Assistant,
                AuthorityTier::Assistant,
                SensitivityTier::Internal,
                BlobKind::TurnText,
                draft.as_bytes().to_vec(),
                SmallVec::new(),
                1,
            )
            .await
            .unwrap();
        let source = session
            .kernel
            .lock()
            .await
            .branch(b)
            .unwrap()
            .latest_handle()
            .unwrap();
        ingest(&session, b, 2, "Continue.".into()).await;
        session.evict_cold_blobs().await;
        session.snapshot_now().await.unwrap();
        source
    };
    let session = open().await.unwrap();
    let budget = TokenBudget::new(2048).with_safety_margin(0, 0);
    let options = ViewOptions {
        ranking: Some(("indigo", &EvidenceRanker::LONGMEMEVAL)),
        ..Default::default()
    };
    let original = session.compile(b, &budget, options).await.unwrap();
    let expanded = session
        .compile_with_recall(b, &budget, options)
        .await
        .unwrap();
    assert_eq!(original.prefix_hash, expanded.prefix_hash);
    assert!(
        expanded
            .ephemeral_post_turn_tail
            .iter()
            .any(|block| block.source_handle == Some(handle) && block.text.contains(&draft))
    );
    assert_eq!(
        session
            .kernel
            .lock()
            .await
            .evicted_blobs_for_handle(b, handle)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        original,
        session.compile(b, &budget, options).await.unwrap()
    );
}
