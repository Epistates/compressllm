use std::sync::Arc;

use compressllm_core::{
    AuthorityTier, BlobKind, BranchId, SensitivityTier, SessionConfig, TenantKey, TokenBudget,
    TurnRole,
};
use compressllm_runtime::{
    ContextSessionBuilder, PersonaPreset, RuntimeConfig, Scope, surface::CtxReadArgs,
    surface::CtxSearchArgs,
};
use compressllm_store::{DurabilityMode, SqliteStore};
use smallvec::SmallVec;
use tempfile::TempDir;

#[tokio::test]
async fn sqlite_restart_hydrates_session_scopes_and_audit_log() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("enterprise_session.sqlite");
    let tenant = TenantKey::from_bytes([77u8; 32]);

    let pre_restart_root;
    let first_handle;
    let rendered_turn_seq;
    let rendered_assembled;

    {
        let store = Arc::new(SqliteStore::open(&db_path, DurabilityMode::StrictFsync).unwrap());
        let (mut config, mut policy) = RuntimeConfig::from_persona(
            PersonaPreset::CodingAgentHarness,
            tenant.clone(),
            "restart-e2e",
        );
        config.budget = TokenBudget::new(1_200)
            .with_safety_margin(100, 500)
            .with_page_token_limit(200);
        policy.sync_compaction = true;

        let session = ContextSessionBuilder::new(store, config, policy)
            .open_or_create(BranchId::MAIN)
            .await
            .unwrap();

        session
            .pin_constraint(
                BranchId::MAIN,
                AuthorityTier::System,
                SensitivityTier::Internal,
                "Never weaken TLS verification across restarts.",
                None,
                100,
            )
            .await
            .unwrap();

        // Ingest enough turns to roll L0 -> L1 and mint archived handles.
        for i in 1..=14u64 {
            let payload = format!(
                "Turn {i}: VERBATIM_MARKER_{i:02} analyzing module_alpha_{i} with detailed diagnostic stack frames {:x<180}",
                i
            );
            session
                .ingest_turn(
                    BranchId::MAIN,
                    TurnRole::User,
                    AuthorityTier::User,
                    SensitivityTier::Internal,
                    BlobKind::TurnText,
                    payload.into_bytes(),
                    SmallVec::new(),
                    100 + i * 10,
                )
                .await
                .unwrap();
        }
        session.flush_background_tasks().await;

        let (handle_id, root) = {
            let k = session.kernel.lock().await;
            let b = k.branch(BranchId::MAIN).unwrap();
            let h = b
                .handles()
                .iter()
                .next()
                .map(|(h, _)| *h)
                .expect("archived handle exists");
            let root = k.canonical_root_hash(BranchId::MAIN).unwrap();
            (h, root)
        };
        first_handle = handle_id;

        session
            .promote_handle(
                BranchId::MAIN,
                first_handle,
                Scope::Project("apollo".into()),
                AuthorityTier::User,
                "Verified cross-session diagnostic",
                9_999,
            )
            .await
            .unwrap();

        let rendered = session
            .assemble_for_provider(BranchId::MAIN, Some("VERBATIM_MARKER_01"))
            .await
            .unwrap();
        rendered_turn_seq = rendered.turn_seq;
        rendered_assembled = rendered.assembled.clone();
        pre_restart_root = session
            .kernel
            .lock()
            .await
            .canonical_root_hash(BranchId::MAIN)
            .unwrap();
        assert_eq!(
            session
                .kernel
                .lock()
                .await
                .canonical_root_hash(BranchId::MAIN)
                .unwrap(),
            root
        );
    }

    // Reopen SQLite cleanly in a brand-new ContextSession via open_or_create
    let store2 = Arc::new(SqliteStore::open(&db_path, DurabilityMode::StrictFsync).unwrap());
    let (mut config2, mut policy2) =
        RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant, "restart-e2e");
    config2.budget = TokenBudget::new(1_200)
        .with_safety_margin(100, 500)
        .with_page_token_limit(200);
    policy2.sync_compaction = true;

    let restored = ContextSessionBuilder::new(store2, config2, policy2)
        .open_or_create(BranchId::MAIN)
        .await
        .unwrap();

    let post_restart_root = restored
        .kernel
        .lock()
        .await
        .canonical_root_hash(BranchId::MAIN)
        .unwrap();
    assert_eq!(post_restart_root, pre_restart_root);

    // 1. Persisted TurnAuditRecord validates bit-exact replay immediately after restart.
    restored
        .verify_forensic_replay(BranchId::MAIN, rendered_turn_seq, &rendered_assembled)
        .await
        .unwrap();

    // 2. Pinned constraint survives restart inside L-Pin.
    let after_asm = restored
        .assemble_for_provider(BranchId::MAIN, None)
        .await
        .unwrap();
    assert!(after_asm.assembled.system_l_pin.iter().any(|b| {
        b.text
            .contains("Never weaken TLS verification across restarts.")
    }));

    // 3. Archived handle lazily hydrates its encrypted blob from SQLite after restart.
    let recalled = restored
        .execute_ctx_read(
            BranchId::MAIN,
            CtxReadArgs {
                ref_id: format!("{first_handle}"),
                page: Some(1),
                query: None,
            },
        )
        .await
        .unwrap();
    assert!(
        recalled.contains("VERBATIM_MARKER_"),
        "expected lazy hydration of archived handle; got: {recalled}"
    );

    // 4. Promoted cross-session scope fact survives restart cleanly.
    let scope_hits = restored
        .execute_ctx_search(
            BranchId::MAIN,
            CtxSearchArgs {
                query: "VERBATIM_MARKER_".into(),
                scope: Some(Scope::Project("apollo".into())),
                count_only: Some(false),
            },
        )
        .await
        .unwrap();
    assert!(
        scope_hits.contains("VERBATIM_MARKER_"),
        "expected persisted scope fact after restart; got: {scope_hits}"
    );
}

#[tokio::test]
async fn cold_blob_eviction_bounds_ram_and_preserves_lossless_recall() {
    let dir = TempDir::new().unwrap();
    let db_path = dir.path().join("cold_eviction.sqlite");
    let store = Arc::new(SqliteStore::open(&db_path, DurabilityMode::Normal).unwrap());

    let mut config = {
        let mut cfg = SessionConfig::new(TenantKey::from_bytes([88u8; 32]));
        cfg.session_tag = "cold-evict".into();
        cfg.budget = TokenBudget::new(1_400)
            .with_safety_margin(100, 500)
            .with_page_token_limit(240);
        cfg
    };
    config.l0_soft_watermark_bps = 4_500;
    config.l0_hard_cap_bps = 7_500;

    let (persona_cfg, mut policy) = RuntimeConfig::from_persona(
        PersonaPreset::CodingAgentHarness,
        config.tenant.clone(),
        "cold-evict",
    );
    config.cache_profile = persona_cfg.cache_profile;
    policy.sync_compaction = true;

    let session = ContextSessionBuilder::new(store, config, policy)
        .build()
        .unwrap();

    let mut total_ingested = 0usize;
    for i in 1..=18u64 {
        let big_turn = format!(
            "Turn {i}: PAYLOAD_ANCHOR_{i:02} {}",
            "diagnostic-line-entry ".repeat(28)
        );
        total_ingested += big_turn.len();
        session
            .ingest_turn(
                BranchId::MAIN,
                TurnRole::User,
                AuthorityTier::User,
                SensitivityTier::Internal,
                BlobKind::TurnText,
                big_turn.into_bytes(),
                SmallVec::new(),
                i * 100,
            )
            .await
            .unwrap();
    }
    session.flush_background_tasks().await;

    // Compaction already evicts cold payloads; invoking evict_cold_blobs directly is idempotent.
    let _ = session.evict_cold_blobs(BranchId::MAIN).await;
    let retained_bytes = session.kernel.lock().await.in_memory_blob_bytes();
    assert!(
        retained_bytes < total_ingested / 2,
        "expected cold blob eviction to slash retained RAM ({retained_bytes} vs total {total_ingested})"
    );

    let first_handle = {
        let k = session.kernel.lock().await;
        let b = k.branch(BranchId::MAIN).unwrap();
        b.handles().iter().next().map(|(h, _)| *h).unwrap()
    };

    // Reading & promoting an evicted cold handle lazily hydrates from SQLite losslessly.
    let text = session
        .execute_ctx_read(
            BranchId::MAIN,
            CtxReadArgs {
                ref_id: format!("{first_handle}"),
                page: Some(1),
                query: None,
            },
        )
        .await
        .unwrap();
    assert!(text.contains("PAYLOAD_ANCHOR_"));

    let fact = session
        .promote_handle(
            BranchId::MAIN,
            first_handle,
            Scope::User("alice".into()),
            AuthorityTier::User,
            "Hydrated cold fact promotion",
            5_000,
        )
        .await
        .unwrap();
    assert!(fact.text.contains("PAYLOAD_ANCHOR_"));
}
