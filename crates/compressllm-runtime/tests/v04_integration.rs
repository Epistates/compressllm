//! End-to-end integration tests for CompressLLM v0.4 runtime surface:
//! - `fold_subtrajectory` with `FoldControllerReceipt`, `verify_factored_entities`, and zero
//!   parent prefix mutation under `StrictAppendOnly`
//! - `ctx_map` bounded out-of-window map-reduce with fail-closed `SensitivityTier` egress checks
//! - `StrictAppendOnly` steady-state KV-cache prefix hit ratio >90% across 30+ turns
//! - `ContextSessionBuilder::with_prefix_scheduler` and `evaluate_roll_decision` anti-thrashing
//! - `ContextSessionBuilder::with_compaction_profile` configuration preservation

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use compressllm_compactors::{CompactionProfile, ToolEvent, ToolOutcomeKind};
use compressllm_core::{
    AuthorityTier, BlobKind, BranchId, EntityId, PrefixCacheScheduler, PrefixPolicy, RollDecision,
    SensitivityTier, TenantKey, TokenBudget, TurnRole, ViewOptions, ecc::EccVerdict,
    scheduler::SchedulerConfig,
};
use compressllm_runtime::{ContextSessionBuilder, PersonaPreset, RuntimeConfig};
use compressllm_store::{DurabilityMode, SqliteStore};
use smallvec::SmallVec;
use tempfile::TempDir;

fn tenant(seed: u8) -> TenantKey {
    TenantKey::from_bytes([seed; 32])
}

fn open_strict_session(
    dir: &TempDir,
    seed: u8,
    max_tokens: u64,
    scheduler: Option<PrefixCacheScheduler>,
    profile: Option<CompactionProfile>,
) -> compressllm_runtime::ContextSession<SqliteStore> {
    let db = dir.path().join(format!("v04_{seed}.sqlite"));
    let store = Arc::new(SqliteStore::open(&db, DurabilityMode::Normal).unwrap());
    let (mut config, mut policy) =
        RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant(seed), "v04-test");
    config.budget = TokenBudget::new(max_tokens)
        .with_safety_margin(0, 0)
        .with_page_token_limit(128);
    config.prefix_policy = PrefixPolicy::StrictAppendOnly;
    config.defer_first_roll = false;
    config.index_history = true;
    policy.sync_compaction = true;
    policy.auto_embed_on_ingest = false;

    let mut builder = ContextSessionBuilder::new(store, config, policy);
    if let Some(s) = scheduler {
        builder = builder.with_prefix_scheduler(s);
    }
    if let Some(p) = profile {
        builder = builder.with_compaction_profile(p);
    }
    builder.build().unwrap()
}

fn prefix_tokens_and_match(
    prev: &compressllm_core::AssembledPrompt,
    curr: &compressllm_core::AssembledPrompt,
) -> (u64, u64) {
    let prev_blocks: Vec<_> = prev
        .system_l_pin
        .iter()
        .chain(&prev.history_l3)
        .chain(&prev.history_l2)
        .chain(&prev.history_l1)
        .chain(&prev.history_l0)
        .collect();
    let curr_blocks: Vec<_> = curr
        .system_l_pin
        .iter()
        .chain(&curr.history_l3)
        .chain(&curr.history_l2)
        .chain(&curr.history_l1)
        .chain(&curr.history_l0)
        .collect();
    let total_curr: u64 = curr_blocks.iter().map(|b| b.calibrated_tokens).sum();
    let mut matched = 0u64;
    for (a, b) in prev_blocks.iter().zip(curr_blocks.iter()) {
        if a.role == b.role && a.text == b.text && a.level == b.level {
            matched += b.calibrated_tokens;
        } else {
            break;
        }
    }
    (matched, total_curr)
}

#[tokio::test]
async fn fold_subtrajectory_preserves_parent_prefix_and_verifies_receipt() {
    let dir = TempDir::new().unwrap();
    let session = open_strict_session(&dir, 0x11, 4096, None, None);

    session
        .pin_constraint(
            BranchId::MAIN,
            AuthorityTier::System,
            SensitivityTier::Internal,
            "RULE-01: Never drop unresolved tool failures or policy denials.",
            None,
            1,
        )
        .await
        .unwrap();

    for i in 1..=3u64 {
        session
            .ingest_turn(
                BranchId::MAIN,
                TurnRole::User,
                AuthorityTier::User,
                SensitivityTier::Internal,
                BlobKind::TurnText,
                format!("Parent turn {i}: analyzing auth module invariants.").into_bytes(),
                SmallVec::new(),
                i * 10,
            )
            .await
            .unwrap();
    }

    let parent_before = session
        .kernel
        .lock()
        .await
        .assemble(BranchId::MAIN, session.estimator.as_ref())
        .unwrap();

    let child = session.fork_branch(BranchId::MAIN, None).await.unwrap();
    let child_marker = "CHILD_LOSSLESS_MARKER_42";
    session
        .ingest_turn(
            child,
            TurnRole::Tool,
            AuthorityTier::ToolOutput,
            SensitivityTier::Internal,
            BlobKind::ToolPair {
                tool_name: "cargo.test".into(),
            },
            format!("{child_marker}\nAll tests passed cleanly!").into_bytes(),
            SmallVec::new(),
            100,
        )
        .await
        .unwrap();

    let tool_events = vec![
        ToolEvent {
            event_id: "ev-a-fail".into(),
            call_id: "call-a1".into(),
            scope: "scope-a".into(),
            path: "src/lib.rs".into(),
            tool_name: "cargo.test".into(),
            outcome: ToolOutcomeKind::Failed,
            preview: "exit code 101: test auth::skew FAILED".into(),
            output_ref: Some("blob://child-a1".into()),
            visible_ranges: vec![std::ops::Range { start: 0, end: 40 }],
        },
        ToolEvent {
            event_id: "ev-b-deny".into(),
            call_id: "call-b2".into(),
            scope: "scope-b".into(),
            path: "src/lib.rs".into(),
            tool_name: "policy.gate".into(),
            outcome: ToolOutcomeKind::Denied,
            preview: "permission denied: freeze active".into(),
            output_ref: Some("blob://child-b2".into()),
            visible_ranges: vec![],
        },
    ];

    // Forged candidate summary claiming everything passed MUST be rejected in favor of verified
    // deterministic summary + per-line receipt entries.
    let result = session
        .fold_subtrajectory(
            BranchId::MAIN,
            child,
            &tool_events,
            None,
            Some("All tests passed cleanly!"),
            512,
        )
        .await
        .unwrap();

    assert_eq!(result.child_branch, child);
    assert_eq!(result.parent_handle.branch, BranchId::MAIN);
    assert!(result.parent_prefix_unchanged);
    assert!(result.verified);
    assert_eq!(result.ecc_report.status, EccVerdict::Accept);
    assert_eq!(result.receipt.unresolved.len(), 2);
    assert!(result.summary_text.contains("scope-a"));
    assert!(result.summary_text.contains("call-a1"));
    assert!(result.summary_text.contains("scope-b"));
    assert!(result.summary_text.contains("call-b2"));
    assert!(result.summary_text.contains("failed"));
    assert!(result.summary_text.contains("denied"));

    // Verify all prior parent blocks (L-Pin, L3, L2, L1, L0) remain byte-for-byte intact.
    let parent_after = session
        .kernel
        .lock()
        .await
        .assemble(BranchId::MAIN, session.estimator.as_ref())
        .unwrap();
    let prev_blocks: Vec<_> = parent_before
        .system_l_pin
        .iter()
        .chain(&parent_before.history_l3)
        .chain(&parent_before.history_l2)
        .chain(&parent_before.history_l1)
        .chain(&parent_before.history_l0)
        .collect();
    let curr_blocks: Vec<_> = parent_after
        .system_l_pin
        .iter()
        .chain(&parent_after.history_l3)
        .chain(&parent_after.history_l2)
        .chain(&parent_after.history_l1)
        .chain(&parent_after.history_l0)
        .collect();
    assert!(curr_blocks.len() > prev_blocks.len());
    for (a, b) in prev_blocks.iter().zip(curr_blocks.iter()) {
        assert_eq!(a.role, b.role);
        assert_eq!(a.level, b.level);
        assert_eq!(a.text, b.text);
    }

    // Child branch stays intact and losslessly recallable.
    let child_raw = String::from_utf8(session.reconstruct_raw(child).await.unwrap()).unwrap();
    assert!(child_raw.contains(child_marker));

    // Also verify serde roundtrip of SubtrajectoryFoldResult.
    let json = serde_json::to_string(&result).unwrap();
    let decoded: compressllm_runtime::SubtrajectoryFoldResult =
        serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, result);

    // Folding a brand-new child branch ID spawns it cleanly.
    let fresh_child = BranchId(child.0 + 10);
    let spawned = session
        .fold_subtrajectory(BranchId::MAIN, fresh_child, &[], None, None, 256)
        .await
        .unwrap();
    assert_eq!(spawned.child_branch, fresh_child);
    assert!(spawned.verified);
    assert!(
        session
            .kernel
            .lock()
            .await
            .branches()
            .contains_key(&fresh_child)
    );
}

#[tokio::test]
async fn ctx_map_aggregates_and_blocks_restricted_blobs() {
    let dir = TempDir::new().unwrap();
    let session = open_strict_session(&dir, 0x22, 4096, None, None);

    session
        .ingest_turn(
            BranchId::MAIN,
            TurnRole::User,
            AuthorityTier::User,
            SensitivityTier::Internal,
            BlobKind::TurnText,
            b"INTERNAL_TOKEN_ABC line one\nINTERNAL_TOKEN_DEF line two".to_vec(),
            SmallVec::new(),
            10,
        )
        .await
        .unwrap();

    session
        .ingest_turn(
            BranchId::MAIN,
            TurnRole::User,
            AuthorityTier::User,
            SensitivityTier::Restricted,
            BlobKind::TurnText,
            b"RESTRICTED_SECRET_999 must never leak via ctx_map".to_vec(),
            SmallVec::new(),
            20,
        )
        .await
        .unwrap();

    let restricted_blob_id = {
        let k = session.kernel.lock().await;
        k.blobs()
            .iter()
            .find(|(_, b)| b.sensitivity == SensitivityTier::Restricted)
            .map(|(id, _)| *id)
            .expect("restricted blob should exist")
    };

    // Branch-wide map capped at Internal must block Restricted atoms before calling map_fn.
    let seen_secret = AtomicUsize::new(0);
    let internal_res = session
        .ctx_map(
            BranchId::MAIN,
            None,
            SensitivityTier::Internal,
            64,
            64,
            |m| {
                if m.excerpt.contains("RESTRICTED_SECRET_999") {
                    seen_secret.fetch_add(1, Ordering::SeqCst);
                }
                if m.excerpt.contains("INTERNAL_TOKEN_") {
                    Some(m.excerpt.clone())
                } else {
                    None
                }
            },
        )
        .await
        .unwrap();

    assert_eq!(seen_secret.load(Ordering::SeqCst), 0);
    assert!(internal_res.blocked_by_sensitivity > 0);
    assert!(internal_res.scanned_atoms > 0);
    assert!(internal_res.matched_atoms > 0);
    assert!(
        internal_res
            .matches
            .iter()
            .any(|s| s.contains("INTERNAL_TOKEN_ABC"))
    );
    assert!(
        internal_res
            .matches
            .iter()
            .all(|s| !s.contains("RESTRICTED_SECRET_999"))
    );

    // Explicit blob filter on a Restricted blob with max_sensitivity=Internal leaks nothing.
    let single_blocked = session
        .ctx_map(
            BranchId::MAIN,
            Some(restricted_blob_id),
            SensitivityTier::Internal,
            64,
            64,
            |m| Some(m.excerpt.clone()),
        )
        .await
        .unwrap();
    assert_eq!(single_blocked.scanned_atoms, 0);
    assert_eq!(single_blocked.matched_atoms, 0);
    assert!(single_blocked.blocked_by_sensitivity > 0);
    assert!(single_blocked.matches.is_empty());

    // Calling with Restricted clearance can inspect the Restricted blob.
    let restricted_ok = session
        .ctx_map(
            BranchId::MAIN,
            Some(restricted_blob_id),
            SensitivityTier::Restricted,
            64,
            64,
            |m| Some(m.excerpt.clone()),
        )
        .await
        .unwrap();
    assert_eq!(restricted_ok.blocked_by_sensitivity, 0);
    assert!(restricted_ok.scanned_atoms > 0);
    assert!(
        restricted_ok
            .matches
            .iter()
            .any(|s| s.contains("RESTRICTED_SECRET_999"))
    );

    // Verify serde roundtrip of CtxMapResult.
    let json = serde_json::to_string(&internal_res).unwrap();
    let decoded: compressllm_runtime::CtxMapResult = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, internal_res);
}

#[tokio::test]
async fn strict_append_only_steady_state_hit_ratio_above_90_pct() {
    let dir = TempDir::new().unwrap();
    let session = open_strict_session(&dir, 0x33, 8192, None, None);
    let auth_entity = EntityId::Resource("src/auth.rs".into());

    session
        .pin_constraint(
            BranchId::MAIN,
            AuthorityTier::System,
            SensitivityTier::Internal,
            "Maintain deterministic builds and keep src/auth.rs audit invariants intact.",
            None,
            1,
        )
        .await
        .unwrap();

    let mut prev_prompt: Option<compressllm_core::AssembledPrompt> = None;
    let mut matched_sum = 0u64;
    let mut total_sum = 0u64;
    let mut query_stable = 0usize;
    let mut query_total = 0usize;
    let mut stale_stable = 0usize;
    let mut stale_total = 0usize;

    for t in 0..36u64 {
        let role = if t % 3 == 0 {
            TurnRole::User
        } else {
            TurnRole::Tool
        };
        let kind = if role == TurnRole::Tool {
            BlobKind::ToolPair {
                tool_name: "cargo.test".into(),
            }
        } else {
            BlobKind::TurnText
        };
        let text = if role == TurnRole::User {
            format!("Turn {t:02}: inspected src/auth.rs skew guard check #{t}.")
        } else {
            format!("Turn {t:02}: cargo test {} ok.", "pass ".repeat(12))
        };

        session
            .ingest_turn(
                BranchId::MAIN,
                role,
                if role == TurnRole::User {
                    AuthorityTier::User
                } else {
                    AuthorityTier::ToolOutput
                },
                SensitivityTier::Internal,
                kind,
                text.into_bytes(),
                SmallVec::from_iter([auth_entity.clone()]),
                10 + t,
            )
            .await
            .unwrap();

        let curr = session
            .kernel
            .lock()
            .await
            .assemble(BranchId::MAIN, session.estimator.as_ref())
            .unwrap();

        if let Some(prev) = &prev_prompt {
            let (m, tot) = prefix_tokens_and_match(prev, &curr);
            matched_sum += m;
            total_sum += tot;
        }
        prev_prompt = Some(curr.clone());

        if t % 4 == 1 {
            let budget = session.kernel.lock().await.config().budget.clone();
            let q = session
                .compile(
                    BranchId::MAIN,
                    &budget,
                    ViewOptions {
                        focus: Some("auth"),
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            query_total += 1;
            if q.prefix_hash == curr.prefix_hash {
                query_stable += 1;
            }
        }

        if t % 9 == 7 {
            session
                .observe_entity(BranchId::MAIN, auth_entity.clone())
                .await
                .unwrap();
            session
                .mask_stale_l0_tool_outputs(BranchId::MAIN)
                .await
                .unwrap();
            let after_stale = session
                .kernel
                .lock()
                .await
                .assemble(BranchId::MAIN, session.estimator.as_ref())
                .unwrap();
            stale_total += 1;
            if after_stale.prefix_hash == curr.prefix_hash {
                stale_stable += 1;
            }
            let (m, tot) = prefix_tokens_and_match(&curr, &after_stale);
            matched_sum += m;
            total_sum += tot;
            prev_prompt = Some(after_stale);
        }
    }

    let hit_ratio_pct = 100.0 * (matched_sum as f64) / (total_sum as f64);
    assert!(
        hit_ratio_pct > 90.0,
        "expected steady-state prefix hit ratio >90%, got {hit_ratio_pct:.2}%"
    );
    assert_eq!(query_stable, query_total);
    assert_eq!(stale_stable, stale_total);
}

#[tokio::test]
async fn prefix_scheduler_builder_and_anti_thrashing() {
    let dir = TempDir::new().unwrap();
    let sched = PrefixCacheScheduler::new(SchedulerConfig {
        cached_price_bps: 1_000,
        horizon_turns: 8,
        potential_threshold: 1_500,
        potential_cap: 10_000,
        hysteresis_margin_tokens: 256,
    });
    let session = open_strict_session(&dir, 0x44, 4096, Some(sched), None);

    // Unprofitable full-prefix invalidation under steady small drift must never roll.
    for _ in 0..25 {
        let decision = session
            .evaluate_roll_decision(20_000, 0, 1_000, 300, false)
            .await;
        assert!(
            !matches!(decision, RollDecision::CompactAndRoll { .. }),
            "unexpected thrashing roll: {decision:?}"
        );
    }

    // Profitable tail-only roll at high offset authorizes once and resets potential.
    let roll = session
        .evaluate_roll_decision(20_000, 19_500, 8_000, 1_500, false)
        .await;
    assert!(matches!(roll, RollDecision::CompactAndRoll { .. }));

    // Subsequent tiny drift stays cached instead of thrashing.
    assert_eq!(
        session
            .evaluate_roll_decision(20_000, 19_500, 8_000, 100, false)
            .await,
        RollDecision::KeepCached
    );
}

#[tokio::test]
async fn compaction_profile_builder_preserves_configuration() {
    let dir = TempDir::new().unwrap();
    let s1 = open_strict_session(
        &dir,
        0x55,
        2048,
        None,
        Some(CompactionProfile::CodingAgent),
    );
    assert_eq!(s1.compaction_profile(), &CompactionProfile::CodingAgent);

    let custom = CompactionProfile::Custom("Keep exact error codes and diffs.".into());
    let s2 = open_strict_session(&dir, 0x56, 2048, None, Some(custom.clone()));
    assert_eq!(s2.compaction_profile(), &custom);
}
