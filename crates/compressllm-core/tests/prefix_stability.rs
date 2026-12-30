use compressllm_core::algebra::{
    ProvenanceConfidence, SpanMap, SpanMapping, TrustMask, VersionVector,
};
use compressllm_core::piece::{CompactedPiece, Piece};
use compressllm_core::scheduler::SchedulerConfig;
use compressllm_core::*;
use smallvec::SmallVec;

const MAIN: BranchId = BranchId::MAIN;
const EST: DefaultHeuristicEstimator = DefaultHeuristicEstimator;

fn strict_kernel(max_tokens: u64) -> SessionKernel {
    let cfg = SessionConfig::new(TenantKey::from_bytes([0x42; 32]))
        .with_budget(TokenBudget::new(max_tokens).with_page_token_limit(512))
        .with_strict_prefix_cache(true);
    SessionKernel::new(cfg).unwrap()
}

fn ingest_turn(
    k: &mut SessionKernel,
    role: TurnRole,
    kind: BlobKind,
    text: &str,
    entities: Vec<EntityId>,
    ts: u64,
) -> HandleId {
    let authority = match role {
        TurnRole::System => AuthorityTier::System,
        TurnRole::User => AuthorityTier::User,
        TurnRole::Assistant => AuthorityTier::Assistant,
        TurnRole::Tool => AuthorityTier::ToolOutput,
    };
    k.step(
        KernelEvent::IngestTurn {
            branch_id: MAIN,
            role,
            authority,
            sensitivity: SensitivityTier::Internal,
            kind,
            bytes: text.as_bytes().to_vec(),
            entities: SmallVec::from_vec(entities),
            timestamp_ns: ts,
        },
        &EST,
    )
    .unwrap();
    k.branch(MAIN).unwrap().latest_handle().unwrap()
}

fn prefix_blocks(p: &AssembledPrompt) -> Vec<(TurnRole, String)> {
    p.system_l_pin
        .iter()
        .chain(&p.history_l3)
        .chain(&p.history_l2)
        .chain(&p.history_l1)
        .chain(&p.history_l0)
        .map(|b| (b.role, b.text.clone()))
        .collect()
}

#[test]
fn session_config_defaults_to_legacy_and_builders_toggle_strict_mode() {
    let tenant = TenantKey::from_bytes([1; 32]);
    let cfg = SessionConfig::new(tenant);
    assert_eq!(cfg.prefix_policy, PrefixPolicy::LegacyView);

    let strict = cfg.clone().with_strict_prefix_cache(true);
    assert_eq!(strict.prefix_policy, PrefixPolicy::StrictAppendOnly);

    let back = strict.with_strict_prefix_cache(false);
    assert_eq!(back.prefix_policy, PrefixPolicy::LegacyView);

    let explicit = cfg.with_prefix_policy(PrefixPolicy::StrictAppendOnly);
    assert_eq!(explicit.prefix_policy, PrefixPolicy::StrictAppendOnly);

    // Serde backwards compatibility: missing prefix_policy defaults to LegacyView.
    let mut json = serde_json::to_value(&explicit).unwrap();
    json.as_object_mut().unwrap().remove("prefix_policy");
    let decoded: SessionConfig = serde_json::from_value(json).unwrap();
    assert_eq!(decoded.prefix_policy, PrefixPolicy::LegacyView);
}

#[test]
fn strict_append_only_never_mutates_or_evicts_prefix_on_queries_work_or_staleness() {
    let mut k = strict_kernel(64_000);
    let auth_entity = EntityId::Resource("src/auth.rs".into());

    k.step(
        KernelEvent::PinConstraint {
            branch_id: MAIN,
            authority: AuthorityTier::System,
            sensitivity: SensitivityTier::Internal,
            text: "Always preserve strict invariants.".into(),
            supersede_id: None,
            timestamp_ns: 1,
        },
        &EST,
    )
    .unwrap();

    let h_obs = ingest_turn(
        &mut k,
        TurnRole::Tool,
        BlobKind::CodeSnapshot {
            uri: "src/auth.rs".into(),
            live_resource: true,
        },
        "pub fn verify() -> bool { true }\n",
        vec![auth_entity.clone()],
        10,
    );
    let h_user = ingest_turn(
        &mut k,
        TurnRole::User,
        BlobKind::TurnText,
        "Please check verify() and update the docs.",
        vec![],
        20,
    );
    let h_asst = ingest_turn(
        &mut k,
        TurnRole::Assistant,
        BlobKind::TurnText,
        "I checked verify(); it currently returns true.",
        vec![],
        30,
    );

    let p0 = k.assemble(MAIN, &EST).unwrap();
    assert!(p0.total_guard_tokens <= p0.effective_limit);
    let base_prefix = prefix_blocks(&p0);
    let base_l1_len = p0.history_l1.len();

    // 1. Query-focused assembly must NOT alter prefix or inject dynamic state into history_l1.
    let budget = k.config().budget.clone();
    let p_query = k
        .compile(
            MAIN,
            &budget,
            &EST,
            ViewOptions {
                focus: Some("verify docs"),
                ..ViewOptions::default()
            },
        )
        .unwrap();
    assert_eq!(prefix_blocks(&p_query), base_prefix);
    assert_eq!(p_query.prefix_hash, p0.prefix_hash);
    assert_eq!(p_query.history_l1.len(), base_l1_len);

    // 2. Work updates must NOT rewrite prefix blocks or inject dynamic state into history_l1.
    k.record_work(
        MAIN,
        WorkUpdate {
            key: "auth/docs".into(),
            source: h_asst,
            kind: WorkKind::Obligation { after: None },
            depends_on: vec![auth_entity.clone()],
        },
    )
    .unwrap();
    let p_work = k.assemble(MAIN, &EST).unwrap();
    assert_eq!(prefix_blocks(&p_work), base_prefix);
    assert_eq!(p_work.prefix_hash, p0.prefix_hash);
    assert_eq!(p_work.history_l1.len(), base_l1_len);

    // 3. Superseding / staleness bump via a new snapshot on the same entity must keep all prior
    //    blocks verbatim and emit staleness banners strictly in ephemeral_post_turn_tail.
    let _h_obs2 = ingest_turn(
        &mut k,
        TurnRole::Tool,
        BlobKind::CodeSnapshot {
            uri: "src/auth.rs".into(),
            live_resource: true,
        },
        "pub fn verify() -> bool { false }\n",
        vec![auth_entity],
        40,
    );
    let p_stale = k.assemble(MAIN, &EST).unwrap();
    assert!(p_stale.total_guard_tokens <= p_stale.effective_limit);
    let after_prefix = prefix_blocks(&p_stale);
    assert!(
        after_prefix.starts_with(&base_prefix),
        "existing prefix blocks must be byte-for-byte stable after staleness bump"
    );
    assert!(
        after_prefix.len() == base_prefix.len() + 1,
        "only the newly appended turn should extend the prefix"
    );
    assert!(
        p_stale
            .history_l0
            .iter()
            .any(|b| b.text.contains("pub fn verify() -> bool { true }")),
        "stale block text must NOT be overwritten in place"
    );
    assert!(
        p_stale.history_l0.iter().all(|b| !b
            .text
            .contains("[Historical observation superseded or stale]")),
        "legacy in-place staleness replacement must NOT appear in StrictAppendOnly"
    );
    assert!(
        p_stale
            .ephemeral_post_turn_tail
            .iter()
            .any(|b| b.text.contains("[Stale:") && b.text.contains(&h_asst.to_string())),
        "compact staleness banner must be emitted in ephemeral_post_turn_tail; got {:?}",
        p_stale.ephemeral_post_turn_tail
    );
    assert_eq!(p_stale.history_l1.len(), base_l1_len);
    assert!(h_obs != h_asst && h_asst != h_user);
}

#[test]
fn strict_append_only_keeps_tier_budgets_stable_as_l0_grows() {
    let mut k = strict_kernel(16_000);
    let mut prev_prefix: Option<Vec<(TurnRole, String)>> = None;
    let mut prev_hash: Option<[u8; 32]> = None;

    for i in 1..=8u64 {
        ingest_turn(
            &mut k,
            if i % 2 == 1 {
                TurnRole::User
            } else {
                TurnRole::Assistant
            },
            BlobKind::TurnText,
            &format!("Turn {i}: stable append-only history entry."),
            vec![],
            i * 10,
        );
        let p = k.assemble(MAIN, &EST).unwrap();
        assert!(p.total_guard_tokens <= p.effective_limit);
        let cur = prefix_blocks(&p);
        if let Some(prev) = &prev_prefix {
            assert!(
                cur.starts_with(prev),
                "turn {i} mutated or evicted an earlier block"
            );
            assert_eq!(cur.len(), prev.len() + 1);
            assert_ne!(Some(p.prefix_hash), prev_hash);
        }
        prev_prefix = Some(cur);
        prev_hash = Some(p.prefix_hash);
    }
}

#[test]
fn strict_append_only_still_redacts_revoked_blobs_in_place() {
    let mut k = strict_kernel(32_000);
    ingest_turn(
        &mut k,
        TurnRole::User,
        BlobKind::TurnText,
        "secret token: top-secret-value-12345",
        vec![],
        10,
    );
    let blob_id = *k.blobs().keys().next().unwrap();
    k.step(
        KernelEvent::RedactBlob {
            blob_id,
            reason: RedactionReason::Pii,
        },
        &EST,
    )
    .unwrap();
    let p = k.assemble(MAIN, &EST).unwrap();
    assert!(p.history_l0.iter().all(|b| b.text == "[REDACTED]"));
}

#[test]
fn fidelity_meter_and_capacity_gate_enforce_extractive_floor() {
    let tenant = TenantKey::from_bytes([7; 32]);
    let blob_id = BlobId([9; 32]);
    let span = SourceSpan::new(blob_id, 0..100, 1..5, None).unwrap();
    let parent = PieceId([3; 32]);

    let make_piece =
        |level: LsmLevel, generation: u8, confs: &[ProvenanceConfidence]| -> CompactedPiece {
            let entries = confs
                .iter()
                .enumerate()
                .map(|(idx, &confidence)| SpanMapping {
                    local_range: (idx as u32)..(idx as u32 + 1),
                    handle: HandleId::main((idx + 1) as u32),
                    sources: SmallVec::from([span.clone()]),
                    raw_total_tokens: 10,
                    confidence,
                })
                .collect();
            CompactedPiece::new(
                &tenant,
                level,
                generation,
                0..2,
                (1, 2),
                "summary text",
                SpanMap::new(entries).unwrap(),
                SmallVec::from([parent]),
                VersionVector::new(),
                SmallVec::new(),
                TrustMask::from_tier(AuthorityTier::Assistant),
                SensitivityTier::Internal,
                Vec::new(),
                false,
            )
            .unwrap()
        };

    let gen0 = make_piece(LsmLevel::L3, 0, &[ProvenanceConfidence::ExactCitation]);
    assert_eq!(gen0.effective_fidelity_bps(), 10_000);
    assert_eq!(gen0.cumulative_resistance_milli(), 0);

    let gen1 = make_piece(LsmLevel::L1, 1, &[ProvenanceConfidence::ExactCitation]);
    assert_eq!(gen1.effective_fidelity_bps(), 7_500);
    assert_eq!(gen1.cumulative_resistance_milli(), 1_777);

    let gen1_half_fallback = make_piece(
        LsmLevel::L1,
        1,
        &[
            ProvenanceConfidence::ExactCitation,
            ProvenanceConfidence::EpochFallback,
        ],
    );
    assert!(gen1_half_fallback.effective_fidelity_bps() < gen1.effective_fidelity_bps());

    let gen2 = make_piece(LsmLevel::L2, 2, &[ProvenanceConfidence::ExactCitation]);
    assert_eq!(gen2.effective_fidelity_bps(), 5_625);
    assert!(gen2.cumulative_resistance_milli() > gen1.cumulative_resistance_milli());

    let k = strict_kernel(16_000);
    assert!(k.can_lossy_compact(&[Piece::Compacted(gen0.clone())]));
    assert!(k.can_lossy_compact(&[
        Piece::Compacted(gen1.clone()),
        Piece::Compacted(gen1.clone())
    ]));
    // Already at gen 2 -> cannot lossy-compact further.
    assert!(!k.can_lossy_compact(&[Piece::Compacted(gen2)]));
    // Five gen-1 pieces exceed cumulative resistance threshold (5 * 1_777 = 8_885 > 8_000).
    let many_gen1: Vec<Piece> = (0..5).map(|_| Piece::Compacted(gen1.clone())).collect();
    assert!(!k.can_lossy_compact(&many_gen1));
}

#[test]
fn scheduler_prevents_thrashing_across_long_session() {
    let mut sched = PrefixCacheScheduler::new(SchedulerConfig {
        cached_price_bps: 1_000,
        horizon_turns: 8,
        potential_threshold: 2_000,
        potential_cap: 15_000,
        hysteresis_margin_tokens: 256,
    });

    // Unprofitable full-prefix roll across 50 turns -> zero rolls.
    for _ in 0..50 {
        let d = sched.evaluate(30_000, 0, 2_000, 500, false);
        assert!(!matches!(d, RollDecision::CompactAndRoll { .. }));
    }
    assert_eq!(sched.rolls_authorized(), 0);
    assert_eq!(sched.potential(), 15_000);

    // Tail roll near end of prefix (only 500 tokens invalidated) with large savings is authorized.
    let d = sched.evaluate(30_000, 29_500, 10_000, 0, false);
    assert!(matches!(
        d,
        RollDecision::CompactAndRoll {
            expected_net_savings_tokens
        } if expected_net_savings_tokens > 0
    ));
    assert_eq!(sched.potential(), 0);
    assert_eq!(sched.rolls_authorized(), 1);
}
