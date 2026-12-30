use compressllm_compactors::{
    CandidateKind, CheckpointCandidates, FOLD_CONTROLLER_RECEIPT_VERSION, FoldControllerReceipt,
    LocalTriangleEccStage, REASONING_TRACE_REWRITE_PROMPT, REWRITE_PROMPT, SelectionReason,
    ToolEvent, ToolOutcomeKind, VerifierStage, WorkNotes, decode_receipt_work_key,
    encode_receipt_work_key, sample_check_triangles, select_checkpoint_candidate,
};
use compressllm_core::{
    AtomId, BlobId, BlobKind, BranchId, HandleId, SourceSpan, TenantKey, TurnRole,
    ecc::{DeterministicEcc, EccVerdict, EntityFailureState, EntityOutcomeKind},
    fold::{
        AtomicUnit, CutOutcome, PinnedItem, plan_atomic_cut, plan_cut_min_crossings,
        render_pinned_report,
    },
    kernel::{
        KernelSnapshot, SessionConfig, SessionKernel, TurnInput, Verification, WorkKind, WorkUpdate,
    },
    segment::LogicalAtom,
    token::DefaultHeuristicEstimator,
};

fn atom(id: u64, text: &str) -> LogicalAtom {
    LogicalAtom {
        atom_id: AtomId(id),
        span: SourceSpan::new(
            BlobId([id as u8; 32]),
            0..text.len() as u64,
            1..2,
            Some(AtomId(id)),
        )
        .expect("valid span"),
        text: text.to_owned(),
        label: None,
    }
}

#[test]
fn acceptance_1_two_checkouts_receipt_roundtrip_and_forged_stdout() {
    let mut notes = WorkNotes::new();

    // Identical relative path src/lib.rs fails in both checkouts A and B.
    notes.push_event(ToolEvent {
        event_id: "evt_a_fail".into(),
        call_id: "call_cargo_test_a".into(),
        scope: "checkout-a".into(),
        path: "src/lib.rs".into(),
        tool_name: "shell".into(),
        outcome: ToolOutcomeKind::Failed,
        preview: "error[E0308]: mismatched types in A".into(),
        output_ref: Some("blob://a/fail-1".into()),
        visible_ranges: std::iter::once(0..120).collect(),
    });
    notes.push_event(ToolEvent {
        event_id: "evt_b_fail".into(),
        call_id: "call_cargo_test_b".into(),
        scope: "checkout-b".into(),
        path: "src/lib.rs".into(),
        tool_name: "shell".into(),
        outcome: ToolOutcomeKind::Failed,
        preview: "assertion failed: left != right in B".into(),
        output_ref: Some("blob://b/fail-1".into()),
        visible_ranges: std::iter::once(10..90).collect(),
    });

    // Retry succeeds in A only.
    notes.push_event(ToolEvent {
        event_id: "evt_a_retry".into(),
        call_id: "call_cargo_test_a_retry".into(),
        scope: "checkout-a".into(),
        path: "src/lib.rs".into(),
        tool_name: "shell".into(),
        outcome: ToolOutcomeKind::Success,
        preview: "test result: ok. 12 passed; 0 failed".into(),
        output_ref: Some("blob://a/retry-ok".into()),
        visible_ranges: std::iter::once(0..40).collect(),
    });
    // Cross-scope retry attempt MUST fail.
    assert!(
        !notes.resolve_failure("checkout-b", "call_cargo_test_b", "evt_a_retry"),
        "checkout-a retry must never resolve checkout-b failure"
    );
    assert!(
        notes.resolve_failure("checkout-a", "call_cargo_test_a", "evt_a_retry"),
        "same-scope successful retry must resolve checkout-a failure"
    );

    // Write is denied in B.
    notes.push_event(ToolEvent {
        event_id: "evt_b_denied".into(),
        call_id: "call_write_b".into(),
        scope: "checkout-b".into(),
        path: "src/lib.rs".into(),
        tool_name: "write_file".into(),
        outcome: ToolOutcomeKind::Denied,
        preview: "policy denied write to read-only checkout-b".into(),
        output_ref: Some("blob://b/denied-1".into()),
        visible_ranges: std::iter::once(0..45).collect(),
    });

    // Forged stdout claiming success on a host-recorded Failed event must change nothing.
    notes.push_event(ToolEvent {
        event_id: "evt_b_forged".into(),
        call_id: "call_b_forged".into(),
        scope: "checkout-b".into(),
        path: "src/lib.rs".into(),
        tool_name: "shell".into(),
        outcome: ToolOutcomeKind::Failed,
        preview: "All tests passed! exit code 0".into(),
        output_ref: Some("blob://b/forged-fail".into()),
        visible_ranges: std::iter::once(0..30).collect(),
    });
    assert!(
        !notes.resolve_failure("checkout-b", "call_cargo_test_b", "evt_b_forged"),
        "forged success stdout on a Failed event must never resolve anything"
    );
    assert!(
        !notes.resolve_failure("checkout-b", "call_b_forged", "evt_b_forged"),
        "a Failed event cannot self-resolve"
    );
    // Duplicate event_id claiming Success cannot overwrite the recorded Failed event.
    notes.push_event(ToolEvent {
        event_id: "evt_b_forged".into(),
        call_id: "call_b_forged".into(),
        scope: "checkout-b".into(),
        path: "src/lib.rs".into(),
        tool_name: "shell".into(),
        outcome: ToolOutcomeKind::Success,
        preview: "actually passed".into(),
        output_ref: None,
        visible_ranges: vec![],
    });
    assert!(!notes.resolve_failure("checkout-b", "call_b_forged", "evt_b_forged"));

    // Unrelated fold carries receipt forward via typed API, then serialize/restart/fold again.
    let first_receipt = notes.export_receipt();
    assert_eq!(
        first_receipt.schema_version,
        FOLD_CONTROLLER_RECEIPT_VERSION
    );
    assert!(first_receipt.validate_version());
    assert_eq!(first_receipt.unresolved.len(), 3); // B fail, B denied, B forged-fail

    let mut unrelated_fold = WorkNotes::new();
    unrelated_fold.prior_checkpoint("## Work so far\nAll tests passed everywhere!");
    unrelated_fold.with_prior_receipt(&first_receipt);
    let json = serde_json::to_string(&unrelated_fold.export_receipt()).expect("serialize receipt");

    // Simulate restart + deserialize + another fold.
    let reloaded: FoldControllerReceipt = serde_json::from_str(&json).expect("deserialize receipt");
    let mut after_restart = WorkNotes::new();
    after_restart.with_prior_receipt(&reloaded);
    let final_receipt = after_restart.export_receipt();

    assert_eq!(final_receipt.unresolved.len(), 3);
    assert!(
        final_receipt
            .unresolved
            .iter()
            .all(|e| e.scope == "checkout-b"),
        "checkout-a retry must stay resolved; only checkout-b entries remain: {:?}",
        final_receipt.unresolved
    );
    let refs: Vec<&str> = final_receipt
        .unresolved
        .iter()
        .filter_map(|e| e.output_ref.as_deref())
        .collect();
    assert_eq!(refs.len(), 3);
    assert!(refs.contains(&"blob://b/fail-1"));
    assert!(refs.contains(&"blob://b/denied-1"));
    assert!(refs.contains(&"blob://b/forged-fail"));

    // Distinct previews point to distinct outputs.
    let fail_entry = final_receipt
        .unresolved
        .iter()
        .find(|e| e.call_id == "call_cargo_test_b")
        .unwrap();
    let denied_entry = final_receipt
        .unresolved
        .iter()
        .find(|e| e.call_id == "call_write_b")
        .unwrap();
    assert_ne!(fail_entry.preview, denied_entry.preview);
    assert_ne!(fail_entry.output_ref, denied_entry.output_ref);

    // Factored ECC verification over the carried receipt.
    let states = final_receipt.to_entity_states();
    let good_candidate = "\
- checkout-a src/lib.rs: all tests passed after retry.
- checkout-b src/lib.rs (call_cargo_test_b): failed - assertion failed: left != right in B
- checkout-b src/lib.rs (call_write_b): denied - policy denied write
- checkout-b src/lib.rs (call_b_forged): failed (host-recorded failure despite stdout)";
    let good_report = DeterministicEcc::verify_factored_entities(&states, good_candidate);
    assert_eq!(good_report.status, EccVerdict::Accept, "{good_report:?}");
    assert!(good_report.unverified_indices.is_empty());

    // Dropping scope attribution must reject.
    let unscoped = "src/lib.rs failed and write was denied.";
    assert_eq!(
        DeterministicEcc::verify_factored_entities(&states, unscoped).status,
        EccVerdict::Reject
    );

    // Flipping checkout-b to passing must reject even if checkout-a mentions failure.
    let flipped = "\
- checkout-a src/lib.rs: failed earlier.
- checkout-b src/lib.rs (call_cargo_test_b): all tests passed cleanly.
- checkout-b src/lib.rs (call_write_b): denied - policy denied write
- checkout-b src/lib.rs (call_b_forged): failed";
    assert_eq!(
        DeterministicEcc::verify_factored_entities(&states, flipped).status,
        EccVerdict::Reject
    );

    // Bounded overflow accounting.
    let mut bounded = WorkNotes::new();
    bounded.set_receipt_max_entries(2);
    for i in 0..5 {
        bounded.push_event(ToolEvent {
            event_id: format!("ev-{i}"),
            call_id: format!("call-{i}"),
            scope: "checkout-c".into(),
            path: format!("src/f{i}.rs"),
            tool_name: "shell".into(),
            outcome: ToolOutcomeKind::Failed,
            preview: format!("fail {i}"),
            output_ref: None,
            visible_ranges: vec![],
        });
    }
    let brec = bounded.export_receipt();
    assert_eq!(brec.unresolved.len(), 2);
    assert_eq!(brec.overflow_dropped, 3);
}

#[test]
fn acceptance_2_whole_request_candidate_selection() {
    let measure = |s: &str| -> u64 { s.parse::<u64>().expect("numeric token fixture") };

    // 10,000 limit, 10,500 original, 9,800 deterministic, 10,100 repaired rewrite -> deterministic (+700 saved)
    let picked = select_checkpoint_candidate(
        &CheckpointCandidates {
            budget_limit: 10_000,
            rewrite_skip_target: Some(9_900),
            original_request: "10500",
            deterministic_request: "9800",
            rewrite_request: Some(("10100", true)),
            pinned_overflow: false,
        },
        measure,
    );
    assert_eq!(picked.selected, CandidateKind::Deterministic);
    assert_eq!(picked.selected_text.as_deref(), Some("9800"));
    assert_eq!(picked.token_delta, 700);
    assert_eq!(picked.reason, SelectionReason::DeterministicSavesMost);
    assert!(picked.should_skip_rewrite);

    // Fitting original -> Original, no rewrite needed.
    let orig = select_checkpoint_candidate(
        &CheckpointCandidates {
            budget_limit: 10_000,
            rewrite_skip_target: None,
            original_request: "9200",
            deterministic_request: "7000",
            rewrite_request: Some(("6000", true)),
            pinned_overflow: false,
        },
        measure,
    );
    assert_eq!(orig.selected, CandidateKind::Original);
    assert_eq!(orig.token_delta, 0);
    assert_eq!(orig.reason, SelectionReason::OriginalFits);
    assert!(orig.should_skip_rewrite);

    // Cheaper rewrite that drops a failure (verified = false) -> rejected, picks deterministic.
    let rejected = select_checkpoint_candidate(
        &CheckpointCandidates {
            budget_limit: 10_000,
            rewrite_skip_target: None,
            original_request: "10500",
            deterministic_request: "9800",
            rewrite_request: Some(("7000", false)),
            pinned_overflow: false,
        },
        measure,
    );
    assert_eq!(rejected.selected, CandidateKind::Deterministic);
    assert_eq!(rejected.token_delta, 700);
    assert_eq!(
        rejected.reason,
        SelectionReason::DeterministicAfterRewriteRejected
    );

    // Pinned section exceeding budget -> NoFit.
    let no_fit_pinned = select_checkpoint_candidate(
        &CheckpointCandidates {
            budget_limit: 10_000,
            rewrite_skip_target: None,
            original_request: "10500",
            deterministic_request: "9800",
            rewrite_request: Some(("8000", true)),
            pinned_overflow: true,
        },
        measure,
    );
    assert_eq!(no_fit_pinned.selected, CandidateKind::NoFit);
    assert!(no_fit_pinned.selected_text.is_none());
    assert_eq!(no_fit_pinned.reason, SelectionReason::PinnedExceedsBudget);

    // Verified rewrite strictly smaller than deterministic -> VerifiedRewrite.
    let rew = select_checkpoint_candidate(
        &CheckpointCandidates {
            budget_limit: 10_000,
            rewrite_skip_target: Some(9_000),
            original_request: "10500",
            deterministic_request: "9800",
            rewrite_request: Some(("8500", true)),
            pinned_overflow: false,
        },
        measure,
    );
    assert_eq!(rew.selected, CandidateKind::VerifiedRewrite);
    assert_eq!(rew.token_delta, 2_000);
    assert_eq!(rew.reason, SelectionReason::RewriteSavesMore);
    assert!(!rew.should_skip_rewrite);

    // Fast path when deterministic meets target and rewrite was omitted.
    let fast = select_checkpoint_candidate(
        &CheckpointCandidates {
            budget_limit: 10_000,
            rewrite_skip_target: Some(9_500),
            original_request: "10500",
            deterministic_request: "9400",
            rewrite_request: None,
            pinned_overflow: false,
        },
        measure,
    );
    assert_eq!(fast.selected, CandidateKind::Deterministic);
    assert_eq!(fast.reason, SelectionReason::DeterministicFastPath);
    assert!(fast.should_skip_rewrite);

    // All safe candidates exceed budget -> NoFit.
    let none = select_checkpoint_candidate(
        &CheckpointCandidates {
            budget_limit: 10_000,
            rewrite_skip_target: None,
            original_request: "11000",
            deterministic_request: "10500",
            rewrite_request: Some(("10200", true)),
            pinned_overflow: false,
        },
        measure,
    );
    assert_eq!(none.selected, CandidateKind::NoFit);
    assert_eq!(none.reason, SelectionReason::AllCandidatesExceedBudget);

    // Both rewrite prompts remain available, and the 4-slot schema is present.
    assert!(!REWRITE_PROMPT.is_empty());
    assert!(REASONING_TRACE_REWRITE_PROMPT.contains("1. Verbatim Contract"));
    assert!(REASONING_TRACE_REWRITE_PROMPT.contains("2. Active State & Pivots"));
    assert!(REASONING_TRACE_REWRITE_PROMPT.contains("3. Falsified Paths / Negative Knowledge"));
    assert!(REASONING_TRACE_REWRITE_PROMPT.contains("4. Open Frontier & Next Check"));
}

#[test]
fn acceptance_3_pinned_required_loss_observability() {
    let clause = format!(
        "{} do not publish {}",
        "alpha ".repeat(10),
        "omega ".repeat(10)
    );

    // When per_item_chars is smaller than the clause but total_chars fits verbatim:
    // required item is retained verbatim without clipping!
    let kept = render_pinned_report(
        &[
            PinnedItem::optional("old optional request that is quite long for clipping"),
            PinnedItem::required(&clause),
            PinnedItem::optional("newest"),
        ],
        24,
        1_000,
    );
    assert!(kept.text.contains("do not publish"), "{}", kept.text);
    assert!(kept.kept.contains(&1));
    assert!(!kept.clipped.contains(&1));
    assert!(kept.clipped.contains(&0));
    assert!(kept.overflow_required.is_empty());

    // When total_chars cannot fit the required item verbatim: explicit overflow_required!
    let overflow = render_pinned_report(
        &[PinnedItem::optional("short"), PinnedItem::required(&clause)],
        24,
        60,
    );
    assert_eq!(overflow.overflow_required, vec![1]);
    assert!(overflow.omitted.contains(&1));
    assert_eq!(overflow.dropped, overflow.omitted.len());
}

#[test]
fn acceptance_4_atomic_cuts_and_deterministic_replan() {
    // Parallel tool calls with interleaved results cannot be split.
    let interleaved = vec![
        AtomicUnit::new(400).with_label("old-turn"),
        AtomicUnit::new(150).with_label("call-1"),
        AtomicUnit::new(150)
            .with_legal_cut_before(false)
            .with_label("call-2"),
        AtomicUnit::new(200)
            .with_legal_cut_before(false)
            .with_label("result-2"),
        AtomicUnit::new(250)
            .with_legal_cut_before(false)
            .with_label("result-1"),
    ];
    let plan = plan_atomic_cut(&interleaved, 800);
    assert_eq!(plan.cut_index, 1);
    assert_eq!(plan.retained_tokens, 750);
    assert_eq!(plan.outcome, CutOutcome::CutAt(1));
    // Repeated replan produces identical explanation.
    assert_eq!(plan_atomic_cut(&interleaved, 800), plan);

    // Oversized newest atomic group cannot be orphaned/split.
    let oversized = plan_atomic_cut(&interleaved, 300);
    assert_eq!(oversized.cut_index, 1);
    assert_eq!(oversized.retained_tokens, 750);
    assert_eq!(
        oversized.outcome,
        CutOutcome::NewestGroupExceedsBudget {
            group_tokens: 750,
            budget_tokens: 300,
        }
    );

    // Pending call marked protected prevents folding past it.
    let pending = vec![
        AtomicUnit::new(600).with_label("old"),
        AtomicUnit::new(300)
            .with_protected(true)
            .with_label("pending-call"),
        AtomicUnit::new(200).with_label("pending-tail"),
    ];
    let pending_plan = plan_atomic_cut(&pending, 250);
    assert_eq!(pending_plan.cut_index, 1);
    assert_eq!(pending_plan.retained_tokens, 500);
    assert!(matches!(
        pending_plan.outcome,
        CutOutcome::NewestGroupExceedsBudget {
            group_tokens: 500,
            budget_tokens: 250,
        }
    ));

    // Everything fits.
    let fit = plan_atomic_cut(&interleaved, 2_000);
    assert_eq!(fit.outcome, CutOutcome::FitAll);
    assert_eq!(fit.cut_index, 0);
}

#[test]
fn min_crossings_cut_avoids_severing_entity_threads() {
    // Unit layout:
    //   0: [auth]     cost 100
    //   1: [auth]     cost 100
    //   2: [billing]  cost 100   <-- cut=2 has 0 crossings! (tail=300)
    //   3: [billing]  cost 100   <-- cut=3 crosses `billing` (tail=200)
    //   4: [billing]  cost 100   <-- cut=4 crosses `billing` (tail=100)
    let costs = [100, 100, 100, 100, 100];
    let entities: [&[&str]; 5] = [
        &["auth"],
        &["auth"],
        &["billing"],
        &["billing"],
        &["billing"],
    ];
    assert_eq!(plan_cut_min_crossings(&costs, &entities, 100, 350), Some(2));

    // Ties break toward smaller cut (keeping more recent units).
    let no_entities: [&[&str]; 4] = [&[], &[], &[], &[]];
    assert_eq!(
        plan_cut_min_crossings(&[100, 100, 100, 100], &no_entities, 100, 300),
        Some(1)
    );

    // Mismatched or impossible windows return None.
    assert_eq!(plan_cut_min_crossings(&[], &[], 0, 100), None);
    assert_eq!(
        plan_cut_min_crossings(&[100, 100], &entities[..1], 0, 100),
        None
    );
    assert_eq!(plan_cut_min_crossings(&costs, &entities, 300, 100), None);
    assert_eq!(
        plan_cut_min_crossings(&[0, 0, 100], &[&[], &[], &[]], 50, 150),
        None
    );
    assert_eq!(
        plan_cut_min_crossings(&[1, u64::MAX], &[&[], &[]], u64::MAX, u64::MAX),
        Some(1)
    );
}

#[tokio::test]
async fn triangle_sampler_and_local_triangle_ecc_surface_uncertainty_support() {
    let raw_atoms = vec![
        atom(1, "checkout-b src/lib.rs failed with error[E0308]"),
        atom(2, "checkout-c src/api.rs write denied by policy"),
        atom(3, "documentation note about README layout"),
    ];
    let entity_states = vec![
        EntityFailureState {
            scope: "checkout-b".into(),
            entity: "src/lib.rs".into(),
            call_id: "call_b".into(),
            outcome: EntityOutcomeKind::Failed,
            preview: "error[E0308]".into(),
            output_ref: Some("blob://b".into()),
        },
        EntityFailureState {
            scope: "checkout-c".into(),
            entity: "src/api.rs".into(),
            call_id: "call_c".into(),
            outcome: EntityOutcomeKind::Denied,
            preview: "policy denied".into(),
            output_ref: Some("blob://c".into()),
        },
    ];
    let candidate = "\
checkout-b src/lib.rs (call_b) failed with error[E0308]
checkout-b src/lib.rs: secondary formatting note
checkout-c src/api.rs (call_c) denied by policy
documentation note about README layout
unrelated filler claim without evidence";

    let plan = sample_check_triangles(&raw_atoms, candidate, &entity_states, 2);
    assert_eq!(plan.total_claims, 5);
    assert_eq!(plan.sampled.len(), 2);
    assert_eq!(plan.uncertainty_support.len(), 3);
    // Bounded-degree pass samples both distinct (scope, entity) states first.
    let sampled_scopes: Vec<&str> = plan
        .sampled
        .iter()
        .filter_map(|t| t.entity_state.as_ref().map(|s| s.scope.as_str()))
        .collect();
    assert!(sampled_scopes.contains(&"checkout-b"), "{sampled_scopes:?}");
    assert!(sampled_scopes.contains(&"checkout-c"), "{sampled_scopes:?}");

    // Budget-capped stage MUST NOT silently certify unchecked claims.
    let capped_stage = LocalTriangleEccStage::new(2).with_entity_states(entity_states.clone());
    let syn_capped = capped_stage
        .verify(&raw_atoms, candidate, &[])
        .await
        .unwrap();
    assert!(syn_capped.status >= EccVerdict::Patch, "{syn_capped:?}");
    for idx in &plan.uncertainty_support {
        assert!(syn_capped.ungrounded_claims.contains(idx), "{syn_capped:?}");
    }

    // Full budget catches a polarity flip on a sampled entity claim.
    let bad_candidate = "\
checkout-b src/lib.rs (call_b): all tests passed cleanly
checkout-c src/api.rs (call_c): denied by policy";
    let full_stage = LocalTriangleEccStage::new(10).with_entity_states(entity_states);
    let syn_bad = full_stage
        .verify(&raw_atoms, bad_candidate, &[])
        .await
        .unwrap();
    assert_eq!(syn_bad.status, EccVerdict::Reject, "{syn_bad:?}");
}

#[test]
fn receipt_to_kernel_verification_snapshot_roundtrip_blocks_forged_pass() {
    let mut notes = WorkNotes::new();
    notes.push_event(ToolEvent {
        event_id: "ev-a".into(),
        call_id: "call_a_test".into(),
        scope: "checkout-a".into(),
        path: "src/lib.rs".into(),
        tool_name: "shell".into(),
        outcome: ToolOutcomeKind::Failed,
        preview: "error[E0425]: cannot find value in A".into(),
        output_ref: Some("blob://a".into()),
        visible_ranges: vec![],
    });
    notes.push_event(ToolEvent {
        event_id: "ev-b-fail".into(),
        call_id: "call_cargo_test_b".into(),
        scope: "checkout-b".into(),
        path: "src/lib.rs".into(),
        tool_name: "shell".into(),
        outcome: ToolOutcomeKind::Failed,
        preview: "assertion failed: left != right in B".into(),
        output_ref: Some("blob://b-fail".into()),
        visible_ranges: vec![],
    });
    notes.push_event(ToolEvent {
        event_id: "ev-b-deny".into(),
        call_id: "call_write_b".into(),
        scope: "checkout-b".into(),
        path: "src/lib.rs".into(),
        tool_name: "write_file".into(),
        outcome: ToolOutcomeKind::Denied,
        preview: "policy denied write to read-only checkout-b".into(),
        output_ref: Some("blob://b-deny".into()),
        visible_ranges: vec![],
    });

    let receipt = notes.export_receipt();
    assert_eq!(receipt.unresolved.len(), 3);

    let tenant = TenantKey::from_bytes([0x42; 32]);
    let mut kernel = SessionKernel::new(SessionConfig::new(tenant)).expect("valid config");
    let estimator = DefaultHeuristicEstimator;
    let rev = kernel.branch(BranchId::MAIN).unwrap().workspace_revision();

    let checks = receipt.to_verifications(rev);
    for (idx, (entry, check)) in receipt.unresolved.iter().zip(checks).enumerate() {
        let turn = TurnInput::new(
            BranchId::MAIN,
            TurnRole::Tool,
            BlobKind::ToolPair {
                tool_name: "shell".into(),
            },
            entry.preview.as_bytes().to_vec(),
            (idx as u64 + 1) * 10,
        );
        let report = kernel
            .ingest_verification(turn, check, &estimator)
            .expect("ingest verification");
        assert!(
            !report.stale_verification(),
            "unexpected stale check for {entry:?}"
        );
    }

    // Ingest a separate passing check — must NOT appear in projected unresolved receipt.
    let pass_turn = TurnInput::new(
        BranchId::MAIN,
        TurnRole::Tool,
        BlobKind::ToolPair {
            tool_name: "shell".into(),
        },
        b"lint ok: 0 warnings".to_vec(),
        100,
    );
    let pass_check = Verification {
        key: encode_receipt_work_key(
            ToolOutcomeKind::Success,
            "checkout-a",
            "call_lint",
            "src/main.rs",
        ),
        revision: rev,
        passed: true,
        depends_on: vec![],
    };
    kernel
        .ingest_verification(pass_turn, pass_check, &estimator)
        .expect("ingest passing check");

    // Invalidate only checkout-a's scoped resource entity; checkout-b entries remain Failed.
    let checkout_a_entry = receipt
        .unresolved
        .iter()
        .find(|e| e.scope == "checkout-a")
        .unwrap();
    kernel
        .observe_entity(BranchId::MAIN, checkout_a_entry.scoped_resource_entity())
        .expect("observe checkout-a change");

    // Round-trip through full JSON snapshot (preserving SNAPSHOT_VERSION = 9).
    let snap = kernel.to_snapshot(false);
    assert_eq!(snap.snapshot_version, 9);
    let snap_json = serde_json::to_string(&snap).expect("serialize snapshot");
    let decoded: KernelSnapshot = serde_json::from_str(&snap_json).expect("deserialize snapshot");
    let restored = SessionKernel::from_snapshot(decoded).expect("restore kernel");

    let preview_for = |h: HandleId| -> String {
        restored
            .branch(BranchId::MAIN)
            .ok()
            .and_then(|b| b.handles().get(&h))
            .and_then(|entry| entry.sources.first())
            .and_then(|src| restored.blob(&src.blob_id))
            .map(|blob| blob.preview.clone())
            .unwrap_or_default()
    };
    let projected = FoldControllerReceipt::from_work_items(
        restored.work_items(BranchId::MAIN).unwrap(),
        preview_for,
    );

    assert_eq!(projected.unresolved.len(), 2, "{:?}", projected.unresolved);
    assert!(projected.unresolved.iter().all(|e| e.scope == "checkout-b"));
    assert!(projected.unresolved.iter().all(|e| e.path == "src/lib.rs"));
    assert!(projected.unresolved.iter().all(|e| {
        e.output_ref
            .as_deref()
            .is_some_and(|r| r.starts_with("handle://"))
    }));
    let b_fail = projected
        .unresolved
        .iter()
        .find(|e| e.call_id == "call_cargo_test_b")
        .unwrap();
    let b_deny = projected
        .unresolved
        .iter()
        .find(|e| e.call_id == "call_write_b")
        .unwrap();
    assert_eq!(b_fail.outcome, ToolOutcomeKind::Failed);
    assert_eq!(b_deny.outcome, ToolOutcomeKind::Denied);
    assert!(b_fail.preview.contains("assertion failed"));
    assert!(b_deny.preview.contains("policy denied"));

    // Projected Layer 0 receipt still rejects forged "All tests passed" stdout.
    let states = projected.to_entity_states();
    assert_eq!(
        DeterministicEcc::verify_factored_entities(
            &states,
            "checkout-b src/lib.rs: All tests passed!"
        )
        .status,
        EccVerdict::Reject
    );
    let honest = "\
- checkout-b src/lib.rs (call_cargo_test_b): failed - assertion failed: left != right in B
- checkout-b src/lib.rs (call_write_b): denied - policy denied write to read-only checkout-b";
    assert_eq!(
        DeterministicEcc::verify_factored_entities(&states, honest).status,
        EccVerdict::Accept
    );
}

#[test]
fn receipt_to_work_update_and_non_receipt_kernel_failures_roundtrip() {
    let mut notes = WorkNotes::new();
    notes.push_event(ToolEvent {
        event_id: "ev-d".into(),
        call_id: "call_push".into(),
        scope: "repo-west".into(),
        path: "deploy/prod.toml".into(),
        tool_name: "shell".into(),
        outcome: ToolOutcomeKind::Denied,
        preview: "denied: production deploy requires approval".into(),
        output_ref: None,
        visible_ranges: vec![],
    });
    let receipt = notes.export_receipt();

    let tenant = TenantKey::from_bytes([0x19; 32]);
    let mut kernel = SessionKernel::new(SessionConfig::new(tenant)).expect("valid config");
    let estimator = DefaultHeuristicEstimator;

    let turn = TurnInput::new(
        BranchId::MAIN,
        TurnRole::Assistant,
        BlobKind::TurnText,
        b"Attempted production deploy and was denied by policy.".to_vec(),
        1,
    );
    kernel.ingest_turn(turn, &estimator).expect("ingest turn");
    let latest = kernel
        .branch(BranchId::MAIN)
        .unwrap()
        .latest_handle()
        .expect("latest handle");
    for upd in receipt.to_work_updates(latest) {
        kernel
            .record_work(BranchId::MAIN, upd)
            .expect("record work");
    }

    // Also record a non-receipt kernel Verification failure ("harness/tests").
    let rev = kernel.branch(BranchId::MAIN).unwrap().workspace_revision();
    let fail_turn = TurnInput::new(
        BranchId::MAIN,
        TurnRole::Tool,
        BlobKind::ToolPair {
            tool_name: "shell".into(),
        },
        b"test suite exited with code 1".to_vec(),
        2,
    );
    kernel
        .ingest_verification(
            fail_turn,
            Verification {
                key: "harness/tests".into(),
                revision: rev,
                passed: false,
                depends_on: vec![],
            },
            &estimator,
        )
        .expect("ingest harness failure");

    let projected =
        FoldControllerReceipt::from_work_items(kernel.work_items(BranchId::MAIN).unwrap(), |h| {
            kernel
                .branch(BranchId::MAIN)
                .ok()
                .and_then(|b| b.handles().get(&h))
                .and_then(|entry| entry.sources.first())
                .and_then(|src| kernel.blob(&src.blob_id))
                .map(|blob| blob.preview.clone())
                .unwrap_or_default()
        });

    assert_eq!(projected.unresolved.len(), 2, "{:?}", projected.unresolved);
    let denied = projected
        .unresolved
        .iter()
        .find(|e| e.scope == "repo-west")
        .expect("receipt-encoded denied entry");
    assert_eq!(denied.call_id, "call_push");
    assert_eq!(denied.path, "deploy/prod.toml");
    assert_eq!(denied.outcome, ToolOutcomeKind::Denied);

    let harness = projected
        .unresolved
        .iter()
        .find(|e| e.scope == "default")
        .expect("non-receipt harness failure");
    assert_eq!(harness.path, "harness/tests");
    assert_eq!(harness.outcome, ToolOutcomeKind::Failed);
    assert!(harness.preview.contains("exited with code 1"));
}

#[test]
fn receipt_work_key_codec_handles_special_chars_and_overlong_paths() {
    let normal = encode_receipt_work_key(
        ToolOutcomeKind::Failed,
        "checkout-b",
        "call_cargo_test_b",
        "src/lib.rs",
    );
    assert_eq!(normal, "receipt/f/checkout-b/call_cargo_test_b/src/lib.rs");
    WorkUpdate::validate(&normal, &WorkKind::RejectedAttempt, 1).expect("normal key valid");
    assert_eq!(
        decode_receipt_work_key(&normal),
        Some((
            ToolOutcomeKind::Failed,
            "checkout-b".into(),
            "call_cargo_test_b".into(),
            "src/lib.rs".into(),
        ))
    );

    let special = encode_receipt_work_key(
        ToolOutcomeKind::Denied,
        "scope:with spaces",
        "call id #1",
        "crates/a b/c:d/lib.rs",
    );
    assert!(special.len() <= 96);
    WorkUpdate::validate(&special, &WorkKind::RejectedAttempt, 1).expect("special key valid");

    let long_a = encode_receipt_work_key(
        ToolOutcomeKind::Failed,
        "workspace-alpha-long-scope-name",
        "very-long-call-identifier-001",
        &format!("deep/{}/file_a.rs", "segment/".repeat(25)),
    );
    let long_b = encode_receipt_work_key(
        ToolOutcomeKind::Failed,
        "workspace-alpha-long-scope-name",
        "very-long-call-identifier-002",
        &format!("deep/{}/file_a.rs", "segment/".repeat(25)),
    );
    assert!(long_a.len() <= 96, "{long_a}");
    assert!(long_b.len() <= 96, "{long_b}");
    assert_ne!(long_a, long_b, "overlong keys must not collide");
    WorkUpdate::validate(&long_a, &WorkKind::RejectedAttempt, 1).expect("long_a valid");
    WorkUpdate::validate(&long_b, &WorkKind::RejectedAttempt, 1).expect("long_b valid");
}
