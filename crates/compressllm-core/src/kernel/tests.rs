use super::*;
use crate::token::DefaultHeuristicEstimator;

#[test]
fn hard_cap_emergency_roll_schedules_upgrade_and_commits_optimistic_rebase() {
    let cfg = SessionConfig {
        budget: TokenBudget::new(400)
            .with_safety_margin(40, 500)
            .with_page_token_limit(96),
        l0_soft_watermark_bps: 7_500,
        l0_hard_cap_bps: 9_800,
        drain_fraction_bps: 8_500,
        ..Default::default()
    };
    let mut kernel = SessionKernel::new(cfg).unwrap();
    let est = DefaultHeuristicEstimator;

    // First moderate turn stays below soft_cap.
    let out1 = kernel
        .step(
            KernelEvent::IngestTurn {
                branch_id: BranchId::MAIN,
                role: TurnRole::User,
                authority: AuthorityTier::User,
                sensitivity: SensitivityTier::Internal,
                kind: BlobKind::TurnText,
                bytes: b"Small setup turn with $5 coupon.".to_vec(),
                entities: SmallVec::new(),
                timestamp_ns: 1_000,
            },
            &est,
        )
        .unwrap();
    assert!(
        !out1
            .effects
            .iter()
            .any(|e| matches!(e, Effect::RunCompactionJob(_)))
    );

    // Second larger turn leaps straight over hard_cap (>98% of l0_budget).
    let big =
        "Long assistant explanation mentioning Target store and Cartwheel app. ".repeat(18);
    let out2 = kernel
        .step(
            KernelEvent::IngestTurn {
                branch_id: BranchId::MAIN,
                role: TurnRole::Assistant,
                authority: AuthorityTier::User,
                sensitivity: SensitivityTier::Internal,
                kind: BlobKind::TurnText,
                bytes: big.into_bytes(),
                entities: SmallVec::new(),
                timestamp_ns: 2_000,
            },
            &est,
        )
        .unwrap();

    assert!(
        out2.audit_events
            .iter()
            .any(|e| matches!(e, AuditEvent::Tier0EmergencyRoll { .. }))
    );
    let job = out2
        .effects
        .iter()
        .find_map(|eff| match eff {
            Effect::RunCompactionJob(j) => Some(j.clone()),
            _ => None,
        })
        .expect("hard_cap roll should still schedule ML upgrade job");

    let complete = kernel
        .step(
            KernelEvent::CompleteCompaction {
                job_id: job.job_id,
                result: Ok(CompactionDraft {
                    text: "- Redeemed $5 coupon at Target [1]\n- Cartwheel app mentioned [2]"
                        .into(),
                    fact_slot_updates: vec![],
                }),
            },
            &est,
        )
        .unwrap();
    assert!(complete.audit_events.iter().any(|e| matches!(
        e,
        AuditEvent::OptimisticRebaseCommitted {
            upgraded_emergency: true,
            ..
        }
    )));
    let l1 = kernel.branch(BranchId::MAIN).unwrap().l1.to_vec();
    let combined: String = l1.iter().map(Piece::render_text).collect();
    assert!(combined.contains("Target"), "l1={combined}");
}

#[test]
fn l1_to_l2_cascade_preserves_multiline_observations() {
    let cfg = SessionConfig {
        max_l1_blocks: 2,
        max_l2_episodes: 4,
        budget: TokenBudget::new(500)
            .with_safety_margin(40, 500)
            .with_page_token_limit(120),
        l0_soft_watermark_bps: 4_000,
        l0_hard_cap_bps: 9_000,
        drain_fraction_bps: 8_000,
        ..Default::default()
    };
    let mut kernel = SessionKernel::new(cfg).unwrap();
    let est = DefaultHeuristicEstimator;

    for idx in 1..=14u64 {
        let text = format!(
            "Session turn {idx}: detail alpha_{idx} and second line beta_{idx} plus third fact gamma_{idx}. {}",
            "padding words for roll trigger ".repeat(6)
        );
        let out = kernel
            .step(
                KernelEvent::IngestTurn {
                    branch_id: BranchId::MAIN,
                    role: TurnRole::User,
                    authority: AuthorityTier::User,
                    sensitivity: SensitivityTier::Internal,
                    kind: BlobKind::TurnText,
                    bytes: text.into_bytes(),
                    entities: SmallVec::new(),
                    timestamp_ns: idx * 1_000,
                },
                &est,
            )
            .unwrap();
        for eff in out.effects {
            if let Effect::RunCompactionJob(job) = eff {
                kernel
                    .step(
                        KernelEvent::CompleteCompaction {
                            job_id: job.job_id,
                            result: Ok(CompactionDraft {
                                text: format!(
                                    "- Line one fact_{idx} [1]\n- Line two detail_preserved_{idx} [1]"
                                ),
                                fact_slot_updates: vec![],
                            }),
                        },
                        &est,
                    )
                    .unwrap();
            }
        }
    }

    let b = kernel.branch(BranchId::MAIN).unwrap();
    assert!(!b.l2.is_empty(), "expected L1 -> L2 consolidation");
    let l2_text: String =
        b.l2.to_vec()
            .into_iter()
            .map(|p| p.render_text())
            .collect::<Vec<_>>()
            .join("\n");
    assert!(
        l2_text.contains("detail_preserved_"),
        "expected multi-line L1 observations to survive L1->L2 cascade, got: {l2_text}"
    );
}

#[test]
fn fact_slot_updates_populate_and_supersede_causal_overlay_ledger() {
    let cfg = SessionConfig {
        defer_first_roll: false,
        budget: TokenBudget::new(400)
            .with_safety_margin(40, 500)
            .with_page_token_limit(96),
        l0_soft_watermark_bps: 3_500,
        l0_hard_cap_bps: 9_500,
        drain_fraction_bps: 8_000,
        ..Default::default()
    };
    let mut kernel = SessionKernel::new(cfg).unwrap();
    let est = DefaultHeuristicEstimator;

    let script = [
        (
            "I live in Austin right now and use Vim as my primary editor. ".repeat(3),
            Some(("user_city", "Austin")),
        ),
        (
            "Update: I just moved from Austin to Seattle yesterday and started a new team. "
                .repeat(3),
            Some(("user_city", "Seattle")),
        ),
        (
            "Wrapping up move checklist and unboxing monitors at the new apartment. ".repeat(3),
            None,
        ),
    ];

    let mut completed_slots = 0usize;
    for (idx, (msg, slot_update)) in script.iter().enumerate() {
        let out = kernel
            .step(
                KernelEvent::IngestTurn {
                    branch_id: BranchId::MAIN,
                    role: TurnRole::User,
                    authority: AuthorityTier::User,
                    sensitivity: SensitivityTier::Internal,
                    kind: BlobKind::TurnText,
                    bytes: msg.as_bytes().to_vec(),
                    entities: SmallVec::new(),
                    timestamp_ns: (idx as u64 + 1) * 1_000,
                },
                &est,
            )
            .unwrap();
        for eff in out.effects {
            if let Effect::RunCompactionJob(job) = eff {
                let updates = match completed_slots {
                    0 => vec![("user_city".into(), "Austin".into())],
                    1 => vec![("user_city".into(), "Seattle".into())],
                    _ => slot_update
                        .map(|(k, v)| vec![(k.to_owned(), v.to_owned())])
                        .unwrap_or_default(),
                };
                completed_slots += 1;
                kernel
                    .step(
                        KernelEvent::CompleteCompaction {
                            job_id: job.job_id,
                            result: Ok(CompactionDraft {
                                text: format!("- Fact observation batch {completed_slots} [1]"),
                                fact_slot_updates: updates,
                            }),
                        },
                        &est,
                    )
                    .unwrap();
            }
        }
    }
    assert!(
        completed_slots >= 2,
        "expected >=2 completed compaction jobs"
    );

    let snap = kernel.to_snapshot(true);
    let restored = SessionKernel::from_snapshot(snap).unwrap();
    let overlay = &restored.branch(BranchId::MAIN).unwrap().overlay;
    let active = overlay.active_facts();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].0, "user_city");
    assert_eq!(active[0].1.value, "Seattle");

    let history = overlay.fact_history("user_city");
    assert_eq!(history.len(), 2);
    assert_eq!(history[0].value, "Austin");
    assert!(history[0].superseded_by.is_some());
    assert_eq!(history[1].value, "Seattle");
    assert!(history[1].superseded_by.is_none());
}

#[test]
fn hard_cap_emergency_roll_replaces_mismatched_in_flight_and_schedules_upgrade() {
    let cfg = SessionConfig {
        defer_first_roll: false,
        budget: TokenBudget::new(180)
            .with_safety_margin(10, 0)
            .with_page_token_limit(96),
        l0_soft_watermark_bps: 4_000,
        l0_hard_cap_bps: 9_000,
        drain_fraction_bps: 7_500,
        ..Default::default()
    };
    let mut kernel = SessionKernel::new(cfg).unwrap();
    let est = DefaultHeuristicEstimator;

    // First trigger a normal soft-watermark compaction covering 1 turn while keeping it in flight.
    let mut first_soft_job = None;
    for idx in 1..=2 {
        let payload =
            format!("Turn {idx}: setup note with enough words to advance watermark. ")
                .repeat(2);
        let out = kernel
            .step(
                KernelEvent::IngestTurn {
                    branch_id: BranchId::MAIN,
                    role: TurnRole::User,
                    authority: AuthorityTier::User,
                    sensitivity: SensitivityTier::Internal,
                    kind: BlobKind::TurnText,
                    bytes: payload.into_bytes(),
                    entities: SmallVec::new(),
                    timestamp_ns: idx * 10,
                },
                &est,
            )
            .unwrap();
        for eff in out.effects {
            if let Effect::RunCompactionJob(job) = eff {
                first_soft_job = Some(job);
            }
        }
        if first_soft_job.is_some() {
            break;
        }
    }
    let stale_job = first_soft_job.expect("expected initial soft-watermark job");
    let initial_covered = stale_job.covered_piece_ids.len();

    // Add large turns while `stale_job` stays unresolved so hard_cap fires with a larger drain_count.
    let mut upgrade_job = None;
    for idx in 10..=15 {
        let huge = format!("Bulk turn {idx}: detailed table and status payload. ").repeat(6);
        let out = kernel
            .step(
                KernelEvent::IngestTurn {
                    branch_id: BranchId::MAIN,
                    role: TurnRole::User,
                    authority: AuthorityTier::User,
                    sensitivity: SensitivityTier::Internal,
                    kind: BlobKind::TurnText,
                    bytes: huge.into_bytes(),
                    entities: SmallVec::new(),
                    timestamp_ns: idx * 10,
                },
                &est,
            )
            .unwrap();
        for eff in out.effects {
            if let Effect::RunCompactionJob(job) = eff {
                upgrade_job = Some(job);
            }
        }
        if upgrade_job.is_some() {
            break;
        }
    }
    let upgrade_job =
        upgrade_job.expect("expected new upgrade job when hard_cap mismatched in_flight");
    assert_ne!(upgrade_job.job_id, stale_job.job_id);
    assert!(upgrade_job.covered_piece_ids.len() >= initial_covered);

    // Old soft job arrives late -> discarded cleanly without corrupting L1.
    let stale_out = kernel
        .step(
            KernelEvent::CompleteCompaction {
                job_id: stale_job.job_id,
                result: Ok(CompactionDraft {
                    text: "- stale [1]".into(),
                    fact_slot_updates: Vec::new(),
                }),
            },
            &est,
        )
        .unwrap();
    assert!(
        stale_out
            .audit_events
            .iter()
            .any(|e| matches!(e, AuditEvent::StaleCompactionDiscarded { .. }))
    );

    // Upgrade job arrives -> cleanly upgrades the emergency stub.
    let upgrade_out = kernel
        .step(
            KernelEvent::CompleteCompaction {
                job_id: upgrade_job.job_id,
                result: Ok(CompactionDraft {
                    text: "- Upgraded full shift schedule preserved [1]".into(),
                    fact_slot_updates: Vec::new(),
                }),
            },
            &est,
        )
        .unwrap();
    assert!(upgrade_out.audit_events.iter().any(|e| matches!(
        e,
        AuditEvent::OptimisticRebaseCommitted {
            upgraded_emergency: true,
            ..
        }
    )));
}

#[test]
fn batched_l0_tool_output_masking_preserves_i4_between_rolls_and_lossless_recall() {
    let cfg = SessionConfig {
        budget: TokenBudget::new(2_000)
            .with_safety_margin(64, 0)
            .with_page_token_limit(256),
        l0_tool_mask_after_turns: Some(2),
        l0_tool_mask_min_tokens: 20,
        ..Default::default()
    };
    let mut kernel = SessionKernel::new(cfg).unwrap();
    let est = DefaultHeuristicEstimator;

    let raw_tool_payload = format!(
        "TOOL_HEADER_OK\n{}\nEND_TOOL_PAYLOAD_MARKER_77",
        "diagnostic verbose line entry with unique payload ".repeat(12)
    );
    kernel
        .step(
            KernelEvent::IngestTurn {
                branch_id: BranchId::MAIN,
                role: TurnRole::Tool,
                authority: AuthorityTier::ToolOutput,
                sensitivity: SensitivityTier::Internal,
                kind: BlobKind::ToolPair {
                    tool_name: "cargo_test".into(),
                },
                bytes: raw_tool_payload.clone().into_bytes(),
                entities: SmallVec::new(),
                timestamp_ns: 100,
            },
            &est,
        )
        .unwrap();

    let p1 = kernel.assemble(BranchId::MAIN, &est).unwrap();
    let before_l0_len = p1.history_l0.len();
    let before_prefix = p1.history_l0[0].text.clone();

    // Advance two turns without rolling -> L0 piece stays unmasked (I4 prefix stability between rolls).
    for idx in 2..=3u64 {
        kernel
            .step(
                KernelEvent::IngestTurn {
                    branch_id: BranchId::MAIN,
                    role: TurnRole::User,
                    authority: AuthorityTier::User,
                    sensitivity: SensitivityTier::Internal,
                    kind: BlobKind::TurnText,
                    bytes: format!("Short follow-up turn {idx}").into_bytes(),
                    entities: SmallVec::new(),
                    timestamp_ns: idx * 100,
                },
                &est,
            )
            .unwrap();
    }
    let p_between = kernel.assemble(BranchId::MAIN, &est).unwrap();
    assert_eq!(p_between.history_l0[0].text, before_prefix);
    assert!(p_between.history_l0.len() >= before_l0_len + 2);

    // Add a fresh recent tool output at turn 4 (within window -> should NOT be masked).
    let recent_tool = format!(
        "RECENT_TOOL_OK\n{}",
        "fresh recent tool output stays verbatim ".repeat(8)
    );
    kernel
        .step(
            KernelEvent::IngestTurn {
                branch_id: BranchId::MAIN,
                role: TurnRole::Tool,
                authority: AuthorityTier::ToolOutput,
                sensitivity: SensitivityTier::Internal,
                kind: BlobKind::ToolPair {
                    tool_name: "read_file".into(),
                },
                bytes: recent_tool.clone().into_bytes(),
                entities: SmallVec::new(),
                timestamp_ns: 400,
            },
            &est,
        )
        .unwrap();

    kernel
        .step(
            KernelEvent::MaskStaleToolOutputs {
                branch_id: BranchId::MAIN,
            },
            &est,
        )
        .unwrap();

    let p_masked = kernel.assemble(BranchId::MAIN, &est).unwrap();
    assert!(
        p_masked.history_l0[0]
            .text
            .starts_with("[ToolOutput masked ")
    );
    assert!(p_masked.history_l0[0].text.contains("TOOL_HEADER_OK"));
    assert!(
        p_masked
            .history_l0
            .last()
            .unwrap()
            .text
            .contains("RECENT_TOOL_OK")
    );

    // Raw bytes remain 100% lossless in store & kernel (I1 + I6).
    let reconstructed =
        String::from_utf8(kernel.reconstruct_raw(BranchId::MAIN).unwrap()).unwrap();
    assert!(reconstructed.contains("END_TOOL_PAYLOAD_MARKER_77"));
    let handle = match &kernel.branch(BranchId::MAIN).unwrap().l0.to_vec()[0] {
        Piece::Verbatim(v) => v.handle.unwrap(),
        Piece::Compacted(_) | Piece::PinnedConstraint(_) => panic!("expected Verbatim piece"),
    };
    let recall = kernel
        .step(
            KernelEvent::Recall {
                branch_id: BranchId::MAIN,
                target_handle: Some(handle),
                query: None,
                page: 1,
            },
            &est,
        )
        .unwrap()
        .recall_result
        .unwrap();
    assert!(recall.content.contains("TOOL_HEADER_OK"));
}

#[test]
fn deterministic_entity_extraction_populates_timeline_without_tail_spam() {
    let mut kernel = SessionKernel::new(SessionConfig::default()).unwrap();
    let est = DefaultHeuristicEstimator;
    for turn in 1..=2u64 {
        let msg = format!(
            "Turn {turn}: edited crates/compressllm-core/src/kernel.rs and fn evaluate_roll_watermarks."
        );
        kernel
            .step(
                KernelEvent::IngestTurn {
                    branch_id: BranchId::MAIN,
                    role: TurnRole::User,
                    authority: AuthorityTier::User,
                    sensitivity: SensitivityTier::Internal,
                    kind: BlobKind::TurnText,
                    bytes: msg.into_bytes(),
                    entities: SmallVec::new(),
                    timestamp_ns: turn * 100,
                },
                &est,
            )
            .unwrap();
    }
    let b = kernel.branch(BranchId::MAIN).unwrap();
    assert_eq!(
        b.overlay
            .entity_timeline(&EntityId::Resource(
                "crates/compressllm-core/src/kernel.rs".into()
            ))
            .len(),
        2
    );
    assert_eq!(
        b.overlay
            .entity_timeline(&EntityId::Symbol {
                resource: "crates/compressllm-core/src/kernel.rs".into(),
                symbol: "evaluate_roll_watermarks".into(),
            })
            .len(),
        2
    );
    assert!(
        b.active_tail.is_empty(),
        "auto-extracted entities must not spam active_tail"
    );
}

#[test]
fn accepted_l1_compaction_indexes_entity_facts_and_observations_into_dossier() {
    let cfg = SessionConfig {
        defer_first_roll: false,
        max_l1_blocks: 1,
        max_l2_episodes: 1,
        budget: TokenBudget::new(400)
            .with_safety_margin(20, 500)
            .with_page_token_limit(96),
        l0_soft_watermark_bps: 4_000,
        l0_hard_cap_bps: 9_800,
        drain_fraction_bps: 7_500,
        ..Default::default()
    };
    let mut kernel = SessionKernel::new(cfg).unwrap();
    let est = DefaultHeuristicEstimator;

    let mut job = None;
    for turn in 1..=3u64 {
        let txt = format!(
            "Caroline mentioned moving from her home country and getting a necklace from Sweden (turn {turn}). {}",
            "extra context detail ".repeat(8)
        );
        let out = kernel
            .step(
                KernelEvent::IngestTurn {
                    branch_id: BranchId::MAIN,
                    role: TurnRole::User,
                    authority: AuthorityTier::User,
                    sensitivity: SensitivityTier::Internal,
                    kind: BlobKind::TurnText,
                    bytes: txt.into_bytes(),
                    entities: SmallVec::new(),
                    timestamp_ns: turn * 100,
                },
                &est,
            )
            .unwrap();
        for eff in out.effects {
            if let Effect::RunCompactionJob(j) = eff {
                job = Some(j);
            }
        }
        if job.is_some() {
            break;
        }
    }
    let j = job.expect("expected soft compaction job");
    kernel
        .step(
            KernelEvent::CompleteCompaction {
                job_id: j.job_id,
                result: Ok(CompactionDraft {
                    text: "- [2023-06-27] Caroline received a Sweden necklace from grandma [1]"
                        .into(),
                    fact_slot_updates: vec![(
                        "entity:Caroline|home_country".into(),
                        "Sweden".into(),
                    )],
                }),
            },
            &est,
        )
        .unwrap();

    let overlay = &kernel.branch(BranchId::MAIN).unwrap().overlay;
    let c_dossier = overlay.entity_dossier("caroline", 8);
    assert!(c_dossier.iter().any(|l| l.contains("home_country: Sweden")));
    let s_dossier = overlay.entity_dossier("sweden", 8);
    assert!(
        s_dossier
            .iter()
            .any(|l| l.contains("Caroline received a Sweden necklace"))
    );
}

#[test]
fn entity_fact_grounding_gate_drops_hallucinated_and_cross_speaker_facts() {
    let atom = LogicalAtom {
        atom_id: crate::AtomId(1),
        span: SourceSpan {
            blob_id: crate::BlobId([1u8; 32]),
            byte_range: 0..90,
            line_range: 1..3,
            atom_id: Some(crate::AtomId(1)),
            verification: false,
        },
        text: "[D1:1] Caroline: I moved from Sweden 4 years ago.\n[D1:2] Melanie: I love camping and painting."
            .into(),
        label: None,
    };
    assert!(is_entity_fact_grounded_in_atoms(
        "Caroline",
        "Sweden",
        std::slice::from_ref(&atom)
    ));
    assert!(!is_entity_fact_grounded_in_atoms(
        "Melanie",
        "Sweden",
        std::slice::from_ref(&atom)
    ));
    assert!(!is_entity_fact_grounded_in_atoms(
        "Caroline",
        "London, UK",
        std::slice::from_ref(&atom)
    ));
}

#[test]
fn clause_subject_scoping_does_not_leak_observations_to_listener() {
    let cfg = SessionConfig {
        defer_first_roll: false,
        tenant: TenantKey::from_bytes([13u8; 32]),
        session_tag: "clause-scope".into(),
        budget: TokenBudget::new(240)
            .with_safety_margin(10, 500)
            .with_page_token_limit(64),
        l0_soft_watermark_bps: 5_000,
        ..Default::default()
    };
    let mut kernel = SessionKernel::new(cfg).unwrap();
    let est = DefaultHeuristicEstimator;

    let mut job = None;
    for (idx, txt) in [
        "Caroline: I moved from Sweden 4 years ago. ".repeat(3),
        "Melanie: I went camping in Oregon last week. ".repeat(3),
        "Caroline: Looking forward to next summer. ".repeat(3),
    ]
    .iter()
    .enumerate()
    {
        let out = kernel
            .step(
                KernelEvent::IngestTurn {
                    branch_id: BranchId::MAIN,
                    role: TurnRole::User,
                    authority: AuthorityTier::User,
                    sensitivity: SensitivityTier::Internal,
                    kind: BlobKind::TurnText,
                    bytes: txt.as_bytes().to_vec(),
                    entities: SmallVec::new(),
                    timestamp_ns: (idx as u64 + 1) * 100,
                },
                &est,
            )
            .unwrap();
        for eff in out.effects {
            if let Effect::RunCompactionJob(j) = eff {
                job = Some(j);
            }
        }
        if idx >= 1 && job.is_some() {
            break;
        }
    }
    let j = job.expect("expected soft compaction job");
    kernel
        .step(
            KernelEvent::CompleteCompaction {
                job_id: j.job_id,
                result: Ok(CompactionDraft {
                    text: "- Caroline: Moved from Sweden 4 years ago; Melanie asked Caroline about camping [1]".into(),
                    fact_slot_updates: vec![
                        ("entity:Melanie|home_country".into(), "Sweden".into()),
                        ("entity:Caroline|home_country".into(), "Sweden".into()),
                        ("entity:Caroline|work_location".into(), "London, UK".into()),
                    ],
                }),
            },
            &est,
        )
        .unwrap();

    let overlay = &kernel.branch(BranchId::MAIN).unwrap().overlay;
    let caroline_dossier = overlay.entity_dossier("Caroline", 12).join("\n");
    let melanie_dossier = overlay.entity_dossier("Melanie", 12).join("\n");
    assert!(caroline_dossier.contains("home_country: Sweden"));
    assert!(!caroline_dossier.contains("London, UK"));
    assert!(
        !melanie_dossier.contains("Sweden"),
        "bleed onto Melanie:\n{melanie_dossier}"
    );
}

#[test]
fn recover_context_overflow_tightens_budget_calibrator_and_rolls_l0() {
    let cfg = SessionConfig {
        tenant: TenantKey::from_bytes([14u8; 32]),
        session_tag: "overflow-recover".into(),
        budget: TokenBudget::new(16_000)
            .with_safety_margin(512, 500)
            .with_page_token_limit(256),
        ..Default::default()
    };
    let mut kernel = SessionKernel::new(cfg).unwrap();
    let est = DefaultHeuristicEstimator;

    for idx in 0..6u64 {
        let txt = format!(
            "Turn {idx}: debugging checkpoint compaction and verifying WAL state for module alpha_{idx} across multiple subsystems. "
        )
        .repeat(8);
        kernel
            .step(
                KernelEvent::IngestTurn {
                    branch_id: BranchId::MAIN,
                    role: TurnRole::User,
                    authority: AuthorityTier::User,
                    sensitivity: SensitivityTier::Internal,
                    kind: BlobKind::TurnText,
                    bytes: txt.into_bytes(),
                    entities: SmallVec::new(),
                    timestamp_ns: (idx + 1) * 100,
                },
                &est,
            )
            .unwrap();
    }

    let prev_effective = kernel.config.budget.effective_limit(&kernel.calibrator);
    let out = kernel
        .step(
            KernelEvent::RecoverContextOverflow {
                branch_id: BranchId::MAIN,
                estimated_tokens: 1_000,
                reported_requested_tokens: Some(1_600),
                reported_limit_tokens: Some(1_500),
                reserve_output_tokens: 256,
            },
            &est,
        )
        .unwrap();

    assert_eq!(kernel.config.budget.max_tokens, 1_500 - 256);
    assert!(kernel.calibrator.multiplier_bps > 10_000);
    let new_effective = kernel.config.budget.effective_limit(&kernel.calibrator);
    assert!(new_effective < prev_effective);

    let recovered_ev = out.audit_events.iter().find_map(|ev| match ev {
        AuditEvent::ContextOverflowRecovered {
            previous_effective_limit,
            new_effective_limit,
            reported_limit_tokens,
            reported_requested_tokens,
            ..
        } => Some((
            *previous_effective_limit,
            *new_effective_limit,
            *reported_limit_tokens,
            *reported_requested_tokens,
        )),
        _ => None,
    });
    assert_eq!(
        recovered_ev,
        Some((prev_effective, new_effective, Some(1_500), Some(1_600)))
    );

    let assembled = kernel.assemble(BranchId::MAIN, &est).unwrap();
    assert!(assembled.total_calibrated_tokens <= new_effective);
}

#[test]
fn recover_context_overflow_without_reported_numbers_still_shrinks_effective_limit() {
    let mut cfg = SessionConfig {
        tenant: TenantKey::from_bytes([15u8; 32]),
        session_tag: "overflow-blind".into(),
        budget: TokenBudget::new(8_000)
            .with_safety_margin(256, 500)
            .with_page_token_limit(256),
        ..Default::default()
    };
    cfg.budget.max_tokens = 8_000;
    let mut kernel = SessionKernel::new(cfg).unwrap();
    kernel.calibrator.multiplier_bps = 40_000;
    kernel.calibrator.observations = 2;
    let est = DefaultHeuristicEstimator;

    let eff0 = kernel.config.budget.effective_limit(&kernel.calibrator);
    kernel
        .step(
            KernelEvent::RecoverContextOverflow {
                branch_id: BranchId::MAIN,
                estimated_tokens: 500,
                reported_requested_tokens: None,
                reported_limit_tokens: None,
                reserve_output_tokens: 256,
            },
            &est,
        )
        .unwrap();
    let eff1 = kernel.config.budget.effective_limit(&kernel.calibrator);
    assert!(eff1 < eff0, "expected {eff1} < {eff0}");

    kernel
        .step(
            KernelEvent::RecoverContextOverflow {
                branch_id: BranchId::MAIN,
                estimated_tokens: 500,
                reported_requested_tokens: None,
                reported_limit_tokens: None,
                reserve_output_tokens: 256,
            },
            &est,
        )
        .unwrap();
    let eff2 = kernel.config.budget.effective_limit(&kernel.calibrator);
    assert!(eff2 < eff1, "expected {eff2} < {eff1}");
}

fn ingest(
    kernel: &mut SessionKernel,
    sensitivity: SensitivityTier,
    authority: AuthorityTier,
    text: &str,
) {
    kernel
        .step(
            KernelEvent::IngestTurn {
                branch_id: BranchId::MAIN,
                role: TurnRole::Assistant,
                authority,
                sensitivity,
                kind: BlobKind::TurnText,
                bytes: text.as_bytes().to_vec(),
                entities: SmallVec::new(),
                timestamp_ns: 1,
            },
            &DefaultHeuristicEstimator,
        )
        .unwrap();
}

#[test]
fn config_validation_rejects_values_that_would_overflow_or_stall() {
    let ok = SessionConfig::default();
    assert!(ok.validate().is_ok());

    let mut c = ok.clone();
    c.budget.max_tokens = 0;
    assert!(SessionKernel::new(c).is_err());

    let mut c = ok.clone();
    c.budget.max_tokens = u64::MAX;
    assert!(SessionKernel::new(c).is_err());

    let mut c = ok.clone();
    c.l0_hard_cap_bps = 20_000;
    assert!(SessionKernel::new(c).is_err());

    let mut c = ok.clone();
    c.l0_soft_watermark_bps = 9_500;
    c.l0_hard_cap_bps = 9_000;
    assert!(SessionKernel::new(c).is_err());

    let mut c = ok;
    c.budget.page_token_limit = 0;
    assert!(SessionKernel::new(c).is_err());
}

#[test]
fn budget_math_does_not_overflow_at_the_largest_accepted_config() {
    let mut cfg = SessionConfig::default();
    cfg.budget.max_tokens = MAX_CONFIG_TOKENS;
    cfg.budget.safety_margin_tokens = 0;
    let mut kernel = SessionKernel::new(cfg).unwrap();
    ingest(
        &mut kernel,
        SensitivityTier::Internal,
        AuthorityTier::User,
        "hello",
    );
    assert_eq!(scale_bps(u64::MAX, 10_000), u64::MAX);
    assert_eq!(
        scale_bps(u64::MAX, 5_500),
        (u64::MAX as u128 * 5_500 / 10_000) as u64
    );
}

#[test]
fn restoring_a_snapshot_with_an_invalid_config_is_refused() {
    let kernel = SessionKernel::new(SessionConfig::default()).unwrap();
    let mut snap = kernel.to_snapshot(true);
    snap.config.budget.max_tokens = 0;
    assert!(SessionKernel::from_snapshot(snap).is_err());
}

#[test]
fn repeat_ingest_keeps_the_highest_sensitivity_and_lowest_authority() {
    let mut kernel = SessionKernel::new(SessionConfig::default()).unwrap();
    ingest(
        &mut kernel,
        SensitivityTier::Public,
        AuthorityTier::User,
        "the same bytes",
    );
    ingest(
        &mut kernel,
        SensitivityTier::Restricted,
        AuthorityTier::ToolOutput,
        "the same bytes",
    );
    ingest(
        &mut kernel,
        SensitivityTier::Internal,
        AuthorityTier::System,
        "the same bytes",
    );
    assert_eq!(kernel.blobs().len(), 1);
    let blob = kernel.blobs().values().next().unwrap();
    assert_eq!(blob.sensitivity, SensitivityTier::Restricted);
    assert_eq!(blob.authority, AuthorityTier::ToolOutput);
}

#[test]
fn repeat_ingest_of_an_evicted_blob_restores_its_payload_and_atoms() {
    let mut kernel = SessionKernel::new(SessionConfig::default()).unwrap();
    ingest(
        &mut kernel,
        SensitivityTier::Internal,
        AuthorityTier::User,
        "payload that will be evicted",
    );
    // Force eviction of the only blob, as the runtime does for cold blobs.
    for blob in kernel.blobs.values_mut() {
        blob.bytes.clear();
        blob.atoms.clear();
        blob.payload_evicted = true;
    }
    ingest(
        &mut kernel,
        SensitivityTier::Internal,
        AuthorityTier::User,
        "payload that will be evicted",
    );
    let blob = kernel.blobs().values().next().unwrap();
    assert!(!blob.payload_evicted);
    assert_eq!(blob.bytes, b"payload that will be evicted");
    assert!(!blob.atoms.is_empty());
}

#[test]
fn utf8_preview_takes_characters_without_decoding_the_whole_blob() {
    let big = "é".repeat(100_000);
    let p = utf8_preview(big.as_bytes(), 160);
    assert_eq!(p.chars().count(), 160);
    assert_eq!(utf8_preview(b"short", 160), "short");
}

#[test]
fn snapshot_plus_event_log_replay_rebuilds_the_same_state() {
    let cfg = SessionConfig {
        budget: TokenBudget::new(600)
            .with_safety_margin(30, 500)
            .with_page_token_limit(64),
        ..Default::default()
    };
    let est = DefaultHeuristicEstimator;
    let mut live = SessionKernel::new(cfg).unwrap();
    live.enable_event_log();

    let turn = |i: usize| KernelEvent::IngestTurn {
        branch_id: BranchId::MAIN,
        role: if i.is_multiple_of(2) {
            TurnRole::User
        } else {
            TurnRole::Assistant
        },
        authority: if i.is_multiple_of(2) {
            AuthorityTier::User
        } else {
            AuthorityTier::Assistant
        },
        sensitivity: SensitivityTier::Internal,
        kind: BlobKind::TurnText,
        bytes: format!(
            "turn {i}: Alice reviewed the budget for project Atlas and filed ticket {i}. {}",
            "detail ".repeat(i % 7 + 3)
        )
        .into_bytes(),
        entities: SmallVec::new(),
        timestamp_ns: i as u64 * 10,
    };
    for i in 0..6 {
        live.step(turn(i), &est).unwrap();
    }
    // Cut a snapshot mid-session, possibly with a compaction job in flight.
    let cut = live.to_snapshot(true);
    let _ = live.drain_event_log();
    let json = serde_json::to_vec(&cut).unwrap();

    for i in 6..40 {
        live.step(turn(i), &est).unwrap();
        if i == 20 {
            live.step(
                KernelEvent::ForkBranch {
                    source_branch: BranchId::MAIN,
                    new_branch_id: None,
                },
                &est,
            )
            .unwrap();
        }
        if i == 30 {
            live.step(
                KernelEvent::ObserveProviderUsage {
                    estimated_tokens: 100,
                    actual_tokens: 140,
                },
                &est,
            )
            .unwrap();
        }
    }
    let events = live.drain_event_log();
    assert!(events.len() >= 34);

    // Events survive a JSON round trip, as the runtime stores them.
    let events: Vec<KernelEvent> = events
        .iter()
        .map(|e| serde_json::from_slice(&serde_json::to_vec(e).unwrap()).unwrap())
        .collect();
    let restored_snap: KernelSnapshot = serde_json::from_slice(&json).unwrap();
    let mut rebuilt = SessionKernel::from_snapshot(restored_snap).unwrap();
    rebuilt.replay_events(events, &est).unwrap();

    assert_eq!(rebuilt.to_snapshot(false), live.to_snapshot(false));
}

#[test]
fn typed_methods_write_the_same_event_log_that_step_replays() {
    let est = DefaultHeuristicEstimator;
    let mut typed = SessionKernel::new(SessionConfig::default()).unwrap();
    typed.enable_event_log();

    for i in 0..4u64 {
        let turn = TurnInput::new(
            BranchId::MAIN,
            TurnRole::User,
            BlobKind::TurnText,
            format!("turn {i} about project Atlas").into_bytes(),
            i * 10,
        );
        typed.ingest_turn(turn, &est).unwrap();
    }
    typed
        .pin_constraint(
            ConstraintInput::new(BranchId::MAIN, AuthorityTier::System, "never delete", 99),
            &est,
        )
        .unwrap();
    typed
        .attach_ephemeral_tail(BranchId::MAIN, "note".into())
        .unwrap();
    let fork = typed.fork_branch(BranchId::MAIN, None).unwrap();
    assert_ne!(fork, BranchId::MAIN);
    assert!(typed.branch(fork).is_ok(), "fork returns the new id");
    typed.merge_branch(fork, BranchId::MAIN).unwrap();
    let page = typed
        .recall(BranchId::MAIN, None, Some("Atlas".into()), 1, &est)
        .unwrap();
    assert!(page.total_pages >= 1);
    assert!(
        typed
            .untrusted_constraint_attempt(
                BranchId::MAIN,
                AuthorityTier::ToolOutput,
                ConstraintId(0),
            )
            .is_err()
    );

    let mut replayed = SessionKernel::new(SessionConfig::default()).unwrap();
    replayed
        .replay_events(typed.drain_event_log(), &est)
        .unwrap();
    assert_eq!(
        typed.canonical_root_hash(BranchId::MAIN).unwrap(),
        replayed.canonical_root_hash(BranchId::MAIN).unwrap()
    );
    assert_eq!(typed.branches().len(), replayed.branches().len());
}
fn user_turn(branch: BranchId, text: &str, ts: u64) -> TurnInput {
    TurnInput::new(
        branch,
        TurnRole::User,
        BlobKind::TurnText,
        text.as_bytes().to_vec(),
        ts,
    )
}

#[test]
fn dropping_a_branch_replays_and_snapshots_without_it() {
    let est = DefaultHeuristicEstimator;
    let mut live = SessionKernel::new(SessionConfig::default()).unwrap();
    live.ingest_turn(
        user_turn(BranchId::MAIN, "shared opening about Atlas", 1),
        &est,
    )
    .unwrap();
    let base = live.to_snapshot(false);
    live.enable_event_log();

    let doomed = live.fork_branch(BranchId::MAIN, None).unwrap();
    let keeper = live.fork_branch(BranchId::MAIN, None).unwrap();
    live.ingest_turn(
        user_turn(doomed, "only the doomed branch saw this", 2),
        &est,
    )
    .unwrap();
    live.ingest_turn(user_turn(keeper, "the keeper's own turn", 3), &est)
        .unwrap();
    let shared_blob = live.branch(BranchId::MAIN).unwrap().ingested_order()[0];
    let doomed_blob = *live
        .branch(doomed)
        .unwrap()
        .ingested_order()
        .last()
        .unwrap();
    let keeper_blob = *live
        .branch(keeper)
        .unwrap()
        .ingested_order()
        .last()
        .unwrap();

    let dropped = live.drop_branch(doomed).unwrap();
    assert_eq!(dropped.branch_id, doomed);
    assert_eq!(dropped.released_blobs, vec![doomed_blob]);
    assert!(dropped.audit_events.iter().any(|e| matches!(
        e,
        AuditEvent::BranchDropped { branch_id, released_blobs: 1 } if *branch_id == doomed
    )));
    assert!(live.branch(doomed).is_err());
    assert!(
        live.blob(&doomed_blob).is_none(),
        "only-dropped blob is released"
    );
    assert!(live.blob(&shared_blob).is_some(), "shared blob stays");
    assert!(live.blob(&keeper_blob).is_some());
    assert!(
        live.assemble(keeper, &est).is_ok(),
        "a sibling fork stays valid"
    );
    assert!(live.drop_branch(doomed).is_err(), "already gone");

    // A snapshot after the drop lacks the branch and the blob, and a resume does not bring
    // either back.
    let snap = live.to_snapshot(false);
    assert!(snap.branches.iter().all(|b| b.id != doomed));
    assert!(snap.blobs.iter().all(|b| b.id != doomed_blob));
    let json = serde_json::to_vec(&snap).unwrap();
    let resumed = SessionKernel::from_snapshot(serde_json::from_slice(&json).unwrap()).unwrap();
    assert!(resumed.branch(doomed).is_err());
    assert!(resumed.blob(&doomed_blob).is_none());

    // Replaying the log (through JSON, as stored) onto the earlier snapshot reproduces it.
    let events: Vec<KernelEvent> = live
        .drain_event_log()
        .iter()
        .map(|e| serde_json::from_slice(&serde_json::to_vec(e).unwrap()).unwrap())
        .collect();
    assert!(events.contains(&KernelEvent::DropBranch { branch_id: doomed }));
    let mut rebuilt = SessionKernel::from_snapshot(base).unwrap();
    rebuilt.replay_events(events, &est).unwrap();
    assert_eq!(rebuilt.to_snapshot(false), live.to_snapshot(false));
    assert!(rebuilt.branch(doomed).is_err());
}

#[test]
fn a_fork_of_a_dropped_branch_keeps_everything_it_copied() {
    let est = DefaultHeuristicEstimator;
    let mut kernel = SessionKernel::new(SessionConfig::default()).unwrap();
    let parent = kernel.fork_branch(BranchId::MAIN, None).unwrap();
    kernel
        .ingest_turn(
            user_turn(parent, "parent turn that the child inherits", 1),
            &est,
        )
        .unwrap();
    let inherited = kernel.branch(parent).unwrap().ingested_order()[0];
    let child = kernel.fork_branch(parent, None).unwrap();

    let dropped = kernel.drop_branch(parent).unwrap();
    assert!(
        dropped.released_blobs.is_empty(),
        "the child still references the blob"
    );
    assert!(kernel.blob(&inherited).is_some());
    assert_eq!(
        kernel.reconstruct_raw(child).unwrap(),
        b"parent turn that the child inherits"
    );
    kernel
        .ingest_turn(user_turn(child, "and it keeps working", 2), &est)
        .unwrap();
    assert!(kernel.assemble(child, &est).is_ok());
}

#[test]
fn the_main_branch_and_a_branch_with_a_job_in_flight_cannot_be_dropped() {
    let est = DefaultHeuristicEstimator;
    let cfg = SessionConfig {
        budget: TokenBudget::new(500)
            .with_safety_margin(40, 500)
            .with_page_token_limit(120),
        l0_soft_watermark_bps: 4_000,
        l0_hard_cap_bps: 9_000,
        drain_fraction_bps: 8_000,
        ..Default::default()
    };
    let mut kernel = SessionKernel::new(cfg).unwrap();
    assert!(matches!(
        kernel.drop_branch(BranchId::MAIN),
        Err(KernelError::BranchNotDroppable(_))
    ));
    assert!(matches!(
        kernel.drop_branch(BranchId(77)),
        Err(KernelError::UnknownBranch(_))
    ));

    let fork = kernel.fork_branch(BranchId::MAIN, None).unwrap();
    for idx in 1..=30u64 {
        let text = format!("turn {idx} {}", "padding words for roll trigger ".repeat(6));
        kernel
            .ingest_turn(user_turn(fork, &text, idx), &est)
            .unwrap();
        if kernel
            .branch(fork)
            .unwrap()
            .in_flight_compaction()
            .is_some()
        {
            break;
        }
    }
    assert!(
        kernel
            .branch(fork)
            .unwrap()
            .in_flight_compaction()
            .is_some(),
        "the fork should have a compaction in flight"
    );
    assert!(matches!(
        kernel.drop_branch(fork),
        Err(KernelError::BranchNotDroppable(_))
    ));
    assert!(
        kernel.branch(fork).is_ok(),
        "a refused drop changes nothing"
    );
}
