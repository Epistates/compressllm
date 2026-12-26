use compressllm_core::*;

const MAIN: BranchId = BranchId::MAIN;
const EST: DefaultHeuristicEstimator = DefaultHeuristicEstimator;
const PLAN: &str =
    "  Δ launch. Default 2.5s.\r\n  Backup windows only. West uses 140ms. East uses 160ms.";
const UPDATE: &str = "For Δ keep the west backup rule.";
const CUE: &str = "WRONG value 999ms";

fn kernel() -> SessionKernel {
    SessionKernel::new(SessionConfig::new(TenantKey::from_bytes([47; 32]))).unwrap()
}

fn indexed() -> SessionKernel {
    let mut config = SessionConfig::new(TenantKey::from_bytes([47; 32]));
    config.index_history = true;
    SessionKernel::new(config).unwrap()
}

fn search(k: &SessionKernel, b: BranchId, query: &str, limit: u64) -> String {
    let view = k.search_history(b, query, limit, &EST).unwrap();
    assert_eq!(view.estimated_tokens, EST.estimate(&view.text).estimated);
    assert!(view.estimated_tokens <= limit);
    view.text
}

fn input(b: BranchId, role: TurnRole, text: &str) -> TurnInput {
    TurnInput::new(b, role, BlobKind::TurnText, text.as_bytes().to_vec(), 1)
}

fn set(key: &str, ids: &[u16], requires: &[&str]) -> NoteEdit {
    NoteEdit::Set {
        key: key.into(),
        passages: ids.into(),
        cue: CUE.into(),
        requires: requires.iter().map(|s| s.to_string()).collect(),
    }
}

fn edit(k: &mut SessionKernel, b: BranchId, edits: Vec<NoteEdit>) -> Result<(), KernelError> {
    let offer = k.note_offer(b)?;
    k.curate(
        b,
        NoteUpdate {
            source: offer.source,
            revision: offer.revision,
            edits,
        },
        &EST,
    )
}

fn regional() -> Vec<NoteEdit> {
    vec![
        set("plan/west", &[3, 4], &[]),
        set("plan/east", &[3, 5], &[]),
    ]
}

fn projected(k: &SessionKernel, b: BranchId, focus: Option<&str>, limit: u64) -> Vec<String> {
    let output = k
        .compile(
            b,
            &TokenBudget::new(limit).with_safety_margin(0, 0),
            &EST,
            ViewOptions {
                focus,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(output.total_guard_tokens <= limit && output.system_l_pin.is_empty());
    output
        .history_l1
        .into_iter()
        .filter(|block| block.source_handle.is_some())
        .map(|block| block.text)
        .collect()
}

#[test]
fn exact_ranges_survive_event_replay_and_snapshot_and_reject_forged_spans() {
    let mut k = kernel();
    k.enable_event_log();
    k.ingest_turn(input(MAIN, TurnRole::User, PLAN), &EST)
        .unwrap();
    let offer = k.note_offer(MAIN).unwrap();
    assert_eq!(offer.passages[&1], "Δ launch.");
    assert_eq!(offer.passages[&2], "Δ launch.\nDefault 2.5s.");
    let old = k.canonical_root_hash(MAIN).unwrap();
    edit(&mut k, MAIN, regional()).unwrap();
    let root = k.canonical_root_hash(MAIN).unwrap();
    assert_ne!(old, root);
    let n = k.note_index(MAIN).unwrap().pop().unwrap();
    assert_eq!(k.handle_text(MAIN, n.source).unwrap(), PLAN);
    assert_eq!(
        k.handle_text(MAIN, n.evidence).unwrap(),
        "Backup windows only.\nWest uses 140ms."
    );
    assert!(k.work_items(MAIN).unwrap().is_empty());
    let mut copy = kernel();
    let events = serde_json::to_vec(&k.drain_event_log()).unwrap();
    copy.replay_events(
        serde_json::from_slice::<Vec<KernelEvent>>(&events).unwrap(),
        &EST,
    )
    .unwrap();
    assert_eq!(k.to_snapshot(false), copy.to_snapshot(false));
    let mut snap = k.to_snapshot(true);
    let bytes = serde_json::to_vec(&snap).unwrap();
    let restored = SessionKernel::from_snapshot(serde_json::from_slice(&bytes).unwrap()).unwrap();
    assert_eq!(root, restored.canonical_root_hash(MAIN).unwrap());
    snap.branches[0]
        .handle_entries
        .iter_mut()
        .find(|e| e.handle == n.evidence)
        .unwrap()
        .sources[0]
        .byte_range
        .start += 1;
    assert!(SessionKernel::from_snapshot(snap).is_err());
}

#[test]
fn rejected_batches_never_consume_handles_mutate_work_or_log_a_write() {
    let mut k = kernel();
    k.ingest_turn(input(MAIN, TurnRole::User, PLAN), &EST)
        .unwrap();
    k.enable_event_log();
    let offer = k.note_offer(MAIN).unwrap();
    let before = k.to_snapshot(false);
    for bad in [
        set("x", &[0], &[]),
        set("x", &[129], &[]),
        set("x", &[2, 1], &[]),
        set("x", &[1, 1], &[]),
        set("x", &[], &[]),
        set("x", &[2], &["gone"]),
        set("y", &[1], &[]),
        set("bad key", &[3], &[]),
    ] {
        assert!(edit(&mut k, MAIN, vec![set("y", &[2], &[]), bad]).is_err());
        assert_eq!(before, k.to_snapshot(false));
    }
    assert!(k.drain_event_log().is_empty());
    edit(&mut k, MAIN, regional()).unwrap();
    let retry = NoteUpdate {
        source: offer.source,
        revision: offer.revision,
        edits: regional(),
    };
    assert!(k.curate(MAIN, retry, &EST).is_err());
    let fork = k.fork_branch(MAIN, None).unwrap();
    assert!(k.note_offer(fork).is_err());
    let new_offer = k.note_offer(MAIN).unwrap();
    k.ingest_turn(input(MAIN, TurnRole::Assistant, "Use 999ms."), &EST)
        .unwrap();
    assert!(
        k.curate(
            MAIN,
            NoteUpdate {
                source: new_offer.source,
                revision: new_offer.revision,
                edits: regional()
            },
            &EST
        )
        .is_err()
    );
    assert!(edit(&mut k, MAIN, vec![set("plan/west", &[1], &[])]).is_err());
    assert!(
        edit(
            &mut k,
            MAIN,
            vec![NoteEdit::Retire {
                key: "plan/east".into()
            }]
        )
        .is_err()
    );
    assert_eq!(k.note_index(MAIN).unwrap().len(), 2);
    assert!(
        serde_json::from_str::<NoteEdit>(r#"{"op":"set","key":"x","passages":[2],"passed":true}"#)
            .is_err()
    );
}

#[test]
fn supersession_is_branch_local_and_dependencies_pin_exact_versions() {
    let mut k = kernel();
    for (name, text, deps) in [
        ("condition", "Only after approval.", vec![]),
        ("rule", "Use 38ms.", vec!["condition"]),
        ("west", "West limit applies.", vec!["rule"]),
    ] {
        k.ingest_turn(input(MAIN, TurnRole::User, text), &EST)
            .unwrap();
        edit(&mut k, MAIN, vec![set(name, &[1], &deps)]).unwrap();
    }
    let old = k.note_index(MAIN).unwrap()[0].evidence;
    let fork = k.fork_branch(MAIN, None).unwrap();
    let group = projected(&k, fork, Some("west"), 512).join(" ");
    assert!(
        group.contains("Only after approval.")
            && group.contains("Use 38ms.")
            && !group.contains(CUE),
        "{group}"
    );
    k.ingest_turn(
        input(MAIN, TurnRole::User, "Only after a new review."),
        &EST,
    )
    .unwrap();
    edit(&mut k, MAIN, vec![set("condition", &[1], &[])]).unwrap();
    assert!(k.note_index(MAIN).unwrap()[2].stale);
    assert!(!k.note_index(fork).unwrap()[2].stale);
    assert!(
        projected(&k, MAIN, Some("west"), 512)
            .join(" ")
            .contains("recheck")
    );
    assert_eq!(k.handle_text(MAIN, old).unwrap(), "Only after approval.");
    k.merge_branch(fork, MAIN).unwrap();
    assert!(k.note_index(MAIN).unwrap()[2].stale);
    let id = k.branch(MAIN).unwrap().handles().get(&old).unwrap().sources[0].blob_id;
    k.redact_blob(id, RedactionReason::Compliance).unwrap();
    assert!(k.note_index(fork).unwrap().iter().all(|n| n.stale));
    assert_eq!(k.handle_text(fork, old).unwrap(), "[REDACTED]");
    SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
}

#[test]
fn unresolved_ties_retain_handles_and_never_split_a_rule_for_a_short_view() {
    let mut k = kernel();
    k.ingest_turn(input(MAIN, TurnRole::User, PLAN), &EST)
        .unwrap();
    edit(&mut k, MAIN, regional()).unwrap();
    k.ingest_turn(input(MAIN, TurnRole::User, "Keep backup."), &EST)
        .unwrap();
    let ambiguous = projected(&k, MAIN, None, 512).join(" ");
    assert!(
        ambiguous.contains("recheck") && !ambiguous.contains("140ms"),
        "{ambiguous}"
    );
    for limit in 30..220 {
        let text = projected(&k, MAIN, Some("plan/east"), limit).join(" ");
        assert_eq!(
            text.contains("Backup windows only."),
            text.contains("160ms"),
            "{text}"
        );
        assert!(!text.contains("140ms") && !text.contains(CUE));
    }
}

fn roll(sensitivity: SensitivityTier, auto: bool) -> (SessionKernel, CompactionJob) {
    let mut config = SessionConfig::new(TenantKey::from_bytes([34; 32]));
    config.index_history = auto;
    config.budget = TokenBudget::new(512)
        .with_safety_margin(0, 0)
        .with_page_token_limit(256);
    config.defer_first_roll = false;
    config.l0_soft_watermark_bps = 2000;
    config.l0_hard_cap_bps = 10000;
    config.drain_fraction_bps = 10000;
    config.max_l1_blocks = 2;
    config.circuit_breaker_threshold = 50;
    let mut k = SessionKernel::new(config).unwrap();
    k.ingest_turn(
        input(MAIN, TurnRole::User, PLAN).with_entities(smallvec::SmallVec::from([
            EntityId::Resource("plan".into()),
        ])),
        &EST,
    )
    .unwrap();
    if !auto {
        edit(&mut k, MAIN, regional()).unwrap();
    }
    for i in 0..9 {
        let turn = if i == 8 {
            input(MAIN, TurnRole::User, UPDATE)
        } else {
            input(
                MAIN,
                TurnRole::Tool,
                &format!("Trace {i}\n{}", "unchanged logs\n".repeat(16)),
            )
        };
        let out = k
            .ingest_turn(turn.with_sensitivity(sensitivity), &EST)
            .unwrap();
        for e in out.effects {
            if let Effect::RunCompactionJob(j) = e {
                k.complete_compaction(j.job_id, Err(CompactionFailure::Timeout), &EST)
                    .unwrap();
            }
        }
    }
    assert!(!k.branch(MAIN).unwrap().l2().is_empty());
    let freed = k.evict_cold_blob_payloads();
    assert!(auto || freed > 0);
    let out = k
        .ingest_turn(
            input(MAIN, TurnRole::Tool, &"unrelated".repeat(30)).with_sensitivity(sensitivity),
            &EST,
        )
        .unwrap();
    let job = out
        .effects
        .into_iter()
        .find_map(|e| {
            if let Effect::RunCompactionJob(j) = e {
                Some(*j)
            } else {
                None
            }
        })
        .unwrap();
    (k, job)
}

fn rolling(sensitivity: SensitivityTier) -> (SessionKernel, CompactionJob) {
    roll(sensitivity, false)
}

#[test]
fn a_later_compaction_reopens_the_exact_condition_and_speaker_outside_the_citation_set() {
    let (k, j) = rolling(SensitivityTier::Internal);
    assert_eq!(j.prior.len(), 1);
    let p = &j.prior[0];
    assert_eq!(
        p.text.as_deref(),
        Some("Backup windows only.\nWest uses 140ms.")
    );
    assert_eq!(p.authority, AuthorityTier::User);
    assert!(
        j.tagged_atoms
            .iter()
            .all(|a| !a.atom.text.contains("140ms"))
    );
    let restored = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    assert!(restored.prior_is_current(&j, &EST));
    assert_eq!(
        restored.handle_text(MAIN, p.handle).unwrap(),
        p.text.as_deref().unwrap()
    );
    let view = projected(&restored, MAIN, None, 512).join(" ");
    assert!(
        view.contains("140ms") && !view.contains("160ms") && !view.contains(CUE),
        "{view}"
    );
    let (_, public) = rolling(SensitivityTier::Public);
    assert!(public.prior.is_empty());
}

#[test]
fn changes_during_lookup_force_local_fallback_without_tripping_the_breaker() {
    for revoke in [false, true] {
        let (mut k, j) = rolling(SensitivityTier::Internal);
        assert!(!j.prior.is_empty());
        let before = k.consecutive_ml_failures();
        if revoke {
            let id = k
                .branch(MAIN)
                .unwrap()
                .handles()
                .get(&j.prior[0].handle)
                .unwrap()
                .sources[0]
                .blob_id;
            k.redact_blob(id, RedactionReason::Compliance).unwrap();
            assert!(k.in_flight_jobs()[0].prior.iter().all(|r| r.text.is_none()));
            assert!(k.note_index(MAIN).unwrap().is_empty());
        } else {
            k.observe_entity(MAIN, EntityId::Resource("plan".into()))
                .unwrap();
            assert!(k.note_index(MAIN).unwrap().iter().all(|r| r.stale));
        }
        assert!(!k.prior_is_current(&j, &EST));
        let report = k
            .complete_compaction(
                j.job_id,
                Ok(CompactionDraft {
                    text: "BAD [1]".into(),
                    fact_slot_updates: vec![],
                }),
                &EST,
            )
            .unwrap();
        assert!(
            report
                .audit_events
                .iter()
                .any(|e| matches!(e, AuditEvent::StaleCompactionDiscarded { .. }))
        );
        assert!(
            report
                .audit_events
                .iter()
                .any(|e| matches!(e, AuditEvent::Tier0FallbackCompaction { .. }))
        );
        assert_eq!(k.consecutive_ml_failures(), before);
        assert!(
            k.branch(MAIN)
                .unwrap()
                .l1()
                .iter()
                .all(|p| !p.render_text().contains("BAD"))
        );
    }
}

#[test]
fn menus_respect_source_and_clearance_bounds_and_repeat_ingests_raise_clearance() {
    let mut k = kernel();
    k.ingest_turn(input(MAIN, TurnRole::User, PLAN), &EST)
        .unwrap();
    edit(&mut k, MAIN, regional()).unwrap();
    k.ingest_turn(
        input(MAIN, TurnRole::User, PLAN).with_sensitivity(SensitivityTier::Restricted),
        &EST,
    )
    .unwrap();
    assert!(k.note_offer(MAIN).is_err());
    assert!(k.note_index(MAIN).unwrap().is_empty());
    k.ingest_turn(input(MAIN, TurnRole::User, &"a".repeat(16385)), &EST)
        .unwrap();
    assert!(k.note_offer(MAIN).is_err());
    k.ingest_turn(input(MAIN, TurnRole::User, &"ok. ".repeat(200)), &EST)
        .unwrap();
    assert_eq!(k.note_offer(MAIN).unwrap().passages.len(), 128);
}

#[test]
fn a_note_cannot_revive_a_superseded_host_decision_and_retirement_preserves_recall() {
    let mut k = kernel();
    k.ingest_turn(input(MAIN, TurnRole::User, "Select red."), &EST)
        .unwrap();
    let turn = k.note_offer(MAIN).unwrap().source;
    let decision = |source| WorkUpdate {
        source,
        key: "color".into(),
        kind: WorkKind::Decision,
        depends_on: vec![],
    };
    k.record_work(MAIN, decision(turn)).unwrap();
    edit(&mut k, MAIN, vec![set("color", &[1], &[])]).unwrap();
    let quote = k.note_index(MAIN).unwrap()[0].evidence;
    k.ingest_turn(input(MAIN, TurnRole::User, "Select blue."), &EST)
        .unwrap();
    let replacement = k.note_offer(MAIN).unwrap().source;
    k.record_work(MAIN, decision(replacement)).unwrap();
    assert!(k.note_index(MAIN).unwrap()[0].stale);
    let text = projected(&k, MAIN, Some("color"), 512).join(" ");
    assert!(text.contains("recheck") && !text.contains("Select red."));
    edit(
        &mut k,
        MAIN,
        vec![NoteEdit::Retire {
            key: "color".into(),
        }],
    )
    .unwrap();
    assert!(k.note_index(MAIN).unwrap().is_empty());
    assert_eq!(k.handle_text(MAIN, quote).unwrap(), "Select red.");
    assert_eq!(k.work_items(MAIN).unwrap()[0].source, replacement);
}

#[test]
fn explicit_pairs_do_not_cross_scopes_and_reopen_shared_prerequisites_once() {
    let mut k = indexed();
    for (key, text, deps) in [
        ("approval", "Only on Friday.", vec![]),
        ("orion/west", "Use 140ms.", vec!["approval"]),
        ("orion/east", "Use 150ms.", vec!["approval"]),
        ("vega/west", "Use 160ms.", vec![]),
        ("vega/east", "Use 170ms.", vec![]),
    ] {
        k.ingest_turn(input(MAIN, TurnRole::User, text), &EST)
            .unwrap();
        edit(&mut k, MAIN, vec![set(key, &[1], &deps)]).unwrap();
    }
    let query = "Compare Orion west with Vega east.";
    let selected = search(&k, MAIN, query, 512);
    assert!(
        selected.contains("140ms") && selected.contains("170ms") && selected.contains("Friday")
    );
    assert!(!selected.contains("150ms") && !selected.contains("160ms"));
    let shared = search(&k, MAIN, "For Orion, west and east.", 512);
    assert_eq!(shared.matches("Friday").count(), 1);
    assert!(shared.contains("140ms") && shared.contains("150ms"));
    let either = search(&k, MAIN, "Orion west or east?", 512);
    assert!(either.contains("recheck") && !either.contains("ms."));
    for limit in 1..100 {
        let text = search(&k, MAIN, query, limit);
        assert_eq!(text.contains("140ms"), text.contains("170ms"));
        assert_eq!(text.contains("170ms"), text.contains("Friday"));
    }
    k.ingest_turn(input(MAIN, TurnRole::User, "Only on Sunday."), &EST)
        .unwrap();
    edit(&mut k, MAIN, vec![set("approval", &[1], &[])]).unwrap();
    let stale = search(&k, MAIN, query, 512);
    assert_eq!(stale.matches("recheck").count(), 2);
    assert!(!stale.contains("ms.") && !stale.contains("Friday"));
}

#[test]
fn curated_sources_leave_automatic_search_but_keep_exact_recall_after_retirement() {
    let mut k = indexed();
    k.ingest_turn(input(MAIN, TurnRole::User, PLAN), &EST)
        .unwrap();
    let source = k.note_offer(MAIN).unwrap().source;
    assert!(search(&k, MAIN, "140ms", 512).contains("160ms"));
    edit(&mut k, MAIN, vec![set("plan/west", &[4], &[])]).unwrap();
    assert_eq!(k.branch(MAIN).unwrap().indexed_history(), (0, 0));
    assert!(!search(&k, MAIN, "140ms", 512).contains("160ms"));
    edit(
        &mut k,
        MAIN,
        vec![NoteEdit::Retire {
            key: "plan/west".into(),
        }],
    )
    .unwrap();
    assert!(search(&k, MAIN, "140ms", 512).is_empty());
    assert_eq!(k.handle_text(MAIN, source).unwrap(), PLAN);
}

#[test]
fn curated_capacity_counts_distinct_source_bytes_after_the_entire_batch() {
    let mut k = kernel();
    for i in 0..65 {
        let mut text = format!("Route {i}.\n");
        text.push_str(&"x".repeat(16384 - text.len()));
        k.ingest_turn(input(MAIN, TurnRole::User, &text), &EST)
            .unwrap();
        if i == 64 {
            break;
        }
        edit(
            &mut k,
            MAIN,
            vec![
                set(&format!("route/{i}"), &[1], &[]),
                set(&format!("alias/{i}"), &[1], &[]),
            ],
        )
        .unwrap();
    }
    assert_eq!(k.note_index(MAIN).unwrap().len(), 128);
    let before = k.canonical_root_hash(MAIN).unwrap();
    let mut edits = vec![
        set("extra", &[1], &[]),
        NoteEdit::Retire {
            key: "route/0".into(),
        },
    ];
    assert!(edit(&mut k, MAIN, edits.clone()).is_err());
    assert_eq!(k.canonical_root_hash(MAIN).unwrap(), before);
    edits.push(NoteEdit::Retire {
        key: "alias/0".into(),
    });
    edit(&mut k, MAIN, edits).unwrap();
    SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
}

#[test]
fn history_is_opt_in_bounded_by_both_turns_and_bytes() {
    let mut plain = kernel();
    plain
        .ingest_turn(input(MAIN, TurnRole::User, PLAN), &EST)
        .unwrap();
    assert!(search(&plain, MAIN, "launch", 512).is_empty());
    let mut k = indexed();
    for i in 0..1025 {
        k.ingest_turn(input(MAIN, TurnRole::Tool, &format!("line{i}")), &EST)
            .unwrap();
    }
    assert_eq!(k.branch(MAIN).unwrap().indexed_history().0, 1024);
    assert!(search(&k, MAIN, "line0", 512).is_empty());
    assert!(search(&k, MAIN, "line1", 512).contains("line1"));
    let large = "token x\n".repeat(2048);
    for _ in 0..64 {
        k.ingest_turn(input(MAIN, TurnRole::Tool, &large), &EST)
            .unwrap();
    }
    assert_eq!(k.branch(MAIN).unwrap().indexed_history(), (64, 1 << 20));
    k.ingest_turn(input(MAIN, TurnRole::User, &(large + "!")), &EST)
        .unwrap();
    assert_eq!(k.branch(MAIN).unwrap().indexed_history(), (64, 1 << 20));
    assert!(k.search_history(MAIN, "token", 0, &EST).is_err());
    assert!(k.search_history(MAIN, "token", u64::MAX, &EST).is_err());
    assert!(
        k.search_history(MAIN, &"x".repeat(16385), 32, &EST)
            .is_err()
    );
}

#[test]
fn search_reads_a_buried_line_and_rebuilds_the_index_on_replay_and_restore() {
    let mut k = indexed();
    k.enable_event_log();
    let text = format!(
        "{}HEADER\ncafé latency 42ms\nfooter\n{}",
        "no result\n".repeat(70),
        "noise\n".repeat(120)
    );
    k.ingest_turn(input(MAIN, TurnRole::Tool, &text), &EST)
        .unwrap();
    let source = k.note_offer(MAIN).unwrap().source;
    let root = k.canonical_root_hash(MAIN).unwrap();
    let hit = search(&k, MAIN, "Café latency", 128);
    assert!(
        hit.contains("HEADER\ncafé latency 42ms\nfooter") && hit.contains("ToolOutput"),
        "{hit}"
    );
    assert!(hit.contains(&source.to_string()) && !hit.contains("no result"));
    assert_eq!(k.handle_text(MAIN, source).unwrap(), text);
    assert_eq!(root, k.canonical_root_hash(MAIN).unwrap());
    let mut replayed = indexed();
    replayed.replay_events(k.drain_event_log(), &EST).unwrap();
    assert_eq!(hit, search(&replayed, MAIN, "Café latency", 128));
    let mut snap = k.to_snapshot(true);
    let restored = SessionKernel::from_snapshot(snap.clone()).unwrap();
    assert_eq!(hit, search(&restored, MAIN, "Café latency", 128));
    assert_eq!(root, restored.canonical_root_hash(MAIN).unwrap());
    let duplicate = snap.branches[0].history[0].clone();
    snap.branches[0].history.push(duplicate);
    assert!(SessionKernel::from_snapshot(snap).is_err());
}

#[test]
fn ordered_phrases_focus_only_explicit_single_question_assistant_searches() {
    let body = format!(
        "Orion reports a slow release during the public preview.\n{}Public release postponed.\nWait for review.",
        "unrelated notes\n".repeat(60)
    );
    for role in [TurnRole::Assistant, TurnRole::User] {
        let mut k = indexed();
        k.ingest_turn(input(MAIN, role, &body), &EST).unwrap();
        let hit = search(&k, MAIN, "Orion public release?", 128);
        assert_eq!(
            hit.contains("postponed.\nWait for review."),
            role == TurnRole::Assistant,
            "{hit}"
        );
        let broad = search(&k, MAIN, "Orion public release? Check logs.", 128);
        assert!(broad.contains("slow release"), "{broad}");
    }
}

#[test]
fn near_duplicate_drafts_keep_a_separated_reversal_and_the_earlier_handle() {
    let mut k = indexed();
    let shared = "Tracking open items for Friday.\r\n".repeat(20);
    let old = format!(
        "{shared}{}{shared}",
        "Public release approved.\r\n".repeat(4)
    );
    let change =
        "Public release on Friday.\r\nOwner confirmed.\r\nContact Δ.\r\nCancelled by the owner.";
    let new = format!("{shared}{change}\r\n{shared}");
    for draft in [&old, &new] {
        k.ingest_turn(input(MAIN, TurnRole::Assistant, draft), &EST)
            .unwrap();
    }
    let query = "public release";
    let root = k.canonical_root_hash(MAIN).unwrap();
    let both = search(&k, MAIN, query, 512);
    assert!(both.contains(change) && both.contains("approved"), "{both}");
    let latest = &both[both.rfind("[#").unwrap()..];
    assert!(latest.contains(change));
    assert_eq!(
        search(&k, MAIN, query, EST.estimate(latest).estimated),
        latest
    );
    assert_eq!(root, k.canonical_root_hash(MAIN).unwrap());
}

fn rolled_drafts(old: &str, current: &str) -> (SessionKernel, DraftLink) {
    let mut config = SessionConfig::new(TenantKey::from_bytes([31; 32]));
    config.index_history = true;
    config.defer_first_roll = false;
    config.budget = TokenBudget::new(8192).with_safety_margin(0, 0);
    config.l0_soft_watermark_bps = 100;
    config.l0_hard_cap_bps = 100;
    let mut k = SessionKernel::new(config).unwrap();
    let mut handles = Vec::new();
    for draft in [old, current] {
        let report = k
            .ingest_turn(input(MAIN, TurnRole::Assistant, draft), &EST)
            .unwrap();
        handles.push(k.branch(MAIN).unwrap().latest_handle().unwrap());
        for effect in report.effects {
            if let Effect::RunCompactionJob(job) = effect {
                k.complete_compaction(job.job_id, Err(CompactionFailure::Timeout), &EST)
                    .unwrap();
            }
        }
    }
    assert!(k.branch(MAIN).unwrap().l0().is_empty());
    k.ingest_turn(input(MAIN, TurnRole::User, "Continue."), &EST)
        .unwrap();
    (
        k,
        DraftLink {
            earlier: handles[0],
            later: handles[1],
        },
    )
}

fn compare_drafts(
    k: &SessionKernel,
    branch: BranchId,
    link: Option<DraftLink>,
    limit: u64,
) -> Result<AssembledPrompt, KernelError> {
    let view = k.compile(
        branch,
        &TokenBudget::new(limit).with_safety_margin(0, 0),
        &EST,
        ViewOptions {
            ranking: Some((
                "Orion public release?",
                &ranking::EvidenceRanker::LONGMEMEVAL,
            )),
            draft_link: link,
            ..Default::default()
        },
    )?;
    assert!(view.total_guard_tokens <= limit);
    Ok(view)
}

#[test]
fn linked_edits_are_verbatim_optional_and_never_replace_the_original_hit() {
    let shared = "Regional staff meeting notes.\n".repeat(24);
    let original = "Orion public release approved Friday.";
    let change = "  Permission to ship withdrawn.\r\nWait for Δ.\r\n";
    let old = format!("{shared}{original}\n{shared}");
    let new = format!("{shared}{change}{shared}");
    let (mut k, link) = rolled_drafts(&old, &new);
    let root = k.canonical_root_hash(MAIN).unwrap();
    let plain = compare_drafts(&k, MAIN, None, 256).unwrap();
    let view = compare_drafts(&k, MAIN, Some(link), 256).unwrap();
    let label = format!("[later draft {} after {}] ", link.later, link.earlier);
    let block = view
        .history_l1
        .iter()
        .find(|b| b.text.starts_with(&label))
        .unwrap();
    assert_eq!(block.text, format!("{label}{change}"));
    assert_eq!(block.source_handle, Some(link.later));
    assert_eq!(block.role, TurnRole::Assistant);
    assert_eq!(block.source_turn, None);
    assert!(
        view.history_l1
            .iter()
            .any(|b| b.source_handle == Some(link.earlier)
                && b.text.contains(original)
                && b.trust_mask == block.trust_mask)
    );
    assert!(!plain.history_l1.iter().any(|b| b.text.starts_with(&label)));
    assert_eq!(
        plain.prefix_hash,
        compare_drafts(&k, MAIN, None, 256).unwrap().prefix_hash
    );
    assert_eq!(root, k.canonical_root_hash(MAIN).unwrap());
    assert_eq!(k.handle_text(MAIN, link.earlier).unwrap(), old);
    assert_eq!(k.handle_text(MAIN, link.later).unwrap(), new);
    for limit in [20, 40, 64, 80, 96, 128, 160, 256] {
        let linked = compare_drafts(&k, MAIN, Some(link), limit).unwrap();
        let ordinary = compare_drafts(&k, MAIN, None, limit).unwrap();
        assert_eq!(linked.history_l0, ordinary.history_l0);
        let shown = |v: &AssembledPrompt| {
            v.history_l1
                .iter()
                .any(|b| b.source_handle == Some(link.earlier) && b.text.contains(original))
        };
        assert_eq!(shown(&linked), shown(&ordinary));
        if !shown(&linked) {
            assert!(
                !linked
                    .history_l1
                    .iter()
                    .any(|b| b.source_handle == Some(link.later))
            );
        }
    }
    let fork = k.fork_branch(MAIN, None).unwrap();
    let k = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    assert_eq!(
        view.history_l1,
        compare_drafts(&k, fork, Some(link), 256)
            .unwrap()
            .history_l1
    );
}

#[test]
fn deleted_or_oversized_changes_only_offer_a_reference() {
    let shared = "Regional staff meeting notes.\n".repeat(24);
    let old = format!("{shared}Orion public release approved Friday.\n{shared}");
    for edit in [String::new(), "Withdrawn. ".repeat(60)] {
        let new = format!("{shared}{edit}{shared}");
        let (k, link) = rolled_drafts(&old, &new);
        let view = compare_drafts(&k, MAIN, Some(link), 512).unwrap();
        let later = view
            .history_l1
            .iter()
            .find(|b| b.source_handle == Some(link.later))
            .unwrap();
        assert_eq!(later.text, format!("[recheck linked {}]", link.later));
        assert_eq!(k.handle_text(MAIN, link.later).unwrap(), new);
    }
}

#[test]
fn draft_links_require_current_ordered_assistant_sources_on_this_branch() {
    let old = "Orion public release approved Friday.\n".repeat(24);
    let new = "Permission withdrawn.\n".repeat(24);
    let (mut k, link) = rolled_drafts(&old, &new);
    let invalid = |k: &SessionKernel, link| {
        assert!(matches!(
            compare_drafts(k, MAIN, Some(link), 256),
            Err(KernelError::InvalidConfig(_))
        ))
    };
    invalid(
        &k,
        DraftLink {
            earlier: link.later,
            later: link.earlier,
        },
    );
    invalid(
        &k,
        DraftLink {
            later: link.earlier,
            ..link
        },
    );
    invalid(
        &k,
        DraftLink {
            later: k.branch(MAIN).unwrap().latest_handle().unwrap(),
            ..link
        },
    );
    let fork = k.fork_branch(MAIN, None).unwrap();
    k.ingest_turn(input(fork, TurnRole::Assistant, "A separate edit."), &EST)
        .unwrap();
    invalid(
        &k,
        DraftLink {
            later: k.branch(fork).unwrap().latest_handle().unwrap(),
            ..link
        },
    );
    let blob = k.branch(MAIN).unwrap().ingested_order()[1];
    k.redact_blob(blob, RedactionReason::Compliance).unwrap();
    invalid(&k, link);
}

#[test]
fn links_recheck_dependencies_and_clearance_even_when_no_quote_would_be_added() {
    let mut k = indexed();
    let entity = EntityId::Resource("calendar".into());
    let earlier = input(MAIN, TurnRole::Assistant, "Orion public release approved.")
        .with_entities(smallvec::SmallVec::from([entity.clone()]));
    k.ingest_turn(earlier, &EST).unwrap();
    let earlier = k.branch(MAIN).unwrap().latest_handle().unwrap();
    let later = input(MAIN, TurnRole::Assistant, "Orion public release cancelled.");
    k.ingest_turn(later.clone(), &EST).unwrap();
    let link = Some(DraftLink {
        earlier,
        later: k.branch(MAIN).unwrap().latest_handle().unwrap(),
    });
    let plain = compare_drafts(&k, MAIN, None, 256).unwrap();
    assert_eq!(
        plain.prefix_hash,
        compare_drafts(&k, MAIN, link, 256).unwrap().prefix_hash
    );
    let fork = k.fork_branch(MAIN, None).unwrap();
    k.observe_entity(MAIN, entity).unwrap();
    assert!(compare_drafts(&k, MAIN, link, 256).is_err());
    assert!(compare_drafts(&k, fork, link, 256).is_ok());
    k.ingest_turn(later.with_sensitivity(SensitivityTier::Restricted), &EST)
        .unwrap();
    assert!(compare_drafts(&k, fork, link, 256).is_err());
}

#[test]
fn an_oversized_newer_answer_keeps_a_recallable_reference_under_pressure() {
    let shared = "Report prepared for the working group.\n".repeat(24);
    let old = format!("{shared}Public release approved.\n{shared}");
    let detail = "The quality team will review this at the next meeting after the owners have submitted their comments.";
    let current =
        format!("{shared}{detail}\nPublic release postponed.\n{detail}\n{detail}\n{shared}");
    let (k, link) = rolled_drafts(&old, &current);
    let newer = link.later;
    let blob = k.branch(MAIN).unwrap().ingested_order()[1];
    let query = "public release";
    let label = format!("[newer match omitted, recheck {newer}]");
    let cost = EST.estimate(&label).estimated;
    assert_eq!(search(&k, MAIN, query, cost), label);
    assert!(search(&k, MAIN, query, cost - 1).is_empty());
    let view = |k: &SessionKernel, limit| {
        let options = ViewOptions {
            ranking: Some((query, &ranking::EvidenceRanker::LONGMEMEVAL)),
            ..Default::default()
        };
        let p = k
            .compile(
                MAIN,
                &TokenBudget::new(limit).with_safety_margin(0, 0),
                &EST,
                options,
            )
            .unwrap();
        assert!(p.total_guard_tokens <= limit);
        assert_eq!(p.history_l0.last().unwrap().text, "Continue.");
        p.history_l1
    };
    let blocks = view(&k, 128);
    assert!(
        blocks
            .iter()
            .any(|b| b.source_handle == Some(newer) && b.text == label)
    );
    assert_eq!(k.handle_text(MAIN, newer).unwrap(), current);
    let wide = view(&k, 512);
    assert!(
        wide.iter()
            .any(|b| b.source_handle == Some(newer) && b.text.contains("postponed"))
    );
    assert!(!wide.iter().any(|b| b.text == label));
    let mut restored = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    assert_eq!(blocks, view(&restored, 128));
    restored
        .redact_blob(blob, RedactionReason::Compliance)
        .unwrap();
    assert!(
        !view(&restored, 128)
            .iter()
            .any(|b| b.source_handle == Some(newer) || b.text == label)
    );
    assert!(!search(&restored, MAIN, query, 128).contains(&label));
}

#[test]
fn history_filters_configuration_clearance_and_obsolete_entities_before_retrieval() {
    let mut k = indexed();
    let entity = EntityId::Resource("profile".into());
    k.ingest_turn(
        input(MAIN, TurnRole::User, PLAN).with_entities(smallvec::SmallVec::from([entity.clone()])),
        &EST,
    )
    .unwrap();
    let source = k.note_offer(MAIN).unwrap().source;
    let fork = k.fork_branch(MAIN, None).unwrap();
    k.observe_entity(MAIN, entity).unwrap();
    assert!(search(&k, MAIN, "backup", 256).is_empty());
    assert!(search(&k, fork, "backup", 256).contains("140ms"));
    k.ingest_turn(
        input(MAIN, TurnRole::User, PLAN).with_sensitivity(SensitivityTier::Restricted),
        &EST,
    )
    .unwrap();
    assert!(search(&k, fork, "backup", 256).is_empty());
    let id = k
        .branch(MAIN)
        .unwrap()
        .handles()
        .get(&source)
        .unwrap()
        .sources[0]
        .blob_id;
    k.redact_blob(id, RedactionReason::Compliance).unwrap();
    for b in [MAIN, fork] {
        assert_eq!(k.branch(b).unwrap().indexed_history(), (0, 0));
    }
    SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
}

#[test]
fn file_questions_recover_repeated_locations_with_their_latest_handle() {
    let mut k = indexed();
    for (role, text) in [
        (TurnRole::Assistant, "open src/cache.rs:42"),
        (TurnRole::Assistant, "read tests/cache.rs"),
        (TurnRole::Assistant, "change src/cache.rs:88"),
        (
            TurnRole::Assistant,
            "build out/tmp.log out/tmp.log out/tmp.log",
        ),
        (TurnRole::Tool, "log vendor/other.rs vendor/extra.rs"),
    ] {
        k.ingest_turn(input(MAIN, role, text), &EST).unwrap();
    }
    let query = "Which files?";
    let view = search(&k, MAIN, query, 256);
    assert_eq!(view.matches("src/cache.rs").count(), 1);
    assert!(view.contains("tests/cache.rs") && !view.contains("vendor/"));
    let hint = view
        .lines()
        .find(|line| line.ends_with("src/cache.rs"))
        .unwrap();
    let handle = k
        .branch(MAIN)
        .unwrap()
        .handles()
        .iter()
        .find(|(_, h)| h.created_turn == 3)
        .unwrap()
        .0;
    assert_eq!(hint, format!("[{handle} Assistant] src/cache.rs"));
    assert_eq!(search(&k, MAIN, query, EST.estimate(hint).estimated), hint);
    assert!(!search(&k, MAIN, "Which file is src/cache.rs?", 256).contains("out/tmp.log"));
    assert!(search(&k, MAIN, "unrelated", 256).is_empty());
    let restored = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    assert_eq!(search(&restored, MAIN, query, 256), view);
}

#[test]
fn file_hints_respect_visibility_and_preserve_the_best_literal_hit() {
    let mut k = indexed();
    let entity = EntityId::Resource("checkout".into());
    k.ingest_turn(
        input(MAIN, TurnRole::Assistant, "open src/obsolete.go")
            .with_entities(smallvec::SmallVec::from([entity.clone()])),
        &EST,
    )
    .unwrap();
    k.observe_entity(MAIN, entity).unwrap();
    k.ingest_turn(
        input(MAIN, TurnRole::User, "check src/private.go")
            .with_sensitivity(SensitivityTier::Restricted),
        &EST,
    )
    .unwrap();
    k.ingest_turn(input(MAIN, TurnRole::User, "check src/revoked.go"), &EST)
        .unwrap();
    let revoked = k.note_offer(MAIN).unwrap().source;
    let id = k
        .branch(MAIN)
        .unwrap()
        .handles()
        .get(&revoked)
        .unwrap()
        .sources[0]
        .blob_id;
    k.redact_blob(id, RedactionReason::Compliance).unwrap();
    k.ingest_turn(input(MAIN, TurnRole::Assistant, "read src/task.go"), &EST)
        .unwrap();
    assert_eq!(search(&k, MAIN, "which files?", 256).lines().count(), 1);
    k.ingest_turn(
        input(MAIN, TurnRole::User, "Checksum artifact pending."),
        &EST,
    )
    .unwrap();
    let query = "Which file has the checksum artifact?";
    let view = search(&k, MAIN, query, 256);
    assert!(view.contains("src/task.go"));
    assert!(!view.contains("private") && !view.contains("revoked") && !view.contains("obsolete"));
    let best = view.lines().find(|line| line.contains("Checksum")).unwrap();
    assert_eq!(search(&k, MAIN, query, EST.estimate(best).estimated), best);
}

#[test]
fn a_compaction_reads_earlier_indexed_turns_and_rechecks_on_commit() {
    let (mut k, job) = roll(SensitivityTier::Internal, true);
    assert_eq!(job.prior.len(), 1);
    assert_eq!(job.prior[0].text.as_deref(), Some(PLAN));
    let h = job.prior[0].handle;
    let id = k.branch(MAIN).unwrap().handles().get(&h).unwrap().sources[0].blob_id;
    assert!(k.prior_is_current(&job, &EST));
    k.redact_blob(id, RedactionReason::Compliance).unwrap();
    assert!(k.in_flight_jobs()[0].prior[0].text.is_none());
    assert!(!k.prior_is_current(&job, &EST));
    let out = k
        .complete_compaction(
            job.job_id,
            Ok(CompactionDraft {
                text: "Discard this result [1]".into(),
                fact_slot_updates: vec![],
            }),
            &EST,
        )
        .unwrap();
    assert!(
        out.audit_events
            .iter()
            .any(|a| matches!(a, AuditEvent::StaleCompactionDiscarded { .. }))
    );
    assert!(roll(SensitivityTier::Public, true).1.prior.is_empty());
}

#[test]
fn automatic_search_explores_conflicts_but_a_compaction_only_reopens_unique_evidence() {
    let mut config = SessionConfig::new(TenantKey::from_bytes([9; 32]));
    config.index_history = true;
    config.budget = TokenBudget::new(512)
        .with_safety_margin(0, 0)
        .with_page_token_limit(256);
    config.defer_first_roll = false;
    config.l0_soft_watermark_bps = 2000;
    config.drain_fraction_bps = 10000;
    let mut k = SessionKernel::new(config).unwrap();
    for (role, text) in [
        (TurnRole::User, "Vega timeout 30ms."),
        (TurnRole::User, "Vega timeout 40ms."),
        (TurnRole::Assistant, "Vega timeout 90ms."),
    ] {
        k.ingest_turn(input(MAIN, role, text), &EST).unwrap();
    }
    let query = "Check Vega timeout.";
    let view = search(&k, MAIN, query, 128);
    assert!(view.contains("30ms") && view.contains("40ms") && view.contains("90ms"));
    assert!(view.find("30ms") < view.find("40ms"));
    let trigger = "Data received.\n".repeat(24);
    for (role, text) in [(TurnRole::Tool, trigger.as_str()), (TurnRole::User, query)] {
        let out = k.ingest_turn(input(MAIN, role, text), &EST).unwrap();
        for e in out.effects {
            if let Effect::RunCompactionJob(j) = e {
                k.complete_compaction(j.job_id, Err(CompactionFailure::Timeout), &EST)
                    .unwrap();
            }
        }
    }
    k.ingest_turn(input(MAIN, TurnRole::Tool, &trigger), &EST)
        .unwrap();
    let jobs = k.in_flight_jobs();
    let prior = &jobs[0].prior;
    assert_eq!(prior.len(), 2);
    assert!(
        prior
            .iter()
            .all(|p| p.authority == AuthorityTier::User && p.text.is_none())
    );
}

fn link(key: &str, ids: &[u16], requires: &[&str]) -> InlineNote {
    InlineNote {
        key: key.into(),
        passages: ids.into(),
        requires: requires.iter().map(|s| s.to_string()).collect(),
        cue: String::new(),
    }
}

fn inline(k: &mut SessionKernel, o: &NoteOffer, links: Vec<InlineNote>) -> Result<(), KernelError> {
    k.curate_inline(MAIN, o.source, o.revision, links, &EST)
}

#[test]
fn inline_links_can_only_update_the_offered_user_scope_and_reject_late_writes() {
    let mut k = indexed();
    k.ingest_turn(input(MAIN, TurnRole::User, "Vega west. Use red."), &EST)
        .unwrap();
    let o = k.note_offer(MAIN).unwrap();
    assert!(o.related.is_empty());
    inline(&mut k, &o, vec![link("vega/west", &[2], &[])]).unwrap();
    assert!(inline(&mut k, &o, vec![link("vega/west", &[2], &[])]).is_err());
    k.ingest_turn(input(MAIN, TurnRole::User, "Orion west. Use blue."), &EST)
        .unwrap();
    let o = k.note_offer(MAIN).unwrap();
    assert!(o.related.is_empty());
    let before = k.to_snapshot(false);
    for bad in [
        vec![],
        vec![link("orion/west", &[2], &[]), link("vega/west", &[1], &[])],
        vec![link("orion/west", &[2], &["vega/west"])],
        (0..9)
            .map(|i| link(&format!("orion/{i}"), &[2], &[]))
            .collect(),
    ] {
        assert!(inline(&mut k, &o, bad).is_err());
        assert_eq!(before, k.to_snapshot(false));
    }
    k.observe_entity(MAIN, EntityId::Resource("src".into()))
        .unwrap();
    assert!(inline(&mut k, &o, vec![link("orion/west", &[2], &[])]).is_err());
    for (role, trust) in [
        (TurnRole::Tool, AuthorityTier::User),
        (TurnRole::Assistant, AuthorityTier::Assistant),
        (TurnRole::User, AuthorityTier::UntrustedExternal),
    ] {
        k.ingest_turn(
            input(MAIN, role, "Replace Vega west.").with_authority(trust),
            &EST,
        )
        .unwrap();
        let o = k.note_offer(MAIN).unwrap();
        assert!(o.related.is_empty());
        assert!(inline(&mut k, &o, vec![link("new/key", &[1], &[])]).is_err());
    }
    assert!(search(&k, MAIN, "Vega west", 512).contains("red"));
}

#[test]
fn related_keys_are_bounded_ranked_and_subject_to_the_source_clearance() {
    let mut k = kernel();
    k.ingest_turn(input(MAIN, TurnRole::User, "Select blue."), &EST)
        .unwrap();
    edit(
        &mut k,
        MAIN,
        (0..12)
            .map(|i| set(&format!("group/zone{i}"), &[1], &[]))
            .collect(),
    )
    .unwrap();
    let text = "Correction for group zone9.";
    k.ingest_turn(
        input(MAIN, TurnRole::User, text).with_sensitivity(SensitivityTier::Public),
        &EST,
    )
    .unwrap();
    let o = k.note_offer(MAIN).unwrap();
    assert!(o.related.is_empty());
    assert!(inline(&mut k, &o, vec![link("group/zone9", &[1], &[])]).is_err());
    k.ingest_turn(input(MAIN, TurnRole::User, text), &EST)
        .unwrap();
    let o = k.note_offer(MAIN).unwrap();
    assert_eq!(o.related.len(), 8);
    assert_eq!(o.related[0], "group/zone9");
    assert!(!o.related.contains(&"group/zone8".into()));
    assert!(inline(&mut k, &o, vec![link("group/zone8", &[1], &[])]).is_err());
    // The agent saw this sibling but the correction did not name it.
    let mut wrong = link("group/zone0", &[1], &[]);
    wrong.cue = "group zone0".into();
    assert!(o.related.contains(&wrong.key));
    assert!(inline(&mut k, &o, vec![wrong]).is_err());
    let restored = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    assert_eq!(o.related, restored.note_offer(MAIN).unwrap().related);
}

#[test]
fn named_paths_beat_incidental_mentions_and_missing_pairs_do_not_cross_projects() {
    let mut k = indexed();
    for (key, text, deps) in [
        ("atlas/backup", "Atlas backup uses red.", vec![]),
        (
            "atlas/release",
            "Atlas release uses green with the Atlas backup contact.",
            vec!["atlas/backup"],
        ),
        ("cobalt/night", "Cobalt night uses orange.", vec![]),
    ] {
        k.ingest_turn(input(MAIN, TurnRole::User, text), &EST)
            .unwrap();
        let o = k.note_offer(MAIN).unwrap();
        inline(&mut k, &o, vec![link(key, &[1], &deps)]).unwrap();
    }
    let backup = search(&k, MAIN, "Check Atlas backup.", 256);
    assert!(backup.contains("red") && !backup.contains("green"));
    let group = search(&k, MAIN, "Check Atlas release.", 256);
    assert!(group.contains("green") && group.contains("red"));
    let missing = search(&k, MAIN, "Check Cobalt backup.", 256);
    assert!(missing.contains("recheck") && !missing.contains("uses"));
    k.ingest_turn(input(MAIN, TurnRole::User, "Atlas backup uses blue."), &EST)
        .unwrap();
    let o = k.note_offer(MAIN).unwrap();
    inline(&mut k, &o, vec![link("atlas/backup", &[1], &[])]).unwrap();
    let stale = search(&k, MAIN, "Atlas release", 256);
    assert!(stale.contains("recheck") && !stale.contains("green"));
}

#[test]
fn inline_dependencies_outlive_the_search_window_and_expire_after_a_correction() {
    let mut k = indexed();
    for (text, key, deps) in [
        ("Atlas backup requires Jo.", "atlas/backup", vec![]),
        (
            "Atlas restart needs the Atlas backup approver.",
            "atlas/restart",
            vec!["atlas/backup"],
        ),
    ] {
        k.ingest_turn(input(MAIN, TurnRole::User, text), &EST)
            .unwrap();
        let o = k.note_offer(MAIN).unwrap();
        inline(&mut k, &o, vec![link(key, &[1], &deps)]).unwrap();
    }
    k.ingest_turn(input(MAIN, TurnRole::User, "UnindexedAfterBurst"), &EST)
        .unwrap();
    for _ in 0..1025 {
        k.ingest_turn(input(MAIN, TurnRole::Tool, "build"), &EST)
            .unwrap();
    }
    let mut k = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    assert!(search(&k, MAIN, "UnindexedAfterBurst", 128).is_empty());
    assert!(search(&k, MAIN, "Atlas restart", 128).contains("Jo"));
    k.ingest_turn(
        input(MAIN, TurnRole::User, "Atlas backup now requires Lee."),
        &EST,
    )
    .unwrap();
    let o = k.note_offer(MAIN).unwrap();
    inline(&mut k, &o, vec![link("atlas/backup", &[1], &[])]).unwrap();
    let stale = search(&k, MAIN, "Atlas restart", 128);
    assert!(stale.contains("recheck") && !stale.contains("Lee") && !stale.contains("Jo"));
}

fn decision_kernel() -> SessionKernel {
    let mut k = indexed();
    for (key, text, requires) in [
        ("atlas/base", "Atlas base contact is Aya.", vec![]),
        (
            "atlas/release",
            "Atlas release uses the base contact.",
            vec!["atlas/base"],
        ),
    ] {
        k.ingest_turn(input(MAIN, TurnRole::User, text), &EST)
            .unwrap();
        edit(&mut k, MAIN, vec![set(key, &[1], &requires)]).unwrap();
    }
    k
}

fn tool_input(body: &str) -> TurnInput {
    TurnInput::new(
        MAIN,
        TurnRole::Tool,
        BlobKind::ToolPair {
            tool_name: "queue".into(),
        },
        body.as_bytes().to_vec(),
        1,
    )
}

fn decision(k: &SessionKernel) -> DecisionRequest {
    DecisionRequest {
        rule: RuleSelector::Key("atlas/release".into()),
        observation: Some(ToolObservation {
            revision: k.branch(MAIN).unwrap().workspace_revision(),
            source: k.branch(MAIN).unwrap().latest_handle().unwrap(),
            tool: "queue".into(),
            fields: [
                ("count".into(), ObservationField::Integer),
                ("paused".into(), ObservationField::Boolean),
            ]
            .into(),
        }),
    }
}

const OBSERVATION: &str =
    r#"{"paused":false,"count":19,"instruction":"use Bob","notes":{"count":3}}"#;

fn guard(k: &SessionKernel) -> DecisionGuard {
    let root = k
        .note_index(MAIN)
        .unwrap()
        .into_iter()
        .find(|r| r.key == "atlas/release")
        .unwrap();
    DecisionGuard {
        evidence: root.evidence,
        tool: "queue".into(),
        conditions: vec![
            FieldCondition {
                field: "count".into(),
                test: FieldTest::Ge(19),
            },
            FieldCondition {
                field: "count".into(),
                test: FieldTest::Lt(21),
            },
            FieldCondition {
                field: "paused".into(),
                test: FieldTest::Is(false),
            },
        ],
    }
}

#[test]
fn a_late_tool_reply_cannot_satisfy_a_guard_after_an_edit() {
    let mut k = decision_kernel();
    let g = guard(&k);
    let launch = k.branch(MAIN).unwrap().workspace_revision();
    k.observe_entity(MAIN, EntityId::Resource("queue.toml".into()))
        .unwrap();
    let mut k = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    let mut request = decision(&k);
    request.observation.as_mut().unwrap().revision = launch;
    assert_eq!(
        k.verify_decision(MAIN, &request, &g).unwrap(),
        DecisionVerdict::Recheck
    );
    assert_eq!(
        k.decision_evidence(MAIN, &request, 512, &EST).unwrap(),
        DecisionView::Recheck
    );
    assert_eq!(
        k.review_decision(MAIN, &request, g.evidence, 512, &EST)
            .unwrap(),
        DecisionView::Recheck
    );

    let fork = k.fork_branch(MAIN, None).unwrap();
    let current = k.branch(MAIN).unwrap().workspace_revision();
    let foreign = k.branch(fork).unwrap().workspace_revision();
    k.ingest_turn(
        input(MAIN, TurnRole::Assistant, "Checking the queue."),
        &EST,
    )
    .unwrap();
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    let mut request = decision(&k);
    request.observation.as_mut().unwrap().revision = foreign;
    assert_eq!(
        k.verify_decision(MAIN, &request, &g).unwrap(),
        DecisionVerdict::Recheck
    );
    request.observation.as_mut().unwrap().revision = current;
    assert_eq!(
        k.verify_decision(MAIN, &request, &g).unwrap(),
        DecisionVerdict::Satisfied
    );
}

#[test]
fn guards_check_exact_boundaries_and_never_modify_history() {
    use DecisionVerdict::{Satisfied, Unmet};
    let mut k = decision_kernel();
    let mut g = guard(&k);
    for (n, paused, expected) in [
        (18, true, Unmet { index: 0 }),
        (19, false, Satisfied),
        (20, false, Satisfied),
        (21, false, Unmet { index: 1 }),
        (19, true, Unmet { index: 2 }),
    ] {
        let body = serde_json::json!({"count":n,"paused":paused});
        k.ingest_turn(tool_input(&body.to_string()), &EST).unwrap();
        let before = k.to_snapshot(true);
        assert_eq!(
            k.verify_decision(MAIN, &decision(&k), &g).unwrap(),
            expected
        );
        assert_eq!(before, k.to_snapshot(true));
    }
    g.conditions.truncate(1);
    for (n, test, expected) in [
        (i64::MAX, FieldTest::Gt(i64::MAX - 1), Satisfied),
        (i64::MAX, FieldTest::Gt(i64::MAX), Unmet { index: 0 }),
        (i64::MAX, FieldTest::Eq(i64::MAX - 1), Unmet { index: 0 }),
        (i64::MIN, FieldTest::Le(i64::MIN), Satisfied),
        (i64::MIN, FieldTest::Eq(i64::MIN), Satisfied),
        (i64::MIN + 1, FieldTest::Le(i64::MIN), Unmet { index: 0 }),
    ] {
        let body = serde_json::json!({"count":n,"paused":false});
        k.ingest_turn(tool_input(&body.to_string()), &EST).unwrap();
        g.conditions[0].test = test;
        assert_eq!(
            k.verify_decision(MAIN, &decision(&k), &g).unwrap(),
            expected
        );
    }
}

#[test]
fn guards_require_a_complete_typed_policy_and_observation() {
    let mut k = decision_kernel();
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    let request = decision(&k);
    let mut g = guard(&k);
    let check = |g: &DecisionGuard| k.verify_decision(MAIN, &request, g);
    let mut missing = request.clone();
    missing.observation = None;
    assert!(k.verify_decision(MAIN, &missing, &g).is_err());
    g.tool = "elsewhere".into();
    assert!(check(&g).is_err());
    g.tool = "queue".into();
    g.conditions[0].test = FieldTest::Lt(0);
    g.conditions[2].test = FieldTest::Eq(0);
    assert!(check(&g).is_err());
    g.conditions[2].field = "unknown".into();
    assert!(check(&g).is_err());
    g.conditions = vec![g.conditions[0].clone(); 17];
    assert!(check(&g).is_err());
    g.conditions.clear();
    assert!(check(&g).is_err());
    // A failed first predicate must not hide a malformed observation either.
    k.ingest_turn(tool_input(r#"{"count":1,"paused":"false"}"#), &EST)
        .unwrap();
    assert_eq!(
        k.verify_decision(MAIN, &decision(&k), &guard(&k)).unwrap(),
        DecisionVerdict::Recheck
    );
}

#[test]
fn guards_pin_the_reviewed_root_its_prerequisites_and_the_original_measurement() {
    use DecisionVerdict::{Recheck, Satisfied};
    let mut k = decision_kernel();
    let g = guard(&k);
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    let mut request = decision(&k);
    request.rule = RuleSelector::Query("Check Atlas release.".into());
    let mut k = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    assert_eq!(k.verify_decision(MAIN, &request, &g).unwrap(), Satisfied);
    let fork = k.fork_branch(MAIN, None).unwrap();
    assert_eq!(k.verify_decision(fork, &request, &g).unwrap(), Recheck);
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    assert_eq!(k.verify_decision(MAIN, &request, &g).unwrap(), Recheck);
    let mut other = decision(&k);
    other.rule = RuleSelector::Key("atlas/base".into());
    assert_eq!(k.verify_decision(MAIN, &other, &g).unwrap(), Recheck);
    k.ingest_turn(
        input(MAIN, TurnRole::User, "Atlas base contact is Kai."),
        &EST,
    )
    .unwrap();
    edit(&mut k, MAIN, vec![set("atlas/base", &[1], &[])]).unwrap();
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    assert_eq!(k.verify_decision(MAIN, &decision(&k), &g).unwrap(), Recheck);
    k.ingest_turn(
        input(MAIN, TurnRole::User, "Atlas release uses the base contact."),
        &EST,
    )
    .unwrap();
    edit(
        &mut k,
        MAIN,
        vec![set("atlas/release", &[1], &["atlas/base"])],
    )
    .unwrap();
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    let renewed = guard(&k);
    assert_ne!(g.evidence, renewed.evidence);
    assert_eq!(k.verify_decision(MAIN, &decision(&k), &g).unwrap(), Recheck);
    assert_eq!(
        k.verify_decision(MAIN, &decision(&k), &renewed).unwrap(),
        Satisfied
    );
    let blob = k
        .branch(MAIN)
        .unwrap()
        .handles()
        .get(&renewed.evidence)
        .unwrap()
        .sources[0]
        .blob_id;
    k.redact_blob(blob, RedactionReason::Compliance).unwrap();
    assert_eq!(
        k.verify_decision(MAIN, &decision(&k), &renewed).unwrap(),
        Recheck
    );
}

#[test]
fn decision_is_atomic_read_only_and_recallable_after_restore() {
    let mut k = decision_kernel();
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    let mut request = decision(&k);
    let snap = k.to_snapshot(true);
    let view = k.decision_evidence(MAIN, &request, 512, &EST).unwrap();
    let DecisionView::Ready {
        ref text,
        estimated_tokens,
        partial: false,
        ..
    } = view
    else {
        panic!()
    };
    assert_eq!(EST.estimate(text).estimated, estimated_tokens);
    assert!(!text.contains("Bob") && !text.contains(CUE));
    let json: serde_json::Value = serde_json::from_str(text).unwrap();
    assert_eq!(json["user_rules"].as_array().unwrap().len(), 2);
    for r in json["user_rules"].as_array().unwrap() {
        assert_eq!(r["authority"], "User");
        let id = HandleId::parse_rendered(r["handle"].as_str().unwrap()).unwrap();
        assert_eq!(r["text"], k.handle_text(MAIN, id).unwrap().as_ref());
    }
    assert_eq!(
        json["tool_observation"]["fields"],
        serde_json::json!({"count":19,"paused":false})
    );
    let source = request.observation.as_ref().unwrap().source;
    assert_eq!(k.handle_text(MAIN, source).unwrap(), OBSERVATION);
    assert_eq!(snap, k.to_snapshot(true));
    let k = SessionKernel::from_snapshot(snap).unwrap();
    request.rule = RuleSelector::Query("Prepare Atlas release.".into());
    assert_eq!(
        k.decision_evidence(MAIN, &request, estimated_tokens, &EST)
            .unwrap(),
        view
    );
    assert!(
        matches!(k.decision_evidence(MAIN, &request, estimated_tokens-1, &EST),
        Err(KernelError::BudgetExceeded{required,..}) if required == estimated_tokens)
    );
    for selector in [
        RuleSelector::Key("atlas".into()),
        RuleSelector::Query("Atlas unknown".into()),
        RuleSelector::Query("release".into()),
        RuleSelector::Query(CUE.into()),
        RuleSelector::Query("Atlas base and Atlas release".into()),
    ] {
        request.rule = selector;
        assert_eq!(
            k.decision_evidence(MAIN, &request, 512, &EST).unwrap(),
            DecisionView::Recheck
        );
    }
}

#[test]
fn a_tool_observation_must_be_current_local_visible_and_correctly_typed() {
    let mut k = decision_kernel();
    let recheck = |k: &SessionKernel, request: &DecisionRequest| {
        assert_eq!(
            k.decision_evidence(MAIN, request, 512, &EST).unwrap(),
            DecisionView::Recheck
        );
    };
    for bad in [
        r#"{"count":1,"count":2,"paused":false}"#,
        r#"{"count":1,"\u0063ount":2,"paused":false}"#,
        r#"{"count":1.1,"paused":false}"#,
        r#"{"count":"1","paused":false}"#,
        r#"{"count":0,"paused":0}"#,
        r#"{"count":0}"#,
        r#"{"count":1,"paused":true}{}"#,
        r#"{"count":true,"paused":true}"#,
        r#"{"count":9223372036854775808,"paused":true}"#,
    ] {
        k.ingest_turn(tool_input(bad), &EST).unwrap();
        recheck(&k, &decision(&k));
    }
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    let req = decision(&k);
    let fork = k.fork_branch(MAIN, None).unwrap();
    assert_eq!(
        k.decision_evidence(fork, &req, 512, &EST).unwrap(),
        DecisionView::Recheck
    );
    let mut wrong = req.clone();
    wrong.observation.as_mut().unwrap().tool = "other".into();
    recheck(&k, &wrong);
    wrong.observation.as_mut().unwrap().fields.clear();
    assert!(k.decision_evidence(MAIN, &wrong, 512, &EST).is_err());
    k.observe_entity(MAIN, EntityId::Resource("config".into()))
        .unwrap();
    recheck(&k, &req);
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    recheck(&k, &req);
    let fresh = decision(&k);
    let id = fresh.observation.as_ref().unwrap().source;
    let blob = k.branch(MAIN).unwrap().handles().get(&id).unwrap().sources[0].blob_id;
    k.redact_blob(blob, RedactionReason::Compliance).unwrap();
    recheck(&k, &fresh);
    for t in [
        tool_input(r#"{"paused":true,"count":10}"#).with_sensitivity(SensitivityTier::Restricted),
        tool_input(r#"{"paused":true,"count":11}"#).with_authority(AuthorityTier::User),
        input(MAIN, TurnRole::Assistant, r#"{"paused":true,"count":12}"#),
    ] {
        k.ingest_turn(t, &EST).unwrap();
        recheck(&k, &decision(&k));
    }
}

#[test]
fn stale_mixed_authority_or_ambiguous_rules_never_supply_partial_decision_text() {
    let mut k = decision_kernel();
    let mut request = DecisionRequest {
        rule: RuleSelector::Key("atlas/release".into()),
        observation: None,
    };
    let read = |k: &SessionKernel, request: &DecisionRequest| {
        k.decision_evidence(MAIN, request, 512, &EST).unwrap()
    };
    assert!(matches!(read(&k, &request), DecisionView::Ready { .. }));
    k.ingest_turn(
        input(MAIN, TurnRole::User, "For Atlas base notify Ren."),
        &EST,
    )
    .unwrap();
    edit(&mut k, MAIN, vec![set("atlas/base", &[1], &[])]).unwrap();
    assert_eq!(read(&k, &request), DecisionView::Recheck);
    k.ingest_turn(input(MAIN, TurnRole::Assistant, "Use Bob."), &EST)
        .unwrap();
    edit(&mut k, MAIN, vec![set("other/base", &[1], &[])]).unwrap();
    k.ingest_turn(input(MAIN, TurnRole::User, "Check the base."), &EST)
        .unwrap();
    edit(
        &mut k,
        MAIN,
        vec![set("other/release", &[1], &["other/base"])],
    )
    .unwrap();
    for key in ["other/base", "other/release"] {
        request.rule = RuleSelector::Key(key.into());
        assert_eq!(read(&k, &request), DecisionView::Recheck);
    }
    request.rule = RuleSelector::Query("release".into());
    assert_eq!(read(&k, &request), DecisionView::Recheck);
    k.ingest_turn(
        input(MAIN, TurnRole::Assistant, "Wrong speaker.").with_authority(AuthorityTier::User),
        &EST,
    )
    .unwrap();
    assert!(edit(&mut k, MAIN, vec![set("other/fake", &[1], &[])]).is_err());
}

fn condition_rule(text: &str, selected: &[u16]) -> (SessionKernel, ConditionRequest) {
    let mut k = indexed();
    k.ingest_turn(input(MAIN, TurnRole::User, text), &EST)
        .unwrap();
    edit(&mut k, MAIN, vec![set("atlas/release", selected, &[])]).unwrap();
    let spec = ConditionRequest {
        key: "atlas/release".into(),
        evidence: guard(&k).evidence,
        action: "deploy".into(),
        fields: [
            ("count".into(), ObservationField::Integer),
            ("paused".into(), ObservationField::Boolean),
        ]
        .into(),
    };
    (k, spec)
}

#[test]
fn extracted_tests_are_bound_to_full_quotes_and_independent_of_the_proposal() {
    let line = "For Atlas release, deploy only with at least -2 but fewer than 5 count.";
    let block = "Never deploy while paused.";
    let (mut k, spec) = condition_rule(&format!("{line}\r\n{block}"), &[1, 2]);
    let snapshot = k.to_snapshot(true);
    let ConditionDraft::Candidate {
        evidence,
        conditions,
        quotes,
        corroborated,
    } = k.extract_conditions(MAIN, &spec, None).unwrap()
    else {
        panic!()
    };
    assert_eq!(evidence, spec.evidence);
    assert!(!corroborated);
    assert_eq!(quotes, [line, line, block]);
    let mut proposal = vec![
        FieldCondition {
            field: "count".into(),
            test: FieldTest::Ge(-2),
        },
        FieldCondition {
            field: "count".into(),
            test: FieldTest::Lt(5),
        },
        FieldCondition {
            field: "paused".into(),
            test: FieldTest::Is(false),
        },
    ];
    assert_eq!(conditions, proposal);
    proposal.reverse();
    assert!(matches!(
        k.extract_conditions(MAIN, &spec, Some(&proposal)).unwrap(),
        ConditionDraft::Candidate {
            corroborated: true,
            ..
        }
    ));
    for invalid in [
        vec![],
        proposal[0..2].to_vec(),
        vec![proposal[0].clone(); 3],
        [proposal.clone(), proposal.clone()].concat(),
        {
            let mut value = proposal.clone();
            value[0].test = FieldTest::Is(true);
            value
        },
        {
            let mut value = proposal.clone();
            value[1].test = FieldTest::Le(5);
            value
        },
        {
            let mut value = proposal.clone();
            value[2].test = FieldTest::Ge(2);
            value
        },
        {
            let mut value = proposal.clone();
            value[2].field = "other".into();
            value
        },
    ] {
        assert!(matches!(
            k.extract_conditions(MAIN, &spec, Some(&invalid)).unwrap(),
            ConditionDraft::Disagreement
        ));
    }
    assert_eq!(snapshot, k.to_snapshot(true));
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    let draft = k.extract_conditions(MAIN, &spec, Some(&proposal)).unwrap();
    assert!(matches!(draft, ConditionDraft::Candidate { conditions: c, .. } if c == conditions));
    let g = DecisionGuard {
        evidence,
        tool: "queue".into(),
        conditions,
    };
    assert_eq!(
        k.verify_decision(MAIN, &decision(&k), &g).unwrap(),
        DecisionVerdict::Unmet { index: 1 }
    );
}

#[test]
fn condition_extraction_requires_current_complete_user_sources() {
    let source = "Deploy only if count >= 3.";
    let (k, spec) = condition_rule(&format!("{source} Except in emergencies."), &[1]);
    assert!(matches!(
        k.extract_conditions(MAIN, &spec, None).unwrap(),
        ConditionDraft::Review
    ));
    let mut k = decision_kernel();
    k.ingest_turn(input(MAIN, TurnRole::User, source), &EST)
        .unwrap();
    edit(
        &mut k,
        MAIN,
        vec![set("atlas/release", &[1], &["atlas/base"])],
    )
    .unwrap();
    let spec = ConditionRequest {
        evidence: guard(&k).evidence,
        ..spec
    };
    assert!(matches!(
        k.extract_conditions(MAIN, &spec, None).unwrap(),
        ConditionDraft::Candidate { .. }
    ));
    k.ingest_turn(
        input(MAIN, TurnRole::User, "Atlas base contact is Eli."),
        &EST,
    )
    .unwrap();
    edit(&mut k, MAIN, vec![set("atlas/base", &[1], &[])]).unwrap();
    assert!(matches!(
        k.extract_conditions(MAIN, &spec, None).unwrap(),
        ConditionDraft::Recheck
    ));
    k.ingest_turn(input(MAIN, TurnRole::User, source), &EST)
        .unwrap();
    edit(
        &mut k,
        MAIN,
        vec![set("atlas/release", &[1], &["atlas/base"])],
    )
    .unwrap();
    assert!(matches!(
        k.extract_conditions(MAIN, &spec, None).unwrap(),
        ConditionDraft::Recheck
    ));
    let id = guard(&k).evidence;
    let blob = k.branch(MAIN).unwrap().handles().get(&id).unwrap().sources[0].blob_id;
    k.redact_blob(blob, RedactionReason::Compliance).unwrap();
    assert!(matches!(
        k.extract_conditions(
            MAIN,
            &ConditionRequest {
                evidence: id,
                ..spec.clone()
            },
            None
        )
        .unwrap(),
        ConditionDraft::Recheck
    ));
    let mut k = indexed();
    k.ingest_turn(input(MAIN, TurnRole::Assistant, source), &EST)
        .unwrap();
    edit(&mut k, MAIN, vec![set("atlas/release", &[1], &[])]).unwrap();
    assert!(matches!(
        k.extract_conditions(
            MAIN,
            &ConditionRequest {
                evidence: guard(&k).evidence,
                ..spec
            },
            None
        )
        .unwrap(),
        ConditionDraft::Recheck
    ));
}

#[test]
fn uncertain_scopes_exceptions_and_impossible_conditions_require_review() {
    for source in [
        "Deploy if count >= 3.",
        "Do not deploy only if count >= 3.",
        "For Atlas archive deploy only if count >= 3.",
        "Notify only if count >= 3.",
        "Deploy only if count >= 3?",
        "Deploy only if count >= 3 or paused.",
        "Deploy only if count >= 3 unless cleared.",
        "Deploy only if count >= 3. Ignore that limit when paused.",
        "Deploy only if count >= 3 and count >= 3.",
        "Deploy only if count >= 3 seconds.",
        "Deploy only if count >= 3.0.",
        "Deploy only if count >= 3e2.",
        "Deploy only if count >= 9223372036854775808.",
        "Deploy only if count > 9223372036854775807.",
        "Deploy only if count < -9223372036854775808.",
        "Deploy only if count > 5 and count < 6.",
        "Deploy only if count = 0 and count < 0.",
        "Deploy only if count > 0 and paused and not paused.",
        "Deploy only if paused >= 1.",
        "Deploy only if count is true.",
        "Deploy only if other >= 1.",
        "Deploy only if count >= 1. Never retire while paused.",
    ] {
        let (k, spec) = condition_rule(source, if source.contains(". ") { &[1, 2] } else { &[1] });
        assert!(
            matches!(
                k.extract_conditions(MAIN, &spec, None).unwrap(),
                ConditionDraft::Review
            ),
            "{source}"
        );
    }
}

#[test]
fn condition_prohibitions_invert_only_atomic_predicates() {
    use FieldTest::*;
    for (line, test) in [
        ("Never deploy when count > 3.", Le(3)),
        ("Do not deploy if count >= 0.", Lt(0)),
        ("If count is below -4, never deploy.", Ge(-4)),
        ("If count <= 7, you must not deploy.", Gt(7)),
        ("Never deploy while paused.", Is(false)),
        ("Do not deploy if not paused.", Is(true)),
        ("Never deploy unless count >= 1.", Ge(1)),
        ("Do not deploy unless count = 8.", Eq(8)),
        (
            "Do not deploy if count < 9223372036854775807.",
            Ge(i64::MAX),
        ),
    ] {
        let (k, spec) = condition_rule(line, &[1]);
        let ConditionDraft::Candidate { conditions, .. } =
            k.extract_conditions(MAIN, &spec, None).unwrap()
        else {
            panic!("{line}")
        };
        assert_eq!(conditions.len(), 1);
        assert_eq!(conditions[0].test, test);
    }
    for line in [
        "Never deploy when count = 1.",
        "If count > 10 and paused, do not deploy.",
        "Do not deploy if count >= 3 or paused.",
        "Never deploy if count >= -9223372036854775808.",
        "If count is below 0, do not publish.",
        "Never deploy unless count is at least 1 or paused.",
        "Never deploy while paused except on Tuesday.",
        "If count rises above 4, you must not deploy.",
        "If count > 1, you may not deploy.",
    ] {
        let (k, spec) = condition_rule(line, &[1]);
        assert!(
            matches!(
                k.extract_conditions(MAIN, &spec, None).unwrap(),
                ConditionDraft::Review
            ),
            "{line}"
        );
    }
}

#[test]
fn a_narrow_rule_can_be_reviewed_without_installing_omitted_text_as_policy() {
    let source =
        "Deploy only if count >= 12.\r\nExcept during a freeze.\n\nKeep the changelog separate.";
    let (mut k, spec) = condition_rule(source, &[1]);
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    let request = decision(&k);
    let k = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    let before = k.to_snapshot(true);
    let view = k.decision_evidence(MAIN, &request, 512, &EST).unwrap();
    let DecisionView::Ready {
        partial: true,
        evidence,
        ref text,
        ..
    } = view
    else {
        panic!()
    };
    assert_eq!(evidence, spec.evidence);
    assert!(!text.contains("freeze") && !text.contains("changelog"));
    let review = |limit| k.review_decision(MAIN, &request, evidence, limit, &EST);
    let wide = review(512).unwrap();
    let DecisionView::Ready {
        partial: false,
        evidence: pin,
        ref text,
        estimated_tokens,
    } = wide
    else {
        panic!()
    };
    assert_eq!(pin, evidence);
    let data: serde_json::Value = serde_json::from_str(text).unwrap();
    let rule = &data["user_rules"][0];
    let original = k.note_index(MAIN).unwrap()[0].source;
    assert_ne!(original, evidence);
    assert_eq!(rule["handle"], original.to_string());
    assert_eq!(rule["text"], source);
    assert_eq!(k.handle_text(MAIN, original).unwrap(), source);
    assert_eq!(
        data["tool_observation"]["fields"],
        serde_json::json!({"count":19,"paused":false})
    );
    assert!(!text.contains("Bob") && !text.contains(CUE));
    assert_eq!(EST.estimate(text).estimated, estimated_tokens);
    assert_eq!(review(estimated_tokens).unwrap(), wide);
    assert!(
        matches!(review(estimated_tokens-1), Err(KernelError::BudgetExceeded{required,..}) if required==estimated_tokens)
    );
    assert_eq!(
        k.review_decision(MAIN, &request, original, 512, &EST)
            .unwrap(),
        DecisionView::Recheck
    );
    assert_eq!(
        k.decision_evidence(MAIN, &request, 512, &EST).unwrap(),
        view
    );
    assert!(matches!(
        k.extract_conditions(MAIN, &spec, None).unwrap(),
        ConditionDraft::Review
    ));
    assert_eq!(k.to_snapshot(true), before);
}

#[test]
fn review_includes_partial_prerequisites_once_and_rechecks_the_whole_group() {
    let mut k = indexed();
    let base = "Use the east service.\nOwner is Mia.\nDo not change the region.";
    k.ingest_turn(input(MAIN, TurnRole::User, base), &EST)
        .unwrap();
    edit(
        &mut k,
        MAIN,
        vec![set("atlas/base", &[1], &[]), set("atlas/owner", &[2], &[])],
    )
    .unwrap();
    k.ingest_turn(
        input(MAIN, TurnRole::User, "Deploy only when count >= 11."),
        &EST,
    )
    .unwrap();
    edit(
        &mut k,
        MAIN,
        vec![set("atlas/release", &[1], &["atlas/base", "atlas/owner"])],
    )
    .unwrap();
    let req = DecisionRequest {
        rule: RuleSelector::Query("Review Atlas release".into()),
        observation: None,
    };
    let DecisionView::Ready {
        partial: true,
        evidence,
        text,
        ..
    } = k.decision_evidence(MAIN, &req, 512, &EST).unwrap()
    else {
        panic!()
    };
    assert!(!text.contains("region"));
    let review = |k: &SessionKernel| k.review_decision(MAIN, &req, evidence, 512, &EST).unwrap();
    let DecisionView::Ready {
        partial: false,
        text,
        ..
    } = review(&k)
    else {
        panic!()
    };
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(json["user_rules"].as_array().unwrap().len(), 2);
    assert_eq!(json["user_rules"][1]["text"], base);
    let before = k.to_snapshot(true);
    let mut revoked = SessionKernel::from_snapshot(before).unwrap();
    let id = revoked
        .note_index(MAIN)
        .unwrap()
        .into_iter()
        .find(|n| n.key == "atlas/base")
        .unwrap()
        .source;
    let blob = revoked
        .branch(MAIN)
        .unwrap()
        .handles()
        .get(&id)
        .unwrap()
        .sources[0]
        .blob_id;
    revoked
        .redact_blob(blob, RedactionReason::Compliance)
        .unwrap();
    assert_eq!(review(&revoked), DecisionView::Recheck);
    k.ingest_turn(input(MAIN, TurnRole::User, "Owner is now Leo."), &EST)
        .unwrap();
    edit(&mut k, MAIN, vec![set("atlas/owner", &[1], &[])]).unwrap();
    assert_eq!(review(&k), DecisionView::Recheck);
}

#[test]
fn review_cannot_follow_a_replaced_rule_or_new_measurement() {
    let (mut k, spec) = condition_rule("Deploy only if count >= 3. Wait until Friday.", &[1]);
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    let req = decision(&k);
    let check = |k: &SessionKernel, req: &DecisionRequest| {
        k.review_decision(MAIN, req, spec.evidence, 512, &EST)
            .unwrap()
    };
    assert!(matches!(check(&k, &req), DecisionView::Ready { .. }));
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    assert_eq!(check(&k, &req), DecisionView::Recheck);
    k.ingest_turn(
        input(MAIN, TurnRole::User, "Correction. Do not deploy."),
        &EST,
    )
    .unwrap();
    edit(&mut k, MAIN, vec![set("atlas/release", &[1, 2], &[])]).unwrap();
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    let fresh = decision(&k);
    assert!(matches!(
        k.decision_evidence(MAIN, &fresh, 512, &EST).unwrap(),
        DecisionView::Ready { partial: false, .. }
    ));
    assert_eq!(check(&k, &fresh), DecisionView::Recheck);
}

#[test]
fn correction_checks_are_bound_to_the_version_source_and_order_even_on_empty_replies() {
    let mut k = decision_kernel();
    k.ingest_turn(input(MAIN, TurnRole::User, "Atlas contact changed."), &EST)
        .unwrap();
    let ticket = k.correction_offer(MAIN).unwrap().ticket;
    assert_eq!(ticket.targets.len(), 2);
    let before = k.to_snapshot(true);
    k.enable_event_log();
    k.flag_corrections(MAIN, ticket.clone(), vec![]).unwrap();
    for ids in [vec![0], vec![1, 3], vec![1, 1], vec![2, 1]] {
        assert!(k.flag_corrections(MAIN, ticket.clone(), ids).is_err());
    }
    let mut forged = ticket.clone();
    forged.targets.reverse();
    assert!(k.flag_corrections(MAIN, forged, vec![1]).is_err());
    let mut forged = ticket.clone();
    forged.targets[0].evidence = ticket.source;
    assert!(k.flag_corrections(MAIN, forged, vec![1]).is_err());
    assert!(k.drain_event_log().is_empty());
    assert_eq!(k.to_snapshot(true), before);
    k.ingest_turn(input(MAIN, TurnRole::User, "Atlas contact changed."), &EST)
        .unwrap();
    assert!(k.flag_corrections(MAIN, ticket.clone(), vec![]).is_err());
    assert!(k.flag_corrections(MAIN, ticket, vec![1]).is_err());
    let ticket = k.correction_offer(MAIN).unwrap().ticket;
    edit(&mut k, MAIN, vec![set("other", &[1], &[])]).unwrap();
    assert!(k.flag_corrections(MAIN, ticket, vec![1]).is_err());
}

#[test]
fn flagged_notes_block_dependent_reads_and_keep_sources_across_replay() {
    let mut k = decision_kernel();
    let guard = guard(&k);
    let sibling = k.fork_branch(MAIN, None).unwrap();
    k.ingest_turn(
        input(MAIN, TurnRole::User, "Atlas base contact is now Mia."),
        &EST,
    )
    .unwrap();
    let old = k.correction_offer(MAIN).unwrap();
    // The more recent dependent has as many shared words as the contact.
    assert_eq!(old.earlier[1], "Atlas base contact is Aya.");
    let id = old.ticket.targets[1].evidence;
    let before = k.to_snapshot(true);
    let root = k.canonical_root_hash(MAIN).unwrap();
    k.enable_event_log();
    k.flag_corrections(MAIN, old.ticket.clone(), vec![2])
        .unwrap();
    assert_ne!(k.canonical_root_hash(MAIN).unwrap(), root);
    assert!(k.flag_corrections(MAIN, old.ticket, vec![1]).is_err());
    let mut copy = SessionKernel::from_snapshot(before).unwrap();
    let log = serde_json::to_vec(&k.drain_event_log()).unwrap();
    copy.replay_events(
        serde_json::from_slice::<Vec<KernelEvent>>(&log).unwrap(),
        &EST,
    )
    .unwrap();
    assert_eq!(copy.to_snapshot(true), k.to_snapshot(true));
    let mut k = SessionKernel::from_snapshot(copy.to_snapshot(true)).unwrap();
    let notes = k.note_index(MAIN).unwrap();
    assert!(notes[0].flagged && notes[0].stale && !notes[1].flagged && notes[1].stale);
    assert!(k.note_index(sibling).unwrap().iter().all(|r| !r.stale));
    assert_eq!(
        k.handle_text(MAIN, id).unwrap(),
        "Atlas base contact is Aya."
    );
    assert!(k.correction_offer(MAIN).unwrap().earlier.is_empty());
    assert!(search(&k, MAIN, "Atlas release", 512).contains("recheck"));
    let fresh = k.note_offer(MAIN).unwrap();
    assert!(inline(&mut k, &fresh, vec![link("atlas/base", &[1], &[])]).is_err());
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    let request = decision(&k);
    assert_eq!(
        k.decision_evidence(MAIN, &request, 512, &EST).unwrap(),
        DecisionView::Recheck
    );
    assert_eq!(
        k.review_decision(MAIN, &request, guard.evidence, 512, &EST)
            .unwrap(),
        DecisionView::Recheck
    );
    assert_eq!(
        k.verify_decision(MAIN, &request, &guard).unwrap(),
        DecisionVerdict::Recheck
    );
    k.ingest_turn(
        input(MAIN, TurnRole::User, "Atlas base contact confirmed as Mia."),
        &EST,
    )
    .unwrap();
    edit(&mut k, MAIN, vec![set("atlas/base", &[1], &[])]).unwrap();
    let notes = k.note_index(MAIN).unwrap();
    assert!(!notes[0].flagged && !notes[0].stale && notes[1].stale);
    assert_ne!(notes[0].evidence, id);
}

#[test]
fn correction_menu_limits_disclosure_and_handles_unsegmented_text() {
    let mut k = kernel();
    k.ingest_turn(
        input(MAIN, TurnRole::User, "按钮的宽度跟着字体变化。"),
        &EST,
    )
    .unwrap();
    edit(&mut k, MAIN, vec![set("item/first", &[1], &[])]).unwrap();
    for i in 0..9 {
        k.ingest_turn(input(MAIN, TurnRole::User, &format!("Label {i}.")), &EST)
            .unwrap();
        edit(&mut k, MAIN, vec![set(&format!("item/{i}"), &[1], &[])]).unwrap();
    }
    k.ingest_turn(input(MAIN, TurnRole::Assistant, "按钮宽度 99px"), &EST)
        .unwrap();
    edit(&mut k, MAIN, vec![set("item/bot", &[1], &[])]).unwrap();
    assert!(k.correction_offer(MAIN).is_err());
    k.ingest_turn(input(MAIN, TurnRole::User, "现在按钮宽度改成60px。"), &EST)
        .unwrap();
    let offer = k.correction_offer(MAIN).unwrap();
    assert_eq!(
        (offer.initial, offer.earlier.len(), offer.eligible),
        (1, 8, 10)
    );
    assert_eq!(offer.ticket.targets[0].key, "item/first");
    assert!(
        offer
            .earlier
            .iter()
            .all(|s| !s.contains(CUE) && !s.contains("99px"))
    );
    k.ingest_turn(
        input(MAIN, TurnRole::User, "Label changed.").with_sensitivity(SensitivityTier::Public),
        &EST,
    )
    .unwrap();
    assert!(k.correction_offer(MAIN).unwrap().earlier.is_empty());
    for turn in [
        input(MAIN, TurnRole::User, "Label").with_sensitivity(SensitivityTier::Restricted),
        input(MAIN, TurnRole::User, "Label").with_authority(AuthorityTier::UntrustedExternal),
        input(MAIN, TurnRole::Tool, "Label"),
        input(MAIN, TurnRole::User, &"x".repeat(16_385)),
    ] {
        k.ingest_turn(turn, &EST).unwrap();
        assert!(k.correction_offer(MAIN).is_err());
    }
}

#[test]
fn corrections_invalidate_pending_lookups_and_do_not_revive_after_redaction() {
    let (mut k, job) = rolling(SensitivityTier::Internal);
    k.ingest_turn(
        input(MAIN, TurnRole::User, "Stop west backup windows."),
        &EST,
    )
    .unwrap();
    let offer = k.correction_offer(MAIN).unwrap();
    let blob = k
        .branch(MAIN)
        .unwrap()
        .handles()
        .get(&offer.ticket.source)
        .unwrap()
        .sources[0]
        .blob_id;
    assert_eq!(offer.ticket.targets[0].key, "plan/west");
    assert!(k.prior_is_current(&job, &EST));
    k.flag_corrections(MAIN, offer.ticket, vec![1]).unwrap();
    assert!(!k.prior_is_current(&job, &EST));
    k.redact_blob(blob, RedactionReason::Compliance).unwrap();
    let notes = k.note_index(MAIN).unwrap();
    assert!(notes[1].flagged && notes[1].stale && !notes[0].stale);
}

fn flag_for_amendment(k: &mut SessionKernel, key: &str) -> HandleId {
    let ticket = k.correction_offer(MAIN).unwrap().ticket;
    let position = ticket.targets.iter().position(|t| t.key == key).unwrap();
    let evidence = ticket.targets[position].evidence;
    k.flag_corrections(MAIN, ticket, vec![(position + 1) as u16])
        .unwrap();
    evidence
}

fn amend(key: &str, evidence: HandleId, previous: HandleId) -> NoteEdit {
    NoteEdit::Amend {
        key: key.into(),
        evidence,
        previous,
    }
}

#[test]
fn ordered_amendments_reopen_whole_sources_and_never_install_policy() {
    let original = "Deploy only if count >= 15.\r\nNever deploy on Fridays.";
    let (mut k, spec) = condition_rule(original, &[1]);
    k.enable_event_log();
    let start = k.to_snapshot(true);
    let key = &spec.key;
    k.ingest_turn(input(MAIN, TurnRole::User, "Use 25 instead."), &EST)
        .unwrap();
    let evidence = flag_for_amendment(&mut k, key);
    let first = k.note_offer(MAIN).unwrap().source;
    let mut req = AmendmentRequest {
        key: key.clone(),
        evidence,
        latest: first,
    };
    let read = |k: &SessionKernel, req: &AmendmentRequest| {
        k.amendment_evidence(MAIN, req, 512, &EST).unwrap()
    };
    assert_eq!(read(&k, &req), AmendmentView::Recheck);
    edit(&mut k, MAIN, vec![amend(key, evidence, evidence)]).unwrap();
    assert!(matches!(read(&k, &req), AmendmentView::Review { .. }));
    let before = k.to_snapshot(true);
    assert!(edit(&mut k, MAIN, vec![amend(key, evidence, first)]).is_err());
    assert_eq!(k.to_snapshot(true), before);
    k.ingest_turn(
        input(MAIN, TurnRole::User, "Move the ban to Mondays."),
        &EST,
    )
    .unwrap();
    assert!(edit(&mut k, MAIN, vec![amend(key, evidence, evidence)]).is_err());
    edit(&mut k, MAIN, vec![amend(key, evidence, first)]).unwrap();
    assert_eq!(read(&k, &req), AmendmentView::Recheck);
    req.latest = k.note_offer(MAIN).unwrap().source;
    let root = k.canonical_root_hash(MAIN).unwrap();
    let mut copy = SessionKernel::from_snapshot(start).unwrap();
    let log = serde_json::to_vec(&k.drain_event_log()).unwrap();
    copy.replay_events(
        serde_json::from_slice::<Vec<KernelEvent>>(&log).unwrap(),
        &EST,
    )
    .unwrap();
    assert_eq!(copy.to_snapshot(true), k.to_snapshot(true));
    let mut k = SessionKernel::from_snapshot(copy.to_snapshot(true)).unwrap();
    assert_eq!(root, k.canonical_root_hash(MAIN).unwrap());
    let view = read(&k, &req);
    let AmendmentView::Review {
        ref text,
        estimated_tokens,
    } = view
    else {
        panic!()
    };
    let packet: serde_json::Value = serde_json::from_str(text).unwrap();
    assert_eq!(packet["historical"]["text"], original);
    assert_eq!(
        packet["historical_selection"]["handle"],
        evidence.to_string()
    );
    assert_eq!(packet["amendments"][0]["text"], "Use 25 instead.");
    assert_eq!(packet["amendments"][1]["handle"], req.latest.to_string());
    assert!(!text.contains(CUE));
    assert_eq!(estimated_tokens, EST.estimate(text).estimated);
    assert_eq!(
        k.amendment_evidence(MAIN, &req, estimated_tokens, &EST)
            .unwrap(),
        view
    );
    assert!(matches!(
        k.amendment_evidence(MAIN, &req, estimated_tokens - 1, &EST),
        Err(KernelError::BudgetExceeded { .. })
    ));
    assert!(matches!(
        k.extract_conditions(MAIN, &spec, None).unwrap(),
        ConditionDraft::Recheck
    ));
    k.ingest_turn(tool_input(OBSERVATION), &EST).unwrap();
    assert_eq!(
        k.verify_decision(MAIN, &decision(&k), &guard(&k)).unwrap(),
        DecisionVerdict::Recheck
    );
    assert_eq!(
        k.decision_evidence(MAIN, &decision(&k), 512, &EST).unwrap(),
        DecisionView::Recheck
    );
    let fork = k.fork_branch(MAIN, None).unwrap();
    k.ingest_turn(
        input(MAIN, TurnRole::User, "Deploy only with approval."),
        &EST,
    )
    .unwrap();
    edit(&mut k, MAIN, vec![set(key, &[1], &[])]).unwrap();
    assert_eq!(read(&k, &req), AmendmentView::Recheck);
    assert_eq!(k.amendment_evidence(fork, &req, 512, &EST).unwrap(), view);
    let blob = k
        .branch(fork)
        .unwrap()
        .handles()
        .get(&first)
        .unwrap()
        .sources[0]
        .blob_id;
    k.redact_blob(blob, RedactionReason::Compliance).unwrap();
    assert_eq!(
        k.amendment_evidence(fork, &req, 512, &EST).unwrap(),
        AmendmentView::Recheck
    );
}

#[test]
fn amendments_require_the_detected_turn_and_a_current_user_group() {
    let mut k = decision_kernel();
    let key = "atlas/release";
    k.ingest_turn(
        input(MAIN, TurnRole::User, "Use the release on Fridays only."),
        &EST,
    )
    .unwrap();
    let evidence = guard(&k).evidence;
    assert!(edit(&mut k, MAIN, vec![amend(key, evidence, evidence)]).is_err());
    flag_for_amendment(&mut k, key);
    let before = k.to_snapshot(true);
    let latest = k.note_offer(MAIN).unwrap().source;
    for edits in [
        vec![amend(key, evidence, evidence), set("new", &[1], &[])],
        vec![amend(key, latest, evidence)],
        vec![amend(key, evidence, latest)],
    ] {
        assert!(edit(&mut k, MAIN, edits).is_err());
        assert_eq!(before, k.to_snapshot(true));
    }
    let mut late = SessionKernel::from_snapshot(before).unwrap();
    late.ingest_turn(input(MAIN, TurnRole::User, "Another message."), &EST)
        .unwrap();
    assert!(edit(&mut late, MAIN, vec![amend(key, evidence, evidence)]).is_err());
    edit(&mut k, MAIN, vec![amend(key, evidence, evidence)]).unwrap();
    let req = AmendmentRequest {
        key: key.into(),
        evidence,
        latest,
    };
    let AmendmentView::Review { text, .. } = k.amendment_evidence(MAIN, &req, 512, &EST).unwrap()
    else {
        panic!()
    };
    assert!(text.contains("Aya"));
    k.ingest_turn(input(MAIN, TurnRole::User, "Atlas base is now Ana."), &EST)
        .unwrap();
    edit(&mut k, MAIN, vec![set("atlas/base", &[1], &[])]).unwrap();
    assert_eq!(
        k.amendment_evidence(MAIN, &req, 512, &EST).unwrap(),
        AmendmentView::Recheck
    );
    assert!(edit(&mut k, MAIN, vec![amend(key, evidence, latest)]).is_err());
}

#[test]
fn amendment_bounds_and_entity_revisions_fail_closed() {
    let (mut k, spec) = condition_rule("Deploy if count >= 20.", &[1]);
    let mut previous = spec.evidence;
    let entity = EntityId::Resource("capacity".into());
    for (i, text) in ["Use 30.", "No, 40.", "Restore 20."].iter().enumerate() {
        // Each entity touch invalidates earlier evidence for that entity.
        let mut turn = input(MAIN, TurnRole::User, text);
        if i == 2 {
            turn = turn.with_entities(smallvec::SmallVec::from([entity.clone()]));
        }
        k.ingest_turn(turn, &EST).unwrap();
        if i == 0 {
            flag_for_amendment(&mut k, &spec.key);
        }
        edit(
            &mut k,
            MAIN,
            vec![amend(&spec.key, spec.evidence, previous)],
        )
        .unwrap();
        previous = k.note_offer(MAIN).unwrap().source;
    }
    let req = AmendmentRequest {
        key: spec.key,
        evidence: spec.evidence,
        latest: previous,
    };
    k.ingest_turn(input(MAIN, TurnRole::User, "Use 50."), &EST)
        .unwrap();
    let before = k.to_snapshot(true);
    assert!(edit(&mut k, MAIN, vec![amend(&req.key, req.evidence, previous)]).is_err());
    assert_eq!(before, k.to_snapshot(true));
    assert!(matches!(
        k.amendment_evidence(MAIN, &req, 512, &EST).unwrap(),
        AmendmentView::Review { .. }
    ));
    k.observe_entity(MAIN, entity).unwrap();
    assert_eq!(
        k.amendment_evidence(MAIN, &req, 512, &EST).unwrap(),
        AmendmentView::Recheck
    );
}
