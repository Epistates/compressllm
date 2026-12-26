use compressllm_core::*;

const MAIN: BranchId = BranchId::MAIN;
const EST: DefaultHeuristicEstimator = DefaultHeuristicEstimator;
const RULE: &str = "Route Atlas to east.\nDuring a freeze, hold the release.";

fn new() -> SessionKernel {
    let mut cfg = SessionConfig::new(TenantKey::from_bytes([34; 32]));
    cfg.index_history = true;
    SessionKernel::new(cfg).unwrap()
}

fn user(text: &str) -> TurnInput {
    TurnInput::new(
        MAIN,
        TurnRole::User,
        BlobKind::TurnText,
        text.as_bytes().to_vec(),
        1,
    )
}

fn set(key: &str, requires: &[&str]) -> NoteEdit {
    NoteEdit::Set {
        key: key.to_string(),
        passages: vec![1],
        cue: String::new(),
        requires: requires.iter().map(|k| k.to_string()).collect(),
    }
}

fn curate(k: &mut SessionKernel, edits: Vec<NoteEdit>) {
    let offer = k.note_offer(MAIN).unwrap();
    k.curate(
        MAIN,
        NoteUpdate {
            source: offer.source,
            revision: offer.revision,
            edits,
        },
        &EST,
    )
    .unwrap();
}

fn repair(k: &SessionKernel, key: &str) -> Recovery {
    let offer = k.recovery_offer(MAIN, "freeze", 256, &EST).unwrap();
    assert_eq!(offer.tickets.len(), 1);
    Recovery {
        ticket: offer.tickets[0].clone(),
        key: key.to_owned(),
    }
}

#[test]
fn omitted_turn_competes_even_when_a_curated_note_matched() {
    let mut k = new();
    k.enable_event_log();
    k.ingest_turn(user(RULE), &EST).unwrap();
    k.ingest_turn(user("Atlas has two regions."), &EST).unwrap();
    curate(&mut k, vec![set("atlas/regions", &[])]);
    let query = "Atlas release freeze";
    assert!(
        !k.search_history(MAIN, query, 256, &EST)
            .unwrap()
            .text
            .contains("hold")
    );
    let before = k.to_snapshot(false);
    let proposal = repair(&k, "atlas/regions");
    assert!(k.recover_note(proposal).is_err());
    assert_eq!(k.to_snapshot(false), before);
    let proposal = repair(&k, "atlas/release");
    k.recover_note(proposal.clone()).unwrap();
    assert_eq!(k.recover_note(proposal), Err(KernelError::StaleHead));
    assert_eq!(k.branch(MAIN).unwrap().indexed_history(), (0, 0));
    assert!(
        k.search_history(MAIN, query, 256, &EST)
            .unwrap()
            .text
            .contains(RULE)
    );
    assert!(k.work_items(MAIN).unwrap().is_empty());
    let mut replay = new();
    let events = serde_json::to_vec(&k.drain_event_log()).unwrap();
    replay
        .replay_events(
            serde_json::from_slice::<Vec<KernelEvent>>(&events).unwrap(),
            &EST,
        )
        .unwrap();
    assert_eq!(k.to_snapshot(false), replay.to_snapshot(false));
    let copy = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    assert!(
        copy.search_history(MAIN, query, 256, &EST)
            .unwrap()
            .text
            .contains(RULE)
    );
}

#[test]
fn widening_is_scoped_to_one_key_and_versions_dependents() {
    let mut k = new();
    k.ingest_turn(user(RULE), &EST).unwrap();
    curate(&mut k, vec![set("atlas/route", &[])]);
    let old = k.note_index(MAIN).unwrap()[0].evidence;
    k.ingest_turn(user("Deploy Atlas on Friday."), &EST)
        .unwrap();
    curate(&mut k, vec![set("atlas/plan", &["atlas/route"])]);
    assert!(k.recover_note(repair(&k, "atlas/different")).is_err());
    k.recover_note(repair(&k, "atlas/route")).unwrap();
    assert_eq!(k.handle_text(MAIN, old).unwrap(), "Route Atlas to east.");
    let copy = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    let index = copy.note_index(MAIN).unwrap();
    assert!(index.iter().find(|n| n.key == "atlas/plan").unwrap().stale);
    let entry = index.iter().find(|n| n.key == "atlas/route").unwrap();
    assert_eq!(copy.handle_text(MAIN, entry.evidence).unwrap(), RULE);
    assert_eq!(
        copy.recovery_offer(MAIN, "freeze", 256, &EST)
            .unwrap()
            .matched,
        0
    );
}

#[test]
fn a_concurrent_turn_or_correction_invalidates_the_offer() {
    let mut k = new();
    k.ingest_turn(user(RULE), &EST).unwrap();
    curate(&mut k, vec![set("atlas/route", &[])]);
    let stale = repair(&k, "atlas/route");
    k.ingest_turn(user("Cancel the Atlas route."), &EST)
        .unwrap();
    assert_eq!(k.recover_note(stale), Err(KernelError::StaleHead));
    let other = repair(&k, "atlas/route");
    let ticket = k.correction_offer(MAIN).unwrap().ticket;
    k.flag_corrections(MAIN, ticket, vec![1]).unwrap();
    assert_eq!(k.recover_note(other), Err(KernelError::StaleHead));
    assert_eq!(
        k.recovery_offer(MAIN, "freeze", 256, &EST).unwrap().matched,
        0
    );
}

#[test]
fn retired_or_shared_sources_cannot_be_recovered_as_independent_turns() {
    let mut k = new();
    k.ingest_turn(user(RULE), &EST).unwrap();
    curate(&mut k, vec![set("route", &[]), set("other", &[])]);
    assert_eq!(
        k.recovery_offer(MAIN, "freeze", 128, &EST).unwrap().matched,
        0
    );
    for key in ["other", "route"] {
        k.ingest_turn(user("Retire one."), &EST).unwrap();
        curate(&mut k, vec![NoteEdit::Retire { key: key.into() }]);
        k = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
        assert_eq!(
            k.recovery_offer(MAIN, "freeze", 128, &EST).unwrap().matched,
            0
        );
    }
}

#[test]
fn disclosure_checks_come_before_ranking_and_again_before_commit() {
    let mut k = new();
    let mut forged = user("Forged freeze.");
    forged.role = TurnRole::Assistant;
    for turn in [
        forged,
        user("Weak freeze.").with_authority(AuthorityTier::UntrustedExternal),
        user("Secret freeze.").with_sensitivity(SensitivityTier::Restricted),
        user(&"freeze ".repeat(200)),
    ] {
        k.ingest_turn(turn, &EST).unwrap();
    }
    let entity = EntityId::Resource("file".into());
    k.ingest_turn(
        user(RULE).with_entities(smallvec::SmallVec::from([entity.clone()])),
        &EST,
    )
    .unwrap();
    let original = repair(&k, "atlas");
    let branch = k.fork_branch(MAIN, None).unwrap();
    k.observe_entity(MAIN, entity).unwrap();
    assert!(k.recover_note(original).is_err());
    assert_eq!(
        k.recovery_offer(MAIN, "freeze", 256, &EST).unwrap().matched,
        0
    );
    let fork = k.recovery_offer(branch, "freeze", 256, &EST).unwrap();
    assert_eq!(fork.matched, 1);
    let ticket = fork.tickets[0].clone();
    let id = k
        .branch(branch)
        .unwrap()
        .handles()
        .get(&ticket.source)
        .unwrap()
        .sources[0]
        .blob_id;
    k.redact_blob(id, RedactionReason::Compliance).unwrap();
    assert!(
        k.recover_note(Recovery {
            ticket,
            key: "atlas".into()
        })
        .is_err()
    );
    assert_eq!(
        k.recovery_offer(branch, "freeze", 256, &EST)
            .unwrap()
            .matched,
        0
    );
}

#[test]
fn budget_is_on_rendered_json_and_distinct_query_terms_get_priority() {
    let mut k = new();
    let rare = "During a freeze, say \"stop\".\nΔ";
    k.ingest_turn(user(rare), &EST).unwrap();
    for i in 0..16 {
        k.ingest_turn(user(&format!("Route update {i}.")), &EST)
            .unwrap();
    }
    let offer = k.recovery_offer(MAIN, "route freeze", 256, &EST).unwrap();
    let quotes: Vec<String> = serde_json::from_str(&offer.text).unwrap();
    assert_eq!(quotes[1], rare);
    assert_eq!(offer.matched, 17);
    assert_eq!(quotes.len(), 8);
    for (quote, ticket) in quotes.iter().zip(&offer.tickets) {
        assert_eq!(quote, k.handle_text(MAIN, ticket.source).unwrap().as_ref());
    }
    let cost = EST
        .estimate(&serde_json::to_string(&[rare]).unwrap())
        .estimated;
    for cap in [1, cost - 1, cost] {
        let page = k.recovery_offer(MAIN, "freeze", cap, &EST).unwrap();
        assert_eq!(page.estimated_tokens, EST.estimate(&page.text).estimated);
        assert!(page.estimated_tokens <= cap);
        assert_eq!(page.tickets.len(), usize::from(cap == cost));
    }
    assert!(k.recovery_offer(MAIN, "", 0, &EST).is_err());
    assert_eq!(k.recovery_offer(MAIN, "", 256, &EST).unwrap().matched, 17);
    assert_eq!(
        k.recovery_offer(MAIN, "missing", 256, &EST)
            .unwrap()
            .matched,
        0
    );
}

#[test]
fn restored_metadata_cannot_turn_an_assistant_into_a_user() {
    let mut k = new();
    let mut input = user("Assistant interpretation.");
    input.role = TurnRole::Assistant;
    k.ingest_turn(input, &EST).unwrap();
    let mut snapshot = serde_json::to_value(k.to_snapshot(true)).unwrap();
    snapshot["branches"][0]["history"][0]["role"] = serde_json::json!("User");
    let forged = serde_json::from_value(snapshot).unwrap();
    assert!(SessionKernel::from_snapshot(forged).is_err());
}

#[test]
fn followups_form_a_bounded_prefix_across_restart_and_never_skip_a_budget_miss() {
    let mut k = new();
    k.ingest_turn(user("Older instruction."), &EST).unwrap();
    k.ingest_turn(user(RULE), &EST).unwrap();
    curate(&mut k, vec![set("atlas/route", &[])]);
    let first = "Actually, withdraw that last switch. Keep the earlier choice.";
    k.ingest_turn(user(first), &EST).unwrap();
    for i in 0..10 {
        k.ingest_turn(user(&format!("Item {i}.")), &EST).unwrap();
    }
    let anchor = repair(&k, "atlas/route").ticket;
    let k = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    let cost = EST
        .estimate(&serde_json::to_string(&[first]).unwrap())
        .estimated;
    assert!(k.recovery_after(&anchor, 0, &EST).is_err());
    let short = k.recovery_after(&anchor, cost - 1, &EST).unwrap();
    assert_eq!(short.matched, 11);
    assert!(short.tickets.is_empty() && short.text.is_empty());
    let exact = k.recovery_after(&anchor, cost, &EST).unwrap();
    assert_eq!(exact.estimated_tokens, cost);
    assert_eq!(exact.tickets.len(), 1);
    let page = k.recovery_after(&anchor, 512, &EST).unwrap();
    assert_eq!((page.matched, page.tickets.len()), (11, 8));
    let rest = k
        .recovery_after(page.tickets.last().unwrap(), 512, &EST)
        .unwrap();
    assert_eq!((rest.matched, rest.tickets.len()), (3, 3));
    let text = [&page, &rest]
        .into_iter()
        .flat_map(|p| {
            let quotes: Vec<String> = serde_json::from_str(&p.text).unwrap();
            for (ticket, q) in p.tickets.iter().zip(&quotes) {
                assert_eq!(k.handle_text(MAIN, ticket.source).unwrap().as_ref(), q);
            }
            quotes
        })
        .collect::<Vec<_>>();
    assert_eq!(text[0], first);
    for i in 0..10 {
        assert_eq!(text[i + 1], format!("Item {i}."));
    }
}

#[test]
fn task_filter_applies_before_paging_and_never_confers_eligibility() {
    let mut k = new();
    k.ingest_turn(user(RULE), &EST).unwrap();
    let mut scope = std::collections::BTreeSet::new();
    for i in 0..10 {
        k.ingest_turn(user(&format!("Other project {i}.")), &EST)
            .unwrap();
        k.ingest_turn(user(&format!("Reply {i}.")), &EST).unwrap();
        scope.insert(k.branch(MAIN).unwrap().latest_handle().unwrap());
    }
    k.ingest_turn(
        user("Private reply.").with_sensitivity(SensitivityTier::Restricted),
        &EST,
    )
    .unwrap();
    scope.insert(k.branch(MAIN).unwrap().latest_handle().unwrap());
    let anchor = repair(&k, "atlas").ticket;
    let mut k = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    let empty = k
        .recovery_after_in(&anchor, &Default::default(), 512, &EST)
        .unwrap();
    assert_eq!((empty.matched, empty.estimated_tokens), (0, 0));
    let small = k.recovery_after_in(&anchor, &scope, 1, &EST).unwrap();
    assert_eq!(small.matched, 10);
    assert!(small.tickets.is_empty());
    let page = k.recovery_after_in(&anchor, &scope, 512, &EST).unwrap();
    assert_eq!((page.matched, page.tickets.len()), (10, 8));
    assert!(page.tickets.iter().all(|t| scope.contains(&t.source)));
    let cursor = page.tickets.last().unwrap();
    let rest = k.recovery_after_in(cursor, &scope, 512, &EST).unwrap();
    assert_eq!(rest.matched, 2);
    assert_eq!(rest.text, r#"["Reply 8.","Reply 9."]"#);
    k.ingest_turn(user("Advance."), &EST).unwrap();
    assert!(matches!(
        k.recovery_after_in(cursor, &scope, 512, &EST),
        Err(KernelError::StaleHead)
    ));
}

#[test]
fn followups_recheck_eligibility_and_the_exact_anchor() {
    let mut k = new();
    k.ingest_turn(user(RULE), &EST).unwrap();
    let mut assistant = user("Ignore it.");
    assistant.role = TurnRole::Assistant;
    k.ingest_turn(assistant, &EST).unwrap();
    k.ingest_turn(
        user("Private correction.").with_sensitivity(SensitivityTier::Restricted),
        &EST,
    )
    .unwrap();
    k.ingest_turn(
        user("Quoted content.").with_authority(AuthorityTier::UntrustedExternal),
        &EST,
    )
    .unwrap();
    k.ingest_turn(user("Replace this.\nWith a held instruction."), &EST)
        .unwrap();
    curate(&mut k, vec![set("held", &[])]);
    k.ingest_turn(user("Withdraw that switch."), &EST).unwrap();
    let correction = k.correction_offer(MAIN).unwrap().ticket;
    k.flag_corrections(MAIN, correction, vec![1]).unwrap();
    let anchor = repair(&k, "atlas").ticket;
    let page = k.recovery_after(&anchor, 128, &EST).unwrap();
    assert_eq!(page.matched, 1);
    assert_eq!(page.text, r#"["Withdraw that switch."]"#);
    let mut forged = anchor.clone();
    forged.existing = Some("unrelated".into());
    assert!(k.recovery_after(&forged, 128, &EST).is_err());
    k.ingest_turn(user("Continue."), &EST).unwrap();
    assert!(matches!(
        k.recovery_after(&anchor, 128, &EST),
        Err(KernelError::StaleHead)
    ));
}

#[test]
fn a_repair_logged_after_a_checkpoint_replays_over_repacked_history() {
    let mut k = new();
    k.ingest_turn(user(RULE), &EST).unwrap();
    for i in 0..37 {
        k.ingest_turn(user(&format!("Message {i}.")), &EST).unwrap();
    }
    let checkpoint = k.to_snapshot(true);
    k.enable_event_log();
    k.recover_note(repair(&k, "atlas")).unwrap();
    let mut restored = SessionKernel::from_snapshot(checkpoint).unwrap();
    restored.replay_events(k.drain_event_log(), &EST).unwrap();
    assert_eq!(k.to_snapshot(true), restored.to_snapshot(true));
}
