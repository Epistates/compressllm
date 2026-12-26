use compressllm_core::{
    AuthorityTier, BlobKind, BranchId, ConstraintInput, DefaultHeuristicEstimator, HandleId,
    KernelError, SessionConfig, SessionKernel, TenantKey, TokenBudget, TurnInput, TurnRole,
    token::CharDivEstimator,
};

const MAIN: BranchId = BranchId::MAIN;
const EST: DefaultHeuristicEstimator = DefaultHeuristicEstimator;

fn config() -> SessionConfig {
    SessionConfig::new(TenantKey::from_bytes([7; 32]))
}

#[test]
fn pinned_rules_are_atomic_and_rejected_mutations_do_not_enter_replay() {
    let mut k = SessionKernel::new(config().with_budget(TokenBudget::new(128))).unwrap();
    k.enable_event_log();
    let pin = ConstraintInput::new(
        MAIN,
        AuthorityTier::System,
        "Never remove this constraint. ".repeat(20),
        1,
    );
    k.pin_constraint(pin, &EST).unwrap();
    assert!(matches!(
        k.assemble(MAIN, &EST),
        Err(KernelError::BudgetExceeded { .. })
    ));
    let before = k.to_snapshot(false);
    let id = k.branch(MAIN).unwrap().constraints().active_ids()[0];
    let bad = ConstraintInput::new(MAIN, AuthorityTier::User, "replacement", 2).superseding(id);
    assert!(k.pin_constraint(bad, &EST).is_err());
    assert!(
        k.untrusted_constraint_attempt(MAIN, AuthorityTier::ToolOutput, id)
            .is_err()
    );
    assert_eq!(before, k.to_snapshot(false));
    assert_eq!(k.drain_event_log().len(), 1);
}

#[test]
fn recall_repartitions_after_model_switch_without_gaps_or_duplicate_newlines() {
    let mut k =
        SessionKernel::new(config().with_budget(TokenBudget::new(4096).with_page_token_limit(32)))
            .unwrap();
    let raw = "hello\n\n## 変更 😀\r\n".repeat(16) + &"xyz".repeat(120);
    k.ingest_turn(
        TurnInput::new(
            MAIN,
            TurnRole::Tool,
            BlobKind::LogOutput,
            raw.as_bytes().to_vec(),
            1,
        ),
        &EST,
    )
    .unwrap();
    let h = HandleId::main(1);
    let switched = CharDivEstimator::new("different", 1);
    let mut out = String::new();
    for i in 1.. {
        let page = k.recall(MAIN, Some(h), None, i, &switched).unwrap();
        assert!(page.calibrated_tokens <= 32);
        let text = match page.toc {
            Some(toc) => page.content.strip_prefix(&format!("{toc}\n")).unwrap(),
            None => &page.content,
        };
        out.push_str(text);
        if page.total_pages == i {
            break;
        }
    }
    assert_eq!(out, raw);
    let last = k.recall(MAIN, Some(h), None, u32::MAX, &switched).unwrap();
    assert_eq!(last.page, last.total_pages);
}

#[test]
fn reordered_snapshot_and_duplicate_lines_are_real_changes() {
    let mut k = SessionKernel::new(config()).unwrap();
    let kind = BlobKind::CodeSnapshot {
        uri: "src/main.rs".into(),
        live_resource: true,
    };
    for text in ["a\nb\na\n", "b\na\na\n", "b\na\n"] {
        k.ingest_turn(
            TurnInput::new(
                MAIN,
                TurnRole::Tool,
                kind.clone(),
                text.as_bytes().to_vec(),
                1,
            ),
            &EST,
        )
        .unwrap();
    }
    let p = k.assemble(MAIN, &EST).unwrap();
    assert!(p.history_l0[1].text.contains("@@"));
    assert!(p.history_l0[2].text.contains("-a"));
}

#[test]
fn the_only_user_request_keeps_its_role_under_pressure() {
    let mut k = SessionKernel::new(config().with_budget(TokenBudget::new(512))).unwrap();
    let request = "Please keep this goal active. ".repeat(13);
    let report = k
        .ingest_turn(
            TurnInput::new(
                MAIN,
                TurnRole::User,
                BlobKind::TurnText,
                request.as_bytes().to_vec(),
                1,
            ),
            &EST,
        )
        .unwrap();
    assert!(
        !report
            .effects
            .iter()
            .any(|e| matches!(e, compressllm_core::Effect::RunCompactionJob(_)))
    );
    let assembled = k.assemble(MAIN, &EST).unwrap();
    assert_eq!(assembled.history_l0[0].role, TurnRole::User);
    assert_eq!(assembled.history_l0[0].text, request);
}

#[test]
fn subsequent_pages_measure_only_the_requested_chunk_and_honor_redaction() {
    use compressllm_core::{RedactionReason, TokenEstimate, TokenEstimator};
    use std::sync::atomic::{AtomicUsize, Ordering};
    struct Meter(AtomicUsize);
    impl TokenEstimator for Meter {
        fn id(&self) -> &str {
            "meter"
        }
        fn estimate(&self, text: &str) -> TokenEstimate {
            self.0.fetch_add(text.len(), Ordering::Relaxed);
            EST.estimate(text)
        }
    }
    let meter = Meter(AtomicUsize::new(0));
    let mut k = SessionKernel::new(
        config().with_budget(TokenBudget::new(32_000).with_page_token_limit(128)),
    )
    .unwrap();
    k.ingest_turn(
        TurnInput::new(
            MAIN,
            TurnRole::Tool,
            BlobKind::LogOutput,
            "hello world\n".repeat(2_000).into_bytes(),
            1,
        ),
        &EST,
    )
    .unwrap();
    let h = Some(HandleId::main(1));
    assert!(k.recall(MAIN, h, None, 1, &meter).unwrap().total_pages > 2);
    meter.0.store(0, Ordering::Relaxed);
    let next = k.recall(MAIN, h, None, 2, &meter).unwrap();
    assert_eq!(meter.0.load(Ordering::Relaxed), next.content.len());
    let blob = k.branch(MAIN).unwrap().ingested_order()[0];
    k.redact_blob(blob, RedactionReason::Compliance).unwrap();
    assert_eq!(
        k.recall(MAIN, h, None, 2, &meter).unwrap().content,
        "[REDACTED]"
    );
}
