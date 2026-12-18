//! Before a calibrator has real provider readings, the hard fit check counts the estimator's
//! worst-case upper bound. The soft compaction threshold keeps reading the plain estimate, so
//! normal text is compacted no earlier than it was.

use compressllm_core::{
    AuthorityTier, BlobKind, BranchId, DefaultHeuristicEstimator, Effect, KernelEvent,
    SensitivityTier, SessionConfig, SessionKernel, TenantKey, TokenBudget, TurnRole,
};
use smallvec::SmallVec;

fn kernel() -> SessionKernel {
    let mut cfg = SessionConfig::new(TenantKey::from_bytes([0x61; 32]));
    cfg.budget = TokenBudget::new(20_000).with_page_token_limit(256);
    SessionKernel::new(cfg).unwrap()
}

fn ingest(k: &mut SessionKernel, text: &str, ts: u64) -> Vec<Effect> {
    k.step(
        KernelEvent::IngestTurn {
            branch_id: BranchId::MAIN,
            role: TurnRole::Assistant,
            authority: AuthorityTier::Assistant,
            sensitivity: SensitivityTier::Internal,
            kind: BlobKind::TurnText,
            bytes: text.as_bytes().to_vec(),
            entities: SmallVec::new(),
            timestamp_ns: ts,
        },
        &DefaultHeuristicEstimator,
    )
    .unwrap()
    .effects
}

fn calibrate(k: &mut SessionKernel) {
    for _ in 0..3 {
        k.step(
            KernelEvent::ObserveProviderUsage {
                estimated_tokens: 1_000,
                actual_tokens: 1_000,
            },
            &DefaultHeuristicEstimator,
        )
        .unwrap();
    }
}

/// About 3,000 estimated tokens: over a third of the soft threshold's room, but well under it,
/// while the upper bound (one token per byte) would be over the soft threshold.
fn prose() -> String {
    "The quick brown fox jumps over the lazy dog. ".repeat(200)
}

#[test]
fn normal_text_is_not_compacted_earlier_before_calibration() {
    let est = DefaultHeuristicEstimator;
    for calibrated in [false, true] {
        let mut k = kernel();
        if calibrated {
            calibrate(&mut k);
        }
        let effects = ingest(&mut k, &prose(), 100);
        assert!(
            !effects
                .iter()
                .any(|e| matches!(e, Effect::RunCompactionJob(_))),
            "calibrated={calibrated}: prose under the soft threshold schedules no compaction"
        );
        let a = k.assemble(BranchId::MAIN, &est).unwrap();
        assert!(a.total_calibrated_tokens > 2_000 && a.total_calibrated_tokens < 4_000);
        assert!(
            a.history_l0
                .iter()
                .any(|b| b.text.contains("quick brown fox"))
        );
    }
}

#[test]
fn the_guard_total_is_the_upper_bound_before_calibration_and_the_estimate_after() {
    let est = DefaultHeuristicEstimator;
    let mut fresh = kernel();
    ingest(&mut fresh, &prose(), 100);
    let a = fresh.assemble(BranchId::MAIN, &est).unwrap();
    // The bound for prose is a modest step over the estimate, not a token per byte.
    assert!(a.total_guard_tokens > a.total_calibrated_tokens);
    assert!(a.total_guard_tokens * 10 <= a.total_calibrated_tokens * 15);
    assert!(a.total_guard_tokens <= a.effective_limit);

    let mut cal = kernel();
    calibrate(&mut cal);
    ingest(&mut cal, &prose(), 100);
    let b = cal.assemble(BranchId::MAIN, &est).unwrap();
    assert_eq!(b.total_guard_tokens, b.total_calibrated_tokens);
}
