//! A paired history requires a different continuation after one changed event.
//! This checks visible evidence, not model accuracy.
use compressllm_compactors::Tier0Deterministic;
use compressllm_core::*;

const MAIN: BranchId = BranchId::MAIN;
const NOTES: &str = include_str!("checkout.txt");

fn replay(est: &dyn TokenEstimator, budget: u64, cap: &str, typed: bool) -> (String, usize) {
    let mut config = SessionConfig::new(TenantKey::from_bytes([8; 32]));
    config.budget = TokenBudget::new(budget)
        .with_safety_margin(0, 0)
        .with_page_token_limit(128);
    let mut k = SessionKernel::new(config).unwrap();
    for _ in 0..10 {
        k.observe_provider_usage(1000, 1000);
    }
    let initial = k.to_snapshot(false);
    k.enable_event_log();
    let tier = Tier0Deterministic::default();
    let mut jobs = 0;
    for (i, n) in NOTES.replace("3 attempts", cap).lines().enumerate() {
        let role = if typed {
            match i {
                0 | 6 | 8 | 11 => TurnRole::User,
                2 | 3 | 5 | 9 | 10 | 12 | 13 | 14 => TurnRole::Tool,
                _ => TurnRole::Assistant,
            }
        } else {
            TurnRole::Assistant
        };
        let mut queue = k
            .ingest_turn(
                TurnInput::new(
                    MAIN,
                    role,
                    BlobKind::TurnText,
                    n.as_bytes().to_vec(),
                    i as u64 + 1,
                ),
                est,
            )
            .unwrap()
            .effects;
        while let Some(effect) = queue.pop() {
            if let Effect::RunCompactionJob(j) = effect {
                jobs += 1;
                queue.extend(
                    k.complete_compaction(j.job_id, Ok(tier.compact_job_deterministic(&j)), est)
                        .unwrap()
                        .effects,
                );
            }
        }
    }
    let mut restored = SessionKernel::from_snapshot(initial).unwrap();
    restored.replay_events(k.drain_event_log(), est).unwrap();
    let p = restored.assemble(MAIN, est).unwrap();
    assert_eq!(p, k.assemble(MAIN, est).unwrap());
    assert!(p.total_guard_tokens <= budget);
    let text = p
        .system_l_pin
        .iter()
        .chain(&p.history_l3)
        .chain(&p.history_l2)
        .chain(&p.history_l1)
        .chain(&p.history_l0)
        .map(|b| b.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    (text, jobs)
}

#[test]
fn exact_fit_needs_no_roll_and_a_correction_survives_pressure() {
    #[cfg(feature = "bpe")]
    let est = TiktokenEstimator::o200k_base().unwrap();
    #[cfg(not(feature = "bpe"))]
    let est = DefaultHeuristicEstimator;
    let exact = NOTES
        .lines()
        .map(|s| est.estimate(s).estimated)
        .sum::<u64>();
    let (intact, jobs) = replay(&est, exact, "3 attempts", false);
    assert_eq!(jobs, 0, "an intact history fits");
    assert_eq!(intact, NOTES.trim_end());
    for typed in [false, true] {
        let mut missing = Vec::new();
        let mut identical = Vec::new();
        for budget in (100..=500).step_by(10) {
            let (a, _) = replay(&est, budget, "3 attempts", typed);
            let (b, _) = replay(&est, budget, "4 attempts", typed);
            if a == b {
                identical.push(budget);
            }
            if !a.contains("3 attempts") || !b.contains("4 attempts") {
                missing.push(budget);
            }
        }
        println!(
            "{} typed={typed} identical={identical:?} missing={missing:?}",
            est.id()
        );
        assert!(missing.is_empty());
    }
}
