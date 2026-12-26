use super::*;
use std::sync::OnceLock;

fn est() -> &'static TiktokenEstimator {
    static EST: OnceLock<TiktokenEstimator> = OnceLock::new();
    EST.get_or_init(|| TiktokenEstimator::cl100k_base().unwrap())
}

#[test]
fn identical_failure_can_require_opposite_repairs() {
    let initial = limits(0);
    let wrong = prepare(est(), initial, 0, limits(1), Fixture::Current, false);
    let broken = prepare(est(), initial, 0, initial, Fixture::BrokenTest, false);
    assert_eq!(wrong.proposal, broken.proposal);
    assert_eq!(wrong.report, broken.report);
    assert_eq!(wrong.report.result, ResultCode::SizeMismatch);
    for trial in [&wrong, &broken] {
        let (fixed, cost) = trial.review(est(), Policy::Target, 0);
        assert_eq!(fixed, trial.truth);
        assert_eq!(cost.reads, 1);
        let (_, random) = trial.review(est(), Policy::Random, 1);
        assert_eq!(cost.total(), random.total());
        assert_eq!(trial.review(est(), Policy::Retry, 0).0, limits(1));
    }
}

#[test]
fn same_report_and_ineligible_sources_force_the_same_choice() {
    let initial = limits(0);
    let wrong = prepare(est(), initial, 0, limits(1), Fixture::Current, true);
    let broken = prepare(est(), initial, 0, initial, Fixture::BrokenTest, true);
    for policy in Policy::ALL {
        let (a, first) = wrong.review(est(), policy, 0);
        let (b, second) = broken.review(est(), policy, 0);
        assert_eq!(a, b);
        assert_eq!(first.total(), second.total());
        assert_eq!(first.quotes, 0);
        assert_eq!(first.reads, first.blocked);
    }
}

#[test]
fn stale_build_needs_a_retest_and_an_outage_identifies_no_field() {
    for fixture in [Fixture::StaleBuild, Fixture::Outage] {
        let trial = prepare(est(), limits(0), 1, limits(0), fixture, false);
        assert_ne!(trial.report.result, ResultCode::Pass);
        if fixture == Fixture::StaleBuild {
            assert_ne!(trial.report.tested, trial.proposal);
            assert_eq!(
                trial.check.execute(&trial.kernel, trial.proposal).result,
                ResultCode::Pass
            );
        }
        assert_eq!(trial.review(est(), Policy::Target, 0).1.reads, 0);
        let (retried, cost) = trial.review(est(), Policy::Retry, 0);
        assert_eq!(retried, limits(0));
        assert_eq!(cost.retries, 1);
    }
}

#[test]
fn passing_one_check_does_not_establish_the_exception() {
    let initial = limits(15);
    let truth = limits(13);
    let trial = prepare(est(), initial, 0, truth, Fixture::Current, false);
    assert_eq!(trial.report.result, ResultCode::Pass);
    assert_eq!(trial.review(est(), Policy::Target, 0).0, initial);
    assert_eq!(trial.review(est(), Policy::Direct, 0).0, truth);
    let next = trial.continue_from(est(), initial);
    let mut totals = Totals::default();
    for future in &next {
        totals.record(initial, initial, truth, future, &Cost::default());
    }
    // Only the explicit revision of the incorrect field rescues this patch.
    assert_eq!((totals.next_bad, totals.over, totals.recovered), (4, 4, 0));
}

#[test]
fn independent_amendments_preserve_the_repaired_patch_after_restart() {
    let trial = prepare(est(), limits(0), 0, limits(3), Fixture::Current, false);
    let (repaired, _) = trial.review(est(), Policy::Target, 0);
    assert_eq!(repaired, limits(3));
    let next = trial.continue_from(est(), repaired);
    assert_eq!(
        next.map(|c| c.actual),
        [
            [[5, 5], [3, 3]],
            [[7, 5], [3, 3]],
            [[5, 9], [3, 3]],
            [[5, 5], [9, 3]],
            [[5, 5], [3, 7]],
        ]
    );
    assert_eq!(current(&trial.kernel), limits(0));
}

#[test]
fn conflicting_or_misrouted_replies_cannot_change_an_unrelated_rule() {
    let report = Report {
        route: 0,
        tested: 1,
        result: ResultCode::SizeMismatch,
    };
    let repaired = repair(
        Policy::Target,
        1,
        limits(0),
        report,
        0,
        || unreachable!(),
        |_| wire(&[quote(0, [3, 5]), quote(0, [5, 3]), quote(1, [5, 5])]),
    );
    assert_eq!(repaired, limits(0));
}

#[test]
fn budget_matched_targeting_changes_sign_with_the_test() {
    // One proposed configuration, every position for its one error.
    // Both next destinations and both possible random reads are scored.
    for (fixture, target_bad, random_bad) in
        [(Fixture::Current, 24, 28), (Fixture::BrokenTest, 24, 20)]
    {
        let mut totals = Results::new();
        for i in 0..4 {
            prepare(est(), limits(0), 0, limits(1 << i), fixture, false)
                .compare(est(), &mut totals);
        }
        let target = &totals[&(Some(1), Policy::Target)];
        let random = &totals[&(Some(1), Policy::Random)];
        assert_eq!(
            (target.trials, target.next_bad, random.next_bad),
            (40, target_bad, random_bad)
        );
        assert_eq!(target.cost.total(), random.cost.total());
        assert_eq!(totals[&(Some(1), Policy::Direct)].next_bad, 0);
    }
}
