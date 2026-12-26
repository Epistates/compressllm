use super::evidence::{Comparison, Origin, Record, compile, whole_run};
use super::*;

#[test]
fn same_file_test_and_count_can_exercise_opposite_branches() {
    let file = limits(0);
    let a = execute(CheckKind::Total, 1, file);
    let b = execute(CheckKind::Total, 2, file);
    assert_eq!(a.counts, b.counts);
    assert_eq!((a.read(), b.read()), (1, 2));
    for jobs in [1, 2] {
        let obs = observe(0, jobs, |v| {
            execute(CheckKind::Total, jobs, v).counts == a.counts
        });
        assert_eq!(obs.exhaustive.remaining.fixed(), jobs);
    }
    let short = execute(CheckKind::Short, 15, file);
    assert_eq!(short.read(), 15);
    let obs = observe(0, short.read(), |v| {
        execute(CheckKind::Short, 15, v).counts == short.counts
    });
    assert_eq!(obs.single, 0);
    assert_eq!(obs.exhaustive.remaining, Candidates::ALL);
    assert!(obs.early.replays < obs.exhaustive.replays);
}

#[test]
fn interacting_errors_survive_every_single_flip_check() {
    let file = 0b1100;
    for kind in [CheckKind::ByMode, CheckKind::Total] {
        let result = execute(kind, 15, limits(file));
        let obs = observe(file, result.read(), |v| {
            execute(kind, 15, v).counts == result.counts
        });
        let set = obs.exhaustive.remaining;
        assert_eq!(obs.single, 15);
        assert_eq!(set.fixed(), 0);
        assert!(set.has(0b0011));
        let east = wire(&[quote(0, [5, 5])]);
        if matches!(kind, CheckKind::ByMode) {
            assert_eq!(set.request(), Some("east"));
            assert_eq!(set.resolve("east", &east), Some(limits(0b0011)));
        } else {
            assert_eq!(set.request(), Some(""));
            // A lucky reply can still identify one state. Other replies cannot.
            assert_eq!(set.resolve("east", &wire(&[quote(0, [3, 5])])), None);
        }
    }
}

#[test]
fn replacement_severs_old_correlations_before_reading_new_values() {
    let old = Candidates::matching(|n| n == 0 || n == 15);
    let new_east = wire(&[quote(0, [5, 5])]);
    assert_eq!(old.resolve("east", &new_east), Some(limits(15)));
    let updated = old.invalidate([true, false]);
    assert_eq!(updated.request(), Some(""));
    assert_eq!(updated.resolve("east", &new_east), None);
    assert_eq!(
        updated.resolve("", &wire(&[quote(0, [5, 5]), quote(1, [3, 3])])),
        Some(limits(3))
    );
    let exact = assume(0, 15);
    assert_eq!(exact.invalidate([false, false]), exact);
    assert_eq!(exact.invalidate([true, false]), assume(0, 12));
    assert_eq!(exact.invalidate([false, true]), assume(0, 3));
    assert_eq!(exact.invalidate([true, true]), Candidates::ALL);
}

#[test]
fn missing_or_ineligible_quote_cannot_complete_a_partial_proof() {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut k = session(512);
    let padded = quote(0, [3, 3]) + &" ".repeat(1024);
    ingest(&mut k, &est, TurnRole::User, &padded);
    pressure(&mut k, &est, 1, 12);
    let restored = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    let offer = restored.recovery_offer(B, "east", 64, &est).unwrap();
    assert!(offer.text.is_empty());
    let set = assume(0, 12);
    assert_eq!(set.request(), Some("east"));
    assert_eq!(set.resolve("east", &offer.text), None);
    assert_eq!(set.resolve("", &wire(&[quote(1, [3, 3])])), None);
    assert_eq!(Candidates(0).fixed(), 0);
    assert_eq!(Candidates(0).request(), Some(""));
}

#[test]
fn every_single_round_request_is_minimal_for_its_remaining_states() {
    for bits in 0..=u16::MAX {
        let set = Candidates(bits);
        let states: Vec<_> = (0..16).filter(|&i| set.has(i)).map(limits).collect();
        let identifies = |route: usize| {
            states
                .iter()
                .all(|a| states.iter().all(|b| a == b || a[route] != b[route]))
        };
        let expected = match states.len() {
            0 => Some(""),
            1 => None,
            _ if identifies(0) => Some("east"),
            _ if identifies(1) => Some("west"),
            _ => Some(""),
        };
        assert_eq!(set.request(), expected, "{bits:016b}");
    }
}

#[test]
fn early_search_matches_brute_force_including_untouched_settings() {
    for kind in [
        CheckKind::Each,
        CheckKind::Short,
        CheckKind::Total,
        CheckKind::ByMode,
    ] {
        for jobs in 1..16 {
            for file in 0..16 {
                let result = execute(kind, jobs, limits(file));
                let obs = observe(file, result.read(), |v| {
                    execute(kind, jobs, v).counts == result.counts
                });
                assert_eq!(result.counts, audit::expected_counts(kind, jobs, file));
                let brute = Candidates::matching(|n| {
                    audit::expected_counts(kind, jobs, n) == result.counts
                });
                assert_eq!(obs.exhaustive.remaining, brute);
                assert_eq!(
                    obs.exhaustive.replays,
                    (1 << result.read().count_ones()) - 1
                );
                assert_eq!(obs.early.remaining.intersect(brute), brute);
                for changed in [[false, false], [true, false], [false, true], [true, true]] {
                    assert_eq!(
                        obs.early.remaining.invalidate(changed).request(),
                        brute.invalidate(changed).request()
                    );
                }
            }
        }
    }
}

#[test]
fn two_checks_that_need_both_sources_can_together_need_neither() {
    let file = 9;
    let check = |jobs, v| {
        execute(CheckKind::Each, jobs, v).counts
            == execute(CheckKind::Each, jobs, limits(file)).counts
    };
    let ordinary = observe(file, 5, |v| check(5, v));
    let restricted = observe(file, 10, |v| check(10, v));
    for obs in [ordinary, restricted] {
        assert_eq!(obs.exhaustive.remaining.request(), Some(""));
        assert_eq!(obs.early.replays, 0);
    }
    let prior = ordinary.exhaustive.remaining;
    let combined = probe(prior, file, 10, true, |v| check(10, v));
    assert_eq!(
        combined.remaining,
        prior.intersect(restricted.exhaustive.remaining)
    );
    assert_eq!(combined.remaining.only(), Some(limits(file)));
    assert_eq!(
        combined.remaining.invalidate([false, true]).request(),
        Some("west")
    );
    let repeat = probe(prior, file, 5, false, |_| panic!("already checked"));
    assert_eq!(repeat.remaining, prior);
    assert_eq!(repeat.replays, 0);
}

fn observed(comparison: Comparison, actual: usize) -> Record {
    Record {
        fields: 1,
        rows: 8,
        actual,
        origin: Origin::Fixture(7),
        comparison,
        passed: true,
        expected: None,
    }
}

#[test]
fn a_passing_upper_bound_is_not_an_equality() {
    let mut check = observed(Comparison::AtMost, 2);
    assert_eq!(compile(&[check], 7), Candidates::ALL);
    check.actual = 3;
    assert_eq!(compile(&[check], 7), assume(0, 1));
    check.passed = false;
    assert_eq!(compile(&[check], 7), assume(1, 1));
    check.expected = Some(3); // Impossible. A reported 3 <= 3 cannot fail.
    assert_eq!(compile(&[check], 7).request(), Some(""));
    check.expected = Some(2);
    assert_eq!(compile(&[check], 7), assume(1, 1));
}

#[test]
fn passing_counts_need_independent_current_provenance() {
    let mut check = observed(Comparison::Equal, 2);
    check.expected = Some(2);
    assert_eq!(compile(&[check], 7), assume(1, 1));
    assert_eq!(compile(&[check], 8), Candidates::ALL);
    for origin in [Origin::Unknown, Origin::Proposal, Origin::Constant] {
        assert_eq!(compile(&[Record { origin, ..check }], 7), Candidates::ALL);
    }
    assert_eq!(compile(&[], 7), Candidates::ALL);
    assert_eq!(whole_run(&[], 7, false), Candidates::ALL);
    let unrelated = Record {
        fields: 2,
        origin: Origin::Unknown,
        passed: false,
        ..check
    };
    assert_eq!(whole_run(&[check, unrelated], 7, false), Candidates::ALL);
    assert_eq!(compile(&[check, unrelated], 7), assume(1, 1));
}
