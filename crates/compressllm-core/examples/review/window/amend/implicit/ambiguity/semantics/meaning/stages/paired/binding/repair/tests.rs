use super::*;

#[test]
fn one_count_and_one_branch_faults_have_exactly_the_enumerated_causes() {
    let mut causes = BTreeMap::<_, BTreeSet<_>>::new();
    for old in 0..16 {
        for (kind, counts) in perturb(old) {
            if kind != "double" {
                causes.entry(counts).or_default().insert(old);
            }
        }
    }
    for n in 0u32..81 {
        let counts = std::array::from_fn(|i| n / 3u32.pow(i as u32) % 3);
        for slot in 0..4 {
            for visible in [15, 15 ^ (1 << slot)] {
                let expected: BTreeSet<u8> = causes
                    .get(&counts)
                    .into_iter()
                    .flatten()
                    .flat_map(|&old| [old & visible, (old ^ (1 << slot)) & visible])
                    .collect();
                assert_eq!(
                    worlds(counts, slot, visible),
                    expected.into_iter().collect::<Vec<_>>()
                );
            }
        }
    }
}

#[test]
fn inaccessible_replacements_share_the_same_observation_and_cannot_restore_old_rules() {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let lang = LANGUAGES[0];
    let hidden = [0, 1].map(|b| lookup::source_pair(&est, &lang.rows(0, 1, b, true)));
    assert_eq!(hidden[0], hidden[1]);
    assert!(hidden[0][1].is_none());
    assert_eq!(
        lang.parse(&hidden[0]).unwrap().values,
        [Some(0), None, Some(0), Some(0)]
    );
    let mut rows = lang.rows(0, 1, 1, false).map(Some);
    assert_eq!(lang.parse(&rows).unwrap().values[1], Some(1));
    for invalid in [
        lang.clause(1, 0),
        lang.rows(0, 2, 0, false)[1].clone(),
        "Leave the schedule as written.".into(),
    ] {
        rows[1] = Some(invalid);
        assert_eq!(lang.parse(&rows).unwrap().values[1], None);
    }
}

#[test]
fn cheapest_certificate_matches_brute_force_including_all_future_decisions() {
    let v = Verifier::new();
    let mut d = Decisions {
        v: &v,
        same: BTreeMap::new(),
    };
    let est = TiktokenEstimator::cl100k_base().unwrap();
    for lang in LANGUAGES {
        let prices = lang.prices(&est);
        for first in v.codes.keys().filter_map(|c| c.strip_prefix("rook.")) {
            let states: [States; 16] =
                std::array::from_fn(|i| v.evaluate(&readings(first, lang.actions, i as u8)));
            for available in [15, 14, 13, 11, 7] {
                // Rebuild the union for every subset directly, without
                // reference to the planner's pairwise conflict set.
                let replay = |observed: u8, mask: u8| {
                    (0u8..16)
                        .filter(|w| (w ^ observed) & mask == 0)
                        .map(|w| states[w as usize])
                        .reduce(combined)
                        .unwrap()
                };
                let visible = std::array::from_fn(|t| replay(t as u8, available));
                let classes = std::array::from_fn(|i| {
                    (0..i)
                        .find(|&j| d.equivalent(visible[i], visible[j]))
                        .unwrap_or(i)
                });
                let problem = Problem {
                    classes: &classes,
                    prices: &prices,
                };
                for observed in (0..16).filter(|w| w & !available == 0) {
                    let [_, shown] = d.select(&problem, &visible, observed, available);
                    let expected = (0u8..16)
                        .filter(|mask| {
                            mask & !available == 0
                                && d.equivalent(replay(observed, *mask), visible[observed as usize])
                        })
                        .min_by_key(|&mask| {
                            (plan::cost(&prices, mask, observed), mask.count_ones())
                        });
                    assert_eq!(Some(shown), expected);
                }
            }
        }
    }
}

#[test]
fn adaptive_paths_match_the_full_class_without_exceeding_fixed_cost() {
    // The first clause determines which other clause will matter.
    let classes = std::array::from_fn(|w| if w & 1 == 0 { w >> 1 & 1 } else { w >> 2 & 1 });
    let prices = [[1, 2], [2, 3], [4, 2], [1, 1]];
    let p = Problem {
        classes: &classes,
        prices: &prices,
    };
    let worlds: Vec<_> = (0..16).collect();
    for preferred in [vec![], vec![0, 2, 7], vec![14, 15]] {
        let plan = p.prioritize(worlds.clone(), &preferred);
        assert_eq!(plan.batch, 7);
        for &w in &worlds {
            let (used, remaining) = plan.run(true, |i| Some(bit(w, i)));
            assert_eq!(used, if w & 1 == 0 { 3 } else { 5 });
            assert!(remaining.contains(&w));
            assert!(
                remaining
                    .iter()
                    .all(|&r| classes[r as usize] == classes[w as usize])
            );
            assert!(plan::cost(&prices, used, w) <= plan::cost(&prices, plan.batch, w));
        }
        assert_eq!(plan.run(true, |_| None), (0, worlds.clone()));
        assert_eq!(plan.run(true, |_| Some(2)), (0, worlds.clone()));
    }
}
