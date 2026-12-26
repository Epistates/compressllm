use super::*;
use std::sync::LazyLock;

static PLAN: LazyLock<Planner> = LazyLock::new(Planner::compile);

fn stalled_case() -> [Option<Edit>; 8] {
    use Edit::*;
    [
        Some(Set(0, false)),
        Some(Set(1, true)),
        Some(Keep),
        None,
        Some(Keep),
        None,
        None,
        Some(Cancel),
    ]
}

#[test]
fn a_pair_can_help_even_when_every_single_read_is_useless() {
    let ops = stalled_case();
    let support = sweep::reference(&ops, [3, 5, 6]);
    let [newest, repeat, fixed, adaptive, guarded, fallback] = policies(&PLAN, &ops, [true; 3], 2);
    assert!(repeat.first.is_none());
    assert_eq!(adaptive, fallback);
    let mut totals = [0; 4];
    for full in completions() {
        for i in 0..3 {
            assert_eq!(support[key(partial(full, 1 << i))], 0);
        }
        let masks =
            [newest, fixed, adaptive, guarded].map(|tree| support[key(tree.play(|i| full[i]))]);
        assert_eq!(masks[0] & !masks[3], 0);
        for (n, mask) in totals.iter_mut().zip(masks) {
            *n += mask.count_ones();
        }
    }
    assert_eq!(totals, [180, 972, 1152, 1152]);
}

#[test]
fn no_ineligible_or_duplicate_reads_even_if_the_first_quote_is_inert() {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    for bits in 0..8 {
        let mut rows = base([false, true]);
        rows.extend([OTHER, KEEP, CHANGES[3], CHANGES[0], CANCEL].map(str::to_owned));
        let deferred = [3, 5, 6];
        let expected = std::array::from_fn(|i| bits & (1 << i) != 0);
        for (i, allowed) in deferred.into_iter().zip(expected) {
            if !allowed {
                rows[i].push_str(&" ".repeat(1024));
            }
        }
        let archive = Archive::prepare(&est, &rows, deferred);
        assert_eq!(archive.eligible, expected);
        let budget = (6 - archive.history.reads).min(2);
        for tree in archive_policies(&PLAN, &archive) {
            for full in completions() {
                let mut opened = 0;
                tree.play(|i| {
                    assert!(expected[i]);
                    opened += 1;
                    full[i]
                });
                assert!(opened <= budget);
            }
            let row = observe(&archive, tree);
            assert!(row.opened <= budget);
            for (answer, gold) in row.answers.into_iter().zip(unanimous(truth(&rows))) {
                assert!(answer.is_none() || answer == gold);
            }
        }
    }
}

// Check the optimizer independently by scoring all 1 + 3 * 3^9 trees.
// Each first reply permits stopping or reading either remaining source.
#[test]
fn optimum_matches_full_tree_enumeration() {
    use Edit::*;
    type Rank = (u32, u32, std::cmp::Reverse<usize>);
    for (ops, holes) in [
        (stalled_case(), [3, 5, 6]),
        (
            [
                Some(Set(0, false)),
                Some(Set(1, true)),
                Some(Keep),
                None,
                None,
                None,
                Some(Cancel),
                Some(Other),
            ],
            [3, 4, 5],
        ),
    ] {
        let support = sweep::reference(&ops, holes);
        let [newest, _, fixed, adaptive, guarded, _] = policies(&PLAN, &ops, [true; 3], 2);
        let mut required = [0; RADIX.pow(3)];
        for full in completions() {
            let need = support[key(newest.play(|i| full[i]))];
            for keep in 0..PARTIAL_SETS {
                required[key(partial(full, keep))] |= need;
            }
        }
        let evaluate = |tree: Tree| -> (Rank, bool) {
            let (mut min, mut sum, mut reads, mut safe) = (4, 0, 0, true);
            for first in 0..REPLIES {
                for second in 0..REPLIES {
                    let mut leaf = EMPTY;
                    if let Some(i) = tree.first {
                        leaf[i] = first;
                        reads += 1;
                        if let Some(j) = tree.second[first] {
                            leaf[j] = second;
                            reads += 1;
                        }
                    }
                    let mask = support[key(leaf)];
                    min = min.min(mask.count_ones());
                    sum += mask.count_ones();
                    safe &= required[key(leaf)] & !mask == 0;
                }
            }
            ((min, sum, std::cmp::Reverse(reads)), safe)
        };
        let mut best = [None; 3];
        let mut try_tree = |tree: Tree| {
            let (rank, safe) = evaluate(tree);
            if tree.second.iter().all(|v| *v == tree.second[0]) {
                best[0] = best[0].max(Some(rank));
            }
            best[1] = best[1].max(Some(rank));
            if safe {
                best[2] = best[2].max(Some(rank));
            }
        };
        try_tree(Tree::fixed(None, None));
        for i in 0..3 {
            for mut code in 0..3usize.pow(REPLIES as u32) {
                let second = std::array::from_fn(|_| {
                    let j = code % 3;
                    code /= 3;
                    (j != i).then_some(j)
                });
                try_tree(Tree {
                    first: Some(i),
                    second,
                });
            }
        }
        assert_eq!(
            best,
            [fixed, adaptive, guarded].map(|t| Some(evaluate(t).0))
        );
        assert!(evaluate(guarded).1);
    }
}

#[test]
fn joint_planning_can_be_skipped_for_progress_or_complete_coverage() {
    use Edit::*;
    let mut ops = stalled_case();
    for end in [
        [None, Some(Keep), None, None, Some(Other)],
        [None, None, None, Some(Set(0, true)), Some(Set(1, true))],
    ] {
        ops[3..].copy_from_slice(&end);
        let repeat = policies(&PLAN, &ops, [true; 3], 2)[1];
        assert_eq!(
            fallback(&ops, repeat, || panic!("unnecessary joint planning")),
            repeat
        );
    }
}
