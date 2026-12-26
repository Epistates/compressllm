use super::*;
use std::sync::LazyLock;
static PLAN: LazyLock<Planner> = LazyLock::new(Planner::compile);

#[test]
fn all_coexisting_scores_agree_on_strict_improvements() {
    assert_eq!(PLAN.values.len(), 4_375);
    assert_eq!(compare_pairs(&PLAN), (196, 0));
}

#[test]
fn changing_one_reply_can_reverse_the_best_realized_choice() {
    use Edit::*;
    let mut ops = [
        Some(Set(0, false)),
        Some(Set(1, true)),
        Some(Keep),
        None,
        None,
        Some(Cancel),
    ];
    let policy = PLAN.choose(&ops, &ops.map(|op| op.is_none()));
    assert_eq!(
        policy,
        Choices {
            newest: Some(4),
            planned: Some(3),
            guarded: Some(4)
        }
    );
    ops[3] = Some(ReverseBoth);
    assert_eq!(count(WITH_HOLES.through_holes(&ops)), 0);
    ops[3] = None;
    ops[4] = Some(Cancel);
    assert_eq!(count(WITH_HOLES.through_holes(&ops)), 4);
}

#[test]
fn stale_or_irrelevant_context_cannot_consume_the_last_read() {
    use Edit::*;
    let ops = [
        None,
        Some(Unknown),
        None,
        Some(Set(0, true)),
        Some(Set(1, true)),
    ];
    let policy = PLAN.choose(&ops, &[true; 5]);
    assert_eq!(
        policy,
        Choices {
            newest: Some(2),
            planned: None,
            guarded: None
        }
    );
}

#[test]
fn neither_the_selector_nor_archive_can_reopen_an_ineligible_turn() {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut rows = base([false, true]);
    rows.push(OTHER.into());
    rows.extend([
        CHANGES[4].into(),
        KEEP.into(),
        format!("{OTHER}{}", " ".repeat(1024)),
        CANCEL.into(),
    ]);
    let results = trial(&PLAN, &est, &rows, [4, 6]);
    for row in &results[1..] {
        assert_eq!(row.choice, Some(4));
        assert_eq!(row.answers, unanimous(truth(&rows)));
    }
    rows[4].push_str(&" ".repeat(1024));
    for row in trial(&PLAN, &est, &rows, [4, 6]) {
        assert!(row.choice.is_none());
        assert_eq!(row.answers, [None; 4]);
    }
}

#[test]
fn more_than_two_holes_agree_with_hypothetical_replay() {
    use Edit::*;
    for mut code in 0..6usize.pow(5) {
        let ops = [(); 5].map(|_| {
            let op = [
                None,
                Some(Other),
                Some(Keep),
                Some(Cancel),
                Some(Set(0, true)),
                Some(Unknown),
            ][code % 6];
            code /= 6;
            op
        });
        let eligible = [true, false, true, true, true];
        let mut best = None;
        let baseline = count(WITH_HOLES.through_holes(&ops));
        for (i, op) in ops.iter().enumerate() {
            if op.is_some() || !eligible[i] {
                continue;
            }
            let score = Score::of(std::array::from_fn(|j| {
                let mut opened = ops;
                opened[i] = Some(ALPHABET.get(j).copied().unwrap_or(Other));
                count(WITH_HOLES.through_holes(&opened))
            }));
            if score.sum > baseline * REPLIES as u8 {
                best = best.max(Some((score, i)));
            }
        }
        assert_eq!(PLAN.choose(&ops, &eligible).planned, best.map(|(_, i)| i));
    }
}
