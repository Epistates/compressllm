use super::*;

fn replay(rows: &[String]) -> u8 {
    rows.iter()
        .fold(Focus::GAP, |focus, row| focus.turn(row, Scoped))
        .combined()
        .now
}

#[test]
fn complete_protocol_and_hidden_replacements_match_hand_labels() {
    for case in cases::PROTOCOL {
        for (i, a) in case.earlier.iter().enumerate() {
            for (j, b) in case.later.iter().enumerate() {
                let mut rows = targets::base(pair(case.initial));
                rows.extend([a.to_string(), b.to_string()]);
                rows.extend(case.tail.iter().map(|text| text.to_string()));
                assert_eq!(replay(&rows), outcomes(case.outcomes[i][j]), "{rows:?}");
                for (k, text) in cases::REPLACEMENTS.iter().enumerate() {
                    for (slot, choice) in [(4, 0), (3, 1 + j)] {
                        let mut other = rows.clone();
                        other[slot] = text.to_string();
                        assert_eq!(
                            replay(&other),
                            outcomes(case.witnesses[choice][k]),
                            "{other:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn one_unknown_message_can_contain_multiple_edits() {
    let mut rows: Vec<_> = targets::base(pair("HH")).into_iter().map(Some).collect();
    rows.extend([None, Some("Cancel that.".into())]);
    assert_eq!(interpret(&rows, Single), unanimous(outcomes("HH")));
    assert_eq!(interpret(&rows, Scoped), [None; 4]);
    rows[3] = Some("Allow normal then allow freeze.".into());
    assert_eq!(interpret(&rows, Scoped), unanimous(outcomes("AH HA")));
}

#[test]
fn two_reversals_preserve_the_pair_only_with_a_shared_owner() {
    let mut rows = targets::base(pair("HA"));
    rows.extend(["Pick either Rook or Oak.", "Reverse both.", "Reverse both."].map(String::from));
    let quotes: Vec<_> = rows.into_iter().map(Some).collect();
    assert_eq!(interpret(&quotes, Scoped), unanimous(outcomes("HA")));
    assert_eq!(
        interpret(&quotes, Independent),
        unanimous(outcomes("AH HA"))
    );
}

#[test]
fn opaque_prose_invalidates_the_entire_turn() {
    for text in [
        "For Rook, allow normal. Actually, leave both as they were.",
        "Ignore the example “Cancel that.”",
        "For Rook, allow normal and hold freze.",
        "Do nothing. For Rook, allow normal.",
    ] {
        let mut rows = targets::base(pair("HH"));
        rows.push(text.into());
        assert_eq!(replay(&rows), ALL, "{text}");
        rows.push("For Rook, hold normal.".into());
        assert_eq!(replay(&rows), outcomes("HH HA"));
    }
}

#[test]
fn changed_hidden_turns_are_indistinguishable_after_restart() {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut rows = targets::base(pair("HH"));
    rows.extend(["Oak normal hold", "Reverse both.", "Cancel that."].map(String::from));
    let original = archive(&est, &rows);
    rows[4] = cases::REPLACEMENTS[1].into();
    let changed = archive(&est, &rows);
    assert_eq!(original[1].payload, changed[1].payload);
    assert_ne!(original[3].payload, changed[3].payload);
    assert_eq!(interpret(&events(&original[1]), Scoped), [None; 4]);
    assert_eq!(interpret(&events(&original[3]), Scoped), [Some(false); 4]);
    assert_eq!(interpret(&events(&changed[3]), Scoped), [Some(true); 4]);
}

#[test]
fn merging_reachable_states_preserves_each_future_transition() {
    let mut seen = BTreeSet::from([State::GAP]);
    let mut pending = vec![State::GAP];
    while let Some(s) = pending.pop() {
        for op in machine::ALPHABET {
            let next = s.step(op);
            if seen.insert(next) {
                pending.push(next);
            }
        }
    }
    assert_eq!(seen.len(), MACHINE.reachable);
    // These three projections determine what can be observed now, after
    // cancellation, or after adding a transaction to the current group.
    let signature = |s: State| [s.now, s.skip_last, s.step(Edit::Cancel).now];
    for &a in &seen {
        for &b in seen.range(a..) {
            for op in machine::ALPHABET.into_iter().map(Action::One).chain([
                Action::One(Edit::Other),
                Action::Pair((0, true), (1, false), Grouping::Together),
                Action::Pair((0, false), (1, true), Grouping::Ambiguous),
            ]) {
                let next = |s| signature(op.apply(s, Scoped));
                let (left, right) = (next(a), next(b));
                assert_eq!(next(a.join(b)), std::array::from_fn(|i| left[i] | right[i]));
            }
        }
    }
}
