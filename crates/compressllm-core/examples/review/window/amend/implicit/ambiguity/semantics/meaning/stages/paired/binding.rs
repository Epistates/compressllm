//! Can perfect pairwise counts stand in for a project-conditioned action?
//! The synthetic table has one second action for each ordered project pair.
use super::*;
pub(crate) mod repair;

type Branches<'a> = [&'a str; 2];

// Each row and column contains two cells. The count of the other action
// is implicit. All four project pairs are present once in every table.
fn margins(table: u8) -> [u32; 4] {
    [3, 12, 5, 10].map(|axis| (table & axis).count_ones())
}

fn readings(first: &str, branches: Branches, table: u8) -> Readings {
    (0..4)
        .map(|i| Reading {
            s1: format!("{}.{first}", PROJECTS[i / 2]),
            s2: format!(
                "{}.{}",
                PROJECTS[i % 2],
                branches[((table >> i) & 1) as usize]
            ),
        })
        .collect()
}

fn quote(branches: Branches, table: u8) -> String {
    let mut text = "Choose either independently.".to_string();
    for i in 0..4 {
        text.push_str(&format!(
            "\n{} to {}, {}.",
            PROJECTS[i / 2],
            PROJECTS[i % 2],
            branches[((table >> i) & 1) as usize]
        ));
    }
    text
}

// Only an exact row of this controlled format can resolve the binding.
// Missing, repeated or unknown text supplies no evidence.
fn witness(text: &str, branches: Branches, i: usize) -> Option<u8> {
    let prefix = format!("{} to {}, ", PROJECTS[i / 2], PROJECTS[i % 2]);
    let mut matches = text.lines().filter_map(|s| s.strip_prefix(&prefix));
    let action = matches.next()?.strip_suffix('.')?;
    if matches.next().is_some() {
        return None;
    }
    branches
        .iter()
        .position(|&code| code == action)
        .map(|n| n as u8)
}

fn candidates(summary: [u32; 4]) -> Vec<u8> {
    (0u8..16).filter(|&bits| margins(bits) == summary).collect()
}

// Missing evidence preserves both alternatives. Neither the location
// to read nor the choice of candidate requires the reference table.
fn narrow(text: &str, branches: Branches, a: u8, b: u8) -> Option<u8> {
    let i = (a ^ b).trailing_zeros() as usize;
    let bit = witness(text, branches, i)?;
    Some(if (a >> i) & 1 == bit { a } else { b })
}

pub(crate) fn audit(v: &Verifier) {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let codes: Vec<_> = v
        .codes
        .keys()
        .filter_map(|c| c.strip_prefix("rook."))
        .collect();
    let mut pairs = BTreeMap::<_, Vec<_>>::new();
    for (i, &a) in codes.iter().enumerate() {
        for &b in &codes[i + 1..] {
            let grouping = a
                .strip_prefix("atomic_")
                .is_some_and(|suffix| b.strip_prefix("then_") == Some(suffix));
            pairs
                .entry(if grouping { "grouping" } else { "action" })
                .or_default()
                .push([a, b]);
        }
    }
    for (name, alternatives) in pairs {
        let mut projected = Metrics::default();
        let mut restored = Metrics::default();
        let mut reversed = Metrics::default();
        let mut ambiguous = 0;
        let mut undo = 0;
        let mut source_tokens = 0;
        for branches in alternatives {
            for &first in &codes {
                for table in 0..16 {
                    let gold = readings(first, branches, table);
                    let possible = candidates(margins(table));
                    let all = possible
                        .iter()
                        .flat_map(|&w| readings(first, branches, w))
                        .collect();
                    projected.add(v, &gold, &all, 0, 0);
                    let [a, b] = possible.as_slice() else {
                        assert_eq!(possible, [table]);
                        restored.add(v, &gold, &all, 0, 0);
                        continue;
                    };
                    ambiguous += 1;
                    let left = readings(first, branches, *a);
                    let right = readings(first, branches, *b);
                    assert_eq!(counts::encode(&left), counts::encode(&right));
                    assert_eq!(conditional::encode(&left), conditional::encode(&right));
                    let opposite = if table == *a { &right } else { &left };
                    reversed.add(v, &gold, opposite, 0, 0);
                    let answers = |r| probes(v.evaluate(r)).map(|row| row.map(unanimous));
                    let [now, later] = answers(&gold);
                    let [other, then] = answers(opposite);
                    undo += usize::from(now == other && later != then);
                    if equivalent(v, &left, &right) {
                        restored.add(v, &gold, &all, 0, 0);
                        continue;
                    }
                    let rows = recover(
                        &est,
                        [
                            format!("Pick either Rook or Oak. Apply {first}."),
                            quote(branches, table),
                        ],
                    );
                    source_tokens += est.estimate(&rows[1]).estimated;
                    let result = match narrow(&rows[1], branches, *a, *b) {
                        Some(t) if t == *a => &left,
                        Some(_) => &right,
                        None => &all,
                    };
                    assert_eq!(result, &gold);
                    restored.add(v, &gold, result, 1, 0);
                }
            }
        }
        assert_eq!(restored.errors, 0);
        assert_eq!(projected.unsupported, 0);
        assert_eq!(projected.errors, reversed.unsupported);
        assert_eq!(restored.calls, reversed.errors);
        println!(
            "binding/{name} histories={} ambiguous={} projection_errors={} now_missed={} first_exposed_by_undo={} swapped_unsupported={} checked_rows={} second_quote_tokens={source_tokens} restored_errors={}",
            projected.trials,
            ambiguous,
            projected.errors,
            projected.now.missed,
            undo,
            reversed.unsupported,
            restored.calls,
            restored.errors
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const ACTION: Branches = ["allow_normal", "hold_normal"];
    const GROUPING: Branches = ["atomic_AA", "then_AA"];

    #[test]
    fn one_distinguishing_row_completes_every_binary_table() {
        for bits in 0u8..16 {
            let possible = candidates(margins(bits));
            assert!(possible.contains(&bits));
            if possible.len() == 1 {
                continue;
            }
            assert_eq!(possible, [6, 9]);
            for i in 0..4 {
                for branches in [ACTION, GROUPING] {
                    let bit = witness(&quote(branches, bits), branches, i).unwrap();
                    let kept: Vec<_> = possible
                        .iter()
                        .copied()
                        .filter(|t| (t >> i) & 1 == bit)
                        .collect();
                    assert_eq!(kept, [bits]);
                }
            }
        }
    }

    #[test]
    fn equal_project_links_and_counts_can_hide_a_later_undo_error() {
        let v = Verifier::new();
        let mut later = 0;
        for first in v.codes.keys().filter_map(|s| s.strip_prefix("rook.")) {
            for pair in ["AA", "AH", "HA", "HH"] {
                let together = format!("atomic_{pair}");
                let separate = format!("then_{pair}");
                let branches = [together.as_str(), separate.as_str()];
                let a = readings(first, branches, 6);
                let b = readings(first, branches, 9);
                assert_eq!(counts::encode(&a), counts::encode(&b));
                assert_eq!(conditional::encode(&a), conditional::encode(&b));
                let current = |r| v.evaluate(r).map(|s| unanimous(s.now));
                assert_eq!(current(&a), current(&b));
                if !equivalent(&v, &a, &b) {
                    later += 1;
                    for bits in [6, 9] {
                        assert_eq!(narrow(&quote(branches, bits), branches, 6, 9), Some(bits));
                    }
                }
            }
        }
        assert_eq!(later, 17);
    }

    #[test]
    fn missing_or_conflicting_evidence_cannot_select_a_table() {
        for text in [
            "",
            "Rook to Oak, allow_normal.",
            "Rook to Rook, hold_normal. Extra.",
            "Rook to Rook, hold_normal.\nRook to Rook, allow_normal.",
        ] {
            assert_eq!(narrow(text, ACTION, 6, 9), None);
        }
    }
}
