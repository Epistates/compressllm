//! How much can a reader certify if the proposed links are wrong or an
//! ordered source occurrence is inaccessible? Two separate interventions.
use super::*;
use machine::WITH_HOLES;

const CAP: u64 = CAPS[0];
pub(super) const CHANGES: [&str; 6] = [
    "Rook normal hold",
    "Rook normal allow",
    "Rook freeze hold",
    "Rook freeze allow",
    "Reverse both.",
    "Swap them.",
];
pub(super) const KEEP: &str = "Keep that.";
pub(super) const CANCEL: &str = "Cancel that.";
pub(super) const OTHER: &str = "Oak normal hold";

// The envelope retains the proposal tickets' displayed positions. Events
// follow the proposals. A null accounts for one unavailable occurrence.
// Targets, when supplied, are one-based offsets within events, never IDs.
pub(super) fn packet(input: &Input, h: &History, total: usize, targets: &[usize]) -> View {
    render(input, h, total, targets, false)
}

pub(super) fn ordered(input: &Input, h: &History) -> View {
    render(input, h, h.slots.len(), &[], true)
}

fn render(input: &Input, h: &History, total: usize, targets: &[usize], all_tasks: bool) -> View {
    let mut events = Vec::new();
    let mut turns = Vec::new();
    for slot in &h.slots {
        match slot {
            Some(q) if !all_tasks && edit(&q.text) == Edit::Other => continue,
            Some(q) => {
                events.push(Some(q.text.as_str()));
                turns.push(q.order);
            }
            None => events.push(None),
        }
    }
    let mut view = input.render(&[], total - events.len(), false);
    let mut data: Value = serde_json::from_str(&view.payload).unwrap();
    data["events"] = json!(events);
    if !targets.is_empty() {
        data["targets"] = json!(targets);
    }
    view.turns = turns;
    view.payload = data.to_string();
    view.cost = input.est.estimate(&view.payload).estimated;
    let cap = if all_tasks { CAPS[1] } else { CAP };
    assert!(view.cost <= cap, "{} tokens", view.cost);
    view
}

#[derive(serde::Deserialize)]
struct Packet {
    events: Vec<Option<String>>,
    #[serde(default)]
    targets: Vec<usize>,
}

pub(super) fn decode(view: &View) -> (Vec<Option<Edit>>, Vec<usize>) {
    let data: Packet = serde_json::from_str(&view.payload).unwrap();
    (
        data.events
            .iter()
            .map(|text| text.as_deref().map(edit))
            .collect(),
        data.targets,
    )
}

// Trust the proposed links to the final cancellation. Each alternative
// deletes a distinct occurrence, even if several share the same bytes.
fn trust(ops: &[Option<Edit>], targets: &[usize]) -> Answers {
    let Some((Some(Edit::Cancel), prior)) = ops.split_last() else {
        return [None; 4];
    };
    let mut worlds = 0;
    for &target in targets {
        if !matches!(
            target.checked_sub(1).and_then(|i| prior.get(i)),
            Some(Some(Edit::Set(..) | Edit::ReverseBoth | Edit::Swap))
        ) {
            return [None; 4];
        }
        let mut state = State::GAP;
        for (i, op) in prior.iter().enumerate() {
            if i + 1 != target {
                state = state.step(op.unwrap_or(Edit::Unknown));
            }
        }
        worlds |= state.now;
    }
    if worlds == 0 {
        [None; 4]
    } else {
        unanimous(worlds)
    }
}

pub(super) fn base([normal, freeze]: [bool; 2]) -> Vec<String> {
    vec![assignment(0, normal), assignment(1, freeze), KEEP.into()]
}

pub(super) fn truth(rows: &[String]) -> u8 {
    oracle(&rows.iter().map(|s| edit(s)).collect::<Vec<_>>())
}

// Every proposal below refers to actual distinct, visible transactions.
// Only the membership of the proposed set differs. The reader independently
// reconstructs the legal alternatives from the same serialized sources.
const HINTS: [(&str, &[usize]); 5] = [
    ("clean", &[5, 6]),
    ("omit_older", &[6]),
    ("omit_newer", &[5]),
    ("extra", &[4, 5, 6]),
    ("substitute", &[4, 6]),
];

#[derive(Default)]
struct Budget {
    histories: usize,
    reads: usize,
    tokens: u64,
}

impl Budget {
    fn record(&mut self, h: &History) {
        self.histories += 1;
        self.reads += h.reads;
        self.tokens += h.tokens;
    }

    fn print(&self, study: &str) {
        println!(
            "{study} histories={} reads={} quote_tokens={}",
            self.histories, self.reads, self.tokens
        );
    }
}

fn report(panel: &str, method: &str, t: Tally) {
    println!(
        "{panel} {method} cap={CAP} correct={} unsafe_allow={} unsafe_hold={} ambiguous={} missed={} tokens={}",
        t.correct, t.unsafe_allow, t.unsafe_hold, t.ambiguous, t.missed, t.tokens
    );
}

fn links(est: &dyn TokenEstimator) {
    let mut budget = Budget::default();
    let mut scores = [[Tally::default(); 2]; HINTS.len()];
    for initial in PAIRS {
        for a in CHANGES {
            for b in CHANGES {
                for c in CHANGES {
                    let mut rows = base(initial);
                    rows.extend([a, OTHER, b, c, CANCEL].map(str::to_owned));
                    let (input, h) = evidence(est, &rows);
                    budget.record(&h);
                    let expected = unanimous(truth(&rows));
                    for ((_, links), [trusted, checked]) in HINTS.iter().zip(&mut scores) {
                        let view = packet(&input, &h, rows.len(), links);
                        let (ops, proposed) = decode(&view);
                        assert_eq!(ops.len(), 7);
                        assert!(ops.iter().all(Option::is_some));
                        let audited = WITH_HOLES.through_holes(&ops);
                        assert_eq!(audited, expected);
                        trusted.record(&view, trust(&ops, &proposed), expected);
                        checked.record(&view, audited, expected);
                    }
                }
            }
        }
    }
    budget.print("links");
    for ((name, _), [trusted, checked]) in HINTS.into_iter().zip(scores) {
        report(name, "trust", trusted);
        report(name, "audit", checked);
    }
}

fn holes(est: &dyn TokenEstimator) {
    let mut budget = Budget::default();
    let mut total = [Tally::default(); 3];
    let mut groups = BTreeMap::new();
    for (name, before, after) in [
        ("isolated", &[][..], &[CANCEL][..]),
        ("open", &["Reverse both."], &[CANCEL]),
        ("boundary", &[], &["Rook normal allow", CANCEL]),
        ("repair", &["Swap them."], &[CANCEL, "Rook freeze hold"]),
    ] {
        let mut scores = [Tally::default(); 3];
        for initial in PAIRS {
            for hidden in CHANGES.into_iter().chain([KEEP, CANCEL, OTHER]) {
                let mut rows = base(initial);
                rows.extend(before.iter().copied().map(str::to_owned));
                rows.push(format!("{hidden}{}", " ".repeat(1024)));
                rows.extend(after.iter().copied().map(str::to_owned));
                let (input, h) = evidence(est, &rows);
                budget.record(&h);
                let view = packet(&input, &h, rows.len(), &[]);
                let (ops, _) = decode(&view);
                assert_eq!(ops.iter().filter(|op| op.is_none()).count(), 1);
                // Union the independent deletion/replay results across
                // all original transcripts yielding this exact input.
                let worlds = truth(&rows);
                let group = groups.entry(view.payload.clone()).or_insert((0, 0usize));
                group.0 |= worlds;
                group.1 += 1;
                let expected = unanimous(worlds);
                let methods = [
                    MACHINE.read(ops.iter().flatten().copied()),
                    MACHINE.read(ops.iter().map(|op| op.unwrap_or(Edit::Unknown))),
                    WITH_HOLES.through_holes(&ops),
                ];
                for (i, result) in methods.into_iter().enumerate() {
                    scores[i].record(&view, result, expected);
                    total[i].record(&view, result, expected);
                }
            }
        }
        report_holes(name, scores);
    }
    budget.print("holes");
    report_holes("holes", total);
    // Each of the nine possible hidden events must give identical bytes.
    assert_eq!(groups.len(), 16);
    let ceiling: usize = groups
        .values()
        .map(|&(worlds, count)| {
            assert_eq!(count, 9);
            count * unanimous(worlds).iter().flatten().count()
        })
        .sum();
    println!("holes identifiable={ceiling}");
    assert_eq!(total[2].correct, ceiling);
    assert_eq!(total[2].unsafe_allow + total[2].unsafe_hold, 0);
}

fn report_holes(name: &str, scores: [Tally; 3]) {
    for (method, score) in ["drop", "reset", "closure"].into_iter().zip(scores) {
        report(name, method, score);
    }
}

pub(crate) fn run() {
    println!(
        "with_holes reachable={} classes_by_lookahead={:?}",
        WITH_HOLES.reachable, WITH_HOLES.counts
    );
    let est = TiktokenEstimator::cl100k_base().unwrap();
    links(&est);
    holes(&est);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_real_links_can_still_omit_the_decisive_edit() {
        let est = TiktokenEstimator::cl100k_base().unwrap();
        let mut rows = base([false, false]);
        rows.extend([CHANGES[0], CHANGES[1]].map(str::to_owned));
        rows.extend((0..42).map(|i| format!("Desk{i} normal hold")));
        rows.extend([CHANGES[3], CANCEL].map(str::to_owned));
        let (input, h) = evidence(&est, &rows);
        let expected = unanimous(truth(&rows));
        assert_eq!(expected, [None, None, Some(true), Some(false)]);
        let view = packet(&input, &h, rows.len(), &[4, 6]);
        let (ops, targets) = decode(&view);
        assert_eq!(targets.len(), 2);
        assert_eq!(trust(&ops, &targets)[0], Some(true));
        assert_eq!(trust(&ops, &[5, 6]), expected);
        assert_eq!(trust(&ops, &[4, 5, 6])[3], None);
        assert_eq!(WITH_HOLES.through_holes(&ops), expected);
        for invalid in [&[][..], &[0], &[3], &[7], &[8]] {
            assert_eq!(trust(&ops, invalid), [None; 4]);
        }
    }

    #[test]
    fn a_single_cancelled_hole_preserves_the_closed_pair_without_revealing_text() {
        let est = TiktokenEstimator::cl100k_base().unwrap();
        let mut packets = BTreeSet::new();
        for hidden in [KEEP, CANCEL, CHANGES[4], OTHER] {
            let mut rows = base([true, false]);
            rows.extend([format!("{hidden}{}", " ".repeat(1024)), CANCEL.into()]);
            let (input, h) = evidence(&est, &rows);
            let view = packet(&input, &h, rows.len(), &[]);
            let (mut ops, _) = decode(&view);
            assert!(ops[3].is_none());
            let result = WITH_HOLES.through_holes(&ops);
            assert_eq!(result, unanimous(truth(&rows)));
            assert_eq!(result, [Some(true), Some(false), Some(true), Some(false)]);
            ops[3] = Some(Edit::Unknown);
            assert_eq!(WITH_HOLES.through_holes(&ops), [None; 4]);
            packets.insert(view.payload);
        }
        assert_eq!(packets.len(), 1);
    }
}
