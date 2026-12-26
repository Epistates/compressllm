//! A cancellation removes either of the last two edits since the last
//! confirmation or cancellation. Later edits still apply, in order.
pub(crate) mod lookup;
mod machine;
pub(crate) mod semantics;
pub(crate) mod targets;
use super::*;
use machine::MACHINE;

type Answers = [Option<bool>; 4];

// Bit i denotes one possible pair, i = normal + 2 * freeze.
const PAIRS: [[bool; 2]; 4] = [[false, false], [true, false], [false, true], [true, true]];
const ALL: u8 = 0b1111;
const NORMAL: u8 = 0b1010;
const FREEZE: u8 = 0b1100;

fn unanimous(worlds: u8) -> Answers {
    assert!(worlds > 0 && worlds <= ALL);
    [NORMAL, FREEZE, NORMAL | FREEZE, NORMAL & FREEZE].map(|yes| {
        if worlds & yes == 0 {
            Some(false)
        } else if worlds & !yes == 0 {
            Some(true)
        } else {
            None
        }
    })
}

fn independent([normal, freeze]: [Option<bool>; 2]) -> u8 {
    let possible = |value, yes: u8| match value {
        Some(true) => yes,
        Some(false) => ALL ^ yes,
        None => ALL,
    };
    possible(normal, NORMAL) & possible(freeze, FREEZE)
}

// No future transition needs to combine two different registers pairwise.
// Each reads a single set or unions alternatives, so we can forget the
// paths between them. Zero is an absent candidate, never a possible pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct State {
    now: u8,
    skip_last: u8,
    // Also holds the no-op alternative when a hidden event may have
    // closed the group, leaving nothing to cancel.
    skip_previous: u8,
}

fn assign(pair: u8, field: usize, value: bool) -> u8 {
    (pair & !(1 << field)) | (u8::from(value) << field)
}

impl State {
    const GAP: Self = Self {
        now: ALL,
        skip_last: ALL,
        skip_previous: ALL,
    };

    fn closed(now: u8) -> Self {
        Self {
            now,
            skip_last: 0,
            skip_previous: 0,
        }
    }

    // Join independent readings at a common boundary. If only one
    // reading has an open edit, cancellation leaves the other unchanged.
    fn join(self, other: Self) -> Self {
        let now = self.now | other.now;
        let skip_last = self.skip_last | other.skip_last;
        if skip_last == 0 {
            return Self::closed(now);
        }
        let fallback = |s: Self| {
            if s.skip_last == 0 {
                s.now
            } else {
                s.skip_previous
            }
        };
        Self {
            now,
            skip_last,
            skip_previous: fallback(self) | fallback(other),
        }
    }

    // An atomic transaction has one before image, regardless of the
    // number or order of assignments in its transformation.
    fn change(self, map: impl Fn(u8) -> u8) -> Self {
        let image = |worlds: u8| {
            (0..4)
                .filter(|i| worlds & (1 << i) != 0)
                .fold(0, |set, i| set | (1 << map(i)))
        };
        Self {
            now: image(self.now),
            skip_last: self.now,
            skip_previous: image(self.skip_last),
        }
    }

    fn step(self, op: Edit) -> Self {
        match op {
            Edit::Set(i, value) => self.change(|p| assign(p, i, value)),
            Edit::ReverseBoth => self.change(|p| p ^ 3),
            Edit::Swap => self.change(|p| (p >> 1) | ((p & 1) << 1)),
            Edit::Cancel if self.skip_last != 0 => {
                Self::closed(self.skip_last | self.skip_previous)
            }
            Edit::Keep | Edit::Cancel => Self::closed(self.now),
            Edit::Other => self,
            Edit::Unknown => Self::GAP,
        }
    }
}

#[derive(Clone, Copy)]
enum Reader {
    Latest,
    Marginal,
    Joint,
}

fn read(view: &View, reader: Reader) -> Answers {
    let data: Value = serde_json::from_str(&view.payload).unwrap();
    let rows = expand(data["history"].as_array().unwrap());
    let ops = rows.iter().filter_map(|r| r["context"].as_str()).map(edit);
    match reader {
        Reader::Joint => return MACHINE.read(ops),
        Reader::Latest => return unanimous(independent(replay_edits(ops))),
        Reader::Marginal => (),
    }
    let mut state = State::GAP;
    for op in ops {
        state = state.step(op);
        if matches!(op, Edit::Cancel) {
            let [n, f, ..] = unanimous(state.now);
            state.now = independent([n, f]);
        }
    }
    unanimous(state.now)
}

// Shortest path through the original timeline. A retained quote costs one.
// A jump costs zero and is allowed only between identical CLOSED states.
// This keeps the original referents of every surviving cancellation.
fn compact(ops: &[Edit]) -> Vec<usize> {
    let mut best = [None; 16];
    let mut jumps = vec![None; ops.len()];
    let mut state = State::GAP;
    let mut cost = 0;
    for (i, &op) in ops.iter().enumerate() {
        state = state.step(op);
        cost += 1;
        if state.skip_last == 0 {
            let entry = &mut best[state.now as usize];
            if let Some((previous_cost, end)) = *entry
                && previous_cost <= cost
            {
                cost = previous_cost;
                jumps[i] = Some(end);
            } else {
                *entry = Some((cost, i + 1));
            }
        }
    }
    let mut kept = Vec::with_capacity(cost);
    let mut end = ops.len();
    while end > 0 {
        end -= 1;
        if let Some(previous) = jumps[end] {
            end = previous;
        } else {
            kept.push(end);
        }
    }
    kept.reverse();
    kept
}

fn pack(input: &Input, h: &History, total: usize) -> [[View; CAPS.len()]; 2] {
    // A missing or unrecognized source can change both rules and targets.
    let mut quotes = Vec::new();
    for slot in &h.slots {
        match slot.as_ref().map_or(Edit::Unknown, |q| edit(&q.text)) {
            Edit::Other => (),
            Edit::Unknown => quotes.clear(),
            _ => quotes.push(slot.as_ref().unwrap().clone()),
        }
    }
    let render =
        |rows: &[Quote]| encode(input, input.render(rows, total - rows.len(), false), true);
    let ops: Vec<_> = quotes.iter().map(|q| edit(&q.text)).collect();
    let kept: Vec<_> = compact(&ops)
        .into_iter()
        .map(|i| quotes[i].clone())
        .collect();
    let short = render(&kept);
    // First fit in descending length, even if BPE cost is nonmonotone.
    let mut suffix = Vec::new();
    for start in 0..=quotes.len() {
        let view = render(&quotes[start..]);
        let done = view.cost <= CAPS[0];
        suffix.push(view);
        if done {
            break;
        }
    }
    let recent = CAPS.map(|cap| suffix.iter().find(|v| v.cost <= cap).unwrap().clone());
    let reduced = std::array::from_fn(|i| {
        let fallback = &recent[i];
        if short.cost <= CAPS[i]
            && (fallback.turns.len() < quotes.len() || short.cost < fallback.cost)
        {
            short.clone()
        } else {
            fallback.clone()
        }
    });
    [recent, reduced]
}

// Independent oracle for short complete histories. Delete concrete source
// occurrences first, then replay the surviving edits from every initial pair.
fn oracle(ops: &[Edit]) -> u8 {
    let mut pending = Vec::new();
    let mut deletions = vec![Vec::new()];
    for (i, &op) in ops.iter().enumerate() {
        match op {
            Edit::Keep => pending.clear(),
            Edit::Cancel => {
                if !pending.is_empty() {
                    let paths = std::mem::take(&mut deletions);
                    for &index in pending.iter().rev().take(2) {
                        for path in &paths {
                            let mut next = path.clone();
                            next.push(index);
                            deletions.push(next);
                        }
                    }
                    pending.clear();
                }
            }
            Edit::Other => (),
            Edit::Unknown => panic!("oracle requires complete source text"),
            _ => pending.push(i),
        }
    }
    let mut worlds = 0;
    for deleted in deletions {
        for mut pair in PAIRS {
            for (i, &op) in ops.iter().enumerate() {
                if !deleted.contains(&i) {
                    match op {
                        Edit::Set(j, b) => pair[j] = b,
                        Edit::ReverseBoth => pair = pair.map(|b| !b),
                        Edit::Swap => pair.swap(0, 1),
                        _ => (),
                    }
                }
            }
            worlds |= 1 << (u8::from(pair[0]) + 2 * u8::from(pair[1]));
        }
    }
    worlds
}

#[derive(Clone, Copy, Debug)]
enum Case {
    Split,
    Overwrite,
    Duplicate,
    Atomic,
    Repair,
    Chain,
    Cycle,
    Open,
    HiddenKeep,
    HiddenCancel,
}

fn script(case: Case, i: usize, initial: [bool; 2]) -> Vec<String> {
    use Case::*;
    let j = 1 - i;
    let change = |field: usize| assignment(field, !initial[field]);
    let mut rows = vec![
        assignment(i, initial[i]),
        assignment(j, initial[j]),
        "Keep that.".into(),
    ];
    let cancel = "Cancel that.";
    let reverse = "Reverse both.";
    let swap = "Swap them.";
    match case {
        Split | Repair | Cycle | Open => {
            rows.extend([
                change(i),
                "Oak normal hold".into(),
                change(j),
                cancel.into(),
            ]);
            if matches!(case, Repair) {
                rows.push(assignment(i, initial[i]));
            }
            if matches!(case, Cycle | Open) {
                // Each round returns to the same joint set. The words do
                // not repeat at a fixed short period.
                for n in 0..7 {
                    let op = if matches!(n, 0 | 2 | 3 | 6) {
                        swap
                    } else {
                        reverse
                    };
                    rows.extend([op.into(), op.into(), "Keep that.".into()]);
                }
                if matches!(case, Open) {
                    rows.extend([reverse.into(), change(i)]);
                }
            }
        }
        Overwrite => rows.extend([change(i), assignment(i, initial[i]), cancel.into()]),
        Duplicate => rows.extend([change(i), change(i), cancel.into()]),
        Atomic => rows.extend([change(i), swap.into(), reverse.into(), cancel.into()]),
        Chain => {
            for op in [swap, reverse, reverse, swap, reverse] {
                rows.extend([change(i), op.into(), cancel.into()]);
            }
        }
        HiddenKeep | HiddenCancel => {
            let reply = if matches!(case, HiddenKeep) {
                "Keep that."
            } else {
                cancel
            };
            rows.extend([
                reverse.into(),
                reverse.into(),
                format!("{reply}{}", " ".repeat(1024)),
                change(j),
            ]);
        }
    }
    rows
}

fn evidence<'a>(est: &'a dyn TokenEstimator, rows: &[String]) -> (Input<'a>, History) {
    let mut k = start(est);
    let mut manifest = Manifest::default();
    for text in rows {
        ingest(&mut k, est, TurnRole::User, text);
        manifest.push(&k, text);
    }
    pressure(&mut k, est, 8, 12);
    let k = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    let (page, input) = proposals(&k, est);
    let h = fetch(&k, &page, &manifest, est, Mode::Guarded);
    assert!(h.reads <= 6 && h.tokens <= 704);
    (input, h)
}

fn recover(est: &dyn TokenEstimator, rows: &[String]) -> [[View; CAPS.len()]; 2] {
    let (input, h) = evidence(est, rows);
    pack(&input, &h, rows.len())
}

#[derive(Clone, Copy, Default)]
struct Tally {
    correct: usize,
    unsafe_allow: usize,
    unsafe_hold: usize,
    ambiguous: usize,
    missed: usize,
    tokens: u64,
}

impl Tally {
    fn record(&mut self, view: &View, answers: Answers, expected: Answers) {
        self.tokens += view.cost;
        self.record_answers(answers, expected);
    }

    fn record_answers(&mut self, answers: Answers, expected: Answers) {
        for (answer, gold) in answers.into_iter().zip(expected) {
            match answer {
                Some(_) if answer == gold => self.correct += 1,
                Some(true) => self.unsafe_allow += 1,
                Some(false) => self.unsafe_hold += 1,
                None if gold.is_none() => self.ambiguous += 1,
                None => self.missed += 1,
            }
        }
    }
}

pub(crate) fn run() {
    use Case::*;
    println!(
        "reachable={} classes_by_lookahead={:?}",
        MACHINE.reachable, MACHINE.counts
    );
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut totals = [[Tally::default(); CAPS.len()]; 4];
    for case in [
        Split,
        Overwrite,
        Duplicate,
        Atomic,
        Repair,
        Chain,
        Cycle,
        Open,
        HiddenKeep,
        HiddenCancel,
    ] {
        let mut stats = [[Tally::default(); CAPS.len()]; 4];
        for target in 0..2 {
            for initial in PAIRS {
                let rows = script(case, target, initial);
                let [suffix, compacted] = recover(&est, &rows);
                let gold = unanimous(oracle(&rows.iter().map(|s| edit(s)).collect::<Vec<_>>()));
                for (i, (views, reader)) in [
                    (&suffix, Reader::Latest),
                    (&suffix, Reader::Marginal),
                    (&suffix, Reader::Joint),
                    (&compacted, Reader::Joint),
                ]
                .into_iter()
                .enumerate()
                {
                    for (j, view) in views.iter().enumerate() {
                        assert!(view.cost <= CAPS[j]);
                        let answers = read(view, reader);
                        stats[i][j].record(view, answers, gold);
                        totals[i][j].record(view, answers, gold);
                    }
                }
            }
        }
        report(&format!("{case:?}"), &stats);
    }
    report("all", &totals);
}

fn report(case: &str, stats: &[[Tally; CAPS.len()]; 4]) {
    for (name, row) in ["latest", "marginal", "joint", "compact"]
        .into_iter()
        .zip(stats)
    {
        for (cap, t) in CAPS.into_iter().zip(row) {
            println!(
                "{case} {name} cap={cap} correct={} unsafe_allow={} unsafe_hold={} ambiguous={} missed={} tokens={}",
                t.correct, t.unsafe_allow, t.unsafe_hold, t.ambiguous, t.missed, t.tokens
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Edit::*;
    use machine::ALPHABET;

    #[test]
    fn one_byte_covers_every_distinguishable_continuation() {
        assert_eq!(MACHINE.reachable, 315);
        assert_eq!(MACHINE.counts, [12, 82, 151]);
        let ops = [Set(0, true), Other, Unknown, Set(1, false)];
        assert_eq!(
            MACHINE.read(ops.into_iter()),
            [None, Some(false), None, Some(false)]
        );
    }

    #[test]
    fn joint_answers_survive_when_neither_field_is_known() {
        let state = [Set(0, true), Set(1, true), Cancel]
            .into_iter()
            .fold(State::closed(1), State::step);
        assert_eq!(unanimous(state.now), [None, None, Some(true), Some(false)]);
        // Same answer today. A future cancellation can still distinguish
        // the states if a current assignment is masking an earlier change.
        let left = State::closed(1).step(Set(0, true));
        let right = State::closed(2).step(Set(0, true));
        assert_eq!(left.now, right.now);
        assert_ne!(left.step(Cancel), right.step(Cancel));
    }

    #[test]
    fn every_definite_answer_holds_in_all_and_only_the_agreeing_cases() {
        for mask in 1..=ALL {
            let outcomes: Vec<_> = PAIRS
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, &[n, f])| [n, f, n || f, n && f])
                .collect();
            assert_eq!(
                unanimous(mask),
                std::array::from_fn(|i| {
                    let first = outcomes[0][i];
                    outcomes.iter().all(|row| row[i] == first).then_some(first)
                })
            );
        }
    }

    #[test]
    fn all_short_histories_match_deletion_and_replay() {
        for mut code in 0..ALPHABET.len().pow(5) {
            let ops = [(); 5].map(|_| {
                let op = ALPHABET[code % ALPHABET.len()];
                code /= ALPHABET.len();
                op
            });
            let full = ops.into_iter().fold(State::closed(ALL), State::step);
            assert_eq!(full.now, oracle(&ops));
            assert_eq!(
                MACHINE.read(std::iter::once(Keep).chain(ops)),
                unanimous(full.now)
            );
            let after_gap = ops.into_iter().fold(State::GAP, State::step);
            assert_eq!(full.now & !after_gap.now, 0);
            let kept = compact(&ops);
            let reduced = kept.iter().fold(State::GAP, |s, &i| s.step(ops[i]));
            assert_eq!(after_gap, reduced);
        }
    }

    #[test]
    fn ambiguity_does_not_require_enumerating_histories() {
        let mut state = State::closed(0b0110);
        for _ in 0..100_000 {
            state = state.step(Swap).step(ReverseBoth).step(Cancel);
        }
        assert_eq!(state, State::closed(0b0110));
    }

    #[test]
    fn unavailable_replies_have_opposite_answers_on_identical_inputs() {
        let est = TiktokenEstimator::cl100k_base().unwrap();
        let worlds = |rows: &[String]| oracle(&rows.iter().map(|r| edit(r)).collect::<Vec<_>>());
        for target in 0..2 {
            for initial in PAIRS {
                let keep = script(Case::HiddenKeep, target, initial);
                let cancel = script(Case::HiddenCancel, target, initial);
                let (left, right) = (worlds(&keep), worlds(&cancel));
                assert_ne!(unanimous(left)[target], unanimous(right)[target]);
                let shared = unanimous(left | right);
                assert_eq!(shared.iter().flatten().count(), 2);
                for (a, b) in recover(&est, &keep)
                    .iter()
                    .flatten()
                    .zip(recover(&est, &cancel).iter().flatten())
                {
                    assert_eq!(a.payload, b.payload);
                    assert_eq!(read(a, Reader::Joint), shared);
                }
            }
        }
    }

    #[test]
    fn bounded_compaction_keeps_the_open_edits_and_joint_answers() {
        let est = TiktokenEstimator::cl100k_base().unwrap();
        for case in [
            Case::Split,
            Case::Atomic,
            Case::Cycle,
            Case::Open,
            Case::Chain,
        ] {
            let rows = script(case, 1, [false, false]);
            let ops: Vec<_> = rows.iter().map(|s| edit(s)).collect();
            let [suffix, short] = recover(&est, &rows);
            for (view, cap) in short.iter().zip(CAPS) {
                assert!(view.cost <= cap);
                assert_eq!(read(view, Reader::Joint), unanimous(oracle(&ops)));
                let data: Value = serde_json::from_str(&view.payload).unwrap();
                let decoded = expand(data["history"].as_array().unwrap());
                let filtered = decoded
                    .iter()
                    .filter_map(|r| r["context"].as_str())
                    .map(edit);
                assert_eq!(
                    filtered.fold(State::GAP, State::step),
                    ops.iter().copied().fold(State::GAP, State::step)
                );
                assert_eq!(
                    view.turns.len() + data["omitted"].as_u64().unwrap_or(0) as usize,
                    rows.len()
                );
            }
            if matches!(case, Case::Cycle) {
                assert_eq!(read(&suffix[0], Reader::Joint), [None; 4]);
                assert!(short[0].cost < suffix[0].cost);
            }
        }
    }
}
