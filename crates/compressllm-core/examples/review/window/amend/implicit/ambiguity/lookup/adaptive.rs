//! Two reads among three deferred occurrences. Compile a tree from the
//! visible packet before any candidate text is available to the planner.
use super::*;
mod sweep;
#[cfg(test)]
mod tests;

const UNREAD: usize = REPLIES;
const RADIX: usize = REPLIES + 1;
const EMPTY: Seen = [UNREAD; 3];
type Seen = [usize; 3];
type Masks = [u8; RADIX.pow(3)];
const PARTIAL_SETS: usize = (1 << EMPTY.len()) - 1; // all subsets except opening all three
const METHODS: [&str; 6] = [
    "newest", "repeat", "fixed", "adaptive", "guarded", "fallback",
];

fn event(reply: usize) -> Edit {
    ALPHABET.get(reply).copied().unwrap_or(Edit::Other)
}

fn key([a, b, c]: Seen) -> usize {
    (a * RADIX + b) * RADIX + c
}

fn completions() -> impl Iterator<Item = Seen> {
    (0..REPLIES.pow(3)).map(|n| [n / REPLIES / REPLIES, n / REPLIES % REPLIES, n % REPLIES])
}

fn partial(mut replies: Seen, keep: usize) -> Seen {
    for (i, value) in replies.iter_mut().enumerate() {
        if keep & (1 << i) == 0 {
            *value = UNREAD;
        }
    }
    replies
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tree {
    first: Option<usize>,
    second: [Option<usize>; REPLIES],
}

impl Tree {
    fn fixed(first: Option<usize>, second: Option<usize>) -> Self {
        Self {
            first,
            second: [second; REPLIES],
        }
    }

    fn play(self, mut open: impl FnMut(usize) -> usize) -> Seen {
        let mut seen = EMPTY;
        if let Some(i) = self.first {
            seen[i] = open(i);
            if let Some(j) = self.second[seen[i]] {
                assert_ne!(i, j);
                seen[j] = open(j);
            }
        }
        seen
    }
}

// Spend a read only after maximizing the guaranteed count and then the
// uniform mean. A stop has the same weight as nine identical replies.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Value {
    minimum: u8,
    sum: u16,
    saved: usize,
}

#[derive(Clone, Copy)]
struct Branch {
    next: Option<usize>,
    score: Score,
    safe: bool,
}

fn combine(first: Option<usize>, branches: [Branch; REPLIES]) -> (Value, Tree) {
    let value = Value {
        minimum: branches.iter().map(|b| b.score.minimum).min().unwrap(),
        sum: branches.iter().map(|b| u16::from(b.score.sum)).sum(),
        saved: usize::from(first.is_none()) * REPLIES
            + branches.iter().filter(|b| b.next.is_none()).count(),
    };
    (
        value,
        Tree {
            first,
            second: branches.map(|b| b.next),
        },
    )
}

fn optimize(first: usize, rows: &[Vec<Branch>; REPLIES], guarded: bool) -> Option<(Value, Tree)> {
    // The weakest first-reply branch sets the global floor. A stronger
    // branch may trade its surplus guarantee for a better mean or a stop.
    let allowed = |b: &&Branch| !guarded || b.safe;
    let mut floor = 4;
    for row in rows {
        floor = floor.min(row.iter().filter(allowed).map(|b| b.score.minimum).max()?);
    }
    let branches = rows.each_ref().map(|row| {
        *row.iter()
            .filter(allowed)
            .filter(|b| b.score.minimum >= floor)
            .max_by_key(|b| (b.score.sum, b.next.is_none(), b.next))
            .unwrap()
    });
    Some(combine(Some(first), branches))
}

// Only hypothetical replies enter the table. A leaf must retain the union
// of newest-first support over completions compatible with its observations.
struct Forecast {
    support: Masks,
    required: Masks,
}

impl Forecast {
    fn new(ops: &[Option<Edit>], positions: [usize; 3], newest: Tree) -> Self {
        let mut support = [0; RADIX.pow(3)];
        let mut visible = ops.to_vec();
        for a in 0..RADIX {
            for b in 0..RADIX {
                for c in 0..RADIX {
                    let seen = [a, b, c];
                    if !seen.contains(&UNREAD) {
                        continue;
                    }
                    for (i, reply) in positions.into_iter().zip(seen) {
                        visible[i] = (reply != UNREAD).then(|| event(reply));
                    }
                    support[key(seen)] = supported(WITH_HOLES.through_holes(&visible));
                }
            }
        }
        let mut required = [0; RADIX.pow(3)];
        for full in completions() {
            let need = support[key(newest.play(|i| full[i]))];
            for keep in 0..PARTIAL_SETS {
                required[key(partial(full, keep))] |= need;
            }
        }
        Self { support, required }
    }

    fn branch(&self, mut seen: Seen, next: Option<usize>) -> Branch {
        let mut safe = true;
        let masks = std::array::from_fn(|reply| {
            if let Some(j) = next {
                seen[j] = reply;
            }
            let k = key(seen);
            safe &= self.required[k] & !self.support[k] == 0;
            self.support[k]
        });
        Branch {
            next,
            safe,
            score: Score::from_masks(masks),
        }
    }

    fn search(&self, eligible: [bool; 3]) -> [Tree; 3] {
        let mut best = [None; 3];
        let mut offer = |arm: usize, (value, tree): (Value, Tree)| {
            let entry = &mut best[arm];
            if entry.as_ref().is_none_or(|&(old, _)| value >= old) {
                *entry = Some((value, tree));
            }
        };
        let stop = self.branch(EMPTY, None);
        for arm in 0..3 {
            if arm != 2 || stop.safe {
                offer(arm, combine(None, [stop; REPLIES]));
            }
        }
        for i in 0..3 {
            if !eligible[i] {
                continue;
            }
            let choices: Vec<_> = std::iter::once(None)
                .chain((0..3).filter(|&j| j != i && eligible[j]).map(Some))
                .collect();
            let rows: [Vec<Branch>; REPLIES] = std::array::from_fn(|reply| {
                let mut seen = EMPTY;
                seen[i] = reply;
                choices
                    .iter()
                    .map(|&next| self.branch(seen, next))
                    .collect()
            });
            for (j, _) in choices.iter().enumerate() {
                offer(0, combine(Some(i), std::array::from_fn(|r| rows[r][j])));
            }
            for guarded in [false, true] {
                if let Some(candidate) = optimize(i, &rows, guarded) {
                    offer(1 + usize::from(guarded), candidate);
                }
            }
        }
        best.map(|entry| entry.expect("newest-first is feasible").1)
    }
}

// Only pay for joint planning if the one-step reader cannot improve
// the current answer set and at least one question remains unresolved.
fn stalled(ops: &[Option<Edit>], repeat: Tree) -> bool {
    repeat.first.is_none() && WITH_HOLES.through_holes(ops).contains(&None)
}

fn fallback(ops: &[Option<Edit>], repeat: Tree, joint: impl FnOnce() -> Tree) -> Tree {
    if stalled(ops, repeat) {
        joint()
    } else {
        repeat
    }
}

fn policies(
    plan: &Planner,
    ops: &[Option<Edit>],
    eligible: [bool; 3],
    budget: usize,
) -> [Tree; METHODS.len()] {
    let positions: [usize; 3] = ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| op.is_none().then_some(i))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let mut latest = (0..3).rev().filter(|&i| eligible[i]);
    assert!((1..=2).contains(&budget));
    let newest = Tree::fixed(
        latest.next(),
        if budget == 2 { latest.next() } else { None },
    );
    let mut allowed = vec![false; ops.len()];
    for (i, ok) in positions.into_iter().zip(eligible) {
        allowed[i] = ok;
    }
    let slot = |index| positions.iter().position(|&i| i == index).unwrap();
    let policy = plan.choose(ops, &allowed);
    let first = policy.planned.map(slot);
    if budget == 1 {
        let one = Tree::fixed(first, None);
        return [
            newest,
            one,
            one,
            one,
            Tree::fixed(policy.guarded.map(slot), None),
            one,
        ];
    }
    let mut repeat = Tree::fixed(first, None);
    if let Some(i) = first {
        let mut visible = ops.to_vec();
        repeat.second = std::array::from_fn(|reply| {
            visible[positions[i]] = Some(event(reply));
            plan.choose(&visible, &allowed).planned.map(slot)
        });
    }
    let search =
        std::cell::LazyCell::new(|| Forecast::new(ops, positions, newest).search(eligible));
    let fallback = fallback(ops, repeat, || search[1]);
    // The experiment also requests all comparators, even when fallback
    // could return immediately.
    let [fixed, adaptive, guarded] = *search;
    [newest, repeat, fixed, adaptive, guarded, fallback]
}

pub(crate) fn run() {
    let plan = Planner::compile();
    sweep::run(&plan);
    restarted(&plan);
}

fn archive_policies(plan: &Planner, archive: &Archive<3>) -> [Tree; METHODS.len()] {
    policies(
        plan,
        &archive.ops,
        archive.eligible,
        (6 - archive.history.reads).min(2),
    )
}

fn observe(archive: &Archive<3>, tree: Tree) -> Observation {
    archive.observe(tree.first, |reply| {
        let index = match reply {
            Edit::Other => VISIBLE,
            Edit::Unknown => return None,
            _ => column(Some(reply)),
        };
        tree.second[index]
    })
}

fn restarted(plan: &Planner) {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    for (name, tail, deferred) in [
        ("stalled", [OTHER, KEEP, OTHER, OTHER, CANCEL], [3, 5, 6]),
        ("active", [OTHER, OTHER, OTHER, CANCEL, OTHER], [3, 4, 5]),
    ] {
        let mut totals: [Totals; METHODS.len()] = std::array::from_fn(|_| Totals::default());
        let mut first_policy = None;
        for full in completions() {
            let mut rows = base([false, true]);
            rows.extend(tail.map(str::to_owned));
            for (i, j) in deferred.into_iter().zip(full) {
                rows[i] = CHANGES
                    .into_iter()
                    .chain([KEEP, CANCEL, OTHER])
                    .nth(j)
                    .unwrap()
                    .into();
            }
            let archive = Archive::prepare(&est, &rows, deferred);
            assert_eq!(archive.history.reads, 3);
            let trees = archive_policies(plan, &archive);
            assert_eq!(*first_policy.get_or_insert(trees), trees);
            let results = trees.map(|tree| observe(&archive, tree));
            let gold = unanimous(truth(&rows));
            for (baseline, candidate) in [(0, 4), (1, 5)] {
                for (a, b) in results[baseline]
                    .answers
                    .into_iter()
                    .zip(results[candidate].answers)
                {
                    assert!(a.is_none() || a == b);
                }
            }
            for (row, t) in results.into_iter().zip(&mut totals) {
                t.opened += row.opened;
                t.tokens += row.reader_tokens;
                t.host += row.host_tokens;
                for (answer, expected) in row.answers.into_iter().zip(gold) {
                    if answer.is_some() {
                        t.correct += usize::from(answer == expected);
                        t.wrong += usize::from(answer != expected);
                    }
                }
            }
        }
        for (method, t) in METHODS.into_iter().zip(totals) {
            println!(
                "{name} {method} correct={} wrong={} reads={} tokens={} quote_tokens={}",
                t.correct, t.wrong, t.opened, t.tokens, t.host
            );
            assert_eq!(t.wrong, 0);
        }
    }
}
