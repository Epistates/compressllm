//! Allocate one remaining source read from the visible transcript alone.
//! A suffix maps each possible incoming reader state to a four-bit mask of answerable questions.
pub(crate) mod adaptive;
#[cfg(test)]
mod tests;
mod validation;
use super::*;
use machine::{ALPHABET, EXTENDED, VISIBLE, WITH_HOLES, column};
use targets::{CANCEL, CHANGES, KEEP, OTHER, base, decode, packet, truth};
use validation::{compare_pairs, sweep};

const REPLIES: usize = VISIBLE + 1; // eight active events or one inert event

fn count(answers: Answers) -> u8 {
    answers.iter().flatten().count() as u8
}

// Equal weight per event is a property of this experiment, not a prior
// inferred from a model. Compare the minimum first and break ties by sum.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct Score {
    minimum: u8,
    sum: u8,
}

impl Score {
    fn from_masks(masks: [u8; REPLIES]) -> Self {
        Self::of(masks.map(|m| m.count_ones() as u8))
    }

    fn of(replies: [u8; REPLIES]) -> Self {
        Self {
            minimum: *replies.iter().min().unwrap(),
            sum: replies.iter().sum(),
        }
    }
}

fn supported(answers: Answers) -> u8 {
    answers.iter().enumerate().fold(0, |mask, (i, answer)| {
        mask | (u8::from(answer.is_some()) << i)
    })
}

#[derive(Debug, PartialEq, Eq)]
struct Choices {
    newest: Option<usize>,
    planned: Option<usize>,
    guarded: Option<usize>,
}

struct Planner {
    values: Vec<Vec<u8>>,
    prepend: Vec<[usize; EXTENDED]>,
}

impl Planner {
    // Start at the empty suffix and close under prepending each symbol.
    // Identical value vectors can share all earlier transitions.
    fn compile() -> Self {
        let table = &WITH_HOLES.table;
        let empty: Vec<_> = table
            .iter()
            .map(|&(answers, _)| supported(answers))
            .collect();
        let mut values = vec![empty.clone()];
        let mut ids = BTreeMap::from([(empty, 0)]);
        let mut prepend = Vec::new();
        while prepend.len() < values.len() {
            let tail = prepend.len();
            prepend.push(std::array::from_fn(|symbol| {
                let v: Vec<_> = table
                    .iter()
                    .map(|(_, edge)| values[tail][edge[symbol] as usize])
                    .collect();
                *ids.entry(v.clone()).or_insert_with(|| {
                    values.push(v);
                    values.len() - 1
                })
            }));
        }
        Self { values, prepend }
    }

    fn masks(&self, before: u8, after: usize) -> [u8; REPLIES] {
        let edges = WITH_HOLES.table[before as usize].1;
        let mut replies = edges;
        replies[VISIBLE] = before; // opening an inert turn leaves the prefix alone
        replies.map(|id| self.values[after][id as usize])
    }

    // Forward reader states, backward suffix values. No content from a
    // candidate, source ID, cost, or answer key enters this decision.
    fn choose(&self, ops: &[Option<Edit>], eligible: &[bool]) -> Choices {
        assert_eq!(ops.len(), eligible.len());
        let mut state = 0;
        let mut prefixes = Vec::with_capacity(ops.len());
        for &op in ops {
            prefixes.push(state);
            state = WITH_HOLES.step(state, op);
        }
        let baseline = count(WITH_HOLES.table[state as usize].0);
        let newest = (0..ops.len())
            .rev()
            .find(|&i| ops[i].is_none() && eligible[i]);
        let mut required = 0;
        let mut best = None;
        let mut guarded = None;
        let mut tail = 0;
        for (i, &op) in ops.iter().enumerate().rev() {
            match op {
                Some(Edit::Other) => continue,
                Some(Edit::Unknown) => break,
                None if eligible[i] => {
                    let masks = self.masks(prefixes[i], tail);
                    let score = Score::from_masks(masks);
                    if Some(i) == newest {
                        required = masks.into_iter().fold(0, |a, b| a | b);
                    }
                    if score.sum > baseline * REPLIES as u8 {
                        best = best.max(Some((score, i)));
                        // Any reply here can coexist with any reply at the
                        // newest source. Preserve every question it could
                        // resolve for every possible reply at this source.
                        if Some(i) == newest || masks.iter().all(|m| m & required == required) {
                            guarded = guarded.max(Some((score, i)));
                        }
                    }
                }
                _ => (),
            }
            tail = self.prepend[tail][column(op)];
        }
        Choices {
            newest,
            planned: best.map(|(_, i)| i),
            guarded: guarded.map(|(_, i)| i),
        }
    }
}

struct Observation {
    choice: Option<usize>,
    opened: usize,
    answers: Answers,
    reader_tokens: u64,
    host_tokens: u64,
}

// Internal archive state and tickets never cross the planner boundary.
struct Archive<'a, const N: usize> {
    kernel: SessionKernel,
    anchor: RecoveryTicket,
    input: Input<'a>,
    history: History,
    ids: [HandleId; N],
    deferred: [usize; N],
    eligible: [bool; N],
    ops: Vec<Option<Edit>>,
}

impl<'a, const N: usize> Archive<'a, N> {
    fn prepare(est: &'a dyn TokenEstimator, rows: &[String], deferred: [usize; N]) -> Self {
        assert!(deferred.windows(2).all(|p| p[0] < p[1]));
        let mut k = start(est);
        let mut ids = Vec::new();
        for text in rows {
            ingest(&mut k, est, TurnRole::User, text);
            ids.push(k.branch(B).unwrap().latest_handle().unwrap());
        }
        pressure(&mut k, est, 8, 12);
        let k = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
        let (page, input) = proposals(&k, est);
        let fetch = |sources: &BTreeSet<HandleId>, budget| {
            k.recovery_after_in(&page.tickets[0], sources, budget, est)
                .unwrap()
        };
        let visible = ids
            .iter()
            .enumerate()
            .filter_map(|(i, &id)| (!deferred.contains(&i)).then_some(id))
            .collect();
        let first = fetch(&visible, 128);
        assert_eq!(first.tickets.len(), visible.len());
        let mut quotes = BTreeMap::new();
        collect(&first, &mut quotes);
        let handles = k.branch(B).unwrap().handles();
        let quote = |id: HandleId, text: String| Quote {
            order: handles.get(&id).unwrap().created_turn,
            text,
        };
        let mut history = History {
            slots: ids
                .iter()
                .map(|&id| quotes.remove(&id).map(|text| quote(id, text)))
                .collect(),
            reads: 2,
            tokens: page.estimated_tokens + first.estimated_tokens,
        };
        let ids = deferred.map(|i| ids[i]);
        // No complete JSON quote fits one token. Reconcile a mixed batch by
        // probing all but its final member and subtracting their counts.
        let mut probe = |ids: &[HandleId]| {
            let check = fetch(&ids.iter().copied().collect(), 1);
            assert!(check.tickets.is_empty() && check.text.is_empty());
            history.reads += 1;
            history.tokens += check.estimated_tokens;
            check.matched
        };
        let eligible = if N == 2 {
            ids.map(|id| probe(&[id]) == 1)
        } else {
            assert_eq!(N, 3);
            let mut left = probe(&ids);
            std::array::from_fn(|i| {
                let allowed = if left == 0 || left == N - i {
                    left != 0
                } else {
                    probe(&[ids[i]]) == 1
                };
                left -= usize::from(allowed);
                allowed
            })
        };
        let initial = packet(&input, &history, rows.len(), &[]);
        let (ops, _) = decode(&initial);
        assert_eq!(ops.iter().filter(|op| op.is_none()).count(), N);
        Self {
            kernel: k,
            anchor: page.tickets[0].clone(),
            input,
            history,
            ids,
            deferred,
            eligible,
            ops,
        }
    }

    fn open(&self, h: &mut History, i: usize) -> Edit {
        let slot = self.deferred[i];
        assert!(self.eligible[i] && h.slots[slot].is_none() && h.reads < 6);
        let id = self.ids[i];
        let reply = self
            .kernel
            .recovery_after_in(&self.anchor, &BTreeSet::from([id]), 128, self.input.est)
            .unwrap();
        let mut quotes = BTreeMap::new();
        collect(&reply, &mut quotes);
        let text = quotes.remove(&id).expect("selected fixture quote must fit");
        let op = edit(&text);
        h.slots[slot] = Some(Quote {
            order: self
                .kernel
                .branch(B)
                .unwrap()
                .handles()
                .get(&id)
                .unwrap()
                .created_turn,
            text,
        });
        h.reads += 1;
        h.tokens += reply.estimated_tokens;
        op
    }

    // Each arm starts from the same evidence. An inert quote may disappear
    // from the rendered view, so both reads use original occurrence numbers.
    fn observe(
        &self,
        first: Option<usize>,
        next: impl FnOnce(Edit) -> Option<usize>,
    ) -> Observation {
        let mut h = self.history.clone();
        if let Some(i) = first
            && let Some(j) = next(self.open(&mut h, i))
        {
            self.open(&mut h, j);
        }
        assert!(h.tokens <= 704);
        let view = packet(&self.input, &h, h.slots.len(), &[]);
        Observation {
            choice: first.map(|i| self.deferred[i]),
            opened: h.reads - self.history.reads,
            answers: WITH_HOLES.through_holes(&decode(&view).0),
            reader_tokens: view.cost,
            host_tokens: h.tokens,
        }
    }
}

impl Archive<'_, 2> {
    fn opened(&self, mask: usize) -> History {
        let mut h = self.history.clone();
        for i in 0..2 {
            if mask & (1 << i) != 0 && self.eligible[i] {
                self.open(&mut h, i);
            }
        }
        assert!(h.reads <= 6 && h.tokens <= 704);
        h
    }
}

// Compare reader payloads before choosing a rendering. Host eligibility,
// the archive head and both quote budgets are identical to ordered_views.
pub(super) fn source_pair(est: &dyn TokenEstimator, rows: &[String; 2]) -> [Option<String>; 2] {
    let h = Archive::prepare(est, rows, [0, 1]).opened(3);
    let mut slots = h.slots.into_iter();
    std::array::from_fn(|_| slots.next().unwrap().map(|q| q.text))
}

// The semantic audit needs all user turns, including named updates to
// other projects. Each read pattern starts at the same immutable head.
pub(super) fn ordered_views(
    est: &dyn TokenEstimator,
    rows: &[String],
    deferred: [usize; 2],
) -> [View; 4] {
    let archive = Archive::prepare(est, rows, deferred);
    std::array::from_fn(|mask| targets::ordered(&archive.input, &archive.opened(mask)))
}

fn trial(
    plan: &Planner,
    est: &dyn TokenEstimator,
    rows: &[String],
    deferred: [usize; 2],
) -> [Observation; 4] {
    let archive = Archive::prepare(est, rows, deferred);
    let mut candidates = archive.eligible.into_iter();
    let selectable: Vec<_> = archive
        .ops
        .iter()
        .map(|op| op.is_none() && candidates.next().unwrap())
        .collect();
    let policy = plan.choose(&archive.ops, &selectable);
    [None, policy.newest, policy.planned, policy.guarded].map(|slot| {
        let first = slot.map(|i| archive.ops[..i].iter().filter(|op| op.is_none()).count());
        archive.observe(first, |_| None)
    })
}

#[derive(Default)]
struct Totals {
    opened: usize,
    correct: usize,
    wrong: usize,
    tokens: u64,
    host: u64,
}

fn archives(plan: &Planner) {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut totals: [Totals; 4] = std::array::from_fn(|_| Totals::default());
    for (name, between, end) in [
        ("adjacent", &[][..], &[][..]),
        ("undo", &[], &[CANCEL]),
        ("closed", &[KEEP], &[CANCEL]),
        ("open", &["Swap them."], &[CANCEL]),
        ("independent", &[KEEP], &[]),
        ("overwrite", &[], &[CHANGES[1], CHANGES[2]]),
    ] {
        let mut selected = None;
        let mut correct = [0; 4];
        for left in CHANGES.into_iter().chain([KEEP, CANCEL, OTHER]) {
            for right in CHANGES.into_iter().chain([KEEP, CANCEL, OTHER]) {
                let mut rows = base([false, true]);
                rows.push(left.into());
                rows.extend(between.iter().copied().map(str::to_owned));
                let deferred = [3, rows.len()];
                rows.push(right.into());
                rows.extend(end.iter().copied().map(str::to_owned));
                let results = trial(plan, &est, &rows, deferred);
                let choices = results.each_ref().map(|row| row.choice);
                assert_eq!(*selected.get_or_insert(choices), choices);
                for (newest, guarded) in results[1].answers.into_iter().zip(results[3].answers) {
                    assert!(newest.is_none() || newest == guarded);
                }
                let expected = unanimous(truth(&rows));
                for (i, row) in results.into_iter().enumerate() {
                    let t = &mut totals[i];
                    t.opened += row.opened;
                    t.tokens += row.reader_tokens;
                    t.host += row.host_tokens;
                    for (answer, gold) in row.answers.into_iter().zip(expected) {
                        if answer.is_some() {
                            if answer == gold {
                                correct[i] += 1;
                                t.correct += 1;
                            } else {
                                t.wrong += 1;
                            }
                        }
                    }
                }
            }
        }
        println!(
            "{name} no_read={} newest={} planned={} guarded={}",
            correct[0], correct[1], correct[2], correct[3]
        );
    }
    for (method, t) in ["no_read", "newest", "planned", "guarded"]
        .into_iter()
        .zip(totals)
    {
        println!(
            "archive {method} opened={} correct={} wrong={} tokens={} quote_tokens={}",
            t.opened, t.correct, t.wrong, t.tokens, t.host
        );
        assert_eq!(t.wrong, 0);
    }
}

pub(crate) fn run() {
    let plan = Planner::compile();
    let (pairs, conflicts) = compare_pairs(&plan);
    println!(
        "suffixes={} score_pairs={pairs} conflicts={conflicts}",
        plan.values.len()
    );
    sweep(&plan);
    archives(&plan);
}
