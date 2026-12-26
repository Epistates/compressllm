//! Measure interpretation on matched source quotes and the cost of
//! withholding each quote separately. This is a closed development grammar.
use super::*;
mod cases;
pub(crate) mod meaning;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Method {
    Single,
    Split,
    Guess,
    Independent,
    Scoped,
}
use Method::*;

#[derive(Clone, Copy)]
enum Scope {
    Inherit,
    Rook,
    Oak,
    Either,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Grouping {
    Together,
    Separate,
    Ambiguous,
}

#[derive(Clone, Copy)]
enum Action {
    One(Edit),
    Pair((usize, bool), (usize, bool), Grouping),
}

impl Action {
    fn apply(self, state: State, method: Method) -> State {
        let ((i, x), (j, y), group) = match self {
            Self::One(op) => return state.step(op),
            Self::Pair(a, b, group) => (a, b, group),
        };
        let separate = state.step(Edit::Set(i, x)).step(Edit::Set(j, y));
        if method == Split || group == Grouping::Separate {
            return separate;
        }
        let together = state.change(|pair| assign(assign(pair, i, x), j, y));
        if group == Grouping::Together || method == Guess {
            together
        } else {
            together.join(separate)
        }
    }
}

fn assignment_words(text: &str) -> Option<(usize, bool)> {
    let (verb, field) = text.split_once(' ')?;
    let field = FIELDS.iter().position(|f| f.word() == field)?;
    let value = match verb {
        "allow" => true,
        "hold" => false,
        _ => return None,
    };
    Some((field, value))
}

fn statement(text: &str) -> Option<(Scope, Action)> {
    let text = text.trim();
    match text {
        "use rook" => return Some((Scope::Rook, Action::One(Edit::Other))),
        "use oak" => return Some((Scope::Oak, Action::One(Edit::Other))),
        "pick either rook or oak" => return Some((Scope::Either, Action::One(Edit::Other))),
        _ => (),
    }
    if let Some((owner, field, Rule::Set(value))) = parse(text) {
        let task = match owner {
            "rook" => Scope::Rook,
            "oak" => Scope::Oak,
            _ => return None,
        };
        return Some((task, Action::One(Edit::Set(field as usize, value))));
    }
    let (scope, text) = if let Some(s) = text.strip_prefix("for rook, ") {
        (Scope::Rook, s)
    } else if let Some(s) = text.strip_prefix("for oak, ") {
        (Scope::Oak, s)
    } else {
        (
            Scope::Inherit,
            text.strip_prefix("for that project, ").unwrap_or(text),
        )
    };
    let op = match text {
        "reverse both" => Edit::ReverseBoth,
        "swap them" => Edit::Swap,
        "keep that" => Edit::Keep,
        "cancel that" => Edit::Cancel,
        _ => {
            if let Some((i, v)) = assignment_words(text) {
                Edit::Set(i, v)
            } else {
                let (a, b, group) = if let Some((a, b)) = text.split_once(" then ") {
                    (a, b, Grouping::Separate)
                } else {
                    let (a, b) = text.split_once(" and ")?;
                    match b.strip_suffix(" together") {
                        Some(b) => (a, b, Grouping::Together),
                        None => (a, b, Grouping::Ambiguous),
                    }
                };
                return Some((
                    scope,
                    Action::Pair(assignment_words(a)?, assignment_words(b)?, group),
                ));
            }
        }
    };
    Some((scope, Action::One(op)))
}

// Rook and Oak track which owner a later implicit statement refers to.
// Both registers hold possible Rook rules. Oak's own rules cannot affect
// Rook in this grammar. A project change merges paths only at that boundary.
#[derive(Clone, Copy)]
struct Focus {
    rook: Option<State>,
    oak: Option<State>,
}

impl Focus {
    const GAP: Self = Self {
        rook: Some(State::GAP),
        oak: Some(State::GAP),
    };

    fn combined(self) -> State {
        [self.rook, self.oak]
            .into_iter()
            .flatten()
            .reduce(State::join)
            .unwrap()
    }

    fn apply(&mut self, scope: Scope, op: Action, method: Method) {
        match scope {
            Scope::Inherit => (),
            Scope::Rook => {
                *self = Self {
                    rook: Some(self.combined()),
                    oak: None,
                }
            }
            Scope::Oak => {
                *self = Self {
                    rook: None,
                    oak: Some(self.combined()),
                }
            }
            Scope::Either => {
                let prior = self.combined();
                *self = Self {
                    rook: Some(prior),
                    oak: (method != Guess).then_some(prior),
                };
            }
        }
        self.rook = self.rook.map(|s| op.apply(s, method));
        if method == Independent && self.rook.is_some() && self.oak.is_some() {
            let both = Some(self.combined());
            *self = Self {
                rook: both,
                oak: both,
            };
        }
    }

    fn turn(self, text: &str, method: Method) -> Self {
        let lower = text.trim().to_ascii_lowercase();
        let mut next = self;
        for sentence in lower.strip_suffix('.').unwrap_or(&lower).split(". ") {
            let Some((scope, op)) = statement(sentence) else {
                // Never certify a partial parse of an unrecognized message.
                return Self::GAP;
            };
            next.apply(scope, op, method);
        }
        next
    }
}

fn interpret(events: &[Option<String>], method: Method) -> Answers {
    if method == Single {
        let ops: Vec<_> = events.iter().map(|s| s.as_deref().map(edit)).collect();
        return machine::WITH_HOLES.through_holes(&ops);
    }
    let mut focus = Focus::GAP;
    for text in events {
        focus = match text {
            Some(s) => focus.turn(s, method),
            // An unread message may contain multiple transactions or
            // change owners. It is not one missing alphabet symbol.
            None => Focus::GAP,
        };
    }
    unanimous(focus.combined().now)
}

const METHODS: [(&str, Method); 5] = [
    ("single", Single),
    ("split", Split),
    ("guess", Guess),
    ("independent", Independent),
    ("scoped", Scoped),
];

fn pair(label: &str) -> [bool; 2] {
    match label {
        "HH" => [false, false],
        "AH" => [true, false],
        "HA" => [false, true],
        "AA" => [true, true],
        _ => panic!("invalid pair {label}"),
    }
}

fn outcomes(label: &str) -> u8 {
    label.split_whitespace().fold(0, |worlds, word| {
        let [n, f] = pair(word);
        worlds | (1 << (u8::from(n) + 2 * u8::from(f)))
    })
}

struct Trial {
    truth: u8,
    views: [View; 4],
    compatible: [u8; 4],
}

fn archive(est: &dyn TokenEstimator, rows: &[String]) -> [View; 4] {
    let views = lookup::ordered_views(est, rows, [3, 4]);
    for (mask, view) in views.iter().enumerate() {
        let expected = rows.iter().enumerate().map(|(i, row)| match i {
            3 if mask & 1 == 0 => None,
            4 if mask & 2 == 0 => None,
            _ => Some(row),
        });
        assert!(events(view).iter().map(Option::as_ref).eq(expected));
    }
    views
}

fn trials(est: &dyn TokenEstimator, cases: &[cases::Case]) -> Vec<Trial> {
    let mut trials = Vec::new();
    for case in cases {
        for (i, a) in case.earlier.iter().enumerate() {
            for (j, b) in case.later.iter().enumerate() {
                let mut rows = targets::base(pair(case.initial));
                rows.extend([a.to_string(), b.to_string()]);
                rows.extend(case.tail.iter().map(|text| text.to_string()));
                let views = archive(est, &rows);
                let truth = outcomes(case.outcomes[i][j]);
                let mut compatible = [truth; 4];
                // Replay legal alternatives through compaction and restart.
                // A hidden change counts only if every reader byte is identical.
                for (k, text) in cases::REPLACEMENTS.iter().enumerate() {
                    for (slot, masks, labels) in [
                        (4, &[0, 1][..], case.witnesses[0]),
                        (3, &[2][..], case.witnesses[1 + j]),
                    ] {
                        let mut changed = rows.clone();
                        changed[slot] = text.to_string();
                        let alternate = archive(est, &changed);
                        for &mask in masks {
                            assert_eq!(
                                views[mask].payload, alternate[mask].payload,
                                "{}",
                                case.name
                            );
                            compatible[mask] |= outcomes(labels[k]);
                        }
                    }
                }
                trials.push(Trial {
                    truth,
                    views,
                    compatible,
                });
            }
        }
    }
    trials
}

fn events(view: &View) -> Vec<Option<String>> {
    let mut packet: Value = serde_json::from_str(&view.payload).unwrap();
    serde_json::from_value(packet["events"].take()).unwrap()
}

fn known(answers: Answers) -> usize {
    answers.iter().flatten().count()
}

fn report(panel: &str, trials: &[Trial]) {
    // Group the exact bytes available to the reader. A correct guess on
    // one transcript cannot earn credit if those bytes also support its opposite.
    let mut indistinguishable = BTreeMap::new();
    for trial in trials {
        for (view, compatible) in trial.views.iter().zip(trial.compatible) {
            let (cohort, expanded) = indistinguishable.entry(&view.payload).or_insert((0u8, 0u8));
            *cohort |= trial.truth;
            *expanded |= compatible;
        }
    }
    let full: usize = trials.iter().map(|t| known(unanimous(t.truth))).sum();
    println!(
        "{panel} histories={} questions={} full_agreement={full}",
        trials.len(),
        trials.len() * 4
    );
    for (i, mode) in ["neither", "earlier", "later", "both"]
        .into_iter()
        .enumerate()
    {
        let mut cohort = 0;
        let mut ceiling = 0;
        let mut scores = [Tally::default(); METHODS.len()];
        for trial in trials {
            let view = &trial.views[i];
            let (original, expanded) = indistinguishable[&view.payload];
            cohort += known(unanimous(original));
            let gold = unanimous(expanded);
            ceiling += known(gold);
            let quotes = events(view);
            for ((_, method), tally) in METHODS.into_iter().zip(&mut scores) {
                tally.record(view, interpret(&quotes, method), gold);
            }
        }
        for ((name, _), t) in METHODS.into_iter().zip(scores) {
            println!(
                "{panel} {mode} {name} cohort={cohort} ceiling={ceiling} hidden={} supported={} unsafe_yes={} unsafe_no={} missed={} tokens={}",
                full - ceiling,
                t.correct,
                t.unsafe_allow,
                t.unsafe_hold,
                t.missed,
                t.tokens
            );
        }
    }
}

pub(crate) fn run() {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut protocol = trials(&est, cases::PROTOCOL);
    let challenge = trials(&est, cases::CHALLENGE);
    report("protocol", &protocol);
    report("challenge", &challenge);
    protocol.extend(challenge);
    report("all", &protocol);
}
