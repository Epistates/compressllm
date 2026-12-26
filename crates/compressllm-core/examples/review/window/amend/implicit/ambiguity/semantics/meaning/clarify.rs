//! Clarify a disputed *joint* reading only when it can affect a decision.
//! The planner never sees the fixture, request ID or reference annotations.
use super::*;

mod batch;
mod experiment;
mod plan;
#[cfg(test)]
mod tests;

#[derive(Clone, Debug, PartialEq, Eq)]
struct Bounds {
    certain: Readings,
    possible: Readings,
    confirmed: BTreeSet<Query>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Policy {
    All,
    Now,
    Undo,
    Future,
    Sources,
    Guarded,
}

#[derive(Debug, PartialEq, Eq)]
struct Witness<'a> {
    project: usize,
    edits: Vec<&'a str>,
    question: usize,
    before: Option<bool>,
    after: Option<bool>,
}

impl Witness<'_> {
    fn key(&self) -> (usize, usize, usize) {
        (self.edits.len(), self.project, self.question)
    }
}

fn difference<'a>(
    v: &'a Verifier,
    left: [State; 2],
    right: [State; 2],
    policy: Policy,
) -> Option<Witness<'a>> {
    left.into_iter()
        .zip(right)
        .enumerate()
        .filter_map(|(project, (a, b))| {
            let edits = if unanimous(a.now) != unanimous(b.now) {
                Vec::new()
            } else {
                match policy {
                    Policy::Now => return None,
                    Policy::Undo => vec!["cancel"],
                    Policy::Future | Policy::Sources | Policy::Guarded => {
                        score::distinguish(v, a, b)?
                    }
                    Policy::All => unreachable!("literal review needs no witness"),
                }
            };
            let replay = |mut state: State| {
                for edit in &edits {
                    let name = ["rook", "oak"][project];
                    let (_, op) = v.codes[&format!("{name}.{edit}")].unwrap();
                    state = op.apply(state, Scoped);
                }
                unanimous(state.now)
            };
            let (x, y) = (replay(a), replay(b));
            let question = (0..4).find(|&i| x[i] != y[i])?;
            Some(Witness {
                project,
                edits,
                question,
                before: x[question],
                after: y[question],
            })
        })
        .min_by_key(Witness::key)
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Query {
    First(String),
    Second(String),
    Joint(Reading),
}

impl Query {
    fn matches(&self, r: &Reading) -> bool {
        match self {
            Self::First(code) => r.s1 == *code,
            Self::Second(code) => r.s2 == *code,
            Self::Joint(pair) => r == pair,
        }
    }

    fn holds(&self, readings: &Readings) -> bool {
        readings.iter().any(|r| self.matches(r))
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Check<'a> {
    query: Query,
    witness: Option<Witness<'a>>,
}

impl Bounds {
    fn between(a: &Readings, b: &Readings) -> Self {
        Self {
            certain: a.intersection(b).cloned().collect(),
            possible: a.union(b).cloned().collect(),
            confirmed: BTreeSet::new(),
        }
    }

    // A negative answer about one source rules out every pairing with
    // that label. Prefer the largest such group, breaking ties by source.
    fn query(&self, r: &Reading, policy: Policy) -> Query {
        if policy == Policy::Sources {
            let first = Query::First(r.s1.clone());
            let second = Query::Second(r.s2.clone());
            if let Some(q) = [second, first]
                .into_iter()
                .filter(|q| !q.holds(&self.certain) && !self.confirmed.contains(q))
                .max_by_key(|q| self.possible.iter().filter(|s| q.matches(s)).count())
            {
                return q;
            }
        }
        Query::Joint(r.clone())
    }

    fn next<'a>(&self, v: &'a Verifier, policy: Policy) -> Option<Check<'a>> {
        let mut optional = self.possible.difference(&self.certain);
        if policy == Policy::All {
            let reading = optional.next()?.clone();
            return Some(Check {
                query: Query::Joint(reading),
                witness: None,
            });
        }
        // With a nonempty lower bound, every possible disagreement has a
        // witness in at least one single addition. Unanimity can only be
        // lost, never gained, by adding readings to a nonempty set.
        let mut base = self.certain.clone();
        if base.is_empty() {
            // No common reading. Compare singletons against the first.
            // Agreement of all singletons implies agreement of every
            // nonempty subset. Do not confuse an empty set with a world.
            base.insert(self.possible.first()?.clone());
        }
        let left = v.evaluate(&base);
        optional
            .filter(|r| !base.contains(*r))
            .filter_map(|r| {
                let mut other = self.certain.clone();
                other.insert(r.clone());
                let witness = difference(v, left, v.evaluate(&other), policy)?;
                Some((
                    witness.key(),
                    Check {
                        query: self.query(r, policy),
                        witness: Some(witness),
                    },
                ))
            })
            .min_by_key(|(key, _)| *key)
            .map(|(_, check)| check)
    }

    fn resolve(&mut self, q: Query, yes: bool) {
        assert!(q.holds(&self.possible) && !q.holds(&self.certain));
        if yes {
            self.confirmed.insert(q);
        } else {
            self.possible.retain(|r| !q.matches(r));
        }
        self.propagate();
    }

    fn propagate(&mut self) {
        // A yes establishes existence, never an arbitrary pairing. It
        // becomes a definite reading only once one matching pair remains.
        for known in &self.confirmed {
            let mut matching = self.possible.iter().filter(|r| known.matches(r));
            let Some(first) = matching.next() else {
                // Conflicting replies or a reading outside the candidate set.
                // Withhold every decision.
                self.possible.clear();
                self.certain.clear();
                return;
            };
            if matching.next().is_none() {
                self.certain.insert(first.clone());
            }
        }
    }
}

// Insert structural alternatives without changing field values or verbs.
// Flipping both owners preserves a shared or opposite project reference.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Expansion {
    Owners,
    Grouping,
    Nearby,
    Closure,
}

fn expand(readings: &Readings, mode: Expansion) -> Bounds {
    let swap = |s: &str| match s.split_once('.') {
        Some(("rook", op)) => format!("oak.{op}"),
        Some(("oak", op)) => format!("rook.{op}"),
        _ => s.to_string(),
    };
    let regroup = |s: &str| {
        if s.contains(".atomic_") {
            s.replace(".atomic_", ".then_")
        } else {
            s.replace(".then_", ".atomic_")
        }
    };
    let mut b = Bounds::between(readings, readings);
    for r in readings {
        let (a, second) = (&r.s1, &r.s2);
        if mode != Expansion::Owners {
            b.possible.insert(Reading {
                s1: regroup(a),
                s2: second.clone(),
            });
            b.possible.insert(Reading {
                s1: a.clone(),
                s2: regroup(second),
            });
        }
        if mode != Expansion::Grouping {
            for (s1, s2) in [
                (swap(a), second.clone()),
                (a.clone(), swap(second)),
                (swap(a), swap(second)),
            ] {
                b.possible.insert(Reading { s1, s2 });
            }
        }
    }
    if mode == Expansion::Closure {
        loop {
            let next = expand(&b.possible, Expansion::Nearby).possible;
            if next == b.possible {
                break;
            }
            b.possible = next;
        }
    }
    b
}

// Only the projections of an independent source review are known. Each
// code must appear at least once, but its partner can remain unresolved.
fn from_sources(possible: Readings) -> Bounds {
    let confirmed = possible
        .iter()
        .flat_map(|r| [Query::First(r.s1.clone()), Query::Second(r.s2.clone())])
        .collect();
    let mut b = Bounds {
        certain: Readings::new(),
        possible,
        confirmed,
    };
    b.propagate();
    b
}

// A dropped action could be any operation in the supported vocabulary.
// A replacement label set is specific to one source. It conveys no links.
fn reconsider(readings: &Readings, labels: &[BTreeSet<String>; 2]) -> Readings {
    let mut result = readings.clone();
    if readings.iter().all(|r| r.s1 == "ignore") {
        result = result
            .iter()
            .flat_map(|r| {
                labels[0].iter().map(|s1| Reading {
                    s1: s1.clone(),
                    s2: r.s2.clone(),
                })
            })
            .collect();
    }
    if readings.iter().all(|r| r.s2 == "ignore") {
        result = result
            .iter()
            .flat_map(|r| {
                labels[1].iter().map(|s2| Reading {
                    s1: r.s1.clone(),
                    s2: s2.clone(),
                })
            })
            .collect();
    }
    result
}

// The joint reader supplies the lower bound. Propose only additions
// whose presence can change at least one current or future decision.
pub(super) fn candidates(v: &Verifier, joint: &Readings, owners: bool) -> Readings {
    if joint.is_empty() {
        return Readings::new();
    }
    let mut b = Bounds::between(joint, joint);
    if owners {
        b.possible = expand(joint, Expansion::Owners).possible;
    }
    b.possible = score::independent(&b.possible);
    b.batch(v)
}

// Preserve observed action pairs. A relation on projects alone cannot
// settle whether an ignored quote actually contained an action.
pub(super) fn conditional(v: &Verifier, joint: &Readings) -> Readings {
    if joint.iter().any(|r| r.s1 == "ignore" || r.s2 == "ignore") {
        return Readings::new();
    }
    expand(joint, Expansion::Owners).batch(v)
}

pub(super) fn needs_links(v: &Verifier, choices: &Readings) -> bool {
    from_sources(choices.clone())
        .next(v, Policy::Future)
        .is_some()
}

pub(super) fn audit(v: &Verifier, trials: &[Trial]) {
    experiment::run(v, trials);
}

// A diagnostic for two saved completions of the same frozen request.
// Explain the first consequential contrast, without consulting a Trial.
fn diagnostic(v: &Verifier, left: &str, right: &str) -> Value {
    let parse = |raw| v.parse(raw).filter(|rs| !rs.is_empty());
    let (Some(a), Some(b)) = (parse(left), parse(right)) else {
        return json!({"status":"unavailable"});
    };
    let bounds = Bounds::between(&a, &b);
    let Some(check) = bounds.next(v, Policy::Future) else {
        return json!({"status":"equivalent_within_bounds"});
    };
    let Query::Joint(r) = check.query else {
        unreachable!()
    };
    let shared = |q: Query| q.holds(&a) && q.holds(&b);
    let first = shared(Query::First(r.s1.clone()));
    let second = shared(Query::Second(r.s2.clone()));
    let focus = match (first, second) {
        (true, true) => "link",
        (false, true) => "s1",
        (true, false) => "s2",
        (false, false) => "both",
    };
    let witness = check.witness.unwrap();
    let answer = |a| match a {
        Some(true) => "yes",
        Some(false) => "no",
        None => "undetermined",
    };
    let anchor = if bounds.certain.is_empty() {
        bounds
            .possible
            .first()
            .map(|r| json!({"s1":r.s1,"s2":r.s2}))
    } else {
        None
    };
    json!({
        "anchor":anchor,
        "status":"review","focus":focus,
        "admissible_together":{"s1":r.s1,"s2":r.s2},
        "comparison": if bounds.certain.is_empty() {"two_singletons"} else {"add_to_intersection"},
        "project":(["rook","oak"][witness.project]),"continuation":witness.edits,
        "question":(["normal","freeze","either","both"][witness.question]),
        "outcomes":[answer(witness.before),answer(witness.after)]
    })
}

pub(super) fn contrast(v: &Verifier, requests: &Requests, left: &Replies, right: &Replies) {
    for id in requests.0.keys() {
        let detail = diagnostic(v, left.content(id), right.content(id));
        println!("{}", json!({"id":id,"contrast":detail}));
    }
}
