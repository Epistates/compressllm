use super::*;
use std::collections::VecDeque;

// Projects cannot affect one another in this protocol. A discrepancy in
// any interleaving has a witness using only the queried project's edits.
// Explore the reachable product until a decision differs or it closes.
pub(super) fn distinguish(verifier: &Verifier, left: State, right: State) -> Option<Vec<&str>> {
    let mut queue = VecDeque::from([(left, right, Vec::new())]);
    let mut seen = BTreeSet::new();
    while let Some((a, b, path)) = queue.pop_front() {
        if a == b || !seen.insert((a, b)) {
            continue;
        }
        if unanimous(a.now) != unanimous(b.now) {
            return Some(path);
        }
        for (name, action) in &verifier.codes {
            // Both projects have the same transformation alphabet.
            if let Some((0, op)) = action {
                let mut next = path.clone();
                next.push(name.split_once('.').unwrap().1);
                queue.push_back((op.apply(a, Scoped), op.apply(b, Scoped), next));
            }
        }
    }
    None
}

#[derive(Default)]
pub(super) struct Stats {
    trials: usize,
    invalid: usize,
    empty: usize,
    exact: usize,
    omitted: usize,
    added: usize,
    now_equal: usize,
    undo_exposes: usize,
    later: usize,
    example: Option<String>,
    decisions: [Tally; 2],
}

impl Stats {
    pub(super) fn completion(&mut self, v: &Verifier, t: &Trial, reading: Option<&Readings>) {
        self.invalid += usize::from(reading.is_none());
        self.empty += usize::from(reading.is_some_and(Readings::is_empty));
        self.record(v, t, reading.unwrap_or(&Readings::new()));
    }

    fn record(&mut self, verifier: &Verifier, t: &Trial, readings: &Readings) {
        self.trials += 1;
        self.exact += usize::from(*readings == t.labels);
        self.omitted += t.labels.difference(readings).count();
        self.added += readings.difference(&t.labels).count();
        let states = verifier.evaluate(readings);
        let output = probes(states);
        let mut same = [true; 2];
        for (i, projects) in output.into_iter().enumerate() {
            for (mask, gold) in projects.into_iter().zip(t.expected[i]) {
                let answers = unanimous(mask);
                let expected = unanimous(gold);
                self.decisions[i].record_answers(answers, expected);
                same[i] &= answers == expected;
            }
        }
        self.now_equal += usize::from(same[0]);
        self.undo_exposes += usize::from(same[0] && !same[1]);
        if same == [true, true] && *readings != t.labels {
            let reference = verifier.evaluate(&t.labels);
            let witness = states
                .into_iter()
                .zip(reference)
                .zip(["rook", "oak"])
                .filter_map(|((a, b), project)| {
                    distinguish(verifier, a, b).map(|path| (project, path))
                })
                .min_by_key(|(_, path)| path.len());
            if let Some((project, path)) = witness {
                self.later += 1;
                self.example.get_or_insert_with(|| {
                    let changes = readings.symmetric_difference(&t.labels).collect::<Vec<_>>();
                    format!(
                        "id={} changed={changes:?} project={project} continuation={path:?}",
                        t.id
                    )
                });
            }
        }
    }

    pub(super) fn report(&self, arm: &str) {
        println!(
            "{arm} trials={} invalid={} empty={} exact={} omitted={} added={} now_equal={} undo_exposes={} other_exposes={} equivalent={}",
            self.trials,
            self.invalid,
            self.empty,
            self.exact,
            self.omitted,
            self.added,
            self.now_equal,
            self.undo_exposes,
            self.later,
            self.now_equal - self.undo_exposes - self.later
        );
        if let Some(example) = &self.example {
            println!("{arm} witness {example}");
        }
        for (probe, d) in ["now", "undo"].into_iter().zip(&self.decisions) {
            println!(
                "{arm} {probe} supported={} unsafe_yes={} unsafe_no={} missed={}",
                d.correct, d.unsafe_allow, d.unsafe_hold, d.missed
            );
        }
    }
}

pub(super) fn saved(verifier: &Verifier, trials: &[Trial], replies: &Replies) {
    let mut stats = Stats::default();
    for t in trials {
        let readings = verifier.parse(replies.content(&t.id));
        stats.completion(verifier, t, readings.as_ref());
        let readings = readings.unwrap_or_default();
        if readings != t.labels {
            println!(
                "saved id={} omitted={:?} added={:?}",
                t.id,
                t.labels.difference(&readings).collect::<Vec<_>>(),
                readings.difference(&t.labels).collect::<Vec<_>>()
            );
        }
    }
    stats.report("saved");
}

// The cross product preserves every individual source label, while
// discarding dependencies between the two interpretations.
pub(super) fn independent(labels: &Readings) -> Readings {
    labels
        .iter()
        .flat_map(|a| {
            labels.iter().map(move |b| Reading {
                s1: a.s1.clone(),
                s2: b.s2.clone(),
            })
        })
        .collect()
}

// Add exactly one spurious joint reading by changing just one of its
// source labels. Count each distinct resulting set once per history.
pub(super) fn additions(verifier: &Verifier, labels: &Readings) -> Readings {
    let mut extra = Readings::new();
    for r in labels {
        for code in verifier.codes.keys() {
            for candidate in [
                Reading {
                    s1: code.clone(),
                    s2: r.s2.clone(),
                },
                Reading {
                    s1: r.s1.clone(),
                    s2: code.clone(),
                },
            ] {
                if !labels.contains(&candidate) {
                    extra.insert(candidate);
                }
            }
        }
    }
    extra
}

fn perturbations(verifier: &Verifier, trials: &[Trial]) -> [Stats; 4] {
    let mut reference = Stats::default();
    let mut mixed = Stats::default();
    let mut omit = Stats::default();
    let mut add = Stats::default();
    for t in trials {
        reference.record(verifier, t, &t.labels);
        let product = independent(&t.labels);
        assert!(product.len() <= MAX_READINGS);
        mixed.record(verifier, t, &product);
        let mut labels = t.labels.clone();
        if labels.len() > 1 {
            for r in &t.labels {
                labels.remove(r);
                omit.record(verifier, t, &labels);
                labels.insert(r.clone());
            }
        }
        assert!(labels.len() < MAX_READINGS);
        for r in additions(verifier, &t.labels) {
            labels.insert(r.clone());
            add.record(verifier, t, &labels);
            labels.remove(&r);
        }
    }
    [reference, mixed, omit, add]
}

pub(super) fn audit(verifier: &Verifier, trials: &[Trial]) {
    let [reference, mixed, omit, add] = perturbations(verifier, trials);
    reference.report("reference");
    mixed.report("independent");
    omit.report("omit_one");
    add.report("add_one");
}

#[test]
fn perturbations_separate_lost_and_invented_readings() {
    let verifier = Verifier::new();
    let trials = Pilot::freeze(&verifier, false).annotate(&verifier);
    let [reference, mixed, omit, add] = perturbations(&verifier, &trials);
    assert_eq!(reference.exact, 24);
    assert_eq!(reference.decisions.map(|d| d.correct), [157, 145]);
    assert_eq!((mixed.exact, mixed.added, mixed.omitted), (18, 16, 0));
    assert_eq!(
        (omit.trials, omit.now_equal, omit.undo_exposes, omit.later),
        (28, 16, 7, 1)
    );
    assert_eq!(
        (add.trials, add.now_equal, add.undo_exposes, add.later),
        (2214, 777, 229, 188)
    );
    // Narrowing a nonempty set preserves every supported answer.
    // Enlarging it can withhold an answer but cannot invent one.
    for d in omit.decisions {
        assert_eq!(d.missed, 0);
    }
    for d in add.decisions.into_iter().chain(mixed.decisions) {
        assert_eq!((d.unsafe_allow, d.unsafe_hold), (0, 0));
    }
}
