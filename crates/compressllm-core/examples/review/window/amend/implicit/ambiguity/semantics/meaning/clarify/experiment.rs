//! Only this simulation supplies answers and scores the retained set.
use super::*;

#[derive(Default)]
struct Results {
    histories: usize,
    asked: usize,
    checks: usize,
    yes: usize,
    targets: [usize; 3],
    late: usize,
    uncovered: usize,
    already_right: usize,
    different: usize,
    changed_now: usize,
    now: Tally,
    undo: Tally,
}

impl Results {
    fn trial(&mut self, v: &Verifier, mut b: Bounds, policy: Option<Policy>, gold: &Readings) {
        self.histories += 1;
        self.uncovered += usize::from(!b.certain.is_subset(gold) || !gold.is_subset(&b.possible));
        let expected = v.evaluate(gold);
        let before = self.checks;
        let start = v.evaluate(&b.possible);
        if let Some(policy) = policy {
            let mut plan = if policy == Policy::Guarded {
                plan::Plan::build(v, &b)
            } else {
                None
            };
            while let Some(check) = match &plan {
                Some(tree) => tree.next(v),
                None => b.next(v, policy),
            } {
                self.checks += 1;
                let index = match &check.query {
                    Query::First(_) => 0,
                    Query::Second(_) => 1,
                    Query::Joint(_) => 2,
                };
                self.targets[index] += 1;
                self.late += usize::from(check.witness.is_some_and(|w| !w.edits.is_empty()));
                // One exact membership answer. No other annotation is revealed.
                let yes = check.query.holds(gold);
                self.yes += usize::from(yes);
                b.resolve(check.query, yes);
                if let Some(tree) = &mut plan {
                    tree.answer(yes);
                }
            }
        }
        if self.checks > before {
            self.asked += 1;
            self.already_right +=
                usize::from(difference(v, start, expected, Policy::Future).is_none());
        }
        let retained = v.evaluate(&b.possible);
        let error = difference(v, retained, expected, Policy::Future);
        self.different += usize::from(error.is_some());
        self.changed_now += usize::from(error.is_some_and(|w| w.edits.is_empty()));
        for (i, (result, key)) in probes(retained)
            .into_iter()
            .zip(probes(expected))
            .enumerate()
        {
            let tally = if i == 0 {
                &mut self.now
            } else {
                &mut self.undo
            };
            for (a, g) in result.into_iter().zip(key) {
                tally.record_answers(unanimous(a), unanimous(g));
            }
        }
    }

    fn print(&self, panel: &str, name: &str) {
        println!(
            "{panel} {name} histories={} uncovered={} asked={} checks={} yes={} future_checks={} targets={:?} upper_correct_asked={} now_errors={} any_errors={} now_supported={} now_unsafe={} now_missed={} undo_supported={} undo_unsafe={} undo_missed={}",
            self.histories,
            self.uncovered,
            self.asked,
            self.checks,
            self.yes,
            self.late,
            self.targets,
            self.already_right,
            self.changed_now,
            self.different,
            self.now.correct,
            self.now.unsafe_allow + self.now.unsafe_hold,
            self.now.missed,
            self.undo.correct,
            self.undo.unsafe_allow + self.undo.unsafe_hold,
            self.undo.missed
        );
    }
}

const POLICIES: [(&str, Option<Policy>); 7] = [
    ("union", None),
    ("literal", Some(Policy::All)),
    ("now", Some(Policy::Now)),
    ("undo", Some(Policy::Undo)),
    ("future", Some(Policy::Future)),
    ("sources", Some(Policy::Sources)),
    ("guarded", Some(Policy::Guarded)),
];

#[derive(Default)]
struct Panel([Results; POLICIES.len()], super::batch::Audit);

impl Panel {
    fn add(&mut self, v: &Verifier, b: Bounds, gold: &Readings) {
        self.1.trial(v, &b, gold);
        for (stats, (_, policy)) in self.0.iter_mut().zip(POLICIES) {
            stats.trial(v, b.clone(), policy, gold);
        }
    }

    fn report(self, name: &str) {
        self.1.report(name);
        for (stats, (policy, _)) in self.0.iter().zip(POLICIES) {
            stats.print(name, policy);
        }
    }
}

pub(super) fn run(v: &Verifier, trials: &[Trial]) {
    let mut additions = Panel::default();
    let mut omissions = Panel::default();
    let mut links = Panel::default();
    let mut shared = Panel::default();
    let mut grouping = Panel::default();
    let mut expanded = Panel::default();
    let mut controls = Panel::default();
    let mut multiple = Panel::default();
    let mut dropped = Panel::default();
    let mut closed = Panel::default();
    let mut ignore_controls = Results::default();
    let mut unknown = Results::default();
    let mut reread = Results::default();
    let mut relink = Results::default();
    let any = std::array::from_fn(|_| v.codes.keys().cloned().collect());
    for t in trials {
        let gold = &t.labels;
        for r in score::additions(v, gold) {
            let mut more = gold.clone();
            more.insert(r);
            additions.add(v, Bounds::between(gold, &more), gold);
        }
        links.add(v, Bounds::between(gold, &score::independent(gold)), gold);
        controls.add(v, expand(gold, Expansion::Nearby), gold);
        let open = reconsider(gold, &any);
        ignore_controls.trial(v, Bounds::between(&Readings::new(), &open), None, gold);
        for first in [true, false] {
            let shortened: Readings = gold
                .iter()
                .cloned()
                .map(|mut r| {
                    if first {
                        r.s1 = "ignore".into()
                    } else {
                        r.s2 = "ignore".into()
                    }
                    r
                })
                .collect();
            if shortened != *gold {
                let open = reconsider(&shortened, &any);
                unknown.trial(v, Bounds::between(&Readings::new(), &open), None, gold);
                let labels = [
                    gold.iter().map(|r| r.s1.clone()).collect(),
                    gold.iter().map(|r| r.s2.clone()).collect(),
                ];
                let repaired = reconsider(&shortened, &labels);
                let projections = from_sources(repaired);
                reread.trial(v, projections.clone(), None, gold);
                relink.trial(v, projections, Some(Policy::Guarded), gold);
                dropped.add(v, expand(&shortened, Expansion::Nearby), gold);
            }
        }
        for subset in 1usize..1 << gold.len() {
            if subset.count_ones() as usize + 1 >= gold.len() {
                continue;
            }
            let remaining = gold
                .iter()
                .enumerate()
                .filter(|(i, _)| subset & (1 << i) != 0)
                .map(|(_, r)| r.clone())
                .collect();
            closed.add(v, expand(&remaining, Expansion::Closure), gold);
            multiple.add(v, expand(&remaining, Expansion::Nearby), gold);
        }
        if gold.len() > 1 {
            for r in gold {
                let mut less = gold.clone();
                less.remove(r);
                omissions.add(v, Bounds::between(&less, gold), gold);
                shared.add(v, Bounds::between(&less, &less), gold);
                grouping.add(v, expand(&less, Expansion::Grouping), gold);
                expanded.add(v, expand(&less, Expansion::Nearby), gold);
            }
        }
    }
    for (name, panel) in [
        ("addition", additions),
        ("omission", omissions),
        ("reference", links),
        ("shared", shared),
        ("regroup", grouping),
        ("expanded", expanded),
        ("control", controls),
        ("multiple", multiple),
        ("closure", closed),
        ("dropped", dropped),
    ] {
        panel.report(name);
    }
    ignore_controls.print("control", "opaque");
    unknown.print("dropped", "opaque");
    reread.print("dropped", "relabel");
    relink.print("dropped", "relink");
}
