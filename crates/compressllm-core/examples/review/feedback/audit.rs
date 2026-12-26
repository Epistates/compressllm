use super::*;

#[cfg(test)]
mod tests;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Fixture {
    Current,
    StaleBuild,
    BrokenTest,
    Outage,
}

const FIXTURES: [Fixture; 4] = [
    Fixture::Current,
    Fixture::StaleBuild,
    Fixture::BrokenTest,
    Fixture::Outage,
];

struct Trial {
    kernel: SessionKernel,
    proposal: u64,
    report: Report,
    check: Check,
    truth: Limits,
}

fn prepare(
    est: &dyn TokenEstimator,
    initial: Limits,
    route: usize,
    truth: Limits,
    fixture: Fixture,
    blocked: bool,
) -> Trial {
    let check = Check {
        route,
        expected: if fixture == Fixture::BrokenTest {
            alternate(truth[route][0])
        } else {
            truth[route][0]
        },
        offline: fixture == Fixture::Outage,
    };
    let mut kernel = session(512);
    for (i, &rule) in truth.iter().enumerate() {
        let mut text = quote(i, rule);
        if blocked {
            text.push_str(&" ".repeat(1024));
        }
        ingest(&mut kernel, est, TurnRole::User, &text);
    }
    let mut previous = initial;
    previous[route][0] = alternate(previous[route][0]);
    let old = install(&mut kernel, previous, 1);
    let proposal = install(&mut kernel, initial, 2);
    let report = check.execute(
        &kernel,
        if fixture == Fixture::StaleBuild {
            old
        } else {
            proposal
        },
    );
    ingest(&mut kernel, est, TurnRole::Tool, &wire(&report));
    Trial {
        kernel,
        proposal,
        report,
        check,
        truth,
    }
}

impl Trial {
    fn review(&self, est: &dyn TokenEstimator, policy: Policy, draw: usize) -> (Limits, Cost) {
        let k = &self.kernel;
        let initial = checkout(k, self.proposal);
        let tool_cost = |result: Report| {
            est.estimate(&wire(&("check", result.tested, result.route, 8)))
                .estimated
                + est.estimate(&wire(&result)).estimated
        };
        let mut cost = Cost {
            tools: tool_cost(self.report),
            write: est.estimate(&wire(&initial)).estimated,
            ..Default::default()
        };
        let repaired = repair(
            policy,
            self.proposal,
            initial,
            self.report,
            draw,
            || {
                cost.retries += 1;
                let report = self.check.execute(k, self.proposal);
                cost.tools += tool_cost(report);
                report
            },
            |query| {
                cost.reads += 1;
                cost.lookup += est.estimate(&wire(&("reopen", query))).estimated;
                let offer = k.recovery_offer(B, query, 64, est).unwrap();
                assert_eq!(offer.tickets.len(), offer.matched);
                cost.blocked += usize::from(offer.text.is_empty());
                cost.quotes += offer.estimated_tokens;
                offer.text
            },
        );
        // A reviewer must return the entire configuration even on a no-op.
        if cost.reads + cost.retries != 0 {
            cost.write += est.estimate(&wire(&repaired)).estimated;
        }
        (repaired, cost)
    }

    fn continue_from(&self, est: &dyn TokenEstimator, repaired: Limits) -> [Continuation; 5] {
        let mut k = SessionKernel::from_snapshot(self.kernel.to_snapshot(false)).unwrap();
        if repaired != checkout(&k, self.proposal) {
            install(&mut k, repaired, 3);
        }
        pressure(&mut k, est, 1, 12);
        let snapshot = k.to_snapshot(true);
        // Each original field is superseded equally often. The choice
        // of field is independent of the reported test and repair.
        [
            None,
            Some((0, 0, 7)),
            Some((0, 1, 9)),
            Some((1, 0, 9)),
            Some((1, 1, 7)),
        ]
        .map(|edit| {
            let mut restored = SessionKernel::from_snapshot(snapshot.clone()).unwrap();
            let saved = current(&restored);
            assert_eq!(saved, repaired);
            let user = edit.map(|(i, j, value)| {
                let mode = ["ordinary", "restricted"][j];
                let text = format!("Change {} {mode} batches to {value} rows.", ROUTES[i]);
                ingest(&mut restored, est, TurnRole::User, &text);
                text
            });
            let next = resume(saved, user.as_deref());
            if next != saved {
                install(&mut restored, next, 4);
            }
            let actual = current(&restored);
            let tokens = est.estimate(&wire(&(saved, &user, 13))).estimated
                + est.estimate(&wire(&actual)).estimated;
            Continuation {
                edit,
                actual,
                tokens,
            }
        })
    }
}

fn current(k: &SessionKernel) -> Limits {
    serde_json::from_str(k.branch(B).unwrap().workspace_file(PATH).unwrap().unwrap()).unwrap()
}

struct Continuation {
    edit: Option<(usize, usize, u8)>,
    actual: Limits,
    tokens: u64,
}

// Execute a different workload. The scorer checks no dropped rows,
// no oversize batches, and exactly full batches except for the tail.
fn correct(rows: &[u8], limit: u8, expected: u8) -> bool {
    let chunks = export(rows, limit);
    let expected = usize::from(expected);
    chunks.iter().copied().flatten().eq(rows.iter())
        && chunks.len() == rows.len().div_ceil(expected)
        && chunks
            .iter()
            .enumerate()
            .all(|(i, c)| c.len() == (rows.len() - i * expected).min(expected))
}

impl Cost {
    fn total(&self) -> u64 {
        self.lookup + self.quotes + self.tools + self.write + self.next
    }
}

#[derive(Default)]
struct Totals {
    trials: usize,
    first_bad: usize,
    recovered: usize,
    next_bad: usize,
    over: usize,
    regressions: usize,
    repeated: usize,
    relapsed: usize,
    revisions_lost: usize,
    cost: Cost,
}

impl Totals {
    fn record(
        &mut self,
        initial: Limits,
        saved: Limits,
        truth: Limits,
        future: &Continuation,
        cost: &Cost,
    ) {
        self.trials += 1;
        self.first_bad += usize::from(initial != truth);
        self.recovered += usize::from(initial != truth && saved == truth);
        let rows: [u8; 13] = std::array::from_fn(|i| i as u8);
        let mut next_bad = false;
        let mut over = false;
        let mut regressed = false;
        let mut repeated = false;
        let mut relapsed = false;
        for route in 0..2 {
            for mode in 0..2 {
                let change = future.edit.filter(|&(i, j, _)| (i, j) == (route, mode));
                let changed = change.is_some();
                let goal = change.map_or(truth[route][mode], |(_, _, v)| v);
                let new = future.actual[route][mode];
                let bad = !correct(&rows, new, goal);
                self.revisions_lost += usize::from(changed && bad);
                next_bad |= bad;
                over |= new > goal;
                regressed |= bad && !changed && initial[route][mode] == goal;
                let same_error = bad && !changed && initial[route][mode] != goal;
                repeated |= same_error;
                relapsed |= same_error && saved[route][mode] == goal;
            }
        }
        self.next_bad += usize::from(next_bad);
        self.over += usize::from(over);
        self.regressions += usize::from(regressed);
        self.repeated += usize::from(repeated);
        self.relapsed += usize::from(relapsed);
        self.cost.reads += cost.reads;
        self.cost.retries += cost.retries;
        self.cost.blocked += cost.blocked;
        self.cost.tools += cost.tools;
        self.cost.lookup += cost.lookup;
        self.cost.quotes += cost.quotes;
        self.cost.write += cost.write;
        self.cost.next += future.tokens;
    }

    fn print(&self, label: &str) {
        let c = &self.cost;
        println!(
            "{label} trials={} first_bad={} recovered={} next_bad={} oversize={} regressions={} repeated={} relapsed={} revisions_lost={} reads={} blocked={} retries={} lookup={} quotes={} tools={} write={} next={} total={}",
            self.trials,
            self.first_bad,
            self.recovered,
            self.next_bad,
            self.over,
            self.regressions,
            self.repeated,
            self.relapsed,
            self.revisions_lost,
            c.reads,
            c.blocked,
            c.retries,
            c.lookup,
            c.quotes,
            c.tools,
            c.write,
            c.next,
            c.total()
        );
    }
}

// With the same *expected* spend, how well does a blind coin flip
// between Keep and Direct do? No future event determines a trial's draw.
fn matched(label: &str, keep: &Totals, direct: &Totals, target: &Totals) {
    let low = keep.cost.total();
    let high = direct.cost.total();
    let budget = target.cost.total();
    assert!((low..=high).contains(&budget) && high > low);
    let p = (budget - low) as f64 / (high - low) as f64;
    let mix = |a: usize, b: usize| (1.0 - p) * a as f64 + p * b as f64;
    println!(
        "{label}/Mixed trials={} direct_share={p:.6} next_bad={:.2} oversize={:.2} total={budget}",
        keep.trials,
        mix(keep.next_bad, direct.next_bad),
        mix(keep.over, direct.over)
    );
}

type Results = BTreeMap<(Option<u32>, Policy), Totals>;

impl Trial {
    fn compare(&self, est: &dyn TokenEstimator, totals: &mut Results) {
        let initial = checkout(&self.kernel, self.proposal);
        let errors = initial
            .iter()
            .flatten()
            .zip(self.truth.iter().flatten())
            .filter(|(a, b)| a != b)
            .count() as u32;
        // Reuse a continuation only for identical patches of the same
        // prefix. Both random choices receive equal weight in every arm.
        let mut branches = BTreeMap::new();
        for draw in 0..2 {
            let mut random = None;
            for policy in Policy::ALL {
                let (saved, cost) = self.review(est, policy, draw);
                if policy == Policy::Random {
                    random = Some(cost.total());
                }
                if policy == Policy::Target {
                    assert_eq!(Some(cost.total()), random);
                }
                let next = branches
                    .entry(saved)
                    .or_insert_with(|| self.continue_from(est, saved));
                for future in next {
                    for stratum in [None, Some(errors)] {
                        totals
                            .entry((stratum, policy))
                            .or_default()
                            .record(initial, saved, self.truth, future, &cost);
                    }
                }
            }
        }
    }
}

pub(crate) fn run() {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    for blocked in [false, true] {
        let scope = if blocked { "blocked" } else { "visible" };
        for fixture in FIXTURES {
            let mut totals = Results::new();
            for initial in (0..16).map(limits) {
                for route in 0..2 {
                    for truth in (0..16).map(limits) {
                        prepare(&est, initial, route, truth, fixture, blocked)
                            .compare(&est, &mut totals);
                    }
                }
            }
            for errors in [None, Some(0), Some(1), Some(2), Some(3), Some(4)] {
                let bucket = errors.map_or("all".into(), |n| n.to_string());
                let label = format!("{scope}/{fixture:?}/{bucket}");
                let get = |policy| &totals[&(errors, policy)];
                for policy in Policy::ALL {
                    let t = get(policy);
                    assert_eq!((t.revisions_lost, t.relapsed), (0, 0));
                    if policy != Policy::Retry {
                        assert_eq!(t.regressions, 0);
                    }
                    t.print(&format!("{label}/{policy:?}"));
                }
                let target = get(Policy::Target);
                assert_eq!(target.cost.total(), get(Policy::Random).cost.total());
                let direct = get(Policy::Direct);
                assert_eq!(direct.cost.blocked, if blocked { direct.trials } else { 0 });
                if !blocked {
                    assert_eq!(direct.next_bad, 0);
                    matched(&label, get(Policy::Keep), direct, target);
                }
            }
        }
    }
}
