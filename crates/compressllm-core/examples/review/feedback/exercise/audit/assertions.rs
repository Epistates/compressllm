//! Only this fixture builds expected operands and scores the new workload.
use super::super::evidence::{Comparison, Origin, Record, compile, whole_run};
use super::*;

const CURRENT: u64 = 2;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Source {
    Current,
    Missing,
    Circular,
    Old,
    Unrelated,
    Unattributed,
    Mixed,
}

fn capture(
    trace: &Trace,
    expected: [usize; 4],
    old: [usize; 4],
    source: Source,
    comparison: Comparison,
) -> Vec<Record> {
    let mut records = Vec::new();
    for (i, &fields) in trace.fields.iter().enumerate() {
        if fields == 0 {
            continue;
        }
        let actual = trace.counts[i];
        let (origin, target) = match source {
            Source::Missing => continue,
            Source::Circular => (Origin::Proposal, actual),
            Source::Old => (Origin::Fixture(CURRENT - 1), old[i]),
            Source::Unrelated => (Origin::Constant, 3 * fields.count_ones() as usize),
            Source::Unattributed => (Origin::Unknown, actual),
            Source::Mixed if records.is_empty() => (Origin::Proposal, actual),
            Source::Current | Source::Mixed => (Origin::Fixture(CURRENT), expected[i]),
        };
        let passed = match comparison {
            Comparison::Equal => target == actual,
            Comparison::AtMost => target >= actual,
        };
        records.push(Record {
            fields,
            rows: trace.rows,
            actual,
            origin,
            comparison,
            passed,
            expected: Some(target),
        });
    }
    records
}

// Strong control. Rerun only the independently attributed assertions.
// For both operators the reference itself passes and simultaneously
// attains every boundary. The componentwise maximum across all successful
// runs therefore recovers even the hidden upper bounds in this fixture.
fn replay(
    kind: CheckKind,
    file: u8,
    trace: &Trace,
    checked: [bool; 4],
    accepts: impl Fn(&[usize; 4]) -> bool,
) -> Probe {
    let mask = trace.fields.iter().zip(checked).fold(
        0,
        |mask, (&fields, used)| {
            if used { mask | fields } else { mask }
        },
    );
    let mut maximum = [0; 4];
    let mut outputs = Vec::new();
    for delta in 0..16 {
        if delta & !mask != 0 {
            continue;
        }
        let counts = if delta == 0 {
            trace.counts
        } else {
            execute(kind, trace.read(), limits(file ^ delta)).counts
        };
        if accepts(&counts) {
            for (high, value) in maximum.iter_mut().zip(counts) {
                *high = (*high).max(value);
            }
        }
        outputs.push((file ^ delta, counts));
    }
    let mut remaining = Candidates(0);
    for &(variant, counts) in &outputs {
        if (0..4).all(|i| !checked[i] || counts[i] == maximum[i]) {
            remaining.0 |= assume(variant, mask).0;
        }
    }
    Probe {
        remaining,
        replays: outputs.len() - 1,
    }
}

#[derive(Clone, Copy, Debug, Ord, PartialOrd, Eq, PartialEq)]
enum Method {
    Full,
    Read,
    Blind,
    Whole,
    FirstFailure,
    Verdicts,
    Operands,
    Replay,
}

#[derive(Default)]
struct Results {
    cases: usize,
    bytes: usize,
    weaker: usize,
    scores: BTreeMap<Method, Score>,
}

impl Results {
    fn record(
        &mut self,
        file: u8,
        truth: u8,
        trace: &Trace,
        records: &[Record],
        ceiling: Probe,
        offers: &BTreeMap<&str, Offer>,
    ) -> Candidates {
        self.cases += 1;
        self.bytes += wire(&records).len();
        let mut redacted = records.to_vec();
        for record in &mut redacted {
            record.expected = None;
        }
        let end = redacted.iter().position(|r| !r.passed);
        let whole = whole_run(&redacted, CURRENT, end.is_none());
        let prefix = &redacted[..end.map_or(redacted.len(), |i| i + 1)];
        let first = compile(prefix, CURRENT);
        let verdicts = compile(&redacted, CURRENT);
        let operands = compile(records, CURRENT);
        let mut blind = records.to_vec();
        for record in &mut blind {
            record.origin = Origin::Fixture(CURRENT);
        }
        assert_eq!(operands, ceiling.remaining);
        assert!(operands.has(truth));
        assert_eq!(verdicts.intersect(operands), operands);
        assert_eq!(first.intersect(verdicts), verdicts);
        assert_eq!(whole.intersect(first), first);
        self.weaker += usize::from(verdicts != operands);
        for (method, set, calls) in [
            (Method::Full, Candidates::ALL, 0),
            (Method::Read, assume(file, trace.read()), 0),
            (Method::Blind, compile(&blind, CURRENT), 0),
            (Method::Whole, whole, 0),
            (Method::FirstFailure, first, 0),
            (Method::Verdicts, verdicts, 0),
            (Method::Operands, operands, 0),
            (Method::Replay, ceiling.remaining, ceiling.replays),
        ] {
            self.scores.entry(method).or_default().record(
                set,
                operands.fixed(),
                truth,
                calls,
                offers,
            );
        }
        verdicts
    }

    fn print(&self, label: &str) {
        println!(
            "{label} cases={} weaker={} record_bytes={}",
            self.cases, self.weaker, self.bytes
        );
        for (method, s) in &self.scores {
            assert_eq!(s.exact + s.wrong + s.held, self.cases);
            if !matches!(method, Method::Read | Method::Blind) {
                assert_eq!(s.exact, self.cases);
            }
            println!(
                "{label}/{method:?} exact={} wrong={} held={} skip={} one={} both={} tokens={} replays={}",
                s.exact, s.wrong, s.held, s.no_read, s.one, s.both, s.tokens, s.replays
            );
        }
    }
}

const PANELS: [(Source, Comparison); 8] = [
    (Source::Current, Comparison::Equal),
    (Source::Current, Comparison::AtMost),
    (Source::Missing, Comparison::Equal),
    (Source::Circular, Comparison::Equal),
    (Source::Old, Comparison::Equal),
    (Source::Unrelated, Comparison::AtMost),
    (Source::Unattributed, Comparison::Equal),
    (Source::Mixed, Comparison::Equal),
];

pub(crate) fn run() {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut panels = BTreeMap::<String, Results>::new();
    let mut pairs = Score::default();
    let mut declared = Score::default();
    for file in 0..16 {
        for truth in 0..16 {
            let (installed, offers) = archive(&est, limits(truth), limits(file));
            let mut passed = Vec::new();
            for kind in KINDS {
                for jobs in 1..16 {
                    // Before running the exporter, what could the author
                    // already infer from the independent test specification?
                    let expected = expected_counts(kind, jobs, truth);
                    let prior =
                        Candidates::matching(|n| expected_counts(kind, jobs, n) == expected);
                    declared.record(prior, prior.fixed(), truth, 0, &offers);
                    let trace = execute(kind, jobs, installed);
                    let old = expected_counts(kind, jobs, truth ^ 1);
                    for (source, comparison) in PANELS {
                        let records = capture(&trace, expected, old, source, comparison);
                        let checked = trace.fields.map(|fields| {
                            records
                                .iter()
                                .any(|r| r.fields == fields && r.origin == Origin::Fixture(CURRENT))
                        });
                        let ceiling = replay(kind, file, &trace, checked, |actual| {
                            (0..4).all(|i| {
                                !checked[i]
                                    || match comparison {
                                        Comparison::Equal => actual[i] == expected[i],
                                        Comparison::AtMost => actual[i] <= expected[i],
                                    }
                            })
                        });
                        if source == Source::Current {
                            assert_eq!(prior, ceiling.remaining);
                        }
                        let pass = records.iter().all(|r| r.passed);
                        let label = if source == Source::Current {
                            format!("{comparison:?}-{}", if pass { "pass" } else { "fail" })
                        } else {
                            format!("{source:?}")
                        };
                        let verdicts = panels
                            .entry(label)
                            .or_default()
                            .record(file, truth, &trace, &records, ceiling, &offers);
                        if source == Source::Current && comparison == Comparison::Equal && pass {
                            assert_eq!(verdicts, ceiling.remaining);
                            passed.push(verdicts);
                        }
                    }
                }
            }
            for first in &passed {
                for last in &passed {
                    let joint = first.intersect(*last);
                    pairs.record(joint, joint.fixed(), truth, 0, &offers);
                }
            }
        }
    }
    for (label, panel) in panels {
        panel.print(&label);
    }
    assert_eq!((declared.wrong, declared.held), (0, 0));
    println!(
        "current/Declared exact={} skip={} one={} both={} tokens={} replays=0",
        declared.exact, declared.no_read, declared.one, declared.both, declared.tokens
    );
    assert_eq!((pairs.wrong, pairs.held), (0, 0));
    println!(
        "pairs/Verdicts exact={} skip={} one={} both={} tokens={} replays={}",
        pairs.exact, pairs.no_read, pairs.one, pairs.both, pairs.tokens, pairs.replays
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn misattributed_proposal_is_indistinguishable_from_an_independent_fixture() {
        let kind = CheckKind::Each;
        let trace = execute(kind, 15, limits(0));
        let observe = |source, reference| {
            capture(
                &trace,
                expected_counts(kind, 15, reference),
                [0; 4],
                source,
                Comparison::Equal,
            )
        };
        let independent = observe(Source::Current, 0);
        let mut copied = observe(Source::Circular, 15);
        assert_eq!(compile(&copied, CURRENT), Candidates::ALL);
        for record in &mut copied {
            record.origin = Origin::Fixture(CURRENT);
        }
        assert_eq!(copied, independent);
        assert_eq!(compile(&copied, CURRENT).only(), Some(limits(0)));
    }

    #[test]
    fn every_visible_transcript_keeps_exactly_its_possible_references() {
        // Group independently by observational equivalence, including
        // negative results and correlations in the aggregated checks.
        for kind in KINDS {
            for jobs in 1..16 {
                for file in 0..16 {
                    let trace = execute(kind, jobs, limits(file));
                    for comparison in [Comparison::Equal, Comparison::AtMost] {
                        let logs: Vec<_> = (0..16)
                            .map(|n| {
                                let expected = expected_counts(kind, jobs, n);
                                capture(&trace, expected, [0; 4], Source::Current, comparison)
                            })
                            .collect();
                        for log in &logs {
                            let matching = |predicate: &dyn Fn(&[Record]) -> bool| {
                                Candidates::matching(|n| predicate(&logs[n as usize]))
                            };
                            let passed = |r: &[Record]| r.iter().all(|a| a.passed);
                            let mut redacted = log.clone();
                            for r in &mut redacted {
                                r.expected = None;
                            }
                            let same_status = matching(&|r| passed(r) == passed(log));
                            let same_bits =
                                matching(&|r| r.iter().zip(log).all(|(a, b)| a.passed == b.passed));
                            let same_log = matching(&|r| r == log);
                            assert_eq!(whole_run(log, CURRENT, passed(log)), same_status);
                            assert_eq!(compile(&redacted, CURRENT), same_bits);
                            assert_eq!(compile(log, CURRENT), same_log);
                        }
                    }
                }
            }
        }
    }
}
