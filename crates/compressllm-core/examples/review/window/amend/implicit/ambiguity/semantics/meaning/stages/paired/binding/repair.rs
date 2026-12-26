//! Reopen only the clauses needed to resolve a decision under imperfect
//! summaries. An amendment replaces a known scope even when unreadable.
use super::*;
mod packet;
mod plan;
pub(crate) mod references;
#[cfg(test)]
mod tests;
use plan::{Prices, Problem};

fn bit(table: u8, i: usize) -> u8 {
    (table >> i) & 1
}

// Old summaries can be accurate, have one incorrect scalar, or reflect
// one wrong action before counting. A replacement invalidates the old
// cell independently of the error in the old summary.
fn plausible(table: u8, summary: [u32; 4]) -> bool {
    margins(table)
        .into_iter()
        .zip(summary)
        .filter(|(a, b)| a != b)
        .count()
        <= 1
        || (0..4).any(|i| margins(table ^ (1 << i)) == summary)
}

fn worlds(summary: [u32; 4], slot: usize, visible: u8) -> Vec<u8> {
    let update = 1 << slot;
    (0u8..16)
        .filter(|&t| t & !visible == 0 && (plausible(t, summary) || plausible(t ^ update, summary)))
        .collect()
}

fn perturb(table: u8) -> Vec<(&'static str, [u32; 4])> {
    let exact = margins(table);
    let mut result = vec![("clean", exact)];
    for i in 0..4 {
        for n in 0..=2 {
            if n != exact[i] {
                let mut bad = exact;
                bad[i] = n;
                result.push(("scalar", bad));
            }
        }
        result.push(("coherent", margins(table ^ (1 << i))));
        for j in 0..i {
            result.push(("double", margins(table ^ (1 << i) ^ (1 << j))));
        }
    }
    result
}

#[derive(Clone, Copy)]
struct Language {
    actions: Branches<'static>,
    phrases: Branches<'static>,
}

const LANGUAGES: [Language; 2] = [
    Language {
        actions: ["allow_normal", "hold_normal"],
        phrases: ["clear the regular release", "hold the regular release"],
    },
    Language {
        actions: ["atomic_AA", "then_AA"],
        phrases: [
            "approve both runs in one edit",
            "approve regular and then freeze in separate edits",
        ],
    },
];

fn scope(i: usize) -> String {
    let name = ["Rook", "Oak"];
    format!("{} followed by {}", name[i / 2], name[i % 2])
}

impl Language {
    fn clause(self, i: usize, value: u8) -> String {
        format!("For {}, {}.", scope(i), self.phrases[value as usize])
    }

    fn decode(self, i: usize, text: &str) -> Option<u8> {
        [0, 1].into_iter().find(|&x| self.clause(i, x) == text)
    }

    fn prices(self, est: &dyn TokenEstimator) -> Prices {
        std::array::from_fn(|i| [0, 1].map(|b| est.estimate(&self.clause(i, b)).estimated))
    }

    fn rows(self, old: u8, slot: usize, value: u8, hidden: bool) -> [String; 2] {
        let mut base = (0..4)
            .map(|i| self.clause(i, bit(old, i)))
            .collect::<Vec<_>>();
        base.push(format!(
            "My next note replaces the rule for {}.",
            scope(slot)
        ));
        let pad = if hidden {
            " Background only.".repeat(160)
        } else {
            String::new()
        };
        let update = format!(
            "Leave the schedule as written.{pad} There is one exception to that general rule. {}",
            self.clause(slot, value)
        );
        [base.join(" "), update]
    }

    fn parse(self, recovered: &[Option<String>]) -> Option<Evidence> {
        let [Some(base), update] = recovered else {
            return None;
        };
        let mut sentences = base.split_inclusive(". ");
        let mut values = [None; 4];
        for (i, value) in values.iter_mut().enumerate() {
            *value = Some(self.decode(i, sentences.next()?.trim_end())?);
        }
        let tail = sentences.next()?;
        let slot = (0..4)
            .find(|&i| tail == format!("My next note replaces the rule for {}.", scope(i)))?;
        if sentences.next().is_some() {
            return None;
        }
        let stale = values[slot]?;
        // A missing or malformed replacement must not reinstate the old rule.
        values[slot] = update
            .as_deref()
            .and_then(|q| {
                q.strip_prefix(
                    "Leave the schedule as written. There is one exception to that general rule. ",
                )
            })
            .and_then(|q| self.decode(slot, q));
        Some(Evidence {
            slot,
            values,
            stale,
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Evidence {
    slot: usize,
    values: [Option<u8>; 4],
    stale: u8,
}

struct Case {
    old: u8,
    truth: u8,
    evidence: Evidence,
    quotes: [Option<String>; 2],
    full_tokens: u64,
}

fn cases(est: &dyn TokenEstimator, lang: Language, slot: usize, hidden: bool) -> Vec<Case> {
    let mut cases = Vec::new();
    for old in 0..16 {
        let mut prior = None;
        for value in 0..=1 {
            let rows = lang.rows(old, slot, value, hidden);
            let quotes = lookup::source_pair(est, &rows);
            let evidence = lang.parse(&quotes).expect("base must be eligible");
            assert_eq!(evidence.slot, slot);
            assert_eq!(evidence.values[slot], (!hidden).then_some(value));
            if hidden {
                if let Some(previous) = &prior {
                    assert_eq!(previous, &quotes);
                }
                prior = Some(quotes.clone());
            }
            let full_tokens = quotes
                .iter()
                .flatten()
                .map(|q| est.estimate(q).estimated)
                .sum();
            cases.push(Case {
                old,
                truth: (old & !(1 << slot)) | value << slot,
                evidence,
                quotes,
                full_tokens,
            });
        }
    }
    cases
}

type States = [State; 2];

fn combined(a: States, b: States) -> States {
    std::array::from_fn(|i| a[i].join(b[i]))
}

// A given pair of project states occurs across many fault injections.
// Cache the finite continuation search independently of the trial labels.
struct Decisions<'a> {
    v: &'a Verifier,
    same: BTreeMap<(State, State), bool>,
}

impl Decisions<'_> {
    fn equivalent(&mut self, a: States, b: States) -> bool {
        a.into_iter().zip(b).all(|(x, y)| {
            x == y
                || *self
                    .same
                    .entry((x.min(y), x.max(y)))
                    .or_insert_with(|| score::distinguish(self.v, x, y).is_none())
        })
    }

    // Choose evidence without the summary, hidden values or the label.
    // Distinguishing every different decision pattern is sufficient.
    // To preserve the current pattern we only need to rule out alternatives
    // that would actually withdraw one of its supported answers.
    fn select(
        &mut self,
        problem: &Problem,
        visible: &[States; 16],
        observed: u8,
        available: u8,
    ) -> [u8; 2] {
        let mut conflicts: Vec<_> = (0u8..16)
            .filter(|&w| {
                w & !available == 0
                    && problem.classes[w as usize] != problem.classes[observed as usize]
            })
            .collect();
        let strict = problem.certificate(observed, available, &conflicts);
        let full = visible[observed as usize];
        conflicts.retain(|&w| !self.equivalent(full, combined(full, visible[w as usize])));
        [strict, problem.certificate(observed, available, &conflicts)]
    }

    fn record(&mut self, s: &mut Metrics, truth: States, reply: States, reads: usize, tokens: u64) {
        s.trials += 1;
        s.calls += reads;
        s.tokens += tokens;
        if !self.equivalent(truth, reply) {
            s.errors += 1;
            s.unsupported += usize::from(!self.equivalent(reply, combined(reply, truth)));
        }
        for (a, b) in reply.into_iter().zip(truth) {
            s.now.record_answers(unanimous(a.now), unanimous(b.now));
        }
    }
}

type Results = BTreeMap<(&'static str, &'static str), Metrics>;

fn compare(
    decisions: &mut Decisions,
    first: &str,
    lang: Language,
    prices: &Prices,
    cases: &[Case],
    results: &mut Results,
    wire: &mut packet::Audit,
) {
    let example = &cases[0].evidence;
    let slot = example.slot;
    let available = if example.values[slot].is_some() {
        15
    } else {
        15 ^ (1 << slot)
    };
    let gold: [States; 16] = std::array::from_fn(|t| {
        decisions
            .v
            .evaluate(&readings(first, lang.actions, t as u8))
    });
    let visible: [States; 16] =
        std::array::from_fn(|t| combined(gold[t], gold[t ^ (15 ^ available as usize)]));
    let classes = std::array::from_fn(|t| {
        (0..t)
            .find(|&j| decisions.equivalent(visible[t], visible[j]))
            .unwrap_or(t)
    });
    let problem = Problem {
        classes: &classes,
        prices,
    };
    let all: Vec<u8> = (0..16).filter(|w| w & !available == 0).collect();
    let untrusted = problem.solve(all.clone());
    let mut plans = BTreeMap::new();
    for c in cases {
        let values = c.evidence.values;
        let observed = (0..4).fold(0u8, |mask, i| mask | values[i].unwrap_or(0) << i);
        let truth = gold[c.truth as usize];
        let full = visible[observed as usize];
        let stale = (observed & !(1 << slot)) | c.evidence.stale << slot;
        assert_eq!(stale, c.old);
        // Reconstruct from the selected values alone, leaving every
        // unshown clause and the inaccessible replacement unconstrained.
        let [strict, shown] = decisions.select(&problem, &visible, observed, available);
        let strict_tokens = plan::cost(prices, strict, observed);
        let reconstruct = |mask| {
            (0u8..16)
                .filter(|w| (w ^ observed) & mask == 0)
                .map(|w| gold[w as usize])
                .reduce(combined)
                .unwrap()
        };
        let certificate = reconstruct(shown);
        let strict_reply = reconstruct(strict);
        assert!(decisions.equivalent(strict_reply, full));
        assert!(decisions.equivalent(certificate, full));
        wire.check(
            decisions.v,
            c,
            first,
            lang,
            [(None, full), (Some(shown), certificate)],
        );
        let minimum = plan::cost(prices, shown, observed);
        assert!(minimum <= strict_tokens);
        for (fault, summary) in perturb(c.old) {
            let mut record = |arm, reply, checks, tokens| {
                decisions.record(
                    results.entry((fault, arm)).or_default(),
                    truth,
                    reply,
                    checks,
                    tokens,
                )
            };
            record("full", full, 1, c.full_tokens);
            record(
                "distinguish",
                strict_reply,
                strict.count_ones() as usize,
                strict_tokens,
            );
            record(
                "certificate",
                certificate,
                shown.count_ones() as usize,
                minimum,
            );
            record("stale", gold[stale as usize], 0, 0);
            // Trust consistent counts, keeping every matching original
            // table. On a contradiction use the complete eligible evidence.
            let exact = candidates(summary);
            if let Some(reply) = exact
                .into_iter()
                .map(|t| visible[((t & !(1 << slot)) | (observed & (1 << slot))) as usize])
                .reduce(combined)
            {
                let update = values[slot];
                record(
                    "trust",
                    reply,
                    usize::from(update.is_some()),
                    update.map_or(0, |b| prices[slot][b as usize]),
                );
            } else {
                record("trust", full, 1, c.full_tokens);
            }
            let (plan, hint) = plans.entry(summary).or_insert_with(|| {
                let mut allowed = worlds(summary, slot, available);
                if allowed.is_empty() {
                    allowed.clone_from(&all);
                }
                let hinted = problem.prioritize(all.clone(), &allowed);
                (problem.solve(allowed), hinted)
            });
            for (arm, p, adaptive) in [
                ("fixed", &*plan, false),
                ("adaptive", &*plan, true),
                ("untrusted_fixed", &untrusted, false),
                ("untrusted", &untrusted, true),
                ("hint", &*hint, true),
            ] {
                let (used, remaining) = p.run(adaptive, |i| values[i]);
                assert_eq!(used & !available, 0);
                let mut tokens = plan::cost(prices, used, observed);
                let mut reads = used.count_ones() as usize;
                if matches!(arm, "untrusted_fixed" | "untrusted" | "hint") {
                    assert!(tokens >= strict_tokens);
                }
                let outside = fault == "double" && matches!(arm, "fixed" | "adaptive");
                if !outside {
                    assert!(tokens <= plan::cost(prices, p.batch, observed));
                }
                let reply = remaining
                    .iter()
                    .map(|&t| visible[t as usize])
                    .reduce(combined)
                    .unwrap_or_else(|| {
                        // A contradiction can reveal a broken error assumption.
                        // Fetch all remaining active clauses in that case.
                        assert!(outside);
                        tokens = plan::cost(prices, available, observed);
                        reads = available.count_ones() as usize;
                        full
                    });
                if !outside {
                    assert!(decisions.equivalent(reply, full));
                }
                decisions.record(
                    results.entry((fault, arm)).or_default(),
                    truth,
                    reply,
                    reads,
                    tokens,
                );
            }
        }
    }
}

pub(crate) fn audit(v: &Verifier) {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut decisions = Decisions {
        v,
        same: BTreeMap::new(),
    };
    for hidden in [false, true] {
        let mut results = Results::new();
        let mut wire = packet::Audit {
            estimator: &est,
            totals: [0; 2],
        };
        for lang in LANGUAGES {
            let prices = lang.prices(&est);
            for slot in 0..4 {
                let batch = cases(&est, lang, slot, hidden);
                for first in v.codes.keys().filter_map(|c| c.strip_prefix("rook.")) {
                    compare(
                        &mut decisions,
                        first,
                        lang,
                        &prices,
                        &batch,
                        &mut results,
                        &mut wire,
                    );
                }
            }
        }
        let access = if hidden { "hidden" } else { "visible" };
        println!(
            "{access}/packets full_tokens={} certificate_tokens={}",
            wire.totals[0], wire.totals[1]
        );
        for ((fault, arm), s) in results {
            println!(
                "{access}/{fault} {arm} trials={} reads={} tokens={} errors={} unsupported={} now_supported={} now_unsafe={} now_missed={}",
                s.trials,
                s.calls,
                s.tokens,
                s.errors,
                s.unsupported,
                s.now.correct,
                s.now.unsafe_allow + s.now.unsafe_hold,
                s.now.missed
            );
        }
    }
}
