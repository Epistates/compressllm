//! Ask about all consequential pairs at once. Challenge the rejected
//! group separately before using its absence to justify a decision.
use super::*;

impl Bounds {
    pub(super) fn batch(&self, v: &Verifier) -> Readings {
        if self.certain.is_empty() {
            return if self.next(v, Policy::Future).is_some() {
                self.possible.clone()
            } else {
                Readings::new()
            };
        }
        let base = v.evaluate(&self.certain);
        self.possible
            .difference(&self.certain)
            .filter(|&r| {
                let mut augmented = self.certain.clone();
                augmented.insert(r.clone());
                difference(v, base, v.evaluate(&augmented), Policy::Future).is_some()
            })
            .cloned()
            .collect()
    }

    fn retain(&self, rejected: &Readings, challenged: bool) -> Readings {
        if challenged || rejected == &self.possible {
            return self.possible.clone();
        }
        self.possible.difference(rejected).cloned().collect()
    }
}

#[derive(Default)]
struct ErrorCounts {
    trials: usize,
    different: usize,
    unsafe_future: usize,
    now: Tally,
}

impl ErrorCounts {
    fn record(&mut self, v: &Verifier, proposed: &Readings, gold: &Readings) {
        self.trials += 1;
        let kept = v.evaluate(proposed);
        let expected = v.evaluate(gold);
        for (a, b) in kept.into_iter().zip(expected) {
            self.now.record_answers(unanimous(a.now), unanimous(b.now));
        }
        if difference(v, kept, expected, Policy::Future).is_some() {
            self.different += 1;
            // Adding the reference removes an answer iff the proposal
            // asserts something the reference does not support.
            let combined = std::array::from_fn(|i| kept[i].join(expected[i]));
            self.unsafe_future +=
                usize::from(difference(v, kept, combined, Policy::Future).is_some());
        }
    }
}

#[derive(Default)]
pub(super) struct Audit {
    asked: usize,
    checks: usize,
    rechecks: usize,
    rechecked_pairs: usize,
    clean: ErrorCounts,
    unverified: ErrorCounts,
    verified: ErrorCounts,
    flipped_challenge: ErrorCounts,
    repeated: ErrorCounts,
}

impl Audit {
    pub(super) fn trial(&mut self, v: &Verifier, b: &Bounds, gold: &Readings) {
        let batch = b.batch(v);
        let rejected: Readings = batch.difference(gold).cloned().collect();
        self.asked += usize::from(!batch.is_empty());
        self.checks += batch.len();
        self.rechecks += usize::from(!rejected.is_empty());
        self.rechecked_pairs += rejected.len();
        self.clean.record(v, &b.retain(&rejected, false), gold);
        if !rejected.is_empty() {
            self.flipped_challenge
                .record(v, &b.retain(&rejected, true), gold);
        }
        for r in batch {
            let mut wrong = rejected.clone();
            if !wrong.remove(&r) {
                wrong.insert(r);
            }
            let first = b.retain(&wrong, false);
            self.unverified.record(v, &first, gold);
            // The second reviewer only sees the denied pairs and the
            // source quotes. One bit asks if ANY denied pair is possible.
            let challenge = !wrong.is_disjoint(gold);
            self.verified.record(v, &b.retain(&wrong, challenge), gold);
            if challenge {
                // A repeated false negative defeats the second review.
                self.repeated.record(v, &first, gold);
            }
        }
    }

    pub(super) fn report(&self, panel: &str) {
        println!(
            "{panel} batch asked={} checks={} rechecks={} rechecked_pairs={}",
            self.asked, self.checks, self.rechecks, self.rechecked_pairs
        );
        for (name, stat) in [
            ("clean", &self.clean),
            ("flip", &self.unverified),
            ("verified_flip", &self.verified),
            ("flip_challenge", &self.flipped_challenge),
            ("repeated_negative", &self.repeated),
        ] {
            println!(
                "{panel} {name} trials={} any_errors={} any_unsafe={} now_unsafe={} now_missed={}",
                stat.trials,
                stat.different,
                stat.unsafe_future,
                stat.now.unsafe_allow + stat.now.unsafe_hold,
                stat.now.missed
            );
        }
    }
}

#[test]
fn every_single_bit_error_is_conservative_with_an_accurate_recheck() {
    let v = Verifier::new();
    let mut audit = Audit::default();
    for t in Pilot::freeze(&v, false).annotate(&v) {
        if t.labels.len() < 2 {
            continue;
        }
        for omitted in &t.labels {
            let mut seed = t.labels.clone();
            seed.remove(omitted);
            let b = expand(&seed, Expansion::Nearby);
            assert!(t.labels.is_subset(&b.possible));
            audit.trial(&v, &b, &t.labels);
        }
    }
    assert_eq!(
        (audit.asked, audit.checks, audit.rechecked_pairs),
        (28, 91, 71)
    );
    assert_eq!(audit.clean.different, 0);
    assert_eq!(audit.unverified.unsafe_future, 20);
    assert_eq!(audit.verified.unsafe_future, 0);
    assert_eq!(audit.flipped_challenge.unsafe_future, 0);
    assert_eq!(audit.repeated.unsafe_future, 20);
}
