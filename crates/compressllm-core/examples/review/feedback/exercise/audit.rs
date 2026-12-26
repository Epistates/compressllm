use super::*;
mod assertions;
pub(crate) use assertions::run as assertions;

const KINDS: [CheckKind; 4] = [
    CheckKind::Each,
    CheckKind::ByMode,
    CheckKind::Total,
    CheckKind::Short,
];

// Independent assertion fixture. The probing code sees only a pass bit.
// Eight rows need three batches at cap 3 or two at cap 5.
pub(super) fn expected_counts(kind: CheckKind, jobs: u8, reference: u8) -> [usize; 4] {
    let counts = std::array::from_fn(|i| {
        if jobs & (1 << i) == 0 {
            0
        } else if matches!(kind, CheckKind::Short) {
            1
        } else {
            3 - usize::from((reference >> i) & 1)
        }
    });
    let [a, b, c, d] = counts;
    match kind {
        CheckKind::Each | CheckKind::Short => counts,
        CheckKind::ByMode => [a + c, b + d, 0, 0],
        CheckKind::Total => [a + b + c + d, 0, 0, 0],
    }
}

struct Offer {
    raw: String,
    tokens: u64,
}

// Freeze all three possible replies after compaction and restart. A policy
// chooses a request first and only receives the reply it actually requested.
fn archive(
    est: &dyn TokenEstimator,
    user: Limits,
    file: Limits,
) -> (Limits, BTreeMap<&'static str, Offer>) {
    let mut k = session(512);
    for (i, rule) in user.into_iter().enumerate() {
        ingest(&mut k, est, TurnRole::User, &quote(i, rule));
    }
    let id = install(&mut k, file, 1);
    let installed = checkout(&k, id);
    pressure(&mut k, est, 1, 12);
    let restored = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();
    assert_eq!(checkout(&restored, id), installed);
    assert_eq!(installed, file);
    let offers = [ROUTES[0], ROUTES[1], ""]
        .map(|query| {
            let reply = restored.recovery_offer(B, query, 64, est).unwrap();
            let tokens = reply.estimated_tokens + est.estimate(&wire(&("reopen", query))).estimated;
            (
                query,
                Offer {
                    raw: reply.text,
                    tokens,
                },
            )
        })
        .into();
    (installed, offers)
}

#[derive(Default)]
struct Score {
    claims: usize,
    extra: usize,
    wrong_fields: usize,
    no_read: usize,
    one: usize,
    both: usize,
    tokens: u64,
    exact: usize,
    wrong: usize,
    held: usize,
    replays: usize,
}

impl Score {
    fn record(
        &mut self,
        set: Candidates,
        supported: u8,
        truth: u8,
        replays: usize,
        offers: &BTreeMap<&str, Offer>,
    ) {
        let fixed = set.fixed();
        self.claims += fixed.count_ones() as usize;
        self.extra += (fixed & !supported).count_ones() as usize;
        let representative = set.0.trailing_zeros() as u8;
        self.wrong_fields += ((representative ^ truth) & fixed).count_ones() as usize;
        self.replays += replays;
        let resolved = if let Some(query) = set.request() {
            self.one += usize::from(!query.is_empty());
            self.both += usize::from(query.is_empty());
            let reply = &offers[query];
            self.tokens += reply.tokens;
            set.resolve(query, &reply.raw)
        } else {
            self.no_read += 1;
            set.only()
        };
        if let Some(limits_used) = resolved {
            // Different input, both modes at both destinations. Score
            // batch boundaries, even when only aggregate counts were tested.
            let rows: [u8; 13] = std::array::from_fn(|i| i as u8);
            let ok = limits_used
                .iter()
                .flatten()
                .zip(limits(truth).into_iter().flatten())
                .all(|(&cap, expected)| {
                    export(&rows, cap)
                        .iter()
                        .copied()
                        .eq(rows.chunks(expected.into()))
                });
            self.exact += usize::from(ok);
            self.wrong += usize::from(!ok);
        } else {
            self.held += 1;
        }
    }
}

#[derive(Clone, Copy, Debug, Ord, PartialOrd, Eq, PartialEq)]
enum Policy {
    Full,
    File,
    Read,
    Single,
    Fixed,
    Joint,
    Early,
    Scoped,
    Latest,
    Separate,
    Online,
    Combined,
}

#[derive(Default)]
struct Panel {
    passed: usize,
    supported: usize,
    complementary: usize,
    scores: BTreeMap<Policy, Score>,
}

impl Panel {
    fn record(
        &mut self,
        file: u8,
        truth: u8,
        obs: Observation,
        changed: [bool; 2],
        offers: &BTreeMap<&str, Offer>,
    ) {
        self.passed += 1;
        let fixed = obs.exhaustive.remaining.fixed();
        self.supported += fixed.count_ones() as usize;
        for (arm, candidates, calls) in [
            (Policy::Full, Candidates::ALL, 0),
            (Policy::File, assume(file, 15), 0),
            (Policy::Read, assume(file, obs.read), 0),
            (
                Policy::Single,
                assume(file, obs.single),
                obs.read.count_ones() as usize,
            ),
            (Policy::Fixed, assume(file, fixed), obs.exhaustive.replays),
            (
                Policy::Joint,
                obs.exhaustive.remaining,
                obs.exhaustive.replays,
            ),
            (Policy::Early, obs.early.remaining, obs.early.replays),
            (
                Policy::Scoped,
                obs.early.remaining.invalidate(changed),
                obs.early.replays,
            ),
        ] {
            self.scores
                .entry(arm)
                .or_default()
                .record(candidates, fixed, truth, calls, offers);
        }
    }

    // Both tests passed on the same file against the same rule revision.
    // The first test is gone. Only its retained candidate set survives.
    fn pair(
        &mut self,
        file: u8,
        truth: u8,
        first: Observation,
        last: Observation,
        passes: impl Fn(Limits) -> bool,
        offers: &BTreeMap<&str, Offer>,
    ) {
        self.passed += 1;
        let joint = first
            .exhaustive
            .remaining
            .intersect(last.exhaustive.remaining);
        let fixed = joint.fixed();
        self.supported += fixed.count_ones() as usize;
        let separate = first.early.remaining.intersect(last.early.remaining);
        let online = probe(first.early.remaining, file, last.read, true, &passes);
        let combined = probe(first.exhaustive.remaining, file, last.read, true, passes);
        assert_eq!(combined.remaining.request(), joint.request());
        assert_eq!(online.remaining.intersect(joint), joint);
        assert!(joint.has(truth));
        if first.exhaustive.remaining.request() == Some("")
            && last.exhaustive.remaining.request() == Some("")
            && joint.request() != Some("")
        {
            self.complementary += 1;
        }
        for (arm, candidates, calls) in [
            (Policy::Full, Candidates::ALL, 0),
            (Policy::File, assume(file, 15), 0),
            (Policy::Latest, last.early.remaining, last.early.replays),
            (
                Policy::Separate,
                separate,
                first.early.replays + last.early.replays,
            ),
            (
                Policy::Online,
                online.remaining,
                first.early.replays + online.replays,
            ),
            (
                Policy::Joint,
                joint,
                first.exhaustive.replays + last.exhaustive.replays,
            ),
            (
                Policy::Combined,
                combined.remaining,
                first.exhaustive.replays + combined.replays,
            ),
        ] {
            self.scores
                .entry(arm)
                .or_default()
                .record(candidates, fixed, truth, calls, offers);
        }
    }

    fn print(&self, label: &str, aligned: bool, stopped: Policy) {
        println!(
            "{label} passed={} supported={}",
            self.passed, self.supported
        );
        let full = &self.scores[&Policy::Full];
        assert_eq!(full.exact, self.passed);
        let file = &self.scores[&Policy::File];
        let joint = &self.scores[&Policy::Joint];
        let early = &self.scores[&stopped];
        assert_eq!(
            (joint.exact, joint.wrong, joint.tokens),
            (early.exact, early.wrong, early.tokens)
        );
        for (policy, s) in &self.scores {
            assert_eq!(s.exact + s.wrong + s.held, self.passed);
            if *policy == Policy::Scoped
                || (aligned && !matches!(policy, Policy::File | Policy::Read | Policy::Single))
            {
                assert_eq!((s.extra, s.wrong_fields, s.wrong, s.held), (0, 0, 0, 0));
            }
            assert!(s.tokens <= full.tokens);
            let p = s.tokens as f64 / full.tokens as f64;
            let mixed = p * full.exact as f64 + (1.0 - p) * file.exact as f64;
            println!(
                "{label}/{policy:?} claims={} unjustified={} wrong_fields={} skip={} one={} both={} exact={} wrong={} held={} tokens={} replays={} mixed_exact={mixed:.2}",
                s.claims,
                s.extra,
                s.wrong_fields,
                s.no_read,
                s.one,
                s.both,
                s.exact,
                s.wrong,
                s.held,
                s.tokens,
                s.replays
            );
        }
    }
}

pub(crate) fn run() {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut aligned = BTreeMap::<_, Panel>::new();
    let mut stale = Panel::default();
    let mut pairs = Panel::default();
    for file in 0..16 {
        let proposals = limits(file);
        let archives: Vec<_> = (0..16)
            .map(|truth| archive(&est, limits(truth), proposals))
            .collect();
        for reference in 0..16 {
            let (installed, offers) = &archives[reference as usize];
            let mut passed = Vec::new();
            for kind in KINDS {
                for jobs in 1..16 {
                    let actual = execute(kind, jobs, *installed);
                    let expected = expected_counts(kind, jobs, reference);
                    if actual.counts != expected {
                        continue;
                    }
                    let obs = observe(file, actual.read(), |variant| {
                        execute(kind, jobs, variant).counts == expected
                    });
                    passed.push((kind, jobs, expected, obs));
                    assert!(obs.exhaustive.remaining.has(reference));
                    for group in ["all".to_string(), format!("{kind:?}")] {
                        aligned
                            .entry(group)
                            .or_default()
                            .record(file, reference, obs, [false; 2], offers);
                    }
                    // A one-field change in the user's requirement the test
                    // never learned about. The observed test is identical.
                    for i in 0..4 {
                        let truth = reference ^ (1 << i);
                        // Only Scoped sees which destination was replaced.
                        // It cannot see which of its two settings changed.
                        let changed = [i < 2, i >= 2];
                        stale.record(file, truth, obs, changed, &archives[truth as usize].1);
                    }
                }
            }
            for &(_, _, _, first) in &passed {
                for &(kind, jobs, expected, last) in &passed {
                    pairs.pair(
                        file,
                        reference,
                        first,
                        last,
                        |v| execute(kind, jobs, v).counts == expected,
                        offers,
                    );
                }
            }
        }
    }
    for (name, panel) in aligned {
        panel.print(&name, true, Policy::Early);
    }
    stale.print("stale", false, Policy::Early);
    pairs.print("pairs", true, Policy::Combined);
    println!("pairs complementary={}", pairs.complementary);
}
