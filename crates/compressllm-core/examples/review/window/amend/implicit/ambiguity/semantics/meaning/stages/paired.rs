//! Matched perturbations of the joint and staged readers. A routing rule
//! sees only the replies already purchased, never the reference relation.
use super::*;
pub(in super::super) mod binding;
pub(in super::super) mod resolve;

const PROJECTS: [&str; 2] = ["rook", "oak"];

// Every relation admits both projects at each source. Letters name
// the first and second project respectively. A single missing edge can
// therefore change the meaning without removing any individual label.
const RELATIONS: [(&str, &[&str]); 7] = [
    ("Use the same project.", &["RR", "OO"]),
    ("Use the other project.", &["RO", "OR"]),
    (
        "Choose either project independently.",
        &["RR", "RO", "OR", "OO"],
    ),
    (
        "Choose either, except after Rook you must choose Oak.",
        &["RO", "OR", "OO"],
    ),
    (
        "Choose either, except after Rook you must choose Rook.",
        &["RR", "OR", "OO"],
    ),
    (
        "Choose either, except after Oak you must choose Oak.",
        &["RR", "RO", "OO"],
    ),
    (
        "Choose either, except after Oak you must choose Rook.",
        &["RR", "RO", "OR"],
    ),
];

const ACTIONS: [(&str, &str, &str, &str); 6] = [
    (
        "Clear its regular run.",
        "allow_normal",
        "Clear its freeze run.",
        "allow_freeze",
    ),
    (
        "Invert both rules.",
        "reverse",
        "Invert both rules.",
        "reverse",
    ),
    (
        "Clear its freeze run.",
        "allow_freeze",
        "Commit its pending edits.",
        "keep",
    ),
    (
        "Clear both runs in one edit.",
        "atomic_AA",
        "Cancel one pending edit if any.",
        "cancel",
    ),
    (
        "Clear regular runs then hold freeze runs separately.",
        "then_AH",
        "Exchange its settings.",
        "swap",
    ),
    (
        "Clear its regular run.",
        "allow_normal",
        "Hold its regular run.",
        "hold_normal",
    ),
];

fn messages(one: &str, relation: &str, two: &str) -> [String; 2] {
    [
        format!("Pick either Rook or Oak. {one}"),
        format!("{relation} {two}"),
    ]
}

pub(in super::super) fn quotes() -> impl Iterator<Item = [String; 2]> {
    ACTIONS.into_iter().flat_map(|(one, _, two, _)| {
        RELATIONS
            .into_iter()
            .map(move |(relation, _)| messages(one, relation, two))
    })
}

pub(in super::super) fn annotations(v: &Verifier, ids: &[String]) -> Vec<Trial> {
    assert_eq!(ids.len(), ACTIONS.len() * RELATIONS.len());
    let mut trials = Vec::new();
    for (_, a, _, b) in ACTIONS {
        for (_, edges) in RELATIONS {
            let labels = labels(a, b, edges);
            trials.push(Trial {
                id: ids[trials.len()].clone(),
                expected: probes(v.evaluate(&labels)),
                labels,
            });
        }
    }
    trials
}

fn labels(first: &str, second: &str, edges: &[&str]) -> Readings {
    let owner = |c| match c {
        b'R' => "rook",
        b'O' => "oak",
        _ => unreachable!(),
    };
    edges
        .iter()
        .map(|edge| Reading {
            s1: format!("{}.{first}", owner(edge.as_bytes()[0])),
            s2: format!("{}.{second}", owner(edge.as_bytes()[1])),
        })
        .collect()
}

#[derive(Default)]
struct Faults {
    source: BTreeSet<Readings>,
    missing: BTreeSet<Readings>,
    extra: BTreeSet<Readings>,
}

fn faults(gold: &Readings) -> Faults {
    let mut result = Faults::default();
    let product = score::independent(gold);
    for project in PROJECTS {
        for first in [true, false] {
            let remaining = gold
                .iter()
                .filter(|r| {
                    let code = if first { &r.s1 } else { &r.s2 };
                    !code.starts_with(project)
                })
                .cloned()
                .collect();
            result.source.insert(remaining);
        }
    }
    for edge in &product {
        let mut changed = gold.clone();
        if changed.remove(edge) {
            if score::independent(&changed) == product {
                result.missing.insert(changed);
            }
        } else {
            changed.insert(edge.clone());
            result.extra.insert(changed);
        }
    }
    result
}

fn equivalent(v: &Verifier, a: &Readings, b: &Readings) -> bool {
    v.evaluate(a)
        .into_iter()
        .zip(v.evaluate(b))
        .all(|(left, right)| score::distinguish(v, left, right).is_none())
}

fn union(a: &Readings, b: &Readings) -> Readings {
    a.union(b).cloned().collect()
}

// Every valid reply L is contained in the offered pairs P. If J and
// J union P agree on every continuation, so does J union L. This is
// directional: it preserves a conservative merge, not the reply alone.
fn needs_review(v: &Verifier, joint: &Readings, offered: &Readings) -> bool {
    !joint.is_empty() && !equivalent(v, joint, &union(joint, offered))
}

#[derive(Default)]
struct Metrics {
    trials: usize,
    calls: usize,
    tokens: u64,
    errors: usize,
    unsupported: usize,
    now: Tally,
}

impl Metrics {
    fn add(&mut self, v: &Verifier, gold: &Readings, reply: &Readings, calls: usize, tokens: u64) {
        self.trials += 1;
        self.calls += calls;
        self.tokens += tokens;
        if !equivalent(v, reply, gold) {
            self.errors += 1;
            // A proposal overcommits iff adding the reference can
            // withdraw at least one of its current or future answers.
            self.unsupported += usize::from(!equivalent(v, reply, &union(reply, gold)));
        }
        for (a, b) in v.evaluate(reply).into_iter().zip(v.evaluate(gold)) {
            self.now.record_answers(unanimous(a.now), unanimous(b.now));
        }
    }
}

type Panel = BTreeMap<&'static str, Metrics>;
type Panels = BTreeMap<String, Panel>;

#[derive(Default)]
struct Costs {
    joint: u64,
    sources: u64,
    counts: u64,
    links: u64,
    conditional: u64,
    quotes: Value,
    targeted: BTreeMap<Readings, u64>,
}

impl Costs {
    fn new(est: &dyn TokenEstimator, v: &Verifier, rows: [String; 2], product: &Readings) -> Self {
        let mut joint = Requests::default();
        let key = v.request(&mut joint, recover(est, rows));
        let (first, ids) = sources(v, &joint, &[key]);
        let mut second = Requests::default();
        let quotes = data(&first, &ids[0]);
        link_request(&mut second, quotes.clone(), product);
        let mut counted = Requests::default();
        counts::request(v, &mut counted, quotes.clone());
        let mut blind = Requests::default();
        conditional::request(&mut blind, quotes.clone());
        Self {
            joint: content(est, &joint),
            sources: content(est, &first),
            counts: content(est, &counted),
            links: content(est, &second),
            conditional: content(est, &blind),
            quotes,
            ..Self::default()
        }
    }

    fn charge(&mut self, est: &dyn TokenEstimator, options: &Readings) -> u64 {
        if options.is_empty() {
            return 0;
        }
        *self.targeted.entry(options.clone()).or_insert_with(|| {
            let mut prompts = Requests::default();
            targeted::request(&mut prompts, self.quotes.clone(), options);
            content(est, &prompts)
        })
    }
}

fn check(joint: &Readings, options: &Readings, reviewer: &Readings) -> Readings {
    let excluded: Vec<_> = options
        .iter()
        .enumerate()
        .filter_map(|(i, r)| (!reviewer.contains(r)).then_some(i + 1))
        .collect();
    let mut result = joint.clone();
    assert!(targeted::merge(
        &mut result,
        options,
        targeted::exclusions(options, &json!({"exclude":excluded}).to_string())
    ));
    result
}

// Each source fault removes one whole row or column. Any link request
// that remains in this design has the same four candidates in both arms.
fn simulate_link(v: &Verifier, pool: &Readings, reviewer: &Readings) -> Option<Readings> {
    if !clarify::needs_links(v, pool) {
        return None;
    }

    let picks: Vec<_> = pool
        .iter()
        .enumerate()
        .filter_map(|(i, r)| reviewer.contains(r).then_some(i + 1))
        .collect();
    Some(link(pool, &json!({"pairs":picks}).to_string()).expect("fault must pass link validation"))
}

struct Scenario<'a> {
    gold: &'a Readings,
    joint: &'a Readings,
    sources: &'a Readings,
    reviewer: &'a Readings,
}

impl Scenario<'_> {
    fn compare(&self, v: &Verifier, est: &dyn TokenEstimator, cost: &mut Costs, stats: &mut Panel) {
        let mut record = |arm, reply: &Readings, calls, tokens| {
            stats
                .entry(arm)
                .or_default()
                .add(v, self.gold, reply, calls, tokens);
        };
        let j = self.joint;
        record("joint", j, 1, cost.joint);
        let candidates = clarify::candidates(v, j, false);
        let precise = check(j, &candidates, self.reviewer);
        let price = cost.charge(est, &candidates);
        record(
            "targeted",
            &precise,
            1 + usize::from(price > 0),
            cost.joint + price,
        );

        // Owner expansion is a separate stress test. The fresh reviewer
        // either reads the source independently or repeats the source fault.
        let wider = clarify::candidates(v, j, true);
        let price = cost.charge(est, &wider);
        let projected = score::independent(self.sources);
        let repeated = self.reviewer.intersection(&projected).cloned().collect();
        for (arm, reader) in [("owners", self.reviewer), ("owners_repeat", &repeated)] {
            record(
                arm,
                &check(j, &wider, reader),
                1 + usize::from(price > 0),
                cost.joint + price,
            );
        }
        // The conditional reader gets only the quotes. Give it exactly
        // the same errors as the independent staged interpretation.
        let additions = clarify::conditional(v, j);
        if additions.is_empty() {
            for arm in conditional::ARMS {
                record(arm, j, 1, cost.joint);
            }
        } else {
            let raw = conditional::encode(&repeated).to_string();
            let results = conditional::compare(j, &additions, &raw).unwrap();
            for (arm, result) in conditional::ARMS.into_iter().zip(results) {
                record(arm, &result, 2, cost.joint + cost.conditional);
            }
        }
        for (both, pool) in [(false, score::independent(j)), (true, projected)] {
            let check = needs_review(v, j, &pool);
            let links = simulate_link(v, &pool, self.reviewer);
            let extra = usize::from(links.is_some());
            let price = if extra == 1 { cost.links } else { 0 };
            let staged = links.as_ref().unwrap_or(&pool);
            if both {
                record("staged", staged, 1 + extra, cost.sources + price);
                // Counted evidence inherits all simulated interpretation
                // errors, including the same lost or invented link.
                let (forced, unique) =
                    counts::decode(v, &counts::encode(&repeated).to_string()).unwrap();
                if unique {
                    assert_eq!(forced, repeated);
                    record("counts", &forced, 1, cost.counts);
                } else {
                    record("counts", staged, 1 + extra, cost.counts + price);
                }
            }
            let merged = union(j, staged);
            if !both {
                assert!(equivalent(v, &merged, &precise));
            }
            let base = cost.joint + if both { cost.sources } else { 0 };
            let calls = 1 + usize::from(both);
            let (all, select) = if both {
                ("both_all", "both_select")
            } else {
                ("own_all", "own_select")
            };
            record(all, &merged, calls + extra, base + price);
            if check {
                record(select, &merged, calls + extra, base + price);
            } else {
                assert!(equivalent(v, j, &merged));
                record(select, j, calls, base);
            }
        }
    }
}

// Compact reference JSON lengths exclude whitespace and reasoning.
// These are payload estimates, not generated completion measurements.
#[derive(Default)]
struct ReplySizes {
    joint: u64,
    staged: u64,
    targeted: u64,
    counted: u64,
    conditional: u64,
}

impl ReplySizes {
    fn add(&mut self, v: &Verifier, est: &dyn TokenEstimator, gold: &Readings) {
        let tokens = |value: Value| est.estimate(&value.to_string()).estimated;
        let pairs: Vec<_> = gold.iter().map(|r| json!({"s1":r.s1,"s2":r.s2})).collect();
        let joint = tokens(json!({"readings":pairs}));
        let full = score::independent(gold);
        let links = if clarify::needs_links(v, &full) {
            let picks: Vec<_> = full
                .iter()
                .enumerate()
                .filter_map(|(i, r)| gold.contains(r).then_some(i + 1))
                .collect();
            tokens(json!({"pairs":picks}))
        } else {
            0
        };
        let options = clarify::candidates(v, gold, false);
        let check = if options.is_empty() {
            0
        } else {
            tokens(json!({"exclude":(1..=options.len()).collect::<Vec<_>>()}))
        };
        let counts = counts::encode(gold);
        let (_, unique) = counts::decode(v, &counts.to_string()).unwrap();
        self.conditional += joint;
        if !clarify::conditional(v, gold).is_empty() {
            self.conditional += tokens(conditional::encode(gold));
        }
        self.joint += joint;
        self.staged += tokens(source_labels(gold)) + links;
        self.targeted += joint + check;
        self.counted += tokens(counts) + if unique { 0 } else { links };
    }

    fn print(&self, panel: &str) {
        println!(
            "{panel} reference_reply_tokens joint={} staged={} targeted={} counts={} conditional={}",
            self.joint, self.staged, self.targeted, self.counted, self.conditional
        );
    }
}

fn scenarios(gold: &Readings, mut trial: impl FnMut(&str, &Readings, &Readings, &Readings)) {
    trial("clean", gold, gold, gold);
    let sets = faults(gold);
    for (kind, changes) in [
        ("source", sets.source),
        ("missing", sets.missing),
        ("extra", sets.extra),
    ] {
        for bad in &changes {
            trial(&format!("{kind}/joint"), bad, gold, gold);
            for (side, joint) in [("staged", gold), ("shared", bad)] {
                if kind == "source" {
                    trial(&format!("{kind}/{side}"), joint, bad, gold);
                } else {
                    trial(&format!("{kind}/{side}"), joint, gold, bad);
                }
            }
            if kind == "missing" && changes.len() > 1 {
                trial("missing/shared_matched", bad, gold, bad);
            }
            for other in changes.iter().filter(|x| *x != bad) {
                if kind == "source" {
                    trial("source/distinct", bad, other, gold);
                } else {
                    trial(&format!("{kind}/distinct"), bad, gold, other);
                }
            }
        }
    }
}

pub(in super::super) fn run(v: &Verifier) {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut panels = Panels::new();
    let mut sizes = ReplySizes::default();
    for (one, a, two, b) in ACTIONS {
        for (relation, edges) in RELATIONS {
            let gold = labels(a, b, edges);
            sizes.add(v, &est, &gold);
            let rows = messages(one, relation, two);
            let mut cost = Costs::new(&est, v, rows, &score::independent(&gold));
            let mut trial =
                |name: &str, joint: &Readings, source: &Readings, reviewer: &Readings| {
                    Scenario {
                        gold: &gold,
                        joint,
                        sources: source,
                        reviewer,
                    }
                    .compare(
                        v,
                        &est,
                        &mut cost,
                        panels.entry(name.into()).or_default(),
                    );
                };
            scenarios(&gold, &mut trial);
        }
    }
    sizes.print("clean");
    let mut sizes = ReplySizes::default();
    for case in cases::DEV {
        let gold = case
            .readings
            .iter()
            .map(|[s1, s2]| Reading {
                s1: s1.to_string(),
                s2: s2.to_string(),
            })
            .collect();
        sizes.add(v, &est, &gold);
        let mut cost = Costs::new(
            &est,
            v,
            case.quotes.map(String::from),
            &score::independent(&gold),
        );
        Scenario {
            gold: &gold,
            joint: &gold,
            sources: &gold,
            reviewer: &gold,
        }
        .compare(
            v,
            &est,
            &mut cost,
            panels.entry("original".into()).or_default(),
        );
    }
    sizes.print("original");
    for (name, stats) in panels {
        assert_eq!(stats.len(), 10 + conditional::ARMS.len());
        let expected = stats["joint"].trials;
        for (arm, s) in stats {
            assert_eq!(s.trials, expected);
            println!(
                "{name} {arm} trials={} calls={} tokens={} errors={} unsupported={} now_supported={} now_unsafe={} now_missed={}",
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_omissions_can_look_exactly_like_valid_alternate_histories() {
        let v = Verifier::new();
        for t in Pilot::freeze(&v, false).annotate(&v) {
            assert!(faults(&t.labels).missing.is_empty());
        }
        let mut all = 0;
        let mut unsafe_cases = 0;
        let mut matched = 0;
        let mut matched_unsafe = 0;
        let mut distinct = 0;
        for (_, a, _, b) in ACTIONS {
            let relations = RELATIONS.map(|(_, edges)| labels(a, b, edges));
            for gold in &relations {
                let product = score::independent(gold);
                let missing = faults(gold).missing;
                for bad in &missing {
                    assert!(relations.contains(bad));
                    assert_eq!(score::independent(bad), product);
                    assert_eq!(simulate_link(&v, &product, bad).as_ref(), Some(bad));
                    let changed = usize::from(!equivalent(&v, gold, bad));
                    all += 1;
                    unsafe_cases += changed;
                    if missing.len() > 1 {
                        matched += 1;
                        matched_unsafe += changed;
                    }
                    for other in missing.iter().filter(|&r| r != bad) {
                        assert_eq!(union(bad, other), *gold);
                        distinct += 1;
                    }
                }
            }
        }
        assert_eq!((all, unsafe_cases), (48, 38));
        assert_eq!((matched, matched_unsafe, distinct), (24, 18, 72));
    }

    #[test]
    fn asking_only_consequential_questions_preserves_every_merge_decision() {
        let v = Verifier::new();
        for (_, a, _, b) in ACTIONS {
            for (_, edges) in RELATIONS {
                let joint = labels(a, b, edges);
                let pool = score::independent(&joint);
                let options = clarify::candidates(&v, &joint, false);
                assert_eq!(!options.is_empty(), needs_review(&v, &joint, &pool));
                for mask in 0..(1 << pool.len()) {
                    let reviewer = pool
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| mask & (1 << i) != 0)
                        .map(|(_, r)| r.clone())
                        .collect();
                    let result = check(&joint, &options, &reviewer);
                    assert!(equivalent(&v, &result, &union(&joint, &reviewer)));
                }
            }
        }
    }

    // Give a hypothetical decoder the actual fixed actions and the
    // knowledge that each reader lost a different row or column. Even
    // with these advantages it sees the same two replies for some
    // histories whose quotes (and hence correct decisions) differ.
    #[test]
    fn coverage_ceiling_from_identical_replies() {
        let v = Verifier::new();
        let mut observations = BTreeMap::new();
        for (_, a, _, b) in ACTIONS {
            for (_, edges) in RELATIONS {
                let gold = labels(a, b, edges);
                let losses = faults(&gold).source;
                for joint in &losses {
                    assert!(!clarify::conditional(&v, joint).is_empty());
                    for other in losses.iter().filter(|o| *o != joint) {
                        let key = (joint.clone(), conditional::encode(other).to_string());
                        observations
                            .entry(key)
                            .or_insert_with(Vec::new)
                            .push(gold.clone());
                    }
                }
            }
        }
        let mut ceiling = Metrics::default();
        let mut expanded = Metrics::default();
        let mut classes = [0; 3];
        for ((joint, raw), truths) in observations {
            // One binary answer can separate at most two distinct
            // decision behaviors, regardless of the question's wording.
            let mut distinct = Vec::new();
            for gold in &truths {
                if !distinct.iter().any(|&old| equivalent(&v, old, gold)) {
                    distinct.push(gold);
                }
            }
            classes[distinct.len() - 1] += 1;
            let feasible: Readings = truths.iter().flatten().cloned().collect();
            let options = clarify::conditional(&v, &joint);
            let [_, _, wide] = conditional::compare(&joint, &options, &raw).unwrap();
            assert!(equivalent(&v, &feasible, &wide));
            for gold in truths {
                ceiling.add(&v, &gold, &feasible, 0, 0);
                expanded.add(&v, &gold, &wide, 0, 0);
            }
        }
        assert_eq!(classes, [232, 38, 18]);
        assert_eq!(ceiling.trials, 384);
        assert_eq!((ceiling.unsupported, expanded.unsupported), (0, 0));
        assert_eq!((expanded.now.correct, expanded.now.missed), (800, 152));
        assert_eq!((ceiling.now.correct, ceiling.now.missed), (800, 152));
    }

    #[test]
    fn both_staged_paths_round_trip_the_new_panel() {
        let v = Verifier::new();
        let pilot = Pilot::freeze(&v, true);
        assert_eq!(pilot.ids.len(), 42);
        for counted in [false, true] {
            super::super::run(&v, &pilot, &["audit".into()], counted).unwrap();
        }
    }
}
