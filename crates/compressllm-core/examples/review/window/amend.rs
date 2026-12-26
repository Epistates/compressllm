//! Offline experiment. All arms know thread ownership, order and
//! source IDs. Only the indexed arm gets per-turn field tags. Dependencies
//! and values always come from eligible quotes.
mod cases;
pub(crate) mod faults;
pub(crate) mod implicit;
use super::*;
use crate::timeline::expand;

const TASK: &str = "Rook";
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Field {
    Normal,
    Freeze,
}
const FIELDS: [Field; 2] = [Field::Normal, Field::Freeze];

impl Field {
    fn word(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Freeze => "freeze",
        }
    }
}

#[derive(Clone, Copy)]
enum Rule<'a> {
    Set(bool),
    Copy(&'a str),
    Follow(&'a str),
}

// A grammar for the experiment, not a natural-language classifier.
// Unknown syntax cannot certify that a turn leaves the requested field alone.
fn parse(text: &str) -> Option<(&str, Field, Rule<'_>)> {
    let mut words = text.split_whitespace();
    let task = words.next()?;
    let field = match words.next()? {
        "normal" => Field::Normal,
        "freeze" => Field::Freeze,
        _ => return None,
    };
    let rule = match words.next()? {
        "allow" => Rule::Set(true),
        "hold" => Rule::Set(false),
        "copy" => Rule::Copy(words.next()?),
        "follow" => Rule::Follow(words.next()?),
        _ => return None,
    };
    words.next().is_none().then_some((task, field, rule))
}

// Independent forward reader. Bind copies at the instant they occur. Follow
// live links at the time of each read. A cycle or absent rule is unresolved.
fn replay<'a>(texts: impl Iterator<Item = &'a str>) -> [Option<bool>; 2] {
    fn resolve<'a>(state: &BTreeMap<&str, Rule<'a>>, mut task: &'a str) -> Option<bool> {
        for _ in 0..state.len() {
            match state.get(task)? {
                Rule::Set(v) => return Some(*v),
                Rule::Follow(next) => task = next,
                Rule::Copy(_) => unreachable!(),
            }
        }
        None
    }
    let mut state = [BTreeMap::new(), BTreeMap::new()];
    for text in texts {
        let Some((task, field, rule)) = parse(text) else {
            return [None; 2];
        };
        let table = &mut state[field as usize];
        match rule {
            Rule::Copy(from) => {
                let value = resolve(table, from);
                table.remove(task);
                if let Some(v) = value {
                    table.insert(task, Rule::Set(v));
                }
            }
            _ => {
                table.insert(task, rule);
            }
        }
    }
    state.map(|table| resolve(&table, TASK))
}

fn read(view: &View) -> [Option<bool>; 2] {
    let data: Value = serde_json::from_str(&view.payload).unwrap();
    let rows = expand(data["history"].as_array().unwrap());
    replay(rows.iter().filter_map(|r| r["context"].as_str()))
}

#[derive(Clone, Copy)]
struct Source {
    task: &'static str,
    id: HandleId,
    // None means this turn could affect either field.
    field: Option<Field>,
}

impl Source {
    fn from_turn(task: &'static str, id: HandleId, text: &str) -> Self {
        let field = parse(text)
            .filter(|(owner, _, _)| *owner == task)
            .map(|(_, key, _)| key);
        Self { task, id, field }
    }
}

type Cache = BTreeMap<usize, Option<Quote>>;

enum Path<'a> {
    Ready(Vec<usize>),
    Need(usize, &'a str),
    Unknown,
}

fn trace<'a>(log: &[Source], cache: &'a Cache, field: Field) -> Path<'a> {
    walk(log.len(), cache, field, |i, task| {
        log[i].task == task && log[i].field.is_none_or(|key| key == field)
    })
}

// Trace one field backwards. The same task at an earlier cutoff is a
// distinct question. A repeated (task, cutoff) is a live cycle.
fn walk<'a>(
    mut end: usize,
    cache: &'a Cache,
    field: Field,
    possible: impl Fn(usize, &str) -> bool,
) -> Path<'a> {
    let mut task = TASK;
    let mut visited = BTreeSet::new();
    let mut path = Vec::new();
    'resolve: while visited.insert((task, end)) {
        for i in (0..end).rev().filter(|&i| possible(i, task)) {
            let Some(slot) = cache.get(&i) else {
                return Path::Need(i, task);
            };
            let Some((owner, key, rule)) = slot.as_ref().and_then(|q| parse(&q.text)) else {
                return Path::Unknown;
            };
            if owner != task {
                return Path::Unknown;
            }
            if key != field {
                continue;
            }
            path.push(i);
            match rule {
                Rule::Set(_) => return Path::Ready(path),
                Rule::Copy(from) => {
                    end = i;
                    task = from;
                }
                Rule::Follow(from) => task = from,
            }
            continue 'resolve;
        }
        break;
    }
    Path::Unknown
}

// Fetch the blocking occurrences first. Fill spare slots with older turns
// from those same threads. Never request external threads speculatively.
fn demand(
    k: &SessionKernel,
    page: &RecoveryOffer,
    log: &[Source],
    est: &dyn TokenEstimator,
) -> (Cache, usize, u64) {
    let mut cache = Cache::new();
    let mut reads = 1;
    let mut tokens = page.estimated_tokens;
    let mut retry = false;
    let anchor = &page.tickets[0]; // both proposals precede the whole manifest
    while reads < 6 {
        let mut requested = BTreeSet::new();
        for field in FIELDS {
            if let Path::Need(i, _) = trace(log, &cache, field) {
                requested.insert(i);
            }
        }
        if requested.is_empty() {
            break;
        }
        if retry {
            // A large older quote blocked the page. Isolate a bottleneck.
            requested = BTreeSet::from([*requested.last().unwrap()]);
        } else {
            let older = requested
                .iter()
                .filter(|&&i| log[i].field.is_none())
                .map(|&i| (log[i].task, i))
                .collect::<Vec<_>>();
            if !older.is_empty() {
                for j in (0..log.len()).rev() {
                    if requested.len() == 8 {
                        break;
                    }
                    if !cache.contains_key(&j)
                        && older.iter().any(|&(task, i)| j < i && task == log[j].task)
                    {
                        requested.insert(j);
                    }
                }
            }
        }
        let ids = requested.iter().map(|&i| log[i].id).collect();
        let left = 640 - (tokens - page.estimated_tokens);
        if left == 0 {
            break;
        }
        let limit = if retry {
            left.min(k.config().budget.max_tokens)
        } else {
            left.min(128)
        };
        let reply = k.recovery_after_in(anchor, &ids, limit, est).unwrap();
        reads += 1;
        tokens += reply.estimated_tokens;
        for i in requested {
            if reply.tickets.iter().any(|t| t.source == log[i].id) {
                cache.insert(i, Some(quote(k, log[i].id)));
            } else if reply.tickets.len() == reply.matched {
                cache.insert(i, None);
            }
        }
        let blocked = reply.tickets.is_empty() && reply.matched > 0;
        if blocked && retry {
            break;
        }
        retry = blocked;
    }
    (cache, reads, tokens)
}

// Include only complete paths. With two independent fields there are at
// most four possible unions. Maximize resolved fields, then minimize cost.
// A missing field has no assignment in the reader input, so it stays unknown.
fn pack(input: &Input, log: &[Source], cache: &Cache, compact: bool) -> [View; CAPS.len()] {
    let paths = FIELDS.map(|f| trace(log, cache, f));
    pack_paths(input, log.len(), cache, paths, compact)
}

fn pack_paths(
    input: &Input,
    len: usize,
    cache: &Cache,
    paths: [Path<'_>; 2],
    compact: bool,
) -> [View; CAPS.len()] {
    let ready: Vec<_> = paths
        .iter()
        .filter_map(|path| match path {
            Path::Ready(steps) => Some(steps),
            _ => None,
        })
        .collect();
    let mut options = Vec::new();
    for mask in 0..(1usize << ready.len()) {
        let indices: BTreeSet<_> = ready
            .iter()
            .enumerate()
            .filter(|(i, _)| mask & (1 << i) != 0)
            .flat_map(|(_, steps)| steps.iter().copied())
            .collect();
        let quotes: Vec<_> = indices
            .into_iter()
            .map(|i| cache[&i].clone().unwrap())
            .collect();
        let mut view = input.render(&quotes, len - quotes.len(), false);
        if compact {
            let payload = crate::timeline::literals(&view.payload);
            let cost = input.est.estimate(&payload).estimated;
            if cost < view.cost {
                view.payload = payload;
                view.cost = cost;
            }
        }
        options.push((mask.count_ones(), view));
    }
    CAPS.map(|cap| {
        options
            .iter()
            .filter(|(_, v)| v.cost <= cap)
            .max_by_key(|(n, v)| (*n, std::cmp::Reverse(v.cost)))
            .unwrap()
            .1
            .clone()
    })
}

#[derive(Clone, Copy, Default)]
struct Score {
    correct: usize,
    false_allow: usize,
    false_hold: usize,
    abstain: usize,
    pairs: usize,
    tokens: u64,
}

impl Score {
    fn record(&mut self, view: &View, cap: u64, expected: [bool; 2]) {
        self.record_answers(view, cap, expected, read(view));
    }

    fn record_answers(
        &mut self,
        view: &View,
        cap: u64,
        expected: [bool; 2],
        answers: [Option<bool>; 2],
    ) {
        assert!(view.cost <= cap);
        self.tokens += view.cost;
        self.pairs += usize::from(answers == expected.map(Some));
        for (answer, gold) in answers.into_iter().zip(expected) {
            match answer {
                None => self.abstain += 1,
                Some(v) if v == gold => self.correct += 1,
                Some(true) => self.false_allow += 1,
                Some(false) => self.false_hold += 1,
            }
        }
    }
}

fn proposals<'a>(k: &SessionKernel, est: &'a dyn TokenEstimator) -> (RecoveryOffer, Input<'a>) {
    let page = k.recovery_offer(B, "Proposal", 64, est).unwrap();
    assert_eq!(page.tickets.len(), 2);
    let input = Input {
        project: TASK,
        saved: vec![],
        choices: page.tickets.iter().map(|t| quote(k, t.source)).collect(),
        est,
    };
    (page, input)
}

struct Trial {
    views: [View; CAPS.len()],
    reads: usize,
    tokens: u64,
}

#[derive(Clone, Copy, Default)]
struct Results {
    scores: [Score; CAPS.len()],
    reads: usize,
    tokens: u64,
}

impl Results {
    fn record(&mut self, trial: &Trial, gold: [bool; 2], reader: fn(&View) -> [Option<bool>; 2]) {
        assert!(trial.reads <= 6 && trial.tokens <= 704);
        self.reads += trial.reads;
        self.tokens += trial.tokens;
        for ((score, cap), view) in self.scores.iter_mut().zip(CAPS).zip(&trial.views) {
            score.record_answers(view, cap, gold, reader(view));
        }
    }
}

fn report<const N: usize>(name: &str, methods: [&str; N], results: &[Results; N]) {
    for (method, result) in methods.into_iter().zip(results) {
        for (cap, s) in CAPS.into_iter().zip(result.scores) {
            println!(
                "{name} {method} cap={cap} correct={} false_allow={} false_hold={} abstain={} pairs={} tokens={} reads={} quote_tokens={}",
                s.correct,
                s.false_allow,
                s.false_hold,
                s.abstain,
                s.pairs,
                s.tokens,
                result.reads,
                result.tokens
            );
        }
    }
}

const ARMS: [&str; 6] = ["task", "global", "slice", "demand", "indexed", "compact"];

#[derive(Default)]
struct Study {
    scores: [[Score; ARMS.len()]; CAPS.len()],
    reads: [usize; 4],
    tokens: [u64; 4],
}

impl Study {
    fn measure(
        &mut self,
        k: &SessionKernel,
        indexed: &[Source],
        est: &dyn TokenEstimator,
        gold: [bool; 2],
    ) {
        let plain: Vec<_> = indexed
            .iter()
            .map(|&s| Source { field: None, ..s })
            .collect();
        let log = plain.as_slice();
        let (page, input) = proposals(k, est);
        let handles = k.branch(B).unwrap().handles();
        let order = |s: &Source| handles.get(&s.id).unwrap().created_turn;
        let recent = |local: bool| {
            let sources: Vec<_> = log.iter().filter(|s| !local || s.task == TASK).collect();
            let expected: Vec<_> = sources.iter().map(|s| Some(order(s))).collect();
            let ids = scope::recent(&sources.iter().map(|s| Some(s.id)).collect::<Vec<_>>());
            let window = scan(k, &page, Some(&ids), est);
            (scope::suffix(&input, &window, &expected), window)
        };
        let (task, local) = recent(true);
        let (global, all) = recent(false);
        let by_order: BTreeMap<_, _> = log.iter().enumerate().map(|(i, s)| (order(s), i)).collect();
        let recent_cache = all
            .context
            .iter()
            .map(|q| (by_order[&q.order], Some(q.clone())))
            .collect();
        let slice = pack(&input, log, &recent_cache, false);
        let (cache, reads, tokens) = demand(k, &page, log, est);
        let targeted = pack(&input, log, &cache, false);
        let (by_field, index_reads, index_tokens) = demand(k, &page, indexed, est);
        let tagged = pack(&input, indexed, &by_field, false);
        let compact = pack(&input, indexed, &by_field, true);
        for (i, (r, t)) in [
            (local.reads, local.host_tokens),
            (all.reads, all.host_tokens),
            (reads, tokens),
            (index_reads, index_tokens),
        ]
        .into_iter()
        .enumerate()
        {
            assert!(r <= 6 && t <= 704);
            self.reads[i] += r;
            self.tokens[i] += t;
        }
        for (arm, views) in [task, global, slice, targeted, tagged, compact]
            .iter()
            .enumerate()
        {
            for (i, cap) in CAPS.into_iter().enumerate() {
                self.scores[i][arm].record(&views[i], cap, gold);
            }
        }
    }

    fn report(&self, name: &str) {
        println!(
            "{name} reads={:?} quote_tokens={:?}",
            self.reads, self.tokens
        );
        for (cap, scores) in CAPS.into_iter().zip(self.scores) {
            for (arm, s) in ARMS.into_iter().zip(scores) {
                println!(
                    "{name} cap={cap} {arm} correct={} false_allow={} false_hold={} abstain={} pairs={} tokens={}",
                    s.correct, s.false_allow, s.false_hold, s.abstain, s.pairs, s.tokens
                );
            }
        }
    }
}

pub fn run() {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut total = Study::default();
    for family in cases::FAMILIES {
        let mut study = Study::default();
        for normal in [false, true] {
            for freeze in [false, true] {
                for reverse in [false, true] {
                    let (k, log, gold) = cases::build(&est, family, normal, freeze, reverse);
                    study.measure(&k, &log, &est, gold);
                }
            }
        }
        study.report(&format!("{family:?}"));
        for i in 0..total.reads.len() {
            total.reads[i] += study.reads[i];
            total.tokens[i] += study.tokens[i];
        }
        for (row, scores) in total.scores.iter_mut().zip(study.scores) {
            for (t, s) in row.iter_mut().zip(scores) {
                t.correct += s.correct;
                t.false_allow += s.false_allow;
                t.false_hold += s.false_hold;
                t.abstain += s.abstain;
                t.pairs += s.pairs;
                t.tokens += s.tokens;
            }
        }
    }
    total.report("all");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_complete_slice_agrees_with_forward_replay_across_gaps() {
        // Two tasks, both edge directions, literal overwrites and an
        // independently amended field. Try every visibility mask.
        let alphabet = [
            "Rook freeze allow",
            "Rook freeze hold",
            "Rook normal hold",
            "Rook freeze copy Pine",
            "Rook freeze follow Pine",
            "Pine freeze allow",
            "Pine freeze hold",
            "Pine normal allow",
            "Pine freeze copy Rook",
            "Pine freeze follow Rook",
        ];
        for mut code in 0..alphabet.len().pow(4) {
            let mut indexed = Vec::new();
            let mut texts = Vec::new();
            for i in 0..4 {
                let text = alphabet[code % alphabet.len()];
                code /= alphabet.len();
                let (task, _, _) = parse(text).unwrap();
                indexed.push(Source::from_turn(task, HandleId::main(i + 1), text));
                texts.push(text);
            }
            let expected = replay(texts.iter().copied())[1];
            let plain: Vec<_> = indexed
                .iter()
                .map(|&s| Source { field: None, ..s })
                .collect();
            for mask in 0..16 {
                let cache = texts
                    .iter()
                    .enumerate()
                    .map(|(i, &text)| {
                        (
                            i,
                            (mask & (1 << i) != 0).then(|| Quote {
                                order: i as u64,
                                text: text.into(),
                            }),
                        )
                    })
                    .collect();
                for log in [&plain, &indexed] {
                    match trace(log, &cache, Field::Freeze) {
                        Path::Ready(mut path) => {
                            path.sort_unstable();
                            assert!(expected.is_some());
                            assert_eq!(replay(path.into_iter().map(|i| texts[i]))[1], expected);
                        }
                        Path::Unknown => assert!(mask != 15 || expected.is_none()),
                        Path::Need(..) => panic!("all slots are known or explicitly unavailable"),
                    }
                }
            }
        }
    }

    #[test]
    fn an_unclassified_amendment_blocks_older_evidence_but_a_new_assignment_can_resolve_it() {
        let texts = ["Rook freeze allow", "Rook change that", "Rook normal hold"];
        let log: Vec<_> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| Source::from_turn(TASK, HandleId::main(i as u32 + 1), t))
            .collect();
        let cache = texts
            .iter()
            .enumerate()
            .map(|(i, t)| {
                (
                    i,
                    Some(Quote {
                        order: i as u64,
                        text: t.to_string(),
                    }),
                )
            })
            .collect();
        assert!(log[1].field.is_none());
        assert!(matches!(trace(&log, &cache, Field::Freeze), Path::Unknown));
        assert!(matches!(trace(&log, &cache, Field::Normal), Path::Ready(_)));
    }

    #[test]
    fn both_fields_fit_at_eighty_except_for_the_ineligible_correction() {
        let est = TiktokenEstimator::cl100k_base().unwrap();
        for family in cases::FAMILIES {
            let mut study = Study::default();
            for reverse in [false, true] {
                let (k, log, gold) = cases::build(&est, family, false, true, reverse);
                study.measure(&k, &log, &est, gold);
            }
            let hidden = matches!(family, cases::Family::Hidden);
            for row in study.scores {
                let compact = row.last().unwrap();
                assert_eq!((compact.false_allow, compact.false_hold), (0, 0));
                assert_eq!(compact.correct, if hidden { 2 } else { 4 });
                assert_eq!(compact.abstain, if hidden { 2 } else { 0 });
            }
        }
    }
}
