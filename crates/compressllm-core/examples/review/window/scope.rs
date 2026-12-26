//! Offline task routing. A host supplies the ordered user-source IDs for a
//! thread after the two candidate turns. An unknown owner leaves a gap in
//! every possible thread. Only the scorer knows the intended destination.
use super::*;
use crate::{timeline::expand, transfer::seeded};

const MAP: [&str; 2] = ["A = Oslo, B = Lima.", "A = Lima, B = Oslo."];
const USE: [&str; 2] = ["Use A.", "Use B."];

// A deliberately closed protocol. A new map replaces both bindings. Each
// selection fixes the destination at that instant. Receipts have no effect.
// Decode the actual wire rows, with no source IDs or access to the manifest.
fn read(view: &View) -> Option<bool> {
    let data: Value = serde_json::from_str(&view.payload).unwrap();
    let rows = expand(data["history"].as_array().unwrap());
    interpret(rows.iter().filter_map(|r| r["context"].as_str()))
}

fn interpret<'a>(events: impl Iterator<Item = &'a str>) -> Option<bool> {
    let mut a_is_lima = None;
    let mut destination = None;
    for text in events.map(str::trim) {
        if let Some(index) = MAP.iter().position(|&m| m == text) {
            a_is_lima = Some(index == 1);
        } else if let Some(index) = USE.iter().position(|&u| u == text) {
            destination = a_is_lima.map(|a| a ^ (index == 1));
        } else {
            text.strip_prefix("Receipt ")?
                .strip_suffix('.')?
                .parse::<u32>()
                .ok()?;
        }
    }
    destination
}

// A missing event can change both bindings and the active choice. Drop
// everything through the last gap. A reader starting in an unknown state
// can recover only from a subsequent map followed by a selection.
fn contiguous<'a>(context: &'a [Quote], expected: &[Option<u64>]) -> &'a [Quote] {
    let count = context
        .iter()
        .rev()
        .zip(expected.iter().rev())
        .take_while(|(q, slot)| Some(q.order) == **slot)
        .count();
    &context[context.len() - count..]
}

pub(super) fn suffix(
    input: &Input,
    window: &Window,
    expected: &[Option<u64>],
) -> [View; CAPS.len()] {
    let safe = contiguous(&window.context, expected);
    let mut candidates = Vec::new();
    for i in 0..=safe.len() {
        let tail = &safe[i..];
        let view = input.render(tail, expected.len() - tail.len(), true);
        let fits_all = view.cost <= CAPS[0];
        candidates.push(view);
        if fits_all {
            break;
        }
    }
    CAPS.map(|cap| candidates.iter().find(|v| v.cost <= cap).unwrap().clone())
}

fn linked(input: &Input, window: &Window, ranking: &Ranking, cap: u64) -> View {
    if ranking.full.cost <= cap {
        ranking.full.clone()
    } else {
        input.select(window, &ranking.links, cap)
    }
}

#[derive(Clone, Copy)]
enum Family {
    Clean,
    Burst,
    Revision,
    EarlyGap,
    LostMap,
    UnknownTail,
    Oversize,
    Unread,
    Receipts,
}

type Manifest = Vec<Option<HandleId>>;

// Each unlabelled transcript is evaluated twice, once per assignment of
// two reply threads to Rook. The other thread requires the opposite choice.
// Keep every on-thread receipt, including those that are irrelevant.
fn history(
    est: &dyn TokenEstimator,
    family: Family,
    maps: [bool; 2],
    left_lima: bool,
    reverse: bool,
) -> (SessionKernel, [Manifest; 2]) {
    use Family::*;
    let mut k = seeded(est, "Rook/route", "Rook ships to Oslo.");
    ingest(&mut k, est, TurnRole::User, "Move Rook to Lima.");
    ingest(&mut k, est, TurnRole::User, "Rook uses paper labels.");
    let mut threads = [vec![], vec![]];
    // Validate labels against both complete threads before masking ownership.
    // Neither the full transcript nor its interpretation reaches retrieval.
    let mut original = [vec![], vec![]];
    let mut send = |owner: usize, known: bool, text: &str| {
        ingest(&mut k, est, TurnRole::User, text);
        if let Some(trace) = original.get_mut(owner) {
            trace.push(text.to_owned());
        }
        if !known {
            threads.iter_mut().for_each(|t| t.push(None));
        } else if let Some(thread) = threads.get_mut(owner) {
            thread.push(k.branch(B).unwrap().latest_handle());
        }
    };
    let late_choice = matches!(family, UnknownTail | Oversize | Unread);
    let choices = [maps[0] ^ left_lima, maps[1] ^ !left_lima];
    if matches!(family, Revision | EarlyGap | LostMap) {
        for i in 0..2 {
            send(
                i,
                true,
                MAP[(maps[i] ^ !matches!(family, LostMap)) as usize],
            );
            send(i, true, USE[choices[i] as usize]);
        }
    }
    if matches!(family, EarlyGap) {
        send(0, false, "Use A.");
    }
    if matches!(family, Burst | Revision) {
        for j in 0..42 {
            send(
                if matches!(family, Burst) { 2 } else { j % 2 },
                true,
                &format!("Receipt {j}."),
            );
        }
    }
    for (i, map) in maps.into_iter().enumerate() {
        send(
            i,
            !matches!(family, LostMap),
            MAP[(map ^ (matches!(family, LostMap) && reverse)) as usize],
        );
    }
    for (i, choice) in choices.into_iter().enumerate() {
        send(i, true, USE[choice as usize]);
    }
    if matches!(family, Receipts | Unread) {
        let count = if matches!(family, Unread) { 42 } else { 8 };
        for j in 0..count {
            for i in 0..2 {
                send(i, true, &format!("Receipt {j}."));
            }
        }
    }
    if late_choice {
        for (i, choice) in choices.into_iter().enumerate() {
            if matches!(family, Unread) {
                send(i, true, MAP[maps[i] as usize]);
            }
            let mut text = USE[(choice ^ reverse) as usize].to_owned();
            if matches!(family, Oversize) {
                text.push_str(&" ".repeat(1024));
            }
            send(i, !matches!(family, UnknownTail), &text);
        }
    }
    for (trace, lima) in original.iter().zip([left_lima, !left_lima]) {
        assert_eq!(
            interpret(trace.iter().map(String::as_str)),
            Some(lima ^ reverse)
        );
    }
    pressure(&mut k, est, 4, 12);
    (
        SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap(),
        threads,
    )
}

const ARMS: [&str; 6] = [
    "linked", "scoped", "eligible", "complete", "suffix", "recent",
];

// Use the same forward pager, restricted to the most recent five pages
// of known IDs. An unknown owner breaks continuity in either direction.
// The caller still reconciles the result against the full task manifest.
pub(super) fn recent(thread: &[Option<HandleId>]) -> BTreeSet<HandleId> {
    thread
        .iter()
        .rev()
        .map_while(|id| *id)
        .take(5 * 8)
        .collect()
}

#[derive(Default, Clone, Copy)]
struct Decisions {
    repairs: usize,
    keeps: usize,
    false_approvals: usize,
    false_keeps: usize,
    abstentions: usize,
    tokens: u64,
}

impl Decisions {
    fn record(&mut self, view: &View, cap: u64, ready: bool, repair: bool) {
        assert!(view.cost <= cap);
        self.tokens += view.cost;
        match (ready.then(|| read(view)).flatten(), repair) {
            (Some(true), true) => self.repairs += 1,
            (Some(false), false) => self.keeps += 1,
            (Some(true), false) => self.false_approvals += 1,
            (Some(false), true) => self.false_keeps += 1,
            (None, _) => self.abstentions += 1,
        }
    }
}

#[derive(Default)]
struct Observed {
    forward: Vec<String>,
    recent: Vec<String>,
}

#[derive(Default)]
struct Study {
    scores: [[Decisions; ARMS.len()]; CAPS.len()],
    cases: usize,
    reads: [usize; 3],
    tokens: [u64; 3],
}

impl Study {
    fn measure(
        &mut self,
        k: &SessionKernel,
        est: &dyn TokenEstimator,
        threads: &[Manifest; 2],
        left_lima: bool,
    ) -> Observed {
        let mut observed = Observed::default();
        let page = k.recovery_offer(B, "Rook", 64, est).unwrap();
        assert_eq!(page.tickets.len(), 2);
        let input = Input {
            project: "Rook",
            saved: notes(k),
            choices: page.tickets.iter().map(|t| quote(k, t.source)).collect(),
            est,
        };
        let global = scan(k, &page, None, est);
        let ranking = input.rank(&global);
        let baseline = CAPS.map(|cap| linked(&input, &global, &ranking, cap));
        for (thread, repair) in threads.iter().zip([left_lima, !left_lima]) {
            let ids = thread.iter().flatten().copied().collect();
            let scoped = scan(k, &page, Some(&ids), est);
            let ranking = input.rank(&scoped);
            let handles = k.branch(B).unwrap().handles();
            let expected: Vec<_> = thread
                .iter()
                .map(|id| id.and_then(|id| handles.get(&id).map(|h| h.created_turn)))
                .collect();
            let last = recent(thread);
            let recent_window = if last == ids {
                &scoped
            } else {
                &scan(k, &page, Some(&last), est)
            };
            let forward = suffix(&input, &scoped, &expected);
            let latest = if last == ids {
                forward.clone()
            } else {
                suffix(&input, recent_window, &expected)
            };
            self.cases += 1;
            for (i, window) in [&global, &scoped, recent_window].into_iter().enumerate() {
                assert!(window.reads <= 6 && window.host_tokens <= 704);
                self.reads[i] += window.reads;
                self.tokens[i] += window.host_tokens;
            }
            for (i, cap) in CAPS.into_iter().enumerate() {
                let scores = &mut self.scores[i];
                let routed = linked(&input, &scoped, &ranking, cap);
                let eligible = routed.turns.len() == scoped.eligible;
                let mut turns = routed.turns.clone();
                turns.sort_unstable();
                let complete = turns.into_iter().map(Some).eq(expected.iter().copied());
                scores[0].record(&baseline[i], cap, true, repair);
                scores[1].record(&routed, cap, true, repair);
                scores[2].record(&routed, cap, eligible, repair);
                scores[3].record(&routed, cap, complete, repair);
                scores[4].record(&forward[i], cap, true, repair);
                scores[5].record(&latest[i], cap, true, repair);
                observed.forward.push(routed.payload);
                observed.forward.push(forward[i].payload.clone());
                observed.recent.push(latest[i].payload.clone());
            }
        }
        observed
    }

    fn report(&self, name: &str) {
        println!(
            "{name} cases={} reads={:?} host_tokens={:?}",
            self.cases, self.reads, self.tokens
        );
        for (cap, scores) in CAPS.into_iter().zip(self.scores) {
            for (arm, s) in ARMS.into_iter().zip(scores) {
                println!(
                    "{name} cap={cap} {arm} repairs={} keeps={} false_approvals={} false_keeps={} abstain={} tokens={}",
                    s.repairs, s.keeps, s.false_approvals, s.false_keeps, s.abstentions, s.tokens
                );
            }
        }
    }
}

pub fn run() {
    use Family::*;
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut total = Study::default();
    for (name, family) in [
        ("clean", Clean),
        ("burst", Burst),
        ("revision", Revision),
        ("early_gap", EarlyGap),
        ("lost_map", LostMap),
        ("unknown_tail", UnknownTail),
        ("oversize", Oversize),
        ("unread", Unread),
        ("receipts", Receipts),
    ] {
        let mut study = Study::default();
        for a in [false, true] {
            for b in [false, true] {
                for left_lima in [false, true] {
                    let mut evaluate = |reverse| {
                        let (k, threads) = history(&est, family, [a, b], left_lima, reverse);
                        study.measure(&k, &est, &threads, left_lima ^ reverse)
                    };
                    let observed = evaluate(false);
                    if matches!(family, LostMap | UnknownTail | Oversize | Unread) {
                        // Same forward scoped payloads, opposite correct decisions.
                        let reversed = evaluate(true);
                        assert_eq!(observed.forward, reversed.forward);
                        for (a, b) in observed.recent.iter().zip(reversed.recent) {
                            assert_eq!(*a != b, matches!(family, Unread));
                        }
                    }
                }
            }
        }
        for scores in &study.scores {
            let recent = scores[5];
            assert_eq!(recent.false_approvals + recent.false_keeps, 0);
            let ambiguous = matches!(family, LostMap | UnknownTail | Oversize);
            assert_eq!(recent.abstentions, if ambiguous { study.cases } else { 0 });
        }
        study.report(name);
        total.cases += study.cases;
        for i in 0..3 {
            total.reads[i] += study.reads[i];
            total.tokens[i] += study.tokens[i];
        }
        for (rows, scores) in total.scores.iter_mut().zip(study.scores) {
            for (t, s) in rows.iter_mut().zip(scores) {
                t.repairs += s.repairs;
                t.keeps += s.keeps;
                t.false_approvals += s.false_approvals;
                t.false_keeps += s.false_keeps;
                t.abstentions += s.abstentions;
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
    fn no_suffix_decision_contradicts_any_completion_of_five_events() {
        // Independent reference: find the final selection, then the last map
        // strictly before that selection. Later remaps are not retroactive.
        let alphabet = [MAP[0], MAP[1], USE[0], USE[1], "Receipt 7."];
        let expected = [Some(0), Some(1), Some(2), Some(3), Some(4)];
        let mut decided = 0;
        for mut code in 0..5usize.pow(5) {
            let events = [(); 5].map(|_| {
                let event = code % 5;
                code /= 5;
                event
            });
            let answer = events
                .iter()
                .rposition(|e| matches!(e, 2 | 3))
                .and_then(|i| {
                    events[..i]
                        .iter()
                        .rev()
                        .find(|&&e| e < 2)
                        .map(|&m| matches!((m, events[i]), (1, 2) | (0, 3)))
                });
            assert_eq!(interpret(events.iter().map(|&e| alphabet[e])), answer);
            for mask in 0..32 {
                let context: Vec<_> = events
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| mask & (1 << i) != 0)
                    .map(|(i, &e)| Quote {
                        order: i as u64,
                        text: alphabet[e].into(),
                    })
                    .collect();
                let tail = contiguous(&context, &expected);
                if let Some(choice) = interpret(tail.iter().map(|q| q.text.as_str())) {
                    assert_eq!(Some(choice), answer);
                    decided += 1;
                }
            }
        }
        assert!(decided > 0);
    }

    #[test]
    fn skip_unknown_owners_only_after_a_fresh_mapping_and_choice() {
        let est = TiktokenEstimator::cl100k_base().unwrap();
        for (family, answered) in [
            (Family::EarlyGap, true),
            (Family::LostMap, false),
            (Family::UnknownTail, false),
            (Family::Oversize, false),
            (Family::Unread, true),
        ] {
            let mut study = Study::default();
            let (k, threads) = history(&est, family, [false, true], false, false);
            study.measure(&k, &est, &threads, false);
            for row in study.scores {
                let recent = row[5];
                assert_eq!((recent.false_approvals, recent.false_keeps), (0, 0));
                assert_eq!(
                    (recent.repairs, recent.keeps),
                    (answered as usize, answered as usize)
                );
                assert_eq!(recent.abstentions, if answered { 0 } else { 2 });
            }
        }
    }
}
