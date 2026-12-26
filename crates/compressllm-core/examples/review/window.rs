//! Bounded review of the eligible suffix after the first candidate. Discovery
//! and packing have no access to the occurrence used for scoring.
pub(super) mod amend;
pub(super) mod scope;

use super::{
    fixture::{Quote, notes, quote},
    stress::{self, CAPS},
    support::*,
    timeline::{factor, timeline},
};
use compressllm_core::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

struct Window {
    context: Vec<Quote>,
    eligible: usize,
    reads: usize,
    host_tokens: u64,
}

fn scan(
    k: &SessionKernel,
    candidates: &RecoveryOffer,
    scope: Option<&BTreeSet<HandleId>>,
    est: &dyn TokenEstimator,
) -> Window {
    let handles = k.branch(B).unwrap().handles();
    let mut cursor = candidates
        .tickets
        .iter()
        .min_by_key(|t| handles.get(&t.source).unwrap().created_turn)
        .expect("at least one candidate")
        .clone();
    let mut window = Window {
        context: vec![],
        eligible: 0,
        reads: 1,
        host_tokens: candidates.estimated_tokens,
    };
    // Same maximum six reads and 64 + 5 * 128 quote tokens as both_ends.
    let mut left = 5 * 128;
    let mut limit = 128.min(k.config().budget.max_tokens);
    while window.reads < 6 && left > 0 {
        let page = match scope {
            Some(ids) => k.recovery_after_in(&cursor, ids, limit.min(left), est),
            None => k.recovery_after(&cursor, limit.min(left), est),
        }
        .unwrap();
        window.reads += 1;
        window.host_tokens += page.estimated_tokens;
        left -= page.estimated_tokens;
        if window.reads == 2 {
            // Other initial choices are already visible in every payload.
            let visible = candidates
                .tickets
                .iter()
                .filter(|t| **t != cursor && scope.is_none_or(|ids| ids.contains(&t.source)))
                .count();
            window.eligible = page.matched - visible;
        }
        let Some(last) = page.tickets.last() else {
            if page.matched == 0 || limit >= left.min(k.config().budget.max_tokens) {
                break;
            }
            // A large first quote blocked the prefix. Never skip it.
            limit = left.min(k.config().budget.max_tokens);
            continue;
        };
        for t in &page.tickets {
            if !candidates.tickets.contains(t) {
                window.context.push(quote(k, t.source));
            }
        }
        if window.context.len() == window.eligible {
            break;
        }
        cursor = last.clone();
        limit = 128.min(k.config().budget.max_tokens);
    }
    window
}

fn words(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
}

fn normalized(text: &str) -> Vec<String> {
    words(text)
        .map(|w| {
            if w.chars().any(char::is_numeric) {
                w.chars()
                    .map(|c| if c.is_numeric() { '#' } else { c })
                    .collect::<String>()
            } else {
                w
            }
        })
        .collect()
}

// Frequency affects selection only. Exact text, including numbers, is preserved.
fn priority(context: &[Quote]) -> Vec<usize> {
    let docs: Vec<BTreeSet<_>> = context
        .iter()
        .map(|q| {
            words(&q.text)
                .map(|w| {
                    if w.chars().all(char::is_numeric) {
                        "#".into()
                    } else {
                        w
                    }
                })
                .collect()
        })
        .collect();
    let mut counts = BTreeMap::new();
    for word in docs.iter().flatten() {
        *counts.entry(word).or_insert(0u64) += 1;
    }
    let mut order: Vec<_> = (0..context.len()).collect();
    order.sort_by_cached_key(|&i| {
        let words = &docs[i];
        let rarity =
            words.iter().map(|w| 1_000_000 / counts[w]).sum::<u64>() / words.len().max(1) as u64;
        std::cmp::Reverse((rarity, context[i].order))
    });
    order
}

struct Input<'a> {
    project: &'a str,
    saved: Vec<Quote>,
    choices: Vec<Quote>,
    est: &'a dyn TokenEstimator,
}

#[derive(Clone)]
struct View {
    turns: Vec<u64>,
    payload: String,
    cost: u64,
}

struct Ranking {
    ranked: Vec<usize>,
    boundaries: Vec<usize>,
    alternating: Vec<usize>,
    links: Vec<usize>,
    full: View,
}

impl Input<'_> {
    fn rank(&self, window: &Window) -> Ranking {
        let ranked = priority(&window.context);
        let boundaries = self.boundaries(window);
        let mut seen = BTreeSet::new();
        let alternating: Vec<_> = boundaries
            .iter()
            .zip(&ranked)
            .flat_map(|(&b, &r)| [b, r])
            .filter(|i| seen.insert(*i))
            .collect();
        let links = self.follow_references(&window.context, &alternating);
        let full = self.render(
            &window.context,
            window.eligible - window.context.len(),
            true,
        );
        Ranking {
            ranked,
            boundaries,
            alternating,
            links,
            full,
        }
    }

    fn introduced(&self) -> BTreeSet<String> {
        let saved: BTreeSet<_> = self.saved.iter().flat_map(|q| words(&q.text)).collect();
        self.choices
            .iter()
            .flat_map(|q| words(&q.text))
            .filter(|w| !saved.contains(w))
            .collect()
    }

    // A candidate term can lead to an alias definition. Visit later uses of
    // newly introduced terms alongside their source. Do not recurse or grant
    // these turns a repair ticket.
    fn follow_references(&self, ctx: &[Quote], order: &[usize]) -> Vec<usize> {
        let new = self.introduced();
        let mut known: BTreeSet<_> = self
            .saved
            .iter()
            .chain(&self.choices)
            .flat_map(|q| words(&q.text))
            .collect();
        let mut owner: BTreeMap<String, usize> = BTreeMap::new();
        let mut uses = vec![BTreeSet::new(); ctx.len()];
        for (i, q) in ctx.iter().enumerate() {
            let terms: BTreeSet<_> = words(&q.text).collect();
            let linked = !terms.is_disjoint(&new);
            for term in terms {
                if let Some(&source) = owner.get(&term) {
                    uses[source].insert(i);
                } else if known.insert(term.clone()) && linked {
                    owner.insert(term, i);
                }
            }
        }
        let mut seen = BTreeSet::new();
        order
            .iter()
            .flat_map(|&i| std::iter::once(i).chain(uses[i].iter().copied()))
            .filter(|i| seen.insert(*i))
            .collect()
    }

    // Prefer terms introduced by a candidate, then uncommon message shapes.
    // Break ties by distance to a candidate or the known end.
    fn boundaries(&self, window: &Window) -> Vec<usize> {
        let new = self.introduced();
        let mut counts = BTreeMap::new();
        let shapes: Vec<_> = window.context.iter().map(|q| normalized(&q.text)).collect();
        for shape in &shapes {
            *counts.entry(shape).or_insert(0usize) += 1;
        }
        let mut order: Vec<_> = (0..window.context.len()).collect();
        let end = window
            .context
            .last()
            .filter(|_| window.context.len() == window.eligible);
        order.sort_by_cached_key(|&i| {
            let q = &window.context[i];
            let linked = words(&q.text).any(|w| new.contains(&w));
            let distance = self
                .choices
                .iter()
                .chain(end)
                .map(|p| q.order.abs_diff(p.order))
                .min()
                .unwrap();
            (
                !linked,
                counts[&shapes[i]],
                distance,
                std::cmp::Reverse(q.order),
            )
        });
        order
    }

    fn render(&self, ctx: &[Quote], missing: usize, compress: bool) -> View {
        let mut payload = timeline(self.project, &self.saved, &self.choices, ctx);
        if missing > 0 {
            let mut data: Value = serde_json::from_str(&payload).unwrap();
            data["omitted"] = json!(missing);
            payload = data.to_string();
        }
        let mut cost = self.est.estimate(&payload).estimated;
        if compress {
            let packed = factor(&payload);
            let packed_cost = self.est.estimate(&packed).estimated;
            if packed_cost < cost {
                payload = packed;
                cost = packed_cost;
            }
        }
        View {
            turns: ctx.iter().map(|q| q.order).collect(),
            payload,
            cost,
        }
    }

    fn select(&self, window: &Window, order: &[usize], cap: u64) -> View {
        let mut context = Vec::new();
        let mut best = self.render(&context, window.eligible, false);
        assert!(best.cost <= cap);
        for &index in order {
            context.push(window.context[index].clone());
            let next = self.render(&context, window.eligible - context.len(), false);
            if next.cost <= cap {
                best = next;
            } else {
                context.pop();
            }
        }
        best
    }
}

const ARMS: [&str; 7] = [
    "both_ends",
    "scan",
    "rare",
    "boundary",
    "alternating",
    "factored",
    "linked",
];
#[derive(Default, Clone, Copy)]
struct Score {
    gained: usize,
    lost: usize,
    literal: usize,
    visible: usize,
    complete: usize,
    tokens: u64,
}
impl View {
    fn contains_all(&self, targets: &[Quote]) -> bool {
        targets.iter().all(|q| self.turns.contains(&q.order))
    }

    fn literal(&self, targets: &[Quote]) -> bool {
        let data: Value = serde_json::from_str(&self.payload).unwrap();
        let mut order = self.turns.clone();
        order.sort_unstable();
        let mut turns = order.into_iter();
        let mut count = 0;
        for row in data["history"].as_array().unwrap() {
            if let Some(text) = row["context"].as_str() {
                let turn = turns.next().unwrap();
                if let Some(q) = targets.iter().find(|q| q.order == turn) {
                    assert_eq!(text, q.text);
                    count += 1;
                }
            } else if let Some(values) = row["values"].as_array() {
                for _ in values {
                    turns.next().unwrap();
                }
            }
        }
        assert_eq!(turns.len(), 0);
        count == targets.len()
    }
}

impl Score {
    fn record(
        &mut self,
        view: &View,
        targets: &[Quote],
        eligible: usize,
        cap: u64,
        baseline: bool,
    ) {
        assert!(view.cost <= cap);
        let visible = view.contains_all(targets);
        self.gained += usize::from(visible && !baseline);
        self.lost += usize::from(!visible && baseline);
        self.literal += usize::from(view.literal(targets));
        self.visible += usize::from(visible);
        self.complete += usize::from(view.turns.len() == eligible);
        self.tokens += view.cost;
    }
}

#[derive(Default)]
struct Study {
    scores: [[Score; ARMS.len()]; CAPS.len()],
    cases: usize,
    reads: usize,
    tokens: u64,
    baseline_tokens: u64,
    truncated: usize,
    target_only_fit: [usize; CAPS.len()],
}

impl Study {
    fn measure(
        &mut self,
        k: &SessionKernel,
        project: &str,
        query: &str,
        targets: &[HandleId],
        est: &dyn TokenEstimator,
    ) {
        let page = k.recovery_offer(B, query, 64, est).unwrap();
        assert_eq!(page.tickets.len(), 2);
        let input = Input {
            project,
            saved: notes(k),
            choices: page.tickets.iter().map(|t| quote(k, t.source)).collect(),
            est,
        };
        let (baseline, extra_tokens) = stress::strategies(k, &page, &input.choices, est)
            .into_iter()
            .last()
            .unwrap();
        let baseline: Vec<_> = baseline.into_iter().map(|id| quote(k, id)).collect();
        let window = scan(k, &page, None, est);
        self.cases += 1;
        self.baseline_tokens += page.estimated_tokens + extra_tokens;
        self.reads += window.reads;
        self.tokens += window.host_tokens;
        self.truncated += usize::from(window.eligible > window.context.len());

        let chronological: Vec<_> = (0..window.context.len()).collect();
        let Ranking {
            ranked,
            boundaries,
            alternating,
            links,
            full,
        } = input.rank(&window);
        let targets: Vec<_> = targets.iter().map(|&id| quote(k, id)).collect();
        // Diagnostic only. Does the target fit if we knew exactly which
        // messages mattered? No retrieval or selection policy sees this view.
        let target_only = input.render(&targets, window.eligible - targets.len(), false);
        for (cap, fit) in CAPS.into_iter().zip(&mut self.target_only_fit) {
            *fit += usize::from(target_only.cost <= cap);
        }
        for (cap, results) in CAPS.into_iter().zip(&mut self.scores) {
            // Preserve the original benchmark's stop-at-first-miss rule and
            // original payload (no gap counter) for the six-read baseline.
            let mut previous = input.render(&[], 0, false);
            for n in 1..=baseline.len() {
                let next = input.render(&baseline[..n], 0, false);
                if next.cost > cap {
                    break;
                }
                previous = next;
            }
            let forward = input.select(&window, &chronological, cap);
            let diverse = input.select(&window, &ranked, cap);
            let edge = input.select(&window, &boundaries, cap);
            let fused = input.select(&window, &alternating, cap);
            let packed = if full.cost <= cap { &full } else { &fused };
            let linked = if full.cost <= cap || links == alternating {
                None
            } else {
                Some(input.select(&window, &links, cap))
            };
            let baseline_hit = previous.contains_all(&targets);
            let views = [
                &previous,
                &forward,
                &diverse,
                &edge,
                &fused,
                packed,
                linked.as_ref().unwrap_or(packed),
            ];
            // All new arms must disclose unread and unpacked eligible turns.
            for view in &views[1..] {
                let data: Value = serde_json::from_str(&view.payload).unwrap();
                assert_eq!(
                    data["omitted"].as_u64().unwrap_or(0) as usize + view.turns.len(),
                    window.eligible
                );
            }
            for (stats, view) in results.iter_mut().zip(views) {
                stats.record(view, &targets, window.eligible, cap, baseline_hit);
            }
        }
    }

    fn add(&mut self, other: &Self) {
        self.cases += other.cases;
        self.reads += other.reads;
        self.tokens += other.tokens;
        self.baseline_tokens += other.baseline_tokens;
        self.truncated += other.truncated;
        for (i, row) in other.scores.iter().enumerate() {
            self.target_only_fit[i] += other.target_only_fit[i];
            for (total, s) in self.scores[i].iter_mut().zip(row) {
                total.literal += s.literal;
                total.visible += s.visible;
                total.complete += s.complete;
                total.tokens += s.tokens;
                total.gained += s.gained;
                total.lost += s.lost;
            }
        }
    }

    fn report(&self, name: &str) {
        println!(
            "{name} cases={} baseline_reads={} baseline_tokens={} scan_reads={} scan_tokens={} host_gaps={}",
            self.cases,
            6 * self.cases,
            self.baseline_tokens,
            self.reads,
            self.tokens,
            self.truncated
        );
        for ((cap, row), fit) in CAPS.into_iter().zip(self.scores).zip(self.target_only_fit) {
            println!("{name} cap={cap} target_only_fit={fit}");
            for (arm, score) in ARMS.into_iter().zip(row) {
                println!(
                    "{name} cap={cap} {arm} literal={} visible={} complete={} tokens={} gained={} lost={}",
                    score.literal,
                    score.visible,
                    score.complete,
                    score.tokens,
                    score.gained,
                    score.lost
                );
            }
        }
    }
}

fn development(est: &dyn TokenEstimator) -> Study {
    let mut study = Study::default();
    stress::scenarios(|s| {
        let (k, target) = stress::history(s, est);
        study.measure(
            &k,
            s.project,
            &format!("{} release freeze", s.project),
            &[target],
            est,
        );
    });
    study
}

pub fn run() {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut total = development(&est);
    total.report("dev");
    use super::transfer::Series::*;
    for (name, series) in [("batch", Batch), ("mixed", Mixed), ("crossed", Crossed)] {
        let mut study = Study::default();
        super::transfer::visit(&est, series, |k, project, query, target| {
            study.measure(k, project, query, &[target], &est)
        });
        study.report(name);
        total.add(&study);
    }
    for shared in [false, true] {
        let mut aliases = Study::default();
        super::transfer::aliases(&est, shared, |k, targets| {
            aliases.measure(k, "Piper", "Piper", &targets, &est)
        });
        aliases.report(if shared { "shared" } else { "aliases" });
        total.add(&aliases);
    }
    total.report("all");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_large_first_source_gets_a_bounded_retry_and_unread_turns_are_disclosed() {
        let est = TiktokenEstimator::cl100k_base().unwrap();
        let mut k = session(512);
        ingest(&mut k, &est, TurnRole::User, "Anchor.");
        let long = "note ".repeat(175);
        assert!(long.len() <= 1024 && est.estimate(&long).estimated > 128);
        ingest(&mut k, &est, TurnRole::User, &long);
        for i in 0..45 {
            ingest(&mut k, &est, TurnRole::User, &format!("Note {i}."));
        }
        let page = k.recovery_offer(B, "anchor", 64, &est).unwrap();
        let window = scan(&k, &page, None, &est);
        assert_eq!(window.eligible, 46);
        assert_eq!(window.context[0].text, long);
        assert_eq!(window.reads, 6);
        assert!(window.host_tokens <= 704);
        assert!(window.context.len() < window.eligible);
        let input = Input {
            project: "A",
            saved: vec![],
            choices: vec![quote(&k, page.tickets[0].source)],
            est: &est,
        };
        let view = input.select(&window, &input.boundaries(&window), 80);
        let payload: Value = serde_json::from_str(&view.payload).unwrap();
        assert!(view.cost <= 80);
        assert_eq!(payload["omitted"], 46 - view.turns.len());
        assert!(!view.turns.contains(&window.context[0].order));
    }

    #[test]
    fn reference_expansion_preserves_ticket_positions_and_ignores_prior_uses() {
        let q = |order, text: &str| Quote {
            order,
            text: text.into(),
        };
        let input = Input {
            project: "A",
            saved: vec![q(1, "Use Oslo")],
            choices: vec![q(3, "Use Lima"), q(2, "Maybe Paris")],
            est: &DefaultHeuristicEstimator,
        };
        let ctx = vec![
            q(4, "Keep red."),
            q(5, "Lima means blue or red."),
            q(6, "Use red."),
            q(7, "Use blue."),
        ];
        let order = input.follow_references(&ctx, &[1, 0, 2, 3]);
        assert_eq!(order, [1, 3, 0, 2]);
        let view = input.render(&ctx, 0, false);
        let data: Value = serde_json::from_str(&view.payload).unwrap();
        assert_eq!(data["history"][1]["2"], "Maybe Paris");
        assert_eq!(data["history"][2]["1"], "Use Lima");
        assert!(view.contains_all(&[q(5, "Lima means blue or red."), q(7, "Use blue.")]));
        assert!(!view.contains_all(&[q(5, "Lima means blue or red."), q(8, "Use blue.")]));
    }

    #[test]
    fn single_case_tracks_overlapping_pages_and_complete_context() {
        let est = TiktokenEstimator::cl100k_base().unwrap();
        let mut study = Study::default();
        stress::scenarios(|s| {
            if study.cases == 0 {
                let (k, target) = stress::history(s, &est);
                study.measure(&k, s.project, "Birch release freeze", &[target], &est);
            }
        });
        assert_eq!(study.reads, 2);
        assert_eq!(study.truncated, 0);
        for row in study.scores {
            let final_view = row.last().unwrap();
            assert_eq!((final_view.literal, final_view.complete), (1, 1));
        }
    }
}
