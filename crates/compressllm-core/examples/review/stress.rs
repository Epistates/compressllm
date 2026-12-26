//! Offline counterfactuals. Compare what the reader can see, without consulting
//! the hidden follow-up when selecting quotes or granting it a repair ticket.
use super::timeline::timeline;
use super::{
    fixture::{Quote, notes, quote},
    reader::View,
    support::*,
};
use compressllm_core::*;
use serde_json::Value;

fn compare(est: &dyn TokenEstimator) -> (u64, u64) {
    let (requests, trials) = super::freeze(false);
    let mut totals = (0, 0);
    for t in &trials {
        let id = &t.review[View::Ordered as usize];
        let ordered = requests.0[id]["messages"][1]["content"].as_str().unwrap();
        let c = &t.case;
        let compact = timeline(c.project, &c.retained, &c.candidates, &[]);
        totals.0 += est.estimate(ordered).estimated;
        totals.1 += est.estimate(&compact).estimated;

        // Check equivalence against the frozen reader's actual JSON. Same
        // quotes, same relative times, same positions for every choice.
        let expected: Value = serde_json::from_str(ordered).unwrap();
        let parsed: Value = serde_json::from_str(&compact).unwrap();
        let rows = parsed["history"].as_array().unwrap();
        assert_eq!(expected["project"], parsed["project"]);
        for (i, q) in expected["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let row = &rows[q["time"].as_u64().unwrap() as usize - 1];
            assert_eq!(row[(i + 1).to_string()], q["text"]);
        }
        for q in expected["retained"].as_array().unwrap() {
            let row = &rows[q["time"].as_u64().unwrap() as usize - 1];
            assert!(row["saved"].as_array().unwrap().contains(&q["text"]));
        }
    }
    totals
}

const MODES: [&str; 6] = [
    "query",
    "recent",
    "expanded",
    "following",
    "combined",
    "both_ends",
];
pub(super) const CAPS: [u64; 3] = [80, 112, 160];

#[derive(Default, Clone, Copy)]
struct Stats {
    indirect: usize,
    explicit: usize,
    tokens: u64,
    host_tokens: u64,
}

type Results = [[Stats; MODES.len()]; CAPS.len()];

pub(super) struct Scenario {
    pub project: &'static str,
    gap: usize,
    tail: usize,
    explicit: bool,
    confirm: bool,
}

pub(super) fn history(s: &Scenario, est: &dyn TokenEstimator) -> (SessionKernel, HandleId) {
    let Scenario {
        project,
        gap,
        tail,
        explicit,
        confirm,
    } = *s;
    let mut k = session(512);
    ingest(
        &mut k,
        est,
        TurnRole::User,
        &format!("During a freeze route the {project} release to desk 341."),
    );
    let o = k.note_offer(B).unwrap();
    k.curate_inline(
        B,
        o.source,
        o.revision,
        vec![InlineNote {
            key: format!("{project}/freeze"),
            passages: vec![1],
            cue: String::new(),
            requires: vec![],
        }],
        est,
    )
    .unwrap();
    let decoy = format!("The rejected {project} release freeze proposal named desk 611.");
    if project == "Birch" {
        ingest(&mut k, est, TurnRole::User, &decoy);
    }
    ingest(
        &mut k,
        est,
        TurnRole::User,
        &format!("During a freeze switch the {project} release to desk 782."),
    );
    for i in 0..gap {
        ingest(
            &mut k,
            est,
            TurnRole::User,
            &format!("Track invoice {i} separately."),
        );
    }
    let reference = if explicit {
        "the change to 782"
    } else {
        "that change"
    };
    let verb = if confirm { "Confirm" } else { "Cancel" };
    ingest(&mut k, est, TurnRole::User, &format!("{verb} {reference}."));
    let witness = k.note_offer(B).unwrap().source;
    if project == "Coral" {
        ingest(&mut k, est, TurnRole::User, &decoy);
    }
    for i in 0..tail {
        ingest(
            &mut k,
            est,
            TurnRole::User,
            &format!("Archive receipt {i} separately."),
        );
    }
    pressure(&mut k, est, 0, 12);
    let k = SessionKernel::from_snapshot(k.to_snapshot(true)).unwrap();

    (k, witness)
}

// A secondary hit can supply context but never becomes a selectable repair.
fn extra<'a>(
    page: &RecoveryOffer,
    pages: impl IntoIterator<Item = &'a RecoveryOffer>,
) -> Vec<HandleId> {
    let pages: Vec<_> = pages.into_iter().collect();
    let mut pool = Vec::new();
    for rank in 0..pages.iter().map(|p| p.tickets.len()).max().unwrap_or(0) {
        for p in &pages {
            if let Some(t) = p.tickets.get(rank)
                && !page.tickets.contains(t)
                && !pool.contains(&t.source)
            {
                pool.push(t.source);
            }
        }
    }
    pool
}

pub(super) fn strategies(
    k: &SessionKernel,
    page: &RecoveryOffer,
    choices: &[Quote],
    est: &dyn TokenEstimator,
) -> [(Vec<HandleId>, u64); MODES.len()] {
    let recent = k.recovery_offer(B, "", 128, est).unwrap();
    let expanded: Vec<_> = choices
        .iter()
        .map(|q| k.recovery_offer(B, &q.text, 128, est).unwrap())
        .collect();
    let following: Vec<_> = page
        .tickets
        .iter()
        .map(|t| k.recovery_after(t, 128, est).unwrap())
        .collect();

    let tokens = |pages: &[RecoveryOffer]| pages.iter().map(|p| p.estimated_tokens).sum::<u64>();
    let by_text = extra(page, &expanded);
    let by_time = extra(page, &following);
    let mut combined = by_text.clone();
    combined.extend(by_time.iter().filter(|id| !by_text.contains(id)));
    let mut both_ends = by_text.clone();
    let adjacent = following.iter().chain([&recent]);
    both_ends.extend(
        extra(page, adjacent)
            .into_iter()
            .filter(|id| !by_text.contains(id)),
    );
    [
        (Vec::new(), 0),
        (extra(page, [&recent]), recent.estimated_tokens),
        (by_text, tokens(&expanded)),
        (by_time, tokens(&following)),
        (combined, tokens(&expanded) + tokens(&following)),
        (
            both_ends,
            tokens(&expanded) + tokens(&following) + recent.estimated_tokens,
        ),
    ]
}

fn measure(s: &Scenario, est: &dyn TokenEstimator, totals: &mut Results) {
    let project = s.project;
    let (k, witness) = history(s, est);
    let page = k
        .recovery_offer(B, &format!("{project} release freeze"), 64, est)
        .unwrap();
    let choices: Vec<_> = page.tickets.iter().map(|t| quote(&k, t.source)).collect();
    assert_eq!(choices.len(), 2);
    let saved = notes(&k);
    let modes = strategies(&k, &page, &choices, est);
    for (i, (pool, extra_tokens)) in modes.into_iter().enumerate() {
        let mut context = Vec::new();
        let mut sizes = vec![
            est.estimate(&timeline(project, &saved, &choices, &context))
                .estimated,
        ];
        for &source in &pool {
            context.push(quote(&k, source));
            sizes.push(
                est.estimate(&timeline(project, &saved, &choices, &context))
                    .estimated,
            );
            if *sizes.last().unwrap() > CAPS[CAPS.len() - 1] {
                break;
            }
        }
        for (j, cap) in CAPS.into_iter().enumerate() {
            // Include the entire rendered prefix in the budget, including metadata.
            let n = sizes
                .iter()
                .take_while(|&&size| size <= cap)
                .count()
                .checked_sub(1)
                .expect("initial choices fit");
            let stats = &mut totals[j][i];
            if pool[..n].contains(&witness) {
                if s.explicit {
                    stats.explicit += 1;
                } else {
                    stats.indirect += 1;
                }
            }
            stats.tokens += sizes[n];
            stats.host_tokens += page.estimated_tokens + extra_tokens;
        }
    }
}

pub(super) fn scenarios(mut visit: impl FnMut(&Scenario)) {
    for project in ["Birch", "Coral"] {
        for gap in [0, 3, 9] {
            for tail in [0, 10] {
                for explicit in [false, true] {
                    for confirm in [false, true] {
                        visit(&Scenario {
                            project,
                            gap,
                            tail,
                            explicit,
                            confirm,
                        });
                    }
                }
            }
        }
    }
}

fn study(est: &dyn TokenEstimator) -> Results {
    let mut totals = Results::default();
    scenarios(|s| measure(s, est, &mut totals));
    totals
}

pub fn run() {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let (original, compact) = compare(&est);
    println!("dev ordered_payload={original} timeline_payload={compact}");
    for (cap, row) in CAPS.into_iter().zip(study(&est)) {
        for (name, stats) in MODES.into_iter().zip(row) {
            println!(
                "cap={cap} {name} explicit={}/24 indirect={}/24 payload_tokens={} host_quote_tokens={}",
                stats.explicit, stats.indirect, stats.tokens, stats.host_tokens
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_fits_a_smaller_payload_and_keyword_search_misses_indirect_changes() {
        let est = TiktokenEstimator::cl100k_base().unwrap();
        let (numbered, timeline) = compare(&est);
        assert!(timeline < numbered);
        let results = study(&est);
        for row in &results {
            let [query, _, expanded, _, _, both] = row;
            assert_eq!((query.explicit, query.indirect), (0, 0));
            assert_eq!((expanded.explicit, expanded.indirect), (24, 0));
            assert_eq!(both.explicit, 24);
            assert!(both.indirect > 0 && both.indirect < 24);
        }
    }
}
