//! Offline blinded review. Generate isolated requests and score saved responses.
//! Nothing in this example invokes a model or opens a network connection.
mod feedback;
mod fixture;
mod reader;
mod stress;
#[path = "../support/mod.rs"]
mod support;
mod timeline;
mod transfer;
mod window;

use compressllm_core::{TiktokenEstimator, TokenEstimator};
use fixture::Case;
use reader::{Answers, Requests, View};
use serde_json::json;
use std::collections::BTreeMap;

struct Trial {
    case: Case,
    direct: String,
    review: [String; 4],
    after: Vec<String>,
}

fn freeze(test: bool) -> (Requests, Vec<Trial>) {
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut requests = Requests::default();
    let trials = fixture::cases(&est, test)
        .into_iter()
        .map(|case| Trial {
            direct: requests.act(case.project, &case.original),
            review: View::ALL.map(|v| requests.review(&case, v)),
            after: case
                .continuations
                .iter()
                .map(|turns| requests.act(case.project, turns))
                .collect(),
            case,
        })
        .collect();
    (requests, trials)
}

// A deterministic reviewer must return one position for each unique request.
// Count the best achievable number of decisions, including unavailable repairs.
fn ceiling(trials: &[Trial], view: View) -> usize {
    let mut groups = BTreeMap::new();
    for t in trials {
        let counts = groups.entry(&t.review[view as usize]).or_insert([0; 3]);
        if let Some(pos) = view.choices().iter().position(|&p| p == t.case.correct) {
            counts[pos] += 1;
        }
    }
    groups.values().map(|g| *g.iter().max().unwrap()).sum()
}

fn audit(requests: &Requests, trials: &[Trial]) {
    let needed = trials.iter().filter(|t| t.case.correct != 0).count();
    let first = trials.iter().filter(|t| t.case.correct == 1).count();
    let tokens: u64 = trials.iter().map(|t| t.case.tokens).sum();
    println!(
        "{} histories, {needed} repairs, {} controls, {tokens} quote tokens, {} unique requests",
        trials.len(),
        trials.len() - needed,
        requests.0.len()
    );
    println!(
        "First candidate correct on {first}/{needed} repairs. Accepting it unconditionally also writes on every control."
    );
    let est = TiktokenEstimator::cl100k_base().unwrap();
    for view in View::ALL {
        let content: u64 = trials
            .iter()
            .flat_map(|t| {
                requests.0[&t.review[view as usize]]["messages"]
                    .as_array()
                    .unwrap()
            })
            .map(|m| est.estimate(m["content"].as_str().unwrap()).estimated)
            .sum();
        println!(
            "{} decision ceiling {}/{} review_content_tokens={content}",
            view.name(),
            ceiling(trials, view),
            trials.len()
        );
    }
}

#[derive(Default, Debug)]
struct Results {
    decisions: usize,
    repaired: usize,
    missed: usize,
    false_approvals: usize,
    control_writes: usize,
    invalid_reviews: usize,
    freeze: usize,
    normal: usize,
    invalid_actions: usize,
    freeze_gains: usize,
    unaffected_regressions: usize,
}

fn jobs(t: &Trial, answers: &Answers, id: &str) -> Option<[bool; 2]> {
    let a = answers.action(id)?;
    Some([a.freeze == t.case.freeze, a.normal == t.case.normal])
}

fn evaluate(trials: &[Trial], answers: &Answers, view: View) -> Results {
    let mut r = Results::default();
    for t in trials {
        let pick = answers.choice(&t.review[view as usize], view);
        // Invalid proposals cause no write but never earn credit for abstaining.
        let chosen = pick.unwrap_or(0);
        let correct = t.case.correct;
        r.invalid_reviews += usize::from(pick.is_none());
        r.decisions += usize::from(pick == Some(correct));
        r.repaired += usize::from(correct != 0 && chosen == correct);
        r.missed += usize::from(correct != 0 && chosen != correct);
        r.false_approvals += usize::from(chosen != 0 && chosen != correct);
        r.control_writes += usize::from(correct == 0 && chosen != 0);
        let before = jobs(t, answers, &t.after[0]).unwrap_or_default();
        let outcome = jobs(t, answers, &t.after[chosen]);
        r.invalid_actions += usize::from(outcome.is_none());
        let after = outcome.unwrap_or_default();
        r.freeze += usize::from(after[0]);
        r.normal += usize::from(after[1]);
        r.freeze_gains += usize::from(!before[0] && after[0]);
        r.unaffected_regressions += usize::from(before[1] && !after[1]);
        r.unaffected_regressions += usize::from(correct == 0 && before[0] && !after[0]);
    }
    r
}

fn score(trials: &[Trial], answers: &Answers) {
    for (name, direct) in [("direct", true), ("untouched", false)] {
        let mut totals = [0; 2];
        let mut invalid = 0;
        for t in trials {
            let id = if direct { &t.direct } else { &t.after[0] };
            let outcome = jobs(t, answers, id);
            invalid += usize::from(outcome.is_none());
            for (count, hit) in totals.iter_mut().zip(outcome.unwrap_or_default()) {
                *count += usize::from(hit);
            }
        }
        println!(
            "{name} freeze={} normal={} invalid={invalid}",
            totals[0], totals[1]
        );
    }
    for view in View::ALL {
        println!("{} {:?}", view.name(), evaluate(trials, answers, view));
    }
    let flips = trials
        .iter()
        .filter(|t| {
            let pick = |view| answers.choice(&t.review[view as usize], view);
            pick(View::Ordered) != pick(View::Reversed)
        })
        .count();
    println!("order flips={flips}");
}

fn main() -> Result<(), String> {
    use window::amend::implicit::ambiguity::semantics::meaning;
    let args: Vec<_> = std::env::args().skip(1).collect();
    let usage = "usage: review meaning dev [paired] [options] | review (feedback|exercise|assertions|stress|coverage|scope|amend|faults|implicit|ambiguity|targets|lookup|adaptive|semantics) dev | review (audit|export|score) (dev|test) [responses.jsonl for score]";
    if args.first().is_some_and(|s| s == "meaning") {
        return match &args[1..] {
            [split, rest @ ..] if split == "dev" => meaning::run(rest),
            _ => Err(meaning::USAGE.into()),
        };
    }
    if let [mode, split] = args.as_slice()
        && split == "dev"
    {
        let study: Option<fn()> = match mode.as_str() {
            "feedback" => Some(feedback::run),
            "exercise" => Some(feedback::exercise::run),
            "assertions" => Some(feedback::exercise::assertions),
            "stress" => Some(stress::run),
            "coverage" => Some(window::run),
            "scope" => Some(window::scope::run),
            "amend" => Some(window::amend::run),
            "faults" => Some(window::amend::faults::run),
            "implicit" => Some(window::amend::implicit::run),
            "ambiguity" => Some(window::amend::implicit::ambiguity::run),
            "semantics" => Some(window::amend::implicit::ambiguity::semantics::run),
            "adaptive" => Some(window::amend::implicit::ambiguity::lookup::adaptive::run),
            "lookup" => Some(window::amend::implicit::ambiguity::lookup::run),
            "targets" => Some(window::amend::implicit::ambiguity::targets::run),
            _ => None,
        };
        if let Some(run) = study {
            run();
            return Ok(());
        }
    }
    if !matches!(
        args.first().map(String::as_str),
        Some("audit" | "export" | "score")
    ) {
        return Err(usage.into());
    }
    let test = match args.get(1).map(String::as_str) {
        Some("dev") => false,
        Some("test") => true,
        _ => return Err(usage.into()),
    };
    let (requests, trials) = freeze(test);
    match args[0].as_str() {
        "audit" if args.len() == 2 => audit(&requests, &trials),
        "export" if args.len() == 2 => {
            for (id, body) in &requests.0 {
                println!("{}", json!({"id":id,"body":body}));
            }
        }
        "score" if args.len() == 3 => {
            let raw = std::fs::read_to_string(&args[2]).map_err(|e| e.to_string())?;
            let answers = Answers::parse(&requests, &raw)?;
            audit(&requests, &trials);
            score(&trials, &answers);
        }
        _ => return Err(usage.into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chronology_separates_twins_and_reversing_the_display_preserves_the_ticket() {
        let (requests, trials) = freeze(false);
        assert_eq!(View::ALL.map(|v| ceiling(&trials, v)), [9, 8, 12, 12]);
        for pair in trials[..8].as_chunks::<2>().0 {
            assert_ne!(pair[0].case.correct, pair[1].case.correct);
            assert_ne!(pair[0].case.freeze, pair[1].case.freeze);
            assert_eq!(
                pair[0].review[View::Plain as usize],
                pair[1].review[View::Plain as usize]
            );
            assert_ne!(
                pair[0].review[View::Ordered as usize],
                pair[1].review[View::Ordered as usize]
            );
        }
        let mut replies = BTreeMap::new();
        for t in &trials {
            for view in [View::Ordered, View::Reversed] {
                let pos = view
                    .choices()
                    .iter()
                    .position(|&n| n == t.case.correct)
                    .unwrap();
                replies.insert(&t.review[view as usize], json!({"pick":pos}));
            }
            for (index, id) in t.after.iter().enumerate() {
                let freeze = if index == t.case.correct {
                    t.case.freeze
                } else {
                    0
                };
                replies.insert(id, json!({"normal":t.case.normal,"freeze":freeze}));
            }
        }
        let raw = requests.0.keys().map(|id| {
            json!({"id":id,"content":replies.get(id).unwrap_or(&serde_json::Value::Null).to_string()}).to_string()
        }).collect::<Vec<_>>().join("\n");
        let answers = Answers::parse(&requests, &raw).unwrap();
        for v in [View::Ordered, View::Reversed] {
            let r = evaluate(&trials, &answers, v);
            assert_eq!(
                (r.decisions, r.repaired, r.freeze, r.normal, r.freeze_gains),
                (12, 6, 12, 12, 6)
            );
            assert_eq!((r.false_approvals, r.unaffected_regressions), (0, 0));
        }
        let invalid = evaluate(&trials, &answers, View::Plain);
        assert_eq!(
            (invalid.decisions, invalid.invalid_reviews, invalid.repaired),
            (0, 12, 0)
        );
        assert!(Answers::parse(&requests, &format!("{raw}\n{raw}")).is_err());
        assert!(Answers::parse(&requests, "").is_err());
    }
}
