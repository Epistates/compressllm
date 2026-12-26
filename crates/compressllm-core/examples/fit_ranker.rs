//! Fit on LongMemEval oracle positives vs negatives. Evaluate on disjoint
//! questions with the full short-history distractors. Only weights go to stdout.
use compressllm_core::ranking::{EvidenceQuery, EvidenceRanker};
use serde::Deserialize;
use std::collections::HashSet;

#[derive(Deserialize)]
struct Case {
    question_id: String,
    question: String,
    haystack_session_ids: Vec<String>,
    haystack_sessions: Vec<Vec<Turn>>,
}
#[derive(Deserialize)]
struct Turn {
    role: String,
    content: String,
    #[serde(default)]
    has_answer: bool,
}
fn held_out(id: &str) -> bool {
    blake3::hash(id.trim_end_matches("_abs").as_bytes()).as_bytes()[0] < 51
}

fn features(case: &Case) -> Vec<([u8; 6], bool)> {
    let q = EvidenceQuery::new(&case.question);
    case.haystack_sessions
        .iter()
        .flatten()
        .map(|t| (q.features(&t.content, t.role == "user"), t.has_answer))
        .collect()
}

fn fit(cases: &[Case]) -> EvidenceRanker {
    // Pairwise logistic loss. Normalize per question so chatty conversations
    // and questions with several relevant spans do not dominate the gradient.
    let mut pairs = Vec::new();
    for c in cases {
        let rows = features(c);
        let mut comparisons = Vec::new();
        for (positive, _) in rows.iter().filter(|r| r.1) {
            for (negative, _) in rows.iter().filter(|r| !r.1) {
                comparisons.push(std::array::from_fn::<_, 6, _>(|i| {
                    (positive[i] as f64 - negative[i] as f64) / 100.0
                }));
            }
        }
        if !comparisons.is_empty() {
            pairs.push(comparisons);
        }
    }
    assert!(!pairs.is_empty(), "no labelled training pairs");
    let mut weights = [0.0; 6];
    for _ in 0..80 {
        let mut gradient = [0.0; 6];
        for comparisons in &pairs {
            for d in comparisons {
                let margin = d.iter().zip(weights).map(|(x, w)| x * w).sum::<f64>();
                let scale = 1.0 / ((1.0 + margin.exp()) * comparisons.len() as f64);
                for i in 0..6 {
                    gradient[i] += d[i] * scale;
                }
            }
        }
        for i in 0..6 {
            weights[i] += 4.0 * (gradient[i] / pairs.len() as f64 - 0.002 * weights[i]);
        }
    }
    EvidenceRanker {
        weights_v1: weights.map(|w| (w * 1000.0).round() as i16),
    }
}

fn load(path: &str) -> Result<Vec<Case>, Box<dyn std::error::Error>> {
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let oracle = load(&args.next().ok_or("expected oracle dataset")?)?;
    let mut test = load(&args.next().ok_or("expected short dataset")?)?;
    test.retain(|c| {
        held_out(&c.question_id)
            && !c.question_id.ends_with("_abs")
            && c.haystack_sessions.iter().flatten().any(|t| t.has_answer)
    });
    if test.is_empty() {
        return Err("no held-out questions".into());
    }
    let excluded: HashSet<_> = test.iter().flat_map(|c| &c.haystack_session_ids).collect();
    let train: Vec<_> = oracle
        .into_iter()
        .filter(|c| {
            !held_out(&c.question_id)
                && !c.question_id.ends_with("_abs")
                && c.haystack_session_ids
                    .iter()
                    .all(|id| !excluded.contains(id))
                && c.haystack_sessions.iter().flatten().any(|t| t.has_answer)
        })
        .collect();
    let ranker = fit(&train);
    let mut hits = [0usize; 3];
    let mut all = [0usize; 3];
    let mut total = 0;
    for case in &test {
        let rows = features(case);
        total += rows.len();
        let relevant = rows.iter().filter(|r| r.1).count();
        for mode in 0..3 {
            let mut order: Vec<_> = (0..rows.len())
                .filter(|&i| mode == 0 || rows[i].0[3] > 0)
                .collect();
            order.sort_unstable_by_key(|&i| {
                let f = rows[i].0;
                let score = match mode {
                    0 => 0,
                    1 => f[0] as i32,
                    _ => ranker.score(f),
                };
                std::cmp::Reverse((score, i))
            });
            let n = order.iter().take(5).filter(|&&i| rows[i].1).count();
            hits[mode] += usize::from(n > 0);
            all[mode] += usize::from(n == relevant);
        }
    }
    eprintln!(
        "train={} held_out={} candidates={total} [tail, overlap, learned] hit@5={hits:?} complete@5={all:?}",
        train.len(),
        test.len()
    );
    println!("{}", serde_json::to_string(&ranker)?);
    Ok(())
}
