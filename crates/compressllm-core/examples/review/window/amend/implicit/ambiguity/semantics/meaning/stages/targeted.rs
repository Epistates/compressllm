//! A second reader checks only missing pairings with a decision consequence.
//! Every original reading survives, including any mistaken additions.
use super::*;

const CHECK: &str = "Which candidate pairs of codes for s1 and s2 are impossible together? The list is incomplete. Return only their one-based positions in exclude. Do not exclude a pair if uncertain.";

pub(super) fn request(prompts: &mut Requests, quotes: Value, options: &Readings) -> String {
    pair_request(prompts, quotes, options, CHECK, "exclude")
}

pub(super) fn exclusions(options: &Readings, raw: &str) -> Option<Readings> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Response {
        exclude: Vec<usize>,
    }
    if raw.len() > 4096 || !raw.trim_start().starts_with('{') {
        return None;
    }
    let reply: Response = serde_json::from_str(raw).ok()?;
    positions(options, reply.exclude)
}

// Malformed replies cannot remove a disputed possibility. The return
// value records whether the reply passed validation.
pub(super) fn merge(joint: &mut Readings, options: &Readings, rejected: Option<Readings>) -> bool {
    let valid = rejected.is_some();
    joint.extend(options.difference(&rejected.unwrap_or_default()).cloned());
    valid
}

struct Review {
    joint: Option<Readings>,
    options: Readings,
    id: Option<String>,
}

fn prepare(
    v: &Verifier,
    original: &Requests,
    ids: &[String],
    first: &Replies,
    conditional: bool,
) -> (Requests, Vec<Review>) {
    let mut prompts = Requests::default();
    let mut reviews = Vec::new();
    for key in ids {
        let joint = v.parse(first.content(key));
        let options = joint
            .as_ref()
            .map(|j| {
                if conditional {
                    clarify::conditional(v, j)
                } else {
                    clarify::candidates(v, j, false)
                }
            })
            .unwrap_or_default();
        let id = (!options.is_empty()).then(|| {
            let quotes = data(original, key);
            if conditional {
                conditional::request(&mut prompts, quotes)
            } else {
                request(&mut prompts, quotes, &options)
            }
        });
        reviews.push(Review { joint, options, id });
    }
    (prompts, reviews)
}

pub(in super::super) fn run(
    v: &Verifier,
    pilot: &Pilot,
    path: &str,
    saved: Option<&str>,
    conditional: bool,
) -> Result<(), String> {
    let original = &pilot.requests;
    let (requests, reviews) = prepare(v, original, &pilot.ids, &load(original, path)?, conditional);
    let Some(saved) = saved else {
        export(&requests);
        return Ok(());
    };
    let replies = load(&requests, saved)?;
    let est = TiktokenEstimator::cl100k_base().unwrap();
    let mut before = score::Stats::default();
    let mut after = conditional::ARMS.map(|_| score::Stats::default());
    let arms: &[&str] = if conditional {
        &conditional::ARMS
    } else {
        &["targeted"]
    };
    let mut invalid = 0;
    for (t, review) in pilot.annotate(v).iter().zip(reviews) {
        before.completion(v, t, review.joint.as_ref());
        let mut result = review.joint;
        if let (Some(id), Some(readings)) = (review.id, result.as_mut()) {
            let raw = replies.content(&id);
            if conditional {
                if let Some(variants) = conditional::compare(readings, &review.options, raw) {
                    for (stats, variant) in after.iter_mut().zip(variants) {
                        stats.completion(v, t, Some(&variant));
                    }
                    continue;
                }
                // Invalid project answers cannot rule out any variant.
                invalid += 1;
                readings.extend(review.options);
            } else {
                let rejected = exclusions(&review.options, raw);
                invalid += usize::from(!merge(readings, &review.options, rejected));
            }
        }
        for stats in after.iter_mut().take(arms.len()) {
            stats.completion(v, t, result.as_ref());
        }
    }
    println!(
        "joint_requests={} checks={} joint_tokens={} check_tokens={} invalid_checks={invalid}",
        original.0.len(),
        requests.0.len(),
        content(&est, original),
        content(&est, &requests)
    );
    before.report("joint");
    for (stats, arm) in after.iter().zip(arms) {
        stats.report(arm);
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn only_explicit_valid_exclusions_can_narrow_the_review() {
    let options = projection(
        &Verifier::new(),
        r#"{"s1":["oak.reverse","rook.reverse"],"s2":["ignore"]}"#,
    )
    .unwrap();
    assert_eq!(
        exclusions(&options, r#"{"exclude":[]}"#),
        Some(Readings::new())
    );
    assert_eq!(
        exclusions(&options, r#"{"exclude":[2,1]}"#),
        Some(options.clone())
    );
    for raw in [
        r#"{"exclude":[1,1]}"#,
        r#"{"exclude":[1,0]}"#,
        r#"{"exclude":[1,3]}"#,
        r#"{"exclude":[1],"exclude":[]}"#,
        r#"{"exclude":[1],"extra":true}"#,
        r#"[[1]]"#,
    ] {
        let mut readings = Readings::new();
        assert!(!merge(&mut readings, &options, exclusions(&options, raw)));
        assert_eq!(readings, options);
    }
}

#[cfg(test)]
#[test]
fn conditional_prompt_is_independent_of_the_proposal() {
    let v = Verifier::new();
    let mut requests = Requests::default();
    let id = v.request(
        &mut requests,
        ["Pick either project.".into(), "Use the other.".into()],
    );
    let ids = [id.clone()];
    let plan = |a, b| {
        let reply = json!({"readings":[{"s1":a,"s2":b}]});
        let replies = simulate(&requests, std::iter::once((id.clone(), reply)));
        prepare(&v, &requests, &ids, &replies, true).0
    };
    let a = plan("rook.reverse", "rook.reverse");
    let b = plan("oak.allow_normal", "rook.keep");
    assert_eq!(a.0.len(), 1);
    assert_eq!(a.0, b.0);
    assert_eq!(data(&a, a.0.keys().next().unwrap()), data(&requests, &id));
    assert!(plan("ignore", "oak.reverse").0.is_empty());
    assert!(plan("invalid", "ignore").0.is_empty());
}
