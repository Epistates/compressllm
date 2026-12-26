//! Round-trip through a reader that only sees the JSON packet. This is
//! an in-memory development protocol, scoped to the two recovered turns.
use super::*;

#[derive(serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Packet {
    first: String,
    alternatives: [String; 2],
    evidence: Body,
}

#[derive(serde::Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Body {
    Full([Option<String>; 2]),
    Selected {
        revised: usize,
        spans: Vec<(usize, String)>,
    },
}

fn encode(case: &Case, first: &str, lang: Language, selection: Option<u8>) -> String {
    let evidence = match selection {
        None => Body::Full(case.quotes.clone()),
        Some(mask) => {
            let revised = case.evidence.slot;
            let spans = (0..4)
                .filter(|i| mask & (1 << i) != 0)
                .map(|i| {
                    let source = usize::from(i == revised);
                    let quote = case.quotes[source].as_ref().unwrap();
                    let sentence = lang.clause(i, case.evidence.values[i].unwrap());
                    let start = quote
                        .find(&sentence)
                        .expect("selected text must be literal");
                    (source, quote[start..start + sentence.len()].to_owned())
                })
                .collect();
            Body::Selected { revised, spans }
        }
    };
    serde_json::to_string(&Packet {
        first: first.to_owned(),
        alternatives: lang.actions.map(String::from),
        evidence,
    })
    .unwrap()
}

fn decode(v: &Verifier, text: &str) -> Option<States> {
    let packet: Packet = serde_json::from_str(text).ok()?;
    if !v.codes.contains_key(&format!("rook.{}", packet.first)) {
        return None;
    }
    let lang = LANGUAGES
        .into_iter()
        .find(|l| l.actions == packet.alternatives)?;
    let values = match packet.evidence {
        Body::Full(rows) => lang.parse(&rows)?.values,
        Body::Selected { revised, spans } => {
            if revised >= 4 || spans.len() > 4 {
                return None;
            }
            let mut values = [None; 4];
            for (source, sentence) in spans {
                let (i, value) = (0..4).find_map(|i| lang.decode(i, &sentence).map(|b| (i, b)))?;
                if source != usize::from(i == revised) || values[i].replace(value).is_some() {
                    return None;
                }
            }
            values
        }
    };
    // Unshown actions remain possible even if we could guess why the
    // host omitted a clause. No counts or planner state cross this boundary.
    let possible = (0..16)
        .filter(|&t| {
            values
                .iter()
                .enumerate()
                .all(|(i, b)| b.is_none_or(|x| bit(t, i) == x))
        })
        .flat_map(|t| readings(&packet.first, lang.actions, t))
        .collect();
    Some(v.evaluate(&possible))
}

pub(super) struct Audit<'a> {
    pub estimator: &'a dyn TokenEstimator,
    pub totals: [u64; 2],
}

impl Audit<'_> {
    pub fn check(
        &mut self,
        v: &Verifier,
        c: &Case,
        first: &str,
        lang: Language,
        expected: [(Option<u8>, States); 2],
    ) {
        for (total, (selection, states)) in self.totals.iter_mut().zip(expected) {
            let text = encode(c, first, lang, selection);
            *total += self.estimator.estimate(&text).estimated;
            assert_eq!(decode(v, &text), Some(states));
        }
    }
}

#[cfg(test)]
#[test]
fn selected_spans_must_be_unique_exact_and_current() {
    let v = Verifier::new();
    let lang = LANGUAGES[0];
    let packet = |spans| {
        serde_json::to_string(&Packet {
            first: "reverse".into(),
            alternatives: lang.actions.map(String::from),
            evidence: Body::Selected { revised: 0, spans },
        })
        .unwrap()
    };
    let current = (1, lang.clause(0, 1));
    assert!(decode(&v, &packet(vec![current.clone()])).is_some());
    for invalid in [
        vec![(0, lang.clause(0, 0))],
        vec![(1, lang.clause(2, 1))],
        vec![current.clone(), current.clone()],
        vec![current, (1, lang.clause(0, 0))],
        vec![(1, "Leave the schedule as written.".into())],
    ] {
        assert!(decode(&v, &packet(invalid)).is_none());
    }
}
