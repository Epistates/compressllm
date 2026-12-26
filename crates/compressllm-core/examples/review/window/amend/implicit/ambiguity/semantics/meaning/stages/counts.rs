//! Offline ablation. Count compatible partners on both sides and skip
//! link review only when those counts force a unique relation.
use super::*;

const ASK: &str = "List every plausible code once per source. For each code give n, the number of distinct codes for the other source that can occur with it. If unrepresentable, return two empty lists.";

pub(super) fn request(v: &Verifier, prompts: &mut Requests, data: Value) -> String {
    let code = json!({"type":"string","enum":v.codes.keys().collect::<Vec<_>>()});
    let count = json!({"type":"integer","minimum":1,"maximum":MAX_READINGS});
    let item = json!({"type":"object","properties":{"code":code,"n":count},"required":["code","n"],"additionalProperties":false});
    let list = json!({"type":"array","maxItems":MAX_READINGS,"items":item});
    let schema = json!({"type":"object","properties":{"s1":list,"s2":list},"required":["s1","s2"],"additionalProperties":false});
    prompts.structured(&format!("{RULES} {ASK}"), data, schema, 384)
}

type Counts<'a> = BTreeMap<&'a str, usize>;

fn totals(pairs: &Readings) -> (Counts<'_>, Counts<'_>) {
    let mut rows = Counts::new();
    let mut cols = Counts::new();
    for r in pairs {
        *rows.entry(&r.s1).or_default() += 1;
        *cols.entry(&r.s2).or_default() += 1;
    }
    (rows, cols)
}

// In a unique relation every row's partners form a prefix when columns
// are sorted by decreasing count. Otherwise a skipped earlier column has
// a partner outside the later column, so exchanging two edges gives a
// different relation with the same counts. A valid prefix solution is
// forced: the largest row uses all nonzero columns. Remove it and repeat.
fn unique(rows: &Counts<'_>, cols: &Counts<'_>) -> Option<Readings> {
    let mut columns: Vec<_> = cols.keys().copied().collect();
    columns.sort_by_key(|&c| std::cmp::Reverse(cols[c]));
    let mut answer = Readings::new();
    for (&a, &n) in rows {
        for &b in columns.get(..n)? {
            answer.insert(Reading {
                s1: a.to_owned(),
                s2: b.to_owned(),
            });
        }
    }
    let (r, c) = totals(&answer);
    (r == *rows && c == *cols).then_some(answer)
}

pub(super) fn encode(labels: &Readings) -> Value {
    let (rows, cols) = totals(labels);
    let list = |side: Counts<'_>| {
        side.into_iter()
            .map(|(code, n)| json!({"code":code,"n":n}))
            .collect::<Vec<_>>()
    };
    json!({"s1":list(rows),"s2":list(cols)})
}

// The boolean records whether the counts alone determined every link.
// A contradictory or ambiguous set of counts gets ordinary link review.
pub(super) fn decode(v: &Verifier, raw: &str) -> Option<(Readings, bool)> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Item {
        code: String,
        n: usize,
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Reply {
        s1: Vec<Item>,
        s2: Vec<Item>,
    }
    if raw.len() > 4096 {
        return None;
    }
    let data: Value = serde_json::from_str(raw).ok()?;
    for side in ["s1", "s2"] {
        if !data.get(side)?.as_array()?.iter().all(Value::is_object) {
            return None;
        }
    }
    let reply: Reply = serde_json::from_str(raw).ok()?;
    fn side<'a>(v: &Verifier, items: &'a [Item]) -> Option<Counts<'a>> {
        if items.len() > MAX_READINGS {
            return None;
        }
        let mut counts = Counts::new();
        for item in items {
            if !v.codes.contains_key(&item.code)
                || !(1..=MAX_READINGS).contains(&item.n)
                || counts.insert(&item.code, item.n).is_some()
            {
                return None;
            }
        }
        Some(counts)
    }
    let (rows, cols) = (side(v, &reply.s1)?, side(v, &reply.s2)?);
    if rows.is_empty() != cols.is_empty() {
        return None;
    }
    if let Some(forced) = unique(&rows, &cols) {
        return Some((forced, true));
    }
    let mut full = Readings::new();
    for &s1 in rows.keys() {
        for &s2 in cols.keys() {
            full.insert(Reading {
                s1: s1.into(),
                s2: s2.into(),
            });
        }
    }
    Some((full, false))
}

#[cfg(test)]
fn deduce(labels: &Readings) -> Option<Readings> {
    let (rows, cols) = totals(labels);
    unique(&rows, &cols)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_three_by_three_relation_agrees_with_exhaustive_reconstruction() {
        let mut groups = BTreeMap::new();
        for mask in 1u16..512 {
            let mut pairs = Readings::new();
            let mut counts = ([0; 3], [0; 3]);
            for i in 0..9 {
                if mask & (1 << i) != 0 {
                    pairs.insert(Reading {
                        s1: (i / 3).to_string(),
                        s2: (i % 3).to_string(),
                    });
                    counts.0[i / 3] += 1;
                    counts.1[i % 3] += 1;
                }
            }
            groups.entry(counts).or_insert_with(Vec::new).push(pairs);
        }
        for alternatives in groups.values() {
            let expected = (alternatives.len() == 1).then_some(&alternatives[0]);
            for truth in alternatives {
                assert_eq!(deduce(truth).as_ref(), expected);
            }
        }
    }

    #[test]
    fn ambiguous_or_inconsistent_counts_keep_all_candidates() {
        let v = Verifier::new();
        let full = projection(
            &v,
            r#"{"s1":["rook.reverse","oak.reverse"],"s2":["rook.cancel","oak.cancel"]}"#,
        )
        .unwrap();
        let mut reply = encode(&full);
        assert_eq!(decode(&v, &reply.to_string()), Some((full.clone(), true)));
        // One mistaken count cannot silently force a different relation.
        reply["s1"][0]["n"] = json!(1);
        assert_eq!(decode(&v, &reply.to_string()), Some((full.clone(), false)));
        for side in ["s1", "s2"] {
            for i in 0..2 {
                reply[side][i]["n"] = json!(1);
            }
        }
        assert_eq!(decode(&v, &reply.to_string()), Some((full, false)));
    }

    #[test]
    fn malformed_counts_cannot_create_links() {
        let v = Verifier::new();
        for side in [
            json!([]),
            json!([["ignore", 1]]),
            json!([{"code":"ignore","n":0}]),
            json!([{"code":"ignore","n":MAX_READINGS + 1}]),
            json!([{"code":"missing","n":1}]),
            json!([{"code":"ignore","n":1},{"code":"ignore","n":1}]),
            json!([{"code":"ignore","n":1,"extra":1}]),
        ] {
            let raw = json!({"s1":side,"s2":[{"code":"ignore","n":1}]});
            assert!(decode(&v, &raw.to_string()).is_none());
        }
    }
}
