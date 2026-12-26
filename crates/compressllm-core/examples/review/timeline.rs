//! Chronological review data. Only context rows can share repeated fields.
use super::fixture::Quote;
use serde_json::{Value, json};
use std::collections::BTreeMap;

// One row per visible turn. Numeric labels preserve ticket identity even when
// chronological order differs from rank. A partial quote shares its source row.
pub(super) fn timeline(
    project: &str,
    saved: &[Quote],
    choices: &[Quote],
    context: &[Quote],
) -> String {
    #[derive(Default, serde::Serialize)]
    struct Row<'a> {
        #[serde(skip_serializing_if = "Vec::is_empty")]
        saved: Vec<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        context: Option<&'a str>,
        #[serde(flatten)]
        choices: BTreeMap<usize, &'a str>,
    }
    let mut rows: BTreeMap<u64, Row> = BTreeMap::new();
    for q in saved {
        rows.entry(q.order).or_default().saved.push(&q.text);
    }
    for (i, q) in choices.iter().enumerate() {
        rows.entry(q.order)
            .or_default()
            .choices
            .insert(i + 1, &q.text);
    }
    for q in context {
        rows.entry(q.order).or_default().context = Some(&q.text);
    }
    json!({"project":project,"history":rows.into_values().collect::<Vec<_>>()} ).to_string()
}

// Only factor adjacent context rows. The varying string is one whole field,
// so a changed value never gets absorbed into a prefix or suffix.
fn pattern<'a>(a: &'a str, b: &str) -> Option<(&'a str, &'a str)> {
    let same = a
        .chars()
        .zip(b.chars())
        .take_while(|(x, y)| x == y)
        .map(|(c, _)| c.len_utf8())
        .sum::<usize>();
    let start = a[..same]
        .rfind(char::is_whitespace)
        .map_or(0, |i| i + a[i..].chars().next().unwrap().len_utf8());
    let end = a[start..]
        .find(char::is_whitespace)
        .map_or(a.len(), |i| i + start);
    (start > 0 || end < a.len()).then_some((&a[..start], &a[end..]))
}

pub(super) fn factor(payload: &str) -> String {
    let mut data: Value = serde_json::from_str(payload).unwrap();
    let rows = data["history"].as_array().unwrap();
    let mut packed = Vec::new();
    let mut i = 0;
    while i < rows.len() {
        if let Some(a) = rows[i]["context"].as_str()
            && let Some(b) = rows.get(i + 1).and_then(|r| r["context"].as_str())
            && let Some((prefix, suffix)) = pattern(a, b)
        {
            let values: Vec<_> = rows[i..]
                .iter()
                .map_while(|r| {
                    if r.as_object()?.len() != 1 {
                        return None;
                    }
                    let value = r["context"]
                        .as_str()?
                        .strip_prefix(prefix)?
                        .strip_suffix(suffix)?;
                    (!value.is_empty() && !value.contains(char::is_whitespace)).then_some(value)
                })
                .collect();
            if values.len() >= 3 {
                packed.push(json!({"prefix":prefix,"values":values,"suffix":suffix}));
                i += values.len();
                continue;
            }
        }
        packed.push(rows[i].clone());
        i += 1;
    }
    // Decode the actual wire representation, including JSON escaping, before
    // counting any factored evidence as covered.
    let encoded = serde_json::to_string(&packed).unwrap();
    let decoded: Vec<Value> = serde_json::from_str(&encoded).unwrap();
    assert_eq!(&expand(&decoded), rows);
    data["history"] = Value::Array(packed);
    data.to_string()
}

// In the compact variant, a bare JSON string is one exact context turn.
// Keep rows with candidate or saved metadata intact, even on a shared turn.
pub(super) fn literals(payload: &str) -> String {
    let mut data: Value = serde_json::from_str(payload).unwrap();
    let rows = data["history"].as_array_mut().unwrap();
    for row in rows {
        if row.as_object().is_some_and(|r| r.len() == 1) && row["context"].is_string() {
            *row = row["context"].take();
        }
    }
    let encoded = data.to_string();
    let decoded: Value = serde_json::from_str(&encoded).unwrap();
    let original: Value = serde_json::from_str(payload).unwrap();
    assert_eq!(
        expand(decoded["history"].as_array().unwrap()),
        expand(original["history"].as_array().unwrap())
    );
    encoded
}

// Only group consecutive text rows. Saved and selectable rows always
// break a run. Limit the period search to eight turns per starting point.
pub(super) fn repeated(payload: &str) -> Option<String> {
    let mut data: Value = serde_json::from_str(payload).unwrap();
    let rows = data["history"].as_array().unwrap();
    let mut packed = Vec::new();
    let mut rest = rows.as_slice();
    while !rest.is_empty() {
        let run = (1..=8.min(rest.len() / 2))
            .take_while(|&width| rest[width - 1].is_string())
            .filter_map(|width| {
                let block = &rest[..width];
                let count = rest.chunks_exact(width).take_while(|r| *r == block).count();
                (count >= 2).then_some((width, count))
            })
            .max_by_key(|&(width, count)| width * (count - 1));
        if let Some((width, count)) = run {
            packed.push(json!({"repeat":count,"block":&rest[..width]}));
            rest = &rest[width * count..];
        } else {
            packed.push(rest[0].clone());
            rest = &rest[1..];
        }
    }
    if packed.len() == rows.len() {
        return None;
    }
    let expected = expand(rows);
    data["history"] = Value::Array(packed);
    let encoded = data.to_string();
    let wire: Value = serde_json::from_str(&encoded).unwrap();
    assert_eq!(expand(wire["history"].as_array().unwrap()), expected);
    Some(encoded)
}

pub(super) fn expand(decoded: &[Value]) -> Vec<Value> {
    let mut expanded = Vec::new();
    for row in decoded {
        if row.is_string() {
            expanded.push(json!({"context":row}));
        } else if let Some(block) = row["block"].as_array() {
            for _ in 0..row["repeat"].as_u64().unwrap() {
                expanded.extend(block.iter().map(|s| json!({"context":s.as_str().unwrap()})));
            }
        } else if let Some(values) = row["values"].as_array() {
            for v in values {
                let text = format!(
                    "{}{}{}",
                    row["prefix"].as_str().unwrap(),
                    v.as_str().unwrap(),
                    row["suffix"].as_str().unwrap()
                );
                expanded.push(json!({"context":text}));
            }
        } else {
            expanded.push(row.clone());
        }
    }
    expanded
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_blocks_keep_anchors_and_partial_runs() {
        let data = json!({"history":["✅","Cancel that.","✅","Cancel that.",
            {"1":"✅"},"Cancel that.","✅","Cancel that.","✅","Cancel that."],"omitted":2});
        let encoded: Value = serde_json::from_str(&repeated(&data.to_string()).unwrap()).unwrap();
        assert_eq!(encoded["history"][0]["repeat"], 2);
        assert_eq!(encoded["history"][1], data["history"][4]);
        assert_eq!(encoded["history"][3], "Cancel that.");
        assert_eq!(encoded["omitted"], 2);
    }

    #[test]
    fn only_plain_consecutive_context_is_factored_and_every_value_round_trips() {
        let raw = json!({"history":[
            {"context":"A 確認 ✔"}, {"context":"A 拒否 ✔"}, {"context":"A 確認 ✔"},
            {"saved":["A"],"context":"A 9 ✔"},
            {"1":"A 7 ✔"},
            {"context":"A \"x\" ✔"}, {"context":"A \\ ✔"}, {"context":"A 🟠 ✔"},
            {"context":"A two words ✔"}
        ]});
        let literal: Value = serde_json::from_str(&literals(&raw.to_string())).unwrap();
        assert_eq!(literal["history"][0], "A 確認 ✔");
        assert_eq!(literal["history"][3], raw["history"][3]);
        assert_eq!(literal["history"][4], raw["history"][4]);
        let packed: Value = serde_json::from_str(&factor(&raw.to_string())).unwrap();
        let rows = packed["history"].as_array().unwrap();
        assert_eq!(rows.len(), 5);
        assert_eq!(rows[0]["values"], json!(["確認", "拒否", "確認"]));
        assert_eq!(rows[1], raw["history"][3]);
        assert_eq!(rows[2], raw["history"][4]);
        assert_eq!(rows[3]["values"], json!(["\"x\"", "\\", "🟠"]));
        assert_eq!(rows[4], raw["history"][8]);
    }
}
