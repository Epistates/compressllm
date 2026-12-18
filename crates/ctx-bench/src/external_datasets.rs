use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalTurn {
    pub session_idx: u32,
    pub timestamp: Option<String>,
    pub speaker: String,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalQaItem {
    pub question: String,
    pub answer: String,
    pub category: String,
    pub evidence: Vec<String>,
    #[serde(default)]
    pub question_date: Option<String>,
    #[serde(default)]
    pub is_abstention: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalConversation {
    pub id: String,
    pub turns: Vec<ExternalTurn>,
    pub qa: Vec<ExternalQaItem>,
}

fn value_to_clean_string(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Array(arr) => arr
            .iter()
            .map(value_to_clean_string)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(", "),
        other => other.to_string(),
    }
}

/// Loads official LoCoMo JSON (`locomo10.json` format) from disk.
pub fn load_locomo_file(path: &Path) -> Result<Vec<ExternalConversation>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed reading LoCoMo file {}: {e}", path.display()))?;
    load_locomo_json(&raw)
}

/// Parses official LoCoMo JSON (`[{ sample_id, conversation: { session_1..session_N, session_K_date_time }, qa: [...] }]`).
pub fn load_locomo_json(raw: &str) -> Result<Vec<ExternalConversation>, String> {
    let root: Value = serde_json::from_str(raw).map_err(|e| format!("invalid LoCoMo JSON: {e}"))?;
    let items = root
        .as_array()
        .ok_or_else(|| "LoCoMo JSON root must be an array".to_owned())?;

    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let id = item
            .get("sample_id")
            .map(value_to_clean_string)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("locomo-{idx}"));

        let conv = item
            .get("conversation")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("LoCoMo item `{id}` missing `conversation` object"))?;

        let mut sessions: BTreeMap<u32, (&Vec<Value>, Option<String>)> = BTreeMap::new();
        for (k, v) in conv {
            if let Some(rest) = k.strip_prefix("session_") {
                if let Ok(num) = rest.parse::<u32>() {
                    if let Some(arr) = v.as_array() {
                        let ts_key = format!("session_{num}_date_time");
                        let ts = conv
                            .get(&ts_key)
                            .map(value_to_clean_string)
                            .filter(|s| !s.is_empty());
                        sessions.insert(num, (arr, ts));
                    }
                }
            }
        }

        let mut turns = Vec::new();
        for (session_idx, (arr, ts)) in sessions {
            for msg in arr {
                let speaker = msg
                    .get("speaker")
                    .or_else(|| msg.get("role"))
                    .map(value_to_clean_string)
                    .unwrap_or_else(|| "Speaker".to_owned());
                let text = msg
                    .get("text")
                    .or_else(|| msg.get("content"))
                    .map(value_to_clean_string)
                    .unwrap_or_default();
                let dia_id = msg
                    .get("dia_id")
                    .map(value_to_clean_string)
                    .filter(|s| !s.is_empty());
                if text.trim().is_empty() {
                    continue;
                }
                let formatted = match (&ts, &dia_id) {
                    (Some(t), Some(d)) => format!("[{d} | {t}] {speaker}: {text}"),
                    (Some(t), None) => format!("[{t}] {speaker}: {text}"),
                    (None, Some(d)) => format!("[{d}] {speaker}: {text}"),
                    (None, None) => format!("{speaker}: {text}"),
                };
                turns.push(ExternalTurn {
                    session_idx,
                    timestamp: ts.clone(),
                    speaker,
                    text: formatted,
                });
            }
        }

        let mut qa = Vec::new();
        if let Some(qa_arr) = item.get("qa").and_then(Value::as_array) {
            for q in qa_arr {
                let question = q
                    .get("question")
                    .map(value_to_clean_string)
                    .unwrap_or_default();
                let answer = q
                    .get("answer")
                    .map(value_to_clean_string)
                    .unwrap_or_default();
                let category = q
                    .get("category")
                    .map(value_to_clean_string)
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "general".to_owned());
                let evidence = q
                    .get("evidence")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .map(value_to_clean_string)
                            .filter(|s| !s.is_empty())
                            .collect()
                    })
                    .unwrap_or_default();
                if !question.trim().is_empty() && !answer.trim().is_empty() {
                    qa.push(ExternalQaItem {
                        question,
                        answer,
                        category,
                        evidence,
                        question_date: None,
                        is_abstention: false,
                    });
                }
            }
        }

        out.push(ExternalConversation { id, turns, qa });
    }

    Ok(out)
}

/// Loads official LongMemEval JSON (`longmemeval_s.json` / `longmemeval_oracle.json`) from disk.
pub fn load_longmemeval_file(path: &Path) -> Result<Vec<ExternalConversation>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed reading LongMemEval file {}: {e}", path.display()))?;
    load_longmemeval_json(&raw)
}

/// Parses official LongMemEval JSON array.
pub fn load_longmemeval_json(raw: &str) -> Result<Vec<ExternalConversation>, String> {
    let root: Value =
        serde_json::from_str(raw).map_err(|e| format!("invalid LongMemEval JSON: {e}"))?;
    let items = root
        .as_array()
        .ok_or_else(|| "LongMemEval JSON root must be an array".to_owned())?;

    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let id = item
            .get("question_id")
            .map(value_to_clean_string)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("longmemeval-{idx}"));

        let category = item
            .get("question_type")
            .map(value_to_clean_string)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "general".to_owned());
        let question = item
            .get("question")
            .map(value_to_clean_string)
            .unwrap_or_default();
        let answer = item
            .get("answer")
            .map(value_to_clean_string)
            .unwrap_or_default();
        let question_date = item
            .get("question_date")
            .map(value_to_clean_string)
            .filter(|s| !s.is_empty());
        let haystack_dates = item.get("haystack_dates").and_then(Value::as_array);

        let mut turns = Vec::new();
        if let Some(sessions) = item.get("haystack_sessions").and_then(Value::as_array) {
            for (s_idx, sess) in sessions.iter().enumerate() {
                let ts = haystack_dates
                    .and_then(|d| d.get(s_idx))
                    .map(value_to_clean_string)
                    .filter(|s| !s.is_empty());
                if let Some(msgs) = sess.as_array() {
                    for msg in msgs {
                        let speaker = msg
                            .get("role")
                            .map(value_to_clean_string)
                            .unwrap_or_else(|| "user".to_owned());
                        let content = msg
                            .get("content")
                            .map(value_to_clean_string)
                            .unwrap_or_default();
                        if content.trim().is_empty() {
                            continue;
                        }
                        let formatted = match &ts {
                            Some(t) => {
                                format!("[Session {} | {t}] {speaker}: {content}", s_idx + 1)
                            }
                            None => format!("[Session {}] {speaker}: {content}", s_idx + 1),
                        };
                        turns.push(ExternalTurn {
                            session_idx: (s_idx + 1) as u32,
                            timestamp: ts.clone(),
                            speaker,
                            text: formatted,
                        });
                    }
                }
            }
        }

        let qa = if !question.trim().is_empty() && !answer.trim().is_empty() {
            let is_abstention = id.ends_with("_abs");
            vec![ExternalQaItem {
                question,
                answer,
                category,
                evidence: Vec::new(),
                question_date,
                is_abstention,
            }]
        } else {
            Vec::new()
        };

        out.push(ExternalConversation { id, turns, qa });
    }

    Ok(out)
}

fn normalize_tokens(text: &str) -> Vec<String> {
    let lower = text.to_ascii_lowercase();
    let cleaned: String = lower
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' })
        .collect();
    cleaned
        .split_whitespace()
        .filter(|w| !matches!(*w, "a" | "an" | "the"))
        .map(str::to_owned)
        .collect()
}

/// Computes normalized token-level F1 score (standard SQuAD / LoCoMo metric).
pub fn token_f1_score(prediction: &str, reference: &str) -> f64 {
    let pred_toks = normalize_tokens(prediction);
    let ref_toks = normalize_tokens(reference);
    if pred_toks.is_empty() && ref_toks.is_empty() {
        return 1.0;
    }
    if pred_toks.is_empty() || ref_toks.is_empty() {
        return 0.0;
    }

    let mut pred_counts: HashMap<&str, usize> = HashMap::new();
    for t in &pred_toks {
        *pred_counts.entry(t.as_str()).or_insert(0) += 1;
    }

    let mut common = 0usize;
    for t in &ref_toks {
        if let Some(cnt) = pred_counts.get_mut(t.as_str()) {
            if *cnt > 0 {
                *cnt -= 1;
                common += 1;
            }
        }
    }

    if common == 0 {
        return 0.0;
    }
    let precision = common as f64 / pred_toks.len() as f64;
    let recall = common as f64 / ref_toks.len() as f64;
    2.0 * precision * recall / (precision + recall)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_locomo_with_numeric_session_order_and_numeric_answers() {
        let fixture = r#"[
            {
                "sample_id": "conv-42",
                "conversation": {
                    "session_10": [
                        { "speaker": "Bob", "text": "Confirmed DuckDB migration.", "dia_id": "D10:1" }
                    ],
                    "session_10_date_time": "2024-05-10",
                    "session_2": [
                        { "speaker": "Alice", "text": "Initial budget was $5000.", "dia_id": "D2:1" }
                    ],
                    "session_2_date_time": "2024-05-02"
                },
                "qa": [
                    { "question": "How much was the initial budget?", "answer": 5000, "category": 2, "evidence": ["D2:1"] },
                    { "question": "What DB did Bob confirm?", "answer": "DuckDB", "category": "1", "evidence": ["D10:1"] }
                ]
            }
        ]"#;

        let convs = load_locomo_json(fixture).unwrap();
        assert_eq!(convs.len(), 1);
        assert_eq!(convs[0].id, "conv-42");
        assert_eq!(convs[0].turns.len(), 2);
        // session_2 MUST sort numerically before session_10.
        assert_eq!(convs[0].turns[0].session_idx, 2);
        assert_eq!(convs[0].turns[1].session_idx, 10);
        assert_eq!(convs[0].qa[0].answer, "5000");
        assert_eq!(convs[0].qa[0].category, "2");
        assert_eq!(convs[0].qa[1].evidence, vec!["D10:1"]);
    }

    #[test]
    fn parses_longmemeval_and_computes_token_f1() {
        let fixture = r#"[
            {
                "question_id": "lme-01",
                "question_type": "knowledge-update",
                "question": "Which region hosts the GDPR cluster?",
                "answer": "eu-central-1",
                "haystack_dates": ["2025-01-01", "2025-02-01"],
                "haystack_sessions": [
                    [{ "role": "user", "content": "Deploy to us-east-1 initially." }],
                    [{ "role": "user", "content": "Move GDPR cluster to eu-central-1." }]
                ]
            }
        ]"#;
        let convs = load_longmemeval_json(fixture).unwrap();
        assert_eq!(convs.len(), 1);
        assert_eq!(convs[0].turns.len(), 2);
        assert_eq!(convs[0].turns[1].session_idx, 2);
        assert_eq!(convs[0].qa[0].answer, "eu-central-1");
        assert!(!convs[0].qa[0].is_abstention);

        let abs_fixture = r#"[
            {
                "question_id": "0862e8bf_abs",
                "question_type": "single-session-user",
                "question": "What is the name of my hamster?",
                "answer": "You did not mention this information.",
                "haystack_sessions": []
            }
        ]"#;
        let abs_convs = load_longmemeval_json(abs_fixture).unwrap();
        assert!(abs_convs[0].qa[0].is_abstention);

        assert!((token_f1_score("eu-central-1", "eu-central-1") - 1.0).abs() < 1e-9);
        assert!(token_f1_score("The eu-central-1 region", "eu-central-1") > 0.7);
        assert_eq!(token_f1_score("us-west-2", "eu-central-1"), 0.0);
    }
}
