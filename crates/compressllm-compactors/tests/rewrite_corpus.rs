//! Eval corpus for `verify_rewrite`: realistic tool output, each paired with faithful and
//! unfaithful rewrites. The test asserts zero false accepts and zero false rejects.

use compressllm_compactors::{RewriteVerdict, verify_rewrite_with_errors};
use compressllm_core::{AtomId, BlobId, SourceSpan, segment::LogicalAtom};
use serde::Deserialize;

#[derive(Deserialize)]
struct Corpus {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    atoms: Vec<String>,
    errored: Vec<usize>,
    rewrites: Vec<Rewrite>,
}

#[derive(Deserialize)]
struct Rewrite {
    text: String,
    expect: String,
    #[serde(default)]
    literal: String,
    #[serde(default)]
    note: String,
}

fn atom(id: u64, text: &str) -> LogicalAtom {
    LogicalAtom {
        atom_id: AtomId(id),
        span: SourceSpan::new(
            BlobId([1u8; 32]),
            0..text.len() as u64,
            1..2,
            Some(AtomId(id)),
        )
        .unwrap(),
        text: text.to_owned(),
        label: None,
    }
}

/// A fallback longer than any rewrite in the corpus, so the length rule does not decide.
fn fallback() -> String {
    "Notes built without a model. ".repeat(60)
}

#[test]
fn corpus_has_zero_false_accepts_and_zero_false_rejects() {
    let corpus: Corpus =
        serde_json::from_str(include_str!("fixtures/rewrite_corpus.json")).unwrap();
    let fallback = fallback();
    let mut errors = Vec::new();
    let mut checked = 0;
    for case in &corpus.cases {
        let atoms: Vec<LogicalAtom> = case
            .atoms
            .iter()
            .enumerate()
            .map(|(i, t)| atom(i as u64 + 1, t))
            .collect();
        let errored: Vec<AtomId> = case.errored.iter().map(|&i| AtomId(i as u64 + 1)).collect();
        let mut rewrites: Vec<(String, String, String, String)> = case
            .rewrites
            .iter()
            .map(|r| {
                (
                    r.text.clone(),
                    r.expect.clone(),
                    r.literal.clone(),
                    r.note.clone(),
                )
            })
            .collect();
        for blank in ["", "  \n\t"] {
            rewrites.push((
                blank.into(),
                "fallback".into(),
                String::new(),
                "blank".into(),
            ));
        }
        for (text, expect, literal, note) in rewrites {
            checked += 1;
            let out = verify_rewrite_with_errors(&atoms, &errored, &text, &fallback);
            let ok = match expect.as_str() {
                "keep" => out.verdict != RewriteVerdict::FellBack,
                "accepted" => out.verdict == RewriteVerdict::Accepted,
                "fallback" => out.verdict == RewriteVerdict::FellBack && out.text == fallback,
                "patched_with" => {
                    out.verdict == RewriteVerdict::Patched
                        && out.text.contains(&format!("`{literal}`"))
                }
                other => panic!("unknown expectation {other}"),
            };
            if !ok {
                errors.push(format!(
                    "[{}] expected {expect} but got {:?} for {text:?} ({note})\n  flips={:?} missing={:?} dropped={:?}",
                    case.name,
                    out.verdict,
                    out.flips,
                    out.missing_failures,
                    out.dropped_literals.iter().map(|d| &d.literal).collect::<Vec<_>>()
                ));
            }
        }
    }
    assert!(checked >= 90, "corpus shrank: {checked}");
    assert!(
        errors.is_empty(),
        "{} mismatches:\n{}",
        errors.len(),
        errors.join("\n")
    );
}
