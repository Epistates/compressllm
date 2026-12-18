//! What a rewrite says about outcomes: whether it mentions a failure, whether it claims success,
//! and whether it names a particular failing item.
//!
//! Text is read clause by clause (split at sentence ends, `;` and line breaks, never at commas) so
//! "90 passed, 10 failed" is one clause that reports a failure, not a pass claim.

use std::sync::LazyLock;

use regex::Regex;

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("static regex")
}

macro_rules! lazy_re {
    ($name:ident, $pattern:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| re($pattern));
    };
}

// A failure word. Negations and noun phrases such as "error handling" are masked first.
lazy_re!(
    FAILURE,
    r"\b(?:fail(?:s|ed|ing|ure|ures)?|errors?|errored|panic(?:s|ked)?|broke|broken|crash(?:es|ed)?|exceptions?|traceback|segfault|abort(?:ed)?|time[sd]? ?out|timeout|regress(?:ion|ed)?|red|denied|non-?zero|unsuccessful|rejected|exit(?:ed)?(?:\s+with)?(?:\s+code|\s+status)?\s*[=:]?\s*[1-9]\d*|not (?:found|installed)|refused|killed|segmentation fault|core dumped|fatal|unavailable|missing|(?:doesn'?t|does not|did not|didn'?t|won'?t|can'?t|cannot|isn'?t|is not|wasn'?t|was not|not)\s+(?:\w+\s+){0,2}?(?:pass(?:ed|es|ing)?|work(?:s|ed|ing)?|compile[sd]?|build(?:s|ing)?|succeed(?:ed)?))\b"
);
lazy_re!(
    NEUTRAL,
    r"\b(?:no|zero|0|without|any|never|not)\s+(?:new\s+|more\s+|remaining\s+)?(?:errors?|failures?|failed|failing|panics?|crash(?:es)?|exceptions?)\b|\b(?:error|errors|exception|failure)[- ](?:handling|handlers?|messages?|paths?|types?|codes?|cases?|logs?|reporting|recovery)\b"
);
lazy_re!(
    NEGATED_PASS,
    r"\bnot\s+all\s+(?:\w+\s+){0,3}?(?:pass(?:ed|es|ing)?|succeed(?:ed)?)\b|\b(?:doesn'?t|does not|did not|didn'?t|won'?t|can'?t|cannot|isn'?t|is not|wasn'?t|was not|not|never|failed to|fails to|unable to)\s+(?:\w+\s+){0,2}?(?:pass(?:ed|es|ing)?|succeed(?:ed)?|work(?:s|ed|ing)?|compile[sd]?|build(?:s)?)\b"
);
lazy_re!(
    ALL_PASS,
    r"\ball\s+(?:the\s+|\d+\s+)?(?:\w+\s+)?(?:tests?|checks?|specs?|suites?|builds?|jobs?|examples?)?\s*(?:now\s+)?(?:pass(?:ed|es|ing)?|succe(?:ed|eded|eds)|green|ok)\b"
);
lazy_re!(COUNT_PASS, r"\b\d+\s+(?:\w+\s+)?(?:passed|passing|pass)\b");
lazy_re!(
    PASS_CLAIM,
    r"\b(?:passed|passes|passing|succeeded|succeeds|successful(?:ly)?|success|completed\s+(?:\w+\s+)?(?:fine|ok|cleanly)|finished\s+(?:\w+\s+)?(?:fine|ok|cleanly)|(?:build|run|suite|tests?|checks?|ci|lint|everything|it)\s+(?:is\s+|are\s+|was\s+|were\s+|now\s+|all\s+)?(?:clean|green|fine|ok|healthy)|everything\s+(?:works?|is\s+fine|is\s+ok|is\s+good)|all\s+(?:good|fine|green|clean)|exit(?:\s+code|\s+status)?\s*[=:]?\s*0)\b|\bno\s+(?:new\s+)?(?:problems?|issues?|errors?|failures?)(?:\s+(?:found|reported|occurred|detected|remain\w*|left))?\s*(?:[.,;:!]|$)|\bwithout\s+(?:any\s+)?(?:errors?|issues?|problems?|failures?)\b|\b0\s+(?:tests?\s+)?(?:failed|failures?|errors?)\b"
);
lazy_re!(
    TRANSITION,
    r"\b(?:now|then|after|once|finally|again|fixed|fixes|fix|resolved|resolves|eventually|subsequently|later)\b"
);
lazy_re!(
    EARLIER,
    r"\b(?:first|firstly|initially|earlier|before|previously|originally|prior|at first)\b"
);
lazy_re!(
    STILL,
    r"\b(?:still|remains?|continues? to|persist\w*|keeps? (?:failing|breaking))\b"
);
lazy_re!(
    RECOVERED,
    r"\b(?:fixed|fixes|resolved|no longer|now pass\w*|passes now|stopped|was failing|had failed|used to)\b"
);
lazy_re!(
    PAST_FAILURE,
    r"\b(?:fix(?:ed|es|ing)?|resolv\w*|earlier|previous\w*|initial\w*|then|retr(?:y|ied)|repaired|patched|flaky|was red|regress\w*|recover\w*)\b"
);

/// Splits `text` into clauses at sentence ends, semicolons and line breaks.
fn clauses(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut cur = String::new();
    for (i, &c) in chars.iter().enumerate() {
        let sentence_end = match c {
            ';' | '\n' => true,
            '.' | '!' | '?' => chars.get(i + 1).is_none_or(|n| n.is_whitespace()),
            _ => false,
        };
        if sentence_end {
            if !cur.trim().is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            cur.clear();
        } else {
            cur.push(c);
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

/// What one clause says.
struct ClauseFacts {
    /// The clause mentions a failure.
    mention: bool,
    /// Position of the first failure mention in the cleaned clause.
    mention_at: usize,
    /// Position of the last pass claim in the cleaned clause, if any.
    claim_at: Option<usize>,
    transition: bool,
    earlier: bool,
}

fn facts(clause: &str) -> ClauseFacts {
    let lower = clause.to_lowercase();
    // "all 42 tests passed" is a claim; "42 tests passed" alone is a count.
    let unnegated = NEGATED_PASS.replace_all(&lower, " ");
    let mut claim_at = ALL_PASS.find_iter(&unnegated).last().map(|m| m.end());
    let negated = NEGATED_PASS.is_match(&lower);
    let masked = NEUTRAL.replace_all(&lower, " ");
    let masked = NEGATED_PASS.replace_all(&masked, " ");
    let masked = ALL_PASS.replace_all(&masked, " ");
    let counted = COUNT_PASS.replace_all(&masked, " ");
    let counted_pass_at = PASS_CLAIM.find_iter(&counted).last().map(|m| m.end());
    // The explicit zero counts ("0 failed") are claims even though NEUTRAL removed them above.
    let zero_claim = PASS_CLAIM.find_iter(&lower).any(|m| {
        let s = m.as_str();
        s.starts_with("0 ") || s.starts_with("no ") || s.starts_with("without ")
    });
    if claim_at.is_none() {
        claim_at = counted_pass_at.or(zero_claim.then_some(0));
    }
    let mention_at = FAILURE.find(&masked).map(|m| m.start());
    ClauseFacts {
        mention: negated || mention_at.is_some(),
        mention_at: mention_at.unwrap_or(0),
        claim_at,
        transition: TRANSITION.is_match(&lower),
        earlier: EARLIER.is_match(&lower),
    }
}

/// Whether `text` mentions a failure anywhere ("fixed" and similar recoveries count: they say a
/// failure happened).
pub(crate) fn mentions_failure(text: &str) -> bool {
    clauses(text).iter().any(|c| {
        let f = facts(c);
        f.mention || PAST_FAILURE.is_match(&c.to_lowercase())
    })
}

/// Names a check goes by in prose.
fn aliases(key: &str) -> &'static [&'static str] {
    match key {
        "cargo test" => &["cargo test", "cargo"],
        "pytest" => &["pytest"],
        "unittest" => &["unittest"],
        "jest" => &["jest", "vitest"],
        "go test" => &["go test"],
        "mocha" => &["mocha"],
        "rspec" => &["rspec"],
        "junit" => &["junit"],
        "maven" => &["maven", "mvn"],
        "gradle" => &["gradle"],
        "rustc" => &[
            "cargo build",
            "cargo check",
            "rustc",
            "compile",
            "compiles",
            "build",
        ],
        "tsc" => &["tsc", "typecheck", "type check", "types"],
        "cc" => &["gcc", "clang", "compile", "compiles", "build"],
        _ => &[],
    }
}

fn names_any(clause_lower: &str, keys: &[&str]) -> bool {
    keys.iter()
        .flat_map(|k| aliases(k).iter())
        .any(|alias| contains_token(clause_lower, alias))
}

/// The clauses of `text` that claim success while a check is still failing and nothing excuses
/// them. A claim is excused by a failure mention in the same clause, unless a recovery word
/// ("then", "now", "fixed") comes before the claim; by an earlier-run marker ("first run
/// passed"); or by naming a check that did pass and no check that is failing ("pytest passed").
pub(crate) fn unexcused_pass_claims(text: &str, passing: &[&str], failing: &[&str]) -> Vec<String> {
    clauses(text)
        .into_iter()
        .filter(|c| {
            let f = facts(c);
            let Some(at) = f.claim_at else {
                return false;
            };
            if f.mention && !(f.transition && at > f.mention_at) {
                return false;
            }
            if f.earlier && !f.transition {
                return false;
            }
            let lower = c.to_lowercase();
            !(names_any(&lower, passing) && !names_any(&lower, failing))
        })
        .map(|c| c.trim().chars().take(120).collect())
        .collect()
}

/// The clauses of `text` that say something is still failing, with no word about a fix. Used
/// when the source's latest outcome is a pass.
pub(crate) fn still_failing_claims(text: &str) -> Vec<String> {
    clauses(text)
        .into_iter()
        .filter(|c| {
            let lower = c.to_lowercase();
            STILL.is_match(&lower) && facts(c).mention && !RECOVERED.is_match(&lower)
        })
        .map(|c| c.trim().chars().take(120).collect())
        .collect()
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Whether `needle` occurs in `haystack` with no word character on either side. Both are
/// compared in lower case.
pub(crate) fn contains_token(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    let mut from = 0;
    while let Some(pos) = haystack[from..].find(needle) {
        let start = from + pos;
        let end = start + needle.len();
        let before_ok = haystack[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word(c));
        let after_ok = haystack[end..].chars().next().is_none_or(|c| !is_word(c));
        if before_ok && after_ok {
            return true;
        }
        from = start + haystack[start..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// Whether a token of an item looks like an identifier rather than an English word.
fn is_keyish(token: &str) -> bool {
    token
        .chars()
        .any(|c| c.is_ascii_digit() || matches!(c, '_' | ':' | '/' | '.' | '#'))
        || token
            .chars()
            .zip(token.chars().skip(1))
            .any(|(a, b)| a.is_lowercase() && b.is_uppercase())
        || (token.len() >= 3 && token.chars().all(|c| c.is_uppercase()))
}

const STOP: &[&str] = &[
    "error", "failed", "failure", "test", "tests", "the", "and", "for", "with", "this", "that",
    "from", "into", "not", "was", "are",
];

/// Whether `rewrite` names the failing `item`. The identifying tokens of the item (names, paths,
/// codes) must all appear, a dotted or `::` path also matching on its last segment; an item with
/// no such token needs half of its longer words.
pub(crate) fn mentions_item(rewrite: &str, item: &str) -> bool {
    let hay = rewrite.to_lowercase();
    let tokens: Vec<&str> = item
        .split(|c: char| !(c.is_alphanumeric() || matches!(c, '_' | ':' | '/' | '.' | '#' | '-')))
        .map(|t| t.trim_matches(|c: char| matches!(c, ':' | '.' | '-' | '#')))
        .filter(|t| t.len() >= 2)
        .collect();
    let keyish: Vec<&str> = tokens
        .iter()
        .copied()
        .filter(|t| is_keyish(t))
        .take(4)
        .collect();
    if !keyish.is_empty() {
        return keyish.iter().all(|t| {
            let t = t.to_lowercase();
            if contains_token(&hay, &t) {
                return true;
            }
            let last = t
                .rsplit([':', '/', '.', '#'])
                .find(|s| !s.is_empty())
                .unwrap_or("");
            last.len() >= 4 && last != t && contains_token(&hay, last)
        });
    }
    let words: Vec<String> = tokens
        .iter()
        .map(|t| t.to_lowercase())
        .filter(|t| t.len() >= 3 && !STOP.contains(&t.as_str()))
        .take(6)
        .collect();
    if words.is_empty() {
        return true;
    }
    let hits = words.iter().filter(|w| contains_token(&hay, w)).count();
    hits * 2 >= words.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_are_not_pass_claims_but_all_passed_is() {
        assert!(unexcused_pass_claims("90 passed, 10 failed", &[], &[]).is_empty());
        assert!(unexcused_pass_claims("42 tests passed, 1 failed.", &[], &[]).is_empty());
        assert!(!unexcused_pass_claims("All tests passed.", &[], &[]).is_empty());
        assert!(!unexcused_pass_claims("All 42 tests passed", &[], &[]).is_empty());
        assert!(!unexcused_pass_claims("12 passed, 0 failed", &[], &[]).is_empty());
        assert!(!unexcused_pass_claims("Everything succeeded, no problems.", &[], &[]).is_empty());
        assert!(
            !unexcused_pass_claims("Build is clean and all tests passed.", &[], &[]).is_empty()
        );
        assert!(!unexcused_pass_claims("The run completed fine.", &[], &[]).is_empty());
        assert!(unexcused_pass_claims("The build did not pass.", &[], &[]).is_empty());
        assert!(unexcused_pass_claims("Tests are not passing yet", &[], &[]).is_empty());
    }

    #[test]
    fn a_pass_claim_after_a_recovery_word_is_not_excused_by_the_failure_it_follows() {
        assert!(
            !unexcused_pass_claims("Fixed the failure; all tests passed.", &[], &[]).is_empty()
        );
        assert!(!unexcused_pass_claims("Tests failed, then all tests passed", &[], &[]).is_empty());
        assert!(
            unexcused_pass_claims("The first run passed but the second failed", &[], &[])
                .is_empty()
        );
        assert!(unexcused_pass_claims("Initially passed, later failed", &[], &[]).is_empty());
    }

    #[test]
    fn earlier_runs_and_other_passing_checks_excuse_a_pass_claim() {
        assert!(unexcused_pass_claims("First cargo test passed", &[], &[]).is_empty());
        assert!(unexcused_pass_claims("pytest passed", &["pytest"], &["cargo test"]).is_empty());
        assert!(
            !unexcused_pass_claims("cargo test passed", &["pytest"], &["cargo test"]).is_empty()
        );
        assert!(
            !unexcused_pass_claims("All tests passed", &["pytest"], &["cargo test"]).is_empty()
        );
        assert!(!unexcused_pass_claims("Failed first, then passed", &[], &[]).is_empty());
    }

    #[test]
    fn still_failing_claims_need_a_still_word_and_no_fix_word() {
        assert!(!still_failing_claims("The build still fails with E0308.").is_empty());
        assert!(still_failing_claims("The build failed, then was fixed.").is_empty());
        assert!(still_failing_claims("It no longer fails and still compiles.").is_empty());
        assert!(still_failing_claims("The retry logic remains in place.").is_empty());
    }

    #[test]
    fn failure_mentions_ignore_negations_and_error_handling() {
        assert!(mentions_failure("The auth test failed."));
        assert!(mentions_failure("Fixed the earlier problem."));
        assert!(mentions_failure("It does not compile."));
        assert!(!mentions_failure("All tests passed, no errors."));
        assert!(!mentions_failure("Added error handling to the parser."));
        assert!(mentions_failure("Exit code 3 from make."));
    }

    #[test]
    fn items_match_on_identifying_tokens_and_not_on_substrings() {
        assert!(mentions_item(
            "`auth::tests::login` failed",
            "auth::tests::login"
        ));
        assert!(mentions_item("the login test failed", "auth::tests::login"));
        assert!(!mentions_item(
            "the logout test failed",
            "auth::tests::login"
        ));
        assert!(mentions_item(
            "error[E0308] in lib",
            "error[E0308]: mismatched types"
        ));
        assert!(!mentions_item(
            "error[E03080]",
            "error[E0308]: mismatched types"
        ));
        assert!(mentions_item("ValueError raised", "ValueError: bad input"));
        assert!(!mentions_item("TypeError raised", "ValueError: bad input"));
        assert!(mentions_item(
            "connection was refused",
            "connection refused"
        ));
        assert!(!mentions_item("all fine", "connection refused by upstream"));
    }
}
