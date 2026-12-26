//! Literal lookup terms. An identifier is a search hint, never a statement
//! about the current value of a setting or the outcome of a command.
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

use regex::Regex;

use crate::{TokenEstimator, TurnRole};

const EXPLICIT: u8 = 4;

// Prefer whole locators over fragments inside them. Only capture the declared
// symbol from a definition, not every programming token.
static LOCATOR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r#"https?://[^\s<>"'\x60\\]+"#,
        r"|(?:[a-zA-Z]:)?(?:[./\w@~-]*/|[.\\\w@~-]*\\)[\w@~-][\w@.~-]*\.[a-zA-Z0-9]{1,10}\b(?::\d+)?",
        r"|\b[A-Z][A-Z0-9_]*-\d+\b|#\d+\b",
        r"|\b[A-Za-z_]\w*(?:Error|Exception|Failure|Timeout|Denied|Violation)\b",
        r#"|\b[A-Z][A-Z0-9_]+=[^\s"'\\\x60,;]+"#,
        r"|\b(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?\b",
        r"|\b[0-9a-fA-F]{7,64}\b",
        r"|\b(?:fn|def|class|struct|enum|interface|function|trait)\s+([a-zA-Z_]\w*)",
        r"|\b(0[xX][0-9a-fA-F]{1,16})\b",
    ))
    .unwrap()
});

#[derive(Default)]
struct Mention {
    count: u32,
    priority: u8,
    last: usize,
    counted_at: usize,
}

#[derive(Default)]
pub(super) struct Index<'a>(BTreeMap<&'a str, Mention>);

impl<'a> Index<'a> {
    pub(super) fn exclude(&mut self, text: &str) {
        for (term, _) in terms(text) {
            self.0.remove(term);
        }
    }

    pub(super) fn observe(&mut self, text: &'a str, role: TurnRole, at: usize) {
        for (value, symbol) in terms(text) {
            let priority = match role {
                TurnRole::System | TurnRole::User => EXPLICIT,
                _ if symbol => 0,
                _ if value.starts_with('/') || value.starts_with("http") => 1,
                _ => 2,
            };
            self.add(value, priority, at);
        }
    }

    pub(super) fn add(&mut self, value: &'a str, priority: u8, at: usize) {
        let m = self.0.entry(value).or_default();
        if m.counted_at != at || m.count == 0 {
            m.count = m.count.saturating_add(1);
        }
        m.counted_at = at;
        m.last = m.last.max(at);
        m.priority = m.priority.max(priority);
    }

    /// Protect up to two thirds of the budget for file locations and settings.
    /// Rank by speaker and recurrence later, once we know which are missing.
    pub(super) fn reserve(&self, budget: u64, estimator: &dyn TokenEstimator) -> u64 {
        let cap = budget - budget / 3;
        let mut sum = 0u64;
        for &term in self.0.keys() {
            if !term.contains("://") && term.contains(['/', '\\', '=']) {
                sum = sum.saturating_add(estimator.estimate(term).estimated);
                if sum >= cap {
                    return cap;
                }
            }
        }
        sum
    }

    pub(super) fn ranked(self) -> impl Iterator<Item = &'a str> {
        let mut values: Vec<_> = self.0.into_iter().collect();
        // Reward recurrence up to eight records. Each doubling offsets one
        // doubling in byte length. The packer still charges actual token costs.
        values.sort_by_key(|(term, m)| {
            let importance = u32::from(m.priority) + m.count.ilog2().min(3);
            let size = term.len().ilog2();
            Reverse((
                m.priority == EXPLICIT,
                i64::from(importance) - i64::from(size),
                importance,
                m.last,
            ))
        });

        // Keep one whole locator per file ahead of additional line numbers.
        // Explicit locations must never be displaced by a flood of tool output.
        let mut seen = BTreeSet::new();
        let mut extra = Vec::new();
        values.retain(|&(term, ref m)| {
            if let Some(path) = path_key(term)
                && !seen.insert(path)
                && m.priority != EXPLICIT
            {
                extra.push(term);
                return false;
            }
            true
        });
        values.into_iter().map(|(term, _)| term).chain(extra)
    }
}

// Preserve named error codes without indexing every address in a dump.
// Check the preceding word only after matching the whole token so that a
// path such as 0x80070005/log.txt still takes precedence.
fn diagnostic_label(prefix: &str) -> bool {
    let label = prefix
        .trim_end_matches([' ', '\t', ':', '=', '#', '('])
        .rsplit(|c: char| !c.is_alphanumeric() && c != '_')
        .next()
        .unwrap_or_default();
    [
        "error",
        "err",
        "code",
        "hresult",
        "status",
        "exception",
        "failed",
        "fault",
        "panic",
        "errno",
        "exit",
    ]
    .iter()
    .any(|word| label.eq_ignore_ascii_case(word))
}

fn terms(text: &str) -> impl Iterator<Item = (&str, bool)> {
    LOCATOR.captures_iter(text).filter_map(|captures| {
        if let Some(code) = captures.get(2)
            && !diagnostic_label(&text[..code.start()])
        {
            return None;
        }
        let symbol = captures.get(1);
        let value = symbol
            .unwrap_or_else(|| captures.get(0).unwrap())
            .as_str()
            .trim_end_matches(['.', ',', ';', ')', ']', '}']);
        if value.len() > 256
            || value.bytes().all(|b| b.is_ascii_digit())
            || value.contains("/node_modules/")
            || value.contains("/.git/")
            || value.contains("/site-packages/")
            || value.contains("/target/debug/")
        {
            return None;
        }
        Some((value, symbol.is_some()))
    })
}

fn path_key(term: &str) -> Option<&str> {
    if !term.contains(['/', '\\']) || term.contains('=') || term.contains("://") {
        return None;
    }
    Some(match term.rsplit_once(':') {
        Some((path, line)) if !line.is_empty() && line.bytes().all(|b| b.is_ascii_digit()) => path,
        _ => term,
    })
}

/// Literal file locations, excluding assignments, URLs and trailing line numbers.
pub(crate) fn file_paths(text: &str) -> impl Iterator<Item = &str> {
    terms(text).filter_map(|(term, _)| path_key(term))
}

#[cfg(test)]
mod tests {
    use super::*;
    use TurnRole::{Assistant, Tool, User};

    #[test]
    fn other_files_precede_additional_lines_from_the_same_trace() {
        let mut index = Index::default();
        index.observe("src/b.rs:10", Tool, 1);
        index.observe("src/a.rs:11", Tool, 2);
        index.observe("src/a.rs:12", Tool, 3);
        assert_eq!(
            index.ranked().collect::<Vec<_>>(),
            ["src/a.rs:12", "src/b.rs:10", "src/a.rs:11"]
        );
    }

    #[test]
    fn explicit_locations_stay_ahead_of_short_tool_references() {
        let mut index = Index::default();
        index.observe(
            "Compare src/transaction/coordinator.rs:101 and src/transaction/coordinator.rs:202",
            User,
            1,
        );
        for at in 2..20 {
            index.observe("#42", Tool, at);
        }
        assert_eq!(
            index.ranked().collect::<Vec<_>>(),
            [
                "src/transaction/coordinator.rs:101",
                "src/transaction/coordinator.rs:202",
                "#42"
            ]
        );
    }

    #[test]
    fn compact_references_win_ties_without_clipping_longer_terms() {
        let mut index = Index::default();
        index.observe("src/io.rs", Assistant, 1);
        index.observe(
            "integration/storage/generated/snapshot_client.rs:87",
            Tool,
            2,
        );
        assert_eq!(
            index.ranked().collect::<Vec<_>>(),
            [
                "src/io.rs",
                "integration/storage/generated/snapshot_client.rs:87"
            ]
        );
    }

    #[test]
    fn diagnostic_codes_keep_their_prefix_and_ignore_dump_addresses() {
        let text = "HRESULT: 0x80070005 exit code 0X2 errno=0x1f 0xdeadbeef address: 0x7FF00000";
        let mut index = Index::default();
        index.observe(text, Tool, 1);
        index.exclude("exit code 0X2");
        assert_eq!(index.ranked().collect::<Vec<_>>(), ["0x1f", "0x80070005"]);
        assert_eq!(
            file_paths("error 0x80070005/log.txt").collect::<Vec<_>>(),
            ["0x80070005/log.txt"]
        );
        assert_eq!(
            terms("status 0x1bad_suffix code 0x112233445566778899").count(),
            0
        );
    }

    #[test]
    fn diagnostic_code_survives_when_its_source_record_cannot_fit() {
        let log = format!("{} HRESULT: 0x80070005", "trace ".repeat(100));
        let output = crate::compact_handoff(
            "",
            [(Tool, log.as_str()), (User, "Explain the failure.")],
            48,
            &crate::DefaultHeuristicEstimator,
        );
        assert_eq!(
            output,
            "User: Explain the failure.\nIdentifiers: 0x80070005"
        );
    }

    #[test]
    fn location_grouping_distinguishes_drives_urls_and_settings() {
        assert_eq!(path_key(r"C:\src\lib.rs:23"), Some(r"C:\src\lib.rs"));
        assert_eq!(path_key(r"D:\src\lib.rs"), Some(r"D:\src\lib.rs"));
        assert_eq!(path_key("https://host:443"), None);
        assert_eq!(path_key("LOG=src/lib.rs:33"), None);
        assert_eq!(path_key("src/lib.rs:main"), Some("src/lib.rs:main"));
    }
}
