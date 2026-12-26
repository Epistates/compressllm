//! Literal lookup terms. An identifier is a search hint, never a statement
//! about the current value of a setting or the outcome of a command.
use std::collections::BTreeMap;
use std::sync::LazyLock;

use regex::Regex;

use crate::{TokenEstimator, TurnRole};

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
                TurnRole::System | TurnRole::User => 4,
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

    pub(super) fn ranked(self) -> Vec<&'a str> {
        let mut values: Vec<_> = self.0.into_iter().collect();
        // Diminishing returns for a burst of the same log line.
        values.sort_by_key(|(_, m)| {
            std::cmp::Reverse((u32::from(m.priority) + m.count.ilog2().min(3), m.last))
        });
        values.into_iter().map(|(key, _)| key).collect()
    }
}

fn terms(text: &str) -> impl Iterator<Item = (&str, bool)> {
    LOCATOR.captures_iter(text).filter_map(|captures| {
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

/// Literal file locations, excluding assignments, URLs and trailing line numbers.
pub(crate) fn file_paths(text: &str) -> impl Iterator<Item = &str> {
    terms(text).filter_map(|(term, _)| {
        if !term.contains(['/', '\\']) || term.contains('=') || term.contains("://") {
            return None;
        }
        Some(match term.rsplit_once(':') {
            Some((path, line)) if line.bytes().all(|b| b.is_ascii_digit()) => path,
            _ => term,
        })
    })
}
