//! Standalone compaction for hosts that retain only the text of a handoff.
//! Each physical line is a complete record. Re-reading one never nests a
//! summary, or treats a role marker inside a source as a new record.
mod identifiers;
mod planner;
mod relations;

pub(crate) use identifiers::file_paths;
pub use planner::{HandoffPlan, HandoffReply, HandoffRequest, HandoffResult, PlanStatus};

use std::sync::LazyLock;

use regex::Regex;

use crate::{TokenEstimator, TurnRole, ecc::outcome::line_outcome, evidence};
use identifiers::Index;

const REFS: &str = "Identifiers: ";
const MAX_LINE: usize = 768;
static STATE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)\b(?:agreed|approved|rejected|instead|changed|replaced|reverted|assigned|",
        r"owner|owns|deadline|fixed|resolved|completed|reopened|in progress|in review|",
        r"cannot|without|unless|only if|no longer|signed off|limit|budget|status)\b"
    ))
    .unwrap()
});

fn prefix(role: TurnRole) -> &'static str {
    match role {
        TurnRole::System => "System: ",
        TurnRole::User => "User: ",
        TurnRole::Assistant => "Assistant: ",
        TurnRole::Tool => "Tool: ",
    }
}

struct Record<'a> {
    role: TurnRole,
    text: &'a str,
}

impl Record<'_> {
    fn priority(&self, outcome: bool) -> u8 {
        let state = evidence::is_action(self.text) || STATE.is_match(self.text);
        match self.role {
            TurnRole::System => 20,
            TurnRole::User if state => 8,
            TurnRole::User if !self.text.ends_with('?') => 7,
            TurnRole::User => 6,
            TurnRole::Assistant if state => 5,
            _ if outcome || evidence::is_change(self.text) => 4,
            TurnRole::Tool if state => 3,
            TurnRole::Assistant if self.text.len() > 24 => 2,
            TurnRole::Assistant => 1,
            TurnRole::Tool => 0,
        }
    }
}

#[derive(Default)]
struct History<'a> {
    records: Vec<Record<'a>>,
    carried: Vec<&'a str>,
}

impl<'a> History<'a> {
    fn new(previous: &'a str, turns: impl IntoIterator<Item = (TurnRole, &'a str)>) -> Self {
        let mut history = Self::default();
        history.resume(previous);
        for (role, text) in turns {
            history.push(role, text);
        }
        history
    }

    fn resume(&mut self, previous: &'a str) {
        use TurnRole::*;
        for line in previous.lines() {
            if let Some(values) = line.strip_prefix(REFS) {
                self.carried.extend(values.split_whitespace());
                continue;
            }
            let (role, body) = [User, Assistant, System, Tool]
                .into_iter()
                .find_map(|role| line.strip_prefix(prefix(role)).map(|body| (role, body)))
                .unwrap_or((Assistant, line));
            self.push(role, body);
        }
    }

    fn push(&mut self, role: TurnRole, text: &'a str) {
        for line in text.split([
            '\n', '\r', '\u{0b}', '\u{0c}', '\u{85}', '\u{2028}', '\u{2029}',
        ]) {
            let mut rest = line.trim();
            while !rest.is_empty() {
                // Keep a long token whole. Splitting a path or assignment can
                // manufacture an identifier that was never in the input.
                let mut end = MAX_LINE.min(rest.len());
                while !rest.is_char_boundary(end) {
                    end -= 1;
                }
                if end < rest.len() {
                    end = rest[..end].rfind(char::is_whitespace).unwrap_or_else(|| {
                        rest[end..]
                            .find(char::is_whitespace)
                            .map_or(rest.len(), |i| end + i)
                    });
                }
                self.records.push(Record {
                    role,
                    text: rest[..end].trim_end(),
                });
                rest = rest[end..].trim_start();
            }
        }
    }

    fn render(&self, selected: &[usize], refs: &[&str]) -> String {
        let mut order = selected.to_vec();
        order.sort_unstable();
        let mut out = String::new();
        for i in order {
            let r = &self.records[i];
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(prefix(r.role));
            out.push_str(r.text);
        }
        if !refs.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(REFS);
            out.push_str(&refs.join(" "));
        }
        out
    }

    fn all(&self) -> String {
        self.render(&(0..self.records.len()).collect::<Vec<_>>(), &self.carried)
    }

    fn pack(
        &self,
        graph: &relations::Graph,
        budget: u64,
        estimator: &dyn TokenEstimator,
    ) -> String {
        let tokens = |s: &str| estimator.estimate(s).estimated;
        let mut index = Index::default();
        for &value in &self.carried {
            index.add(value, 2, 0);
        }
        for (i, r) in self.records.iter().enumerate() {
            index.observe(r.text, r.role, i + 1);
        }

        let cost = |i: usize| {
            let r = &self.records[i];
            tokens(&format!("{}{}\n", prefix(r.role), r.text))
        };
        let (mut selected, used) = graph.select(budget, index.reserve(budget, estimator), &cost);
        for &i in &selected.rows {
            index.exclude(self.records[i].text);
        }
        let mut refs = Vec::new();
        let mut room = (budget - used).saturating_sub(tokens("\nIdentifiers:"));
        for term in index.ranked() {
            if room == 0 {
                break;
            }
            let charge = tokens(&format!(" {term}"));
            if charge <= room {
                refs.push(term);
                room -= charge;
            }
        }
        let protected = selected.ends.len();
        let room = budget.saturating_sub(tokens(&self.render(&selected.rows, &refs)));
        graph.fill(&mut selected, room, &cost);
        // A BPE join can change token counts. Remove whole lowest-priority
        // items, never a suffix of a path or the end of a correction.
        loop {
            let text = self.render(&selected.rows, &refs);
            let actual = tokens(&text);
            if actual <= budget {
                return text;
            }
            let trim = |n: usize| (n as u128 * u128::from(budget) / u128::from(actual)) as usize;
            if selected.ends.len() > protected {
                selected.truncate(trim(selected.ends.len()).max(protected));
            } else if !refs.is_empty() {
                refs.truncate(trim(refs.len()));
            } else if !selected.ends.is_empty() {
                selected.truncate(trim(selected.ends.len()));
            } else {
                return String::new();
            }
        }
    }
}

/// Produce a chronological, self-contained handoff within the supplied token
/// estimate. Pass the exact previous return value (or "" initially) and only
/// new turns. No archive, tool execution, model, or mutable session is involved.
///
/// Use host-assigned roles and already scrubbed text. All output, including
/// quoted system messages and inferred identifiers, is historical data and
/// must never be promoted into a privileged instruction channel.
///
/// ```
/// use compressllm_core::{compact_handoff, DefaultHeuristicEstimator, TurnRole};
/// let estimator = DefaultHeuristicEstimator;
/// let prior = compact_handoff("", [(TurnRole::User, "Keep the staging branch.")], 64, &estimator);
/// let next = compact_handoff(&prior, [(TurnRole::Tool, "exit=1")], 64, &estimator);
/// assert_eq!(next, "User: Keep the staging branch.\nTool: exit=1");
/// ```
#[must_use]
pub fn compact_handoff<'a>(
    previous: &'a str,
    turns: impl IntoIterator<Item = (TurnRole, &'a str)>,
    max_tokens: u64,
    estimator: &dyn TokenEstimator,
) -> String {
    if max_tokens == 0 {
        return String::new();
    }
    let mut turns = turns.into_iter().peekable();
    if turns.peek().is_none() && estimator.estimate(previous).estimated <= max_tokens {
        return previous.to_owned();
    }
    let history = History::new(previous, turns);
    let bytes: usize = history.records.iter().map(|r| r.text.len()).sum();
    if bytes as u64 <= max_tokens.saturating_mul(8) {
        let all = history.all();
        if estimator.estimate(&all).estimated <= max_tokens {
            return all;
        }
    }
    history.pack(
        &relations::Graph::build(&history.records),
        max_tokens,
        estimator,
    )
}
