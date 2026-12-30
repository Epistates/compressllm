//! Bounded, chronological extractive summaries for tool-heavy histories.
//! Keep separate queues so a burst of diagnostics cannot displace the task,
//! the latest result, or the next action. The archive remains authoritative.

use std::sync::LazyLock;

use regex::Regex;

use crate::{TokenEstimator, align::TaggedAtom, fold::clip_chars};

static ANSI: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\x1b\[[0-9;?]*[ -/]*[@-~]").unwrap());
static CORRECTION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)^\s*(?:user\s+)?(?:correction|revision|amendment|supersedes|retraction)\b")
        .unwrap()
});

pub(crate) fn is_correction(text: &str) -> bool {
    CORRECTION.is_match(text)
}

static ACTION: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)\b(?:decision|decided|must|never|always|do not|blocked|pending|next|todo|",
        r"remaining|requirement|goal|constraint|plan|follow[ -]up)\b"
    ))
    .unwrap()
});
static CHANGE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i:^(?:\*\*\* (?:update|add|delete) file:|diff --git |modified:|",
        r"(?:edited|changed|created|removed|updated|applied|wrote) ))|",
        r"^[MAD] +\S|\b[A-Z_]{3,}=\S+|\S+\.\w+:\d+"
    ))
    .unwrap()
});

pub(crate) fn is_action(text: &str) -> bool {
    is_correction(text) || ACTION.is_match(text)
}

pub(crate) fn is_change(text: &str) -> bool {
    CHANGE.is_match(text)
}

#[derive(Clone)]
struct Line {
    at: u64,
    tag: Option<u32>,
    text: String,
}

impl Line {
    fn render(&self) -> String {
        match self.tag {
            Some(n) => format!("{} [{n}]", self.text),
            None => self.text.clone(),
        }
    }
}

#[derive(Default)]
struct Recent(Vec<Line>);

impl Recent {
    fn add(&mut self, line: Line) {
        self.0.retain(|x| x.text != line.text);
        if self.0.len() == 6 {
            self.0.remove(0);
        }
        self.0.push(line);
    }
}

/// A streaming selection of source excerpts. Memory is bounded independently of log length.
#[derive(Default)]
pub struct Evidence {
    position: u64,
    first: Option<Line>,
    last: Option<Line>,
    outcome: Option<Line>,
    failures: Recent,
    actions: Recent,
    changes: Recent,
    headlines: Recent,
}

impl Evidence {
    /// Adds a source in conversation order. A tag is emitted only for cited drafts.
    pub fn push(&mut self, text: &str, tag: Option<u32>, flagged_error: bool) {
        let mut first = true;
        let mut last = None;
        for raw in text.lines() {
            let raw = raw.rsplit('\r').next().unwrap_or(raw).trim();
            if raw.is_empty() {
                continue;
            }
            if last == Some(raw) {
                continue;
            }
            self.position += 1;
            let cleaned = ANSI.replace_all(raw, "");
            let line = cleaned.trim();
            if line.is_empty() {
                continue;
            }
            let signal = crate::ecc::outcome::line_outcome(line);
            let failure = signal == Some(false) || first && flagged_error;
            let action = is_action(line);
            let change = is_change(line);
            last = Some(raw);
            if first || signal.is_some() || action || change {
                let item = Line {
                    at: self.position,
                    tag,
                    text: excerpt(line),
                };
                if first {
                    self.first.get_or_insert_with(|| item.clone());
                    self.headlines.add(item.clone());
                }
                if signal.is_some() || failure {
                    self.outcome = Some(item.clone());
                }
                if failure {
                    self.failures.add(item.clone());
                }
                if action {
                    self.actions.add(item.clone());
                }
                if change {
                    self.changes.add(item);
                }
            }
            first = false;
        }
        if let Some(line) = last {
            self.last = Some(Line {
                at: self.position,
                tag,
                text: excerpt(ANSI.replace_all(line, "").trim()),
            });
        }
    }

    pub(crate) fn has_outcome(&self) -> bool {
        self.outcome.is_some()
    }

    /// Select by importance, then present in source order. Measure the complete
    /// string, since joining lines can change both BPE and heuristic counts.
    pub fn render(&self, budget: u64, estimator: &dyn TokenEstimator) -> String {
        self.render_with_reserve(budget, estimator, 0)
    }

    /// A test outcome and its diagnostic have first claim. Optional detail
    /// competes with the cost of earlier evidence in the same prompt.
    pub(crate) fn render_with_reserve(
        &self,
        budget: u64,
        estimator: &dyn TokenEstimator,
        reserve: u64,
    ) -> String {
        if budget == 0 {
            return String::new();
        }
        let mut candidates = Vec::new();
        candidates.extend(self.outcome.iter());
        // A terminal exit code and its diagnostic are often on different lines.
        candidates.extend(self.failures.0.iter().rev().find(|line| {
            self.outcome
                .as_ref()
                .is_none_or(|outcome| outcome.at != line.at)
        }));
        let required = candidates.len();
        candidates.extend(self.actions.0.last());
        candidates.extend(self.first.iter());
        candidates.extend(self.changes.0.last());
        candidates.extend(self.last.iter());
        for i in 0..6 {
            for group in [
                &self.failures,
                &self.actions,
                &self.changes,
                &self.headlines,
            ] {
                candidates.extend(group.0.iter().rev().nth(i));
            }
        }
        let mut kept: Vec<&Line> = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        let mut best = String::new();
        for (rank, line) in candidates.into_iter().enumerate() {
            if kept.len() == 12 {
                break;
            }
            if !seen.insert(line.text.as_str()) {
                continue;
            }
            let idx = kept.partition_point(|l| l.at < line.at);
            kept.insert(idx, line);
            let raw_lines: Vec<String> = kept.iter().map(|l| l.render()).collect();
            let packed_lines = pack_evidence_lines(&kept, &raw_lines);
            let rendered = packed_lines.join("\n");
            let limit = if rank < required {
                budget
            } else {
                budget.saturating_sub(reserve)
            };
            if estimator.estimate(&rendered).estimated <= limit {
                best = rendered;
            } else {
                kept.remove(idx);
            }
        }
        best
    }
}

fn pack_evidence_lines(kept: &[&Line], rendered: &[String]) -> Vec<String> {
    if rendered.len() <= 1 {
        return rendered.to_vec();
    }
    // Only run overlap-graph merging across adjacent lines carrying the same citation tag
    // so provenance tags `[n]` remain strictly bound to their originating excerpt.
    let mut merged: Vec<String> = Vec::with_capacity(rendered.len());
    let mut group_start = 0usize;
    while group_start < rendered.len() {
        let tag = kept[group_start].tag;
        let mut group_end = group_start + 1;
        while group_end < rendered.len() && kept[group_end].tag == tag {
            group_end += 1;
        }
        let slice = &rendered[group_start..group_end];
        if slice.len() == 1 {
            merged.push(slice[0].clone());
        } else {
            let texts: Vec<&str> = kept[group_start..group_end]
                .iter()
                .map(|l| l.text.as_str())
                .collect();
            let raw_owned: Vec<String> = texts.iter().map(|s| (*s).to_owned()).collect();
            let overlaps_merged = crate::packing::merge_overlapping_lines(&raw_owned, 12);
            let refs: Vec<&str> = overlaps_merged.iter().map(String::as_str).collect();
            let folded =
                crate::packing::fold_periodic_lines(&refs, crate::packing::MAX_FOLD_PERIOD);
            for line in folded {
                match tag {
                    Some(n) => merged.push(format!("{line} [{n}]")),
                    None => merged.push(line),
                }
            }
        }
        group_start = group_end;
    }
    merged
}

fn excerpt(line: &str) -> String {
    if line.chars().nth(200).is_none() {
        return line.to_owned();
    }
    let tail = line.char_indices().rev().nth(59).unwrap().0;
    format!("{}{}", clip_chars(line, 130), &line[tail..])
}

/// Build a tagged draft or an untagged archive excerpt from the same source set.
pub fn summarize(
    atoms: &[TaggedAtom],
    cited: bool,
    budget: u64,
    estimator: &dyn TokenEstimator,
) -> String {
    let mut evidence = Evidence::default();
    for item in atoms {
        evidence.push(&item.atom.text, cited.then_some(item.tag_index), false);
    }
    evidence.render(budget, estimator)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DefaultHeuristicEstimator;

    #[test]
    fn noise_does_not_displace_late_outcomes_actions_or_edits() {
        let mut e = Evidence::default();
        e.push("Goal: preserve the public API", Some(1), false);
        for n in 2..60 {
            e.push(&format!("progress {n}"), Some(n), false);
        }
        e.push(
            "Compiling\n\x1b[31merror[E0425]: missing name\x1b[0m\nexit=101",
            Some(60),
            false,
        );
        e.push(
            "Modified: src/lib.rs\nNext: verify the fallback",
            Some(61),
            false,
        );
        e.push(
            "test result: ok. 12 passed; 0 failed\nexit=0",
            Some(62),
            false,
        );
        let s = e.render(140, &DefaultHeuristicEstimator);
        for needle in [
            "Goal:",
            "error[E0425]: missing name [60]",
            "src/lib.rs [61]",
            "Next:",
            "exit=0 [62]",
        ] {
            assert!(s.contains(needle), "{s}");
        }
        assert!(s.find("error").unwrap() < s.find("exit=0").unwrap());
        for limit in [0, 1, 10, 75, 140] {
            assert!(
                DefaultHeuristicEstimator
                    .estimate(&e.render(limit, &DefaultHeuristicEstimator))
                    .estimated
                    <= limit
            );
        }
    }
}
