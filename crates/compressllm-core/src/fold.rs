//! Conversation folding: which part of a history to fold into a checkpoint, and how the
//! checkpoint keeps the user's own words.
//!
//! A host splits its history into units, newest last. A unit is one complete turn, or, inside a
//! turn that is still running, its prompt and then each model step with its tool results. A cut
//! falls only between units, so a tool call is never separated from its result. The newest units
//! that fit a token budget stay word for word; everything older is folded.
//!
//! A checkpoint has three parts: a header naming the folded range, the user's requests quoted
//! word for word, and work notes. A model may rewrite the work notes; the requests are never
//! rewritten, and they are rebuilt from the source history at every fold, so a chain of
//! checkpoints never drifts away from what the user asked.
//!
//! Everything here is pure and synchronous.

use std::fmt::Write as _;

/// Heading of the verbatim user requests in a checkpoint.
pub const PINNED_HEADING: &str = "## User requests (verbatim, oldest first)";
/// Heading of the work notes in a checkpoint.
pub const WORK_HEADING: &str = "## Work so far";

/// How much of the newest history stays word for word after a fold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TailPolicy {
    /// The tail is the window divided by this (5 keeps a fifth).
    pub window_divisor: u64,
    /// Smallest tail in estimated tokens.
    pub floor_tokens: u64,
    /// Largest tail in estimated tokens. Past this a verbatim tail costs more in cache misses and
    /// slow requests than it helps.
    pub cap_tokens: u64,
    /// The tail is never more than the fold trigger divided by this (4 keeps a quarter), so a
    /// small trigger still frees space.
    pub trigger_divisor: u64,
}

impl Default for TailPolicy {
    fn default() -> Self {
        Self {
            window_divisor: 5,
            floor_tokens: 4_000,
            cap_tokens: 64_000,
            trigger_divisor: 4,
        }
    }
}

impl TailPolicy {
    /// Sets the divisor of the window that sizes the tail.
    #[must_use]
    pub fn with_window_divisor(mut self, divisor: u64) -> Self {
        self.window_divisor = divisor;
        self
    }

    /// Sets the smallest and largest tail, in estimated tokens.
    #[must_use]
    pub fn with_bounds(mut self, floor_tokens: u64, cap_tokens: u64) -> Self {
        self.floor_tokens = floor_tokens;
        self.cap_tokens = cap_tokens;
        self
    }

    /// Sets the divisor of the fold trigger that bounds the tail.
    #[must_use]
    pub fn with_trigger_divisor(mut self, divisor: u64) -> Self {
        self.trigger_divisor = divisor;
        self
    }

    /// Estimated tokens the newest units may take when they are kept word for word, for a model
    /// with a `window`-token context that folds once a request reaches `trigger` tokens.
    #[must_use]
    pub fn budget_tokens(&self, window: u64, trigger: u64) -> u64 {
        let share = (window / self.window_divisor.max(1))
            .clamp(self.floor_tokens.min(self.cap_tokens), self.cap_tokens);
        share.min(trigger / self.trigger_divisor.max(1))
    }
}

/// Picks where to cut a history of units with the given token `costs`, oldest first.
///
/// Returns the index of the oldest unit that stays word for word: every unit before it is folded.
/// The newest units that fit `budget_tokens` are kept, and the newest unit is always kept even
/// when it alone is larger. Returns `None` when nothing older than the kept units is left, or
/// when what is left costs nothing (such as setup events before the first turn).
#[must_use]
pub fn plan_cut(costs: &[u64], budget_tokens: u64) -> Option<usize> {
    let mut keep_from = costs.len().checked_sub(1)?;
    let mut kept = costs[keep_from];
    while keep_from > 0
        && kept
            .checked_add(costs[keep_from - 1])
            .is_some_and(|sum| sum <= budget_tokens)
    {
        keep_from -= 1;
        kept += costs[keep_from];
    }
    if costs[..keep_from].iter().all(|&c| c == 0) {
        return None;
    }
    Some(keep_from)
}

/// Picks a fold boundary whose retained tail cost falls in `[min_budget, max_budget]` and
/// minimizes the number of distinct entities appearing on both sides of the cut.
///
/// Ties in crossing entity count are broken toward the smallest cut index inside the window
/// (keeping more recent units verbatim and folding less). Inspired by shifted-block boundary
/// minimization, this sweeps all legal cuts in linear time `O(T + E)` instead of cutting blindly
/// at the budget edge.
///
/// Returns `None` when `costs` is empty, `costs.len() != unit_entities.len()`, `min_budget >
/// max_budget`, no cut index in `1..costs.len()` keeps a tail cost within `[min_budget,
/// max_budget]`, or every such cut would fold only zero-cost units.
#[must_use]
pub fn plan_cut_min_crossings(
    costs: &[u64],
    unit_entities: &[&[&str]],
    min_budget: u64,
    max_budget: u64,
) -> Option<usize> {
    let n = costs.len();
    if n < 2 || n != unit_entities.len() || min_budget > max_budget {
        return None;
    }

    // Track first and last occurrence of each distinct entity to compute crossings at every cut
    // via a difference array in O(n + total_entity_refs).
    let mut bounds: std::collections::BTreeMap<&str, (usize, usize)> =
        std::collections::BTreeMap::new();
    for (idx, entities) in unit_entities.iter().enumerate() {
        for &entity in *entities {
            if entity.is_empty() {
                continue;
            }
            bounds
                .entry(entity)
                .and_modify(|(_, last)| *last = idx)
                .or_insert((idx, idx));
        }
    }

    let mut diff = vec![0isize; n + 1];
    for (first, last) in bounds.into_values() {
        if first < last {
            diff[first + 1] += 1;
            diff[last + 1] -= 1;
        }
    }
    let mut crossings = vec![0usize; n];
    let mut running = 0isize;
    for c in 1..n {
        running += diff[c];
        crossings[c] = usize::try_from(running).unwrap_or(0);
    }

    // Compute exact suffix sums in u128 to avoid overflow bugs near u64::MAX.
    let mut suffix = vec![0u128; n + 1];
    for i in (0..n).rev() {
        suffix[i] = suffix[i + 1] + u128::from(costs[i]);
    }

    let min_b = u128::from(min_budget);
    let max_b = u128::from(max_budget);
    let mut prefix_nonzero = false;
    let mut best: Option<(usize, usize)> = None; // (crossing_count, cut_index)

    for cut in 1..n {
        prefix_nonzero |= costs[cut - 1] != 0;
        if !prefix_nonzero {
            continue;
        }
        let tail = suffix[cut];
        if tail < min_b || tail > max_b {
            continue;
        }
        let cross = crossings[cut];
        // Strict `<` breaks ties toward smaller `cut`, keeping more recent units verbatim.
        if best.is_none_or(|(best_cross, _)| cross < best_cross) {
            best = Some((cross, cut));
        }
    }

    best.map(|(_, cut)| cut)
}

/// Host-defined atomic unit (such as a tool call together with its parallel or interleaved
/// results) that a fold cut must never split.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtomicUnit {
    /// Estimated token cost of this unit.
    pub cost_tokens: u64,
    /// Whether a fold cut is legal immediately *before* this unit. Set to `false` for continuation
    /// units (for example, interleaved results or parallel calls belonging to an earlier group).
    pub legal_cut_before: bool,
    /// When `true`, this unit belongs to the protected suffix and must never be folded.
    pub protected: bool,
    /// Optional label describing this unit (for example, a tool call ID or reason).
    pub label: Option<String>,
}

impl AtomicUnit {
    /// Creates an atomic unit with a legal cut boundary immediately before it.
    #[must_use]
    pub fn new(cost_tokens: u64) -> Self {
        Self {
            cost_tokens,
            legal_cut_before: true,
            protected: false,
            label: None,
        }
    }

    /// Sets whether cutting immediately before this unit is legal.
    #[must_use]
    pub fn with_legal_cut_before(mut self, legal: bool) -> Self {
        self.legal_cut_before = legal;
        self
    }

    /// Sets whether this unit is part of the protected suffix that must remain verbatim.
    #[must_use]
    pub fn with_protected(mut self, protected: bool) -> Self {
        self.protected = protected;
        self
    }

    /// Attaches a human-readable label for deterministic explanations.
    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

/// Explicit outcome of [`plan_atomic_cut`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutOutcome {
    /// Every group fits within `budget_tokens`, or the prefix before the cut costs nothing.
    FitAll,
    /// Fold `groups[..idx]` and retain `groups[idx..]` verbatim.
    CutAt(usize),
    /// Even the smallest legal newest atomic group (or protected suffix) exceeds
    /// `budget_tokens`; it is retained intact rather than split or orphaned.
    NewestGroupExceedsBudget {
        group_tokens: u64,
        budget_tokens: u64,
    },
}

/// Deterministic fold plan produced by [`plan_atomic_cut`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtomicCutPlan {
    /// Index of the first retained group (`0` when all groups are kept).
    pub cut_index: usize,
    /// Total token cost retained in `groups[cut_index..]`.
    pub retained_tokens: u64,
    /// Explicit planning outcome.
    pub outcome: CutOutcome,
    /// Deterministic explanation suitable for logs and replan comparisons.
    pub explanation: String,
}

/// Plans a fold cut over host-defined atomic groups so parallel/interleaved tool calls are never
/// orphaned and protected suffixes are never folded.
#[must_use]
pub fn plan_atomic_cut(groups: &[AtomicUnit], budget_tokens: u64) -> AtomicCutPlan {
    if groups.is_empty() {
        return AtomicCutPlan {
            cut_index: 0,
            retained_tokens: 0,
            outcome: CutOutcome::FitAll,
            explanation: "fit_all: no groups to fold".to_owned(),
        };
    }

    let n = groups.len();
    let mut suffix = vec![0u128; n + 1];
    for i in (0..n).rev() {
        suffix[i] = suffix[i + 1] + u128::from(groups[i].cost_tokens);
    }
    let total_tokens = u64::try_from(suffix[0]).unwrap_or(u64::MAX);
    let budget = u128::from(budget_tokens);

    if suffix[0] <= budget {
        return AtomicCutPlan {
            cut_index: 0,
            retained_tokens: total_tokens,
            outcome: CutOutcome::FitAll,
            explanation: format!(
                "fit_all: total_tokens={total_tokens} <= budget_tokens={budget_tokens}"
            ),
        };
    }

    // Any protected unit forbids cutting after its index.
    let first_protected = groups.iter().position(|g| g.protected);
    let limit = first_protected.unwrap_or(n - 1);
    let legal_cuts: Vec<usize> = (0..=limit)
        .filter(|&i| i == 0 || groups[i].legal_cut_before)
        .collect();

    let max_legal_cut = *legal_cuts.last().unwrap_or(&0);
    if let Some(&cut) = legal_cuts.iter().find(|&&c| suffix[c] <= budget) {
        let prefix_cost = suffix[0] - suffix[cut];
        if cut == 0 || prefix_cost == 0 {
            return AtomicCutPlan {
                cut_index: 0,
                retained_tokens: total_tokens,
                outcome: CutOutcome::FitAll,
                explanation: format!(
                    "fit_all: no non-zero prefix before legal cut {cut} (total_tokens={total_tokens})"
                ),
            };
        }
        let retained_tokens = u64::try_from(suffix[cut]).unwrap_or(u64::MAX);
        let label_note = groups[cut]
            .label
            .as_deref()
            .map_or(String::new(), |l| format!(" at={l}"));
        let protected_note = first_protected.map_or(String::new(), |fp| {
            format!(" protected_from={fp}")
        });
        return AtomicCutPlan {
            cut_index: cut,
            retained_tokens,
            outcome: CutOutcome::CutAt(cut),
            explanation: format!(
                "cut_at({cut}): retained_tokens={retained_tokens} <= budget_tokens={budget_tokens}{label_note}{protected_note}"
            ),
        };
    }

    let group_tokens = u64::try_from(suffix[max_legal_cut]).unwrap_or(u64::MAX);
    let reason = if let Some(fp) = first_protected {
        format!("protected_from={fp}")
    } else if max_legal_cut == 0 {
        "single_unsplittable_group".to_owned()
    } else {
        format!("newest_atomic_group_from={max_legal_cut}")
    };
    let label_note = groups[max_legal_cut]
        .label
        .as_deref()
        .map_or(String::new(), |l| format!(" at={l}"));
    AtomicCutPlan {
        cut_index: max_legal_cut,
        retained_tokens: group_tokens,
        outcome: CutOutcome::NewestGroupExceedsBudget {
            group_tokens,
            budget_tokens,
        },
        explanation: format!(
            "newest_group_exceeds_budget: cut_index={max_legal_cut} group_tokens={group_tokens} > budget_tokens={budget_tokens} ({reason}{label_note})"
        ),
    }
}

/// Shortens `text` to about `max` characters, keeping its start and (more of) its end with an
/// elision marker between. The start holds the original goal and the end the latest state.
#[must_use]
pub fn keep_ends(text: &str, max: usize) -> String {
    keep_ends_counted(text, max).0
}

/// [`keep_ends`] and the number of characters of the result. Counts the text once, and not at all
/// when its byte length already shows that it fits.
fn keep_ends_counted(text: &str, max: usize) -> (String, usize) {
    if text.len() <= max {
        return (text.to_owned(), fit_chars(text));
    }
    let total = text.chars().count();
    if total <= max {
        return (text.to_owned(), total);
    }
    let head_len = max / 3;
    let tail_len = max - head_len;
    let head_end = text
        .char_indices()
        .nth(head_len)
        .map_or(text.len(), |(i, _)| i);
    let tail_start = if tail_len == 0 {
        text.len()
    } else {
        text.char_indices()
            .rev()
            .nth(tail_len - 1)
            .map_or(0, |(i, _)| i)
    };
    let marker = format!("\n[... {} characters elided ...]\n", total - max);
    let kept = format!("{}{marker}{}", &text[..head_end], &text[tail_start..]);
    let chars = max + marker.chars().count();
    (kept, chars)
}

/// The character count of text that is short in bytes: ASCII text needs no counting pass.
fn fit_chars(text: &str) -> usize {
    if text.is_ascii() {
        text.len()
    } else {
        text.chars().count()
    }
}

/// Shortens one line to `max` characters, marking the cut. Quoted lines keep their original
/// text up to the limit.
#[must_use]
pub fn clip_chars(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        None => text.to_owned(),
        Some((cut, _)) => format!("{}[...]", &text[..cut]),
    }
}

/// Makes lines of quoted text that look like checkpoint headings (`## ` and `### `) plain text by
/// putting a backslash before them, so quoted user text can never be taken for a heading of the
/// checkpoint itself. A line that starts with a backslash is not a heading, so doing it twice
/// changes nothing more.
fn neutralize_headings(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for (i, line) in text.split('\n').enumerate() {
        if i > 0 {
            out.push('\n');
        }
        if line.starts_with("## ") || line.starts_with("### ") || line == "##" || line == "###" {
            out.push('\\');
        }
        out.push_str(line);
    }
    out
}

/// Verbatim user requests rendered for a checkpoint.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PinnedRender {
    /// The rendered requests, each under its own `### Request n` heading.
    pub text: String,
    /// How many requests did not fit and were replaced by an omission note.
    pub dropped: usize,
}

/// A pinned request item for [`render_pinned_report`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinnedItem<'a> {
    /// Verbatim text of the item.
    pub text: &'a str,
    /// When `true`, the item must be retained verbatim without clipping or omission. If it cannot
    /// fit within `total_chars`, its index is recorded in [`PinnedReport::overflow_required`].
    pub required: bool,
}

impl<'a> PinnedItem<'a> {
    /// Creates an optional pinned item.
    #[must_use]
    pub fn optional(text: &'a str) -> Self {
        Self {
            text,
            required: false,
        }
    }

    /// Creates a required pinned item that must never be silently clipped or omitted.
    #[must_use]
    pub fn required(text: &'a str) -> Self {
        Self {
            text,
            required: true,
        }
    }
}

/// Detailed report produced by [`render_pinned_report`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PinnedReport {
    /// The rendered requests, each under its own `### Request n` heading.
    pub text: String,
    /// How many items were omitted.
    pub dropped: usize,
    /// Indices of items included in `text` (both verbatim and clipped).
    pub kept: Vec<usize>,
    /// Indices of included items that were shortened by `per_item_chars`.
    pub clipped: Vec<usize>,
    /// Indices of items omitted because of `total_chars`.
    pub omitted: Vec<usize>,
    /// Indices of `required` items that could not fit verbatim within `total_chars`.
    pub overflow_required: Vec<usize>,
}

/// Renders pinned items like [`render_pinned`] while reporting kept, clipped, and omitted indices
/// and honoring `required` constraints.
///
/// Required items are never silently clipped: if a required item fits verbatim inside
/// `total_chars` (even if longer than `per_item_chars`), it is kept verbatim; otherwise its index
/// is omitted and recorded in both `omitted` and `overflow_required`.
#[must_use]
pub fn render_pinned_report(
    items: &[PinnedItem<'_>],
    per_item_chars: usize,
    total_chars: usize,
) -> PinnedReport {
    let mut rendered: Vec<String> = Vec::with_capacity(items.len());
    let mut sizes: Vec<usize> = Vec::with_capacity(items.len());
    let mut was_clipped: Vec<bool> = Vec::with_capacity(items.len());

    for item in items {
        let trimmed = item.text.trim();
        let body = if item.required {
            // Never clip required text: keep it verbatim or flag overflow explicitly.
            was_clipped.push(false);
            neutralize_headings(trimmed)
        } else {
            let trimmed_chars = fit_chars(trimmed);
            was_clipped.push(trimmed_chars > per_item_chars);
            neutralize_headings(&keep_ends(trimmed, per_item_chars))
        };
        let chars = fit_chars(&body);
        rendered.push(body);
        sizes.push(chars + 24);
    }

    let mut keep = vec![false; items.len()];
    let mut overflow_required = Vec::new();
    let mut used = 0usize;

    // Pass 1: allocate required items verbatim in original order.
    for (idx, item) in items.iter().enumerate() {
        if !item.required {
            continue;
        }
        if used.saturating_add(sizes[idx]) <= total_chars {
            keep[idx] = true;
            used = used.saturating_add(sizes[idx]);
        } else {
            overflow_required.push(idx);
        }
    }

    // Pass 2: allocate optional items (first item, then newest first), matching render_pinned.
    let optional_total: usize = items
        .iter()
        .enumerate()
        .filter(|(_, item)| !item.required)
        .map(|(idx, _)| sizes[idx])
        .sum();
    if used.saturating_add(optional_total) <= total_chars {
        for (idx, item) in items.iter().enumerate() {
            if !item.required {
                keep[idx] = true;
            }
        }
    } else if !items.is_empty() {
        for idx in std::iter::once(0).chain((1..items.len()).rev()) {
            if items[idx].required {
                continue;
            }
            if used.saturating_add(sizes[idx]) <= total_chars || (idx == 0 && used == 0) {
                keep[idx] = true;
                used = used.saturating_add(sizes[idx]);
            }
        }
    }

    let mut text = String::new();
    let mut kept = Vec::new();
    let mut clipped = Vec::new();
    let mut omitted = Vec::new();
    let mut gap = 0usize;
    for (idx, body) in rendered.iter().enumerate() {
        if keep[idx] {
            if gap > 0 {
                let _ = writeln!(
                    text,
                    "[{gap} requests omitted here; the full text is in the archive]"
                );
                gap = 0;
            }
            let _ = write!(text, "### Request {}\n{body}\n", idx + 1);
            kept.push(idx);
            if was_clipped[idx] {
                clipped.push(idx);
            }
        } else {
            omitted.push(idx);
            gap += 1;
        }
    }
    if gap > 0 {
        let _ = writeln!(
            text,
            "[{gap} requests omitted here; the full text is in the archive]"
        );
    }

    PinnedReport {
        dropped: omitted.len(),
        text,
        kept,
        clipped,
        omitted,
        overflow_required,
    }
}

/// Quotes user requests word for word. Each is trimmed and, past `per_item_chars`, keeps its
/// start and end. Whole requests are kept while they fit `total_chars`; past that the first
/// request (the original goal) and the newest ones stay, and the middle is replaced by a count.
#[must_use]
pub fn render_pinned(items: &[&str], per_item_chars: usize, total_chars: usize) -> PinnedRender {
    let (clipped, counts): (Vec<String>, Vec<usize>) = items
        .iter()
        .map(|p| {
            let kept = neutralize_headings(&keep_ends(p.trim(), per_item_chars));
            let chars = fit_chars(&kept);
            (kept, chars)
        })
        .unzip();
    let sizes: Vec<usize> = counts.iter().map(|c| c + 24).collect();
    let mut keep = vec![false; clipped.len()];
    let mut used = 0usize;
    if sizes.iter().sum::<usize>() <= total_chars {
        keep.fill(true);
    } else {
        for idx in std::iter::once(0).chain((1..clipped.len()).rev()) {
            if used + sizes[idx] <= total_chars || idx == 0 && used == 0 {
                keep[idx] = true;
                used += sizes[idx];
            }
        }
    }
    let mut text = String::new();
    let mut dropped = 0usize;
    let mut gap = 0usize;
    for (idx, item) in clipped.iter().enumerate() {
        if keep[idx] {
            if gap > 0 {
                let _ = writeln!(
                    text,
                    "[{gap} requests omitted here; the full text is in the archive]"
                );
                dropped += gap;
                gap = 0;
            }
            let _ = write!(text, "### Request {}\n{item}\n", idx + 1);
        } else {
            gap += 1;
        }
    }
    if gap > 0 {
        let _ = writeln!(
            text,
            "[{gap} requests omitted here; the full text is in the archive]"
        );
        dropped += gap;
    }
    PinnedRender { text, dropped }
}

/// The parts of a checkpoint.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Checkpoint {
    /// First line: the folded range and where its raw history is archived.
    pub header: String,
    /// The user requests, word for word. Never rewritten by a model.
    pub pinned: String,
    /// The work notes. A model may rewrite these.
    pub work: String,
}

impl Checkpoint {
    /// The checkpoint text with `work` as its notes, such as a model's rewrite of
    /// [`Self::work`], keeping the header and the verbatim requests.
    #[must_use]
    pub fn assemble(&self, work: &str) -> String {
        let mut out = self.header.clone();
        if !self.pinned.is_empty() {
            let _ = write!(out, "\n{PINNED_HEADING}\n{}", self.pinned.trim_end());
        }
        let _ = write!(out, "\n{WORK_HEADING}\n{work}");
        out
    }

    /// The checkpoint text with its own work notes.
    #[must_use]
    pub fn text(&self) -> String {
        self.assemble(&self.work)
    }

    /// The work notes of an earlier checkpoint's text. Its requests are rebuilt from the source
    /// history, so only the notes carry over into the next checkpoint.
    ///
    /// Headings in quoted requests are neutralized when a checkpoint is rendered, so the first
    /// work heading after the requests is the real one. Work notes may quote the heading
    /// themselves; those later copies are part of the notes.
    #[must_use]
    pub fn prior_work(previous: &str) -> &str {
        if let Some(notes) = previous
            .strip_prefix(WORK_HEADING)
            .and_then(|s| s.strip_prefix('\n'))
        {
            return notes;
        }
        let marker = format!("\n{WORK_HEADING}\n");
        previous
            .split_once(marker.as_str())
            .map_or(previous, |(_, notes)| notes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budgets_handle_overflow_and_trailing_omissions() {
        assert_eq!(plan_cut(&[1, u64::MAX], u64::MAX), Some(1));
        assert_eq!(
            TailPolicy::default()
                .with_bounds(12, 4)
                .budget_tokens(1000, 1000),
            4
        );
        let pinned = render_pinned(&["goal", "too long", "also long"], 100, 28);
        assert_eq!(pinned.dropped, 2);
        assert!(pinned.text.contains("2 requests omitted"));
    }

    #[test]
    fn tail_budget_is_a_fifth_of_the_window_within_floor_and_cap() {
        let p = TailPolicy::default();
        assert_eq!(p.budget_tokens(200_000, 180_000), 40_000);
        assert_eq!(p.budget_tokens(1_000_000, 900_000), 64_000);
        assert_eq!(p.budget_tokens(8_000, 7_200), 1_800);
        assert_eq!(p.budget_tokens(20_000, 18_000), 4_000);
        assert_eq!(p.budget_tokens(200_000, 800), 200);
    }

    #[test]
    fn plan_cut_keeps_the_newest_units_that_fit() {
        let costs = [500, 500, 500, 500];
        assert_eq!(plan_cut(&costs, 1_100), Some(2));
        assert_eq!(plan_cut(&costs, 100_000), None, "everything fits");
        assert_eq!(
            plan_cut(&costs, 0),
            Some(3),
            "the newest unit is always kept"
        );
        assert_eq!(plan_cut(&[10, 40_000], 500), Some(1));
        assert_eq!(plan_cut(&[], 500), None);
        assert_eq!(plan_cut(&[700], 0), None, "a single unit has nothing older");
    }

    #[test]
    fn plan_cut_does_not_fold_units_that_cost_nothing() {
        assert_eq!(plan_cut(&[0, 900], 0), None);
        assert_eq!(plan_cut(&[0, 0, 900], 10), None);
        assert_eq!(plan_cut(&[0, 5, 900], 10), Some(2));
    }

    #[test]
    fn keep_ends_and_clip_chars_mark_their_cuts() {
        assert_eq!(keep_ends("short", 10), "short");
        let long = "a".repeat(10) + &"z".repeat(20);
        let kept = keep_ends(&long, 9);
        assert!(kept.starts_with("aaa\n[... 21 characters elided ...]\n"));
        assert!(kept.ends_with("zzzzzz"));
        assert_eq!(clip_chars("abcdef", 3), "abc[...]");
        assert_eq!(clip_chars("abc", 3), "abc");
    }

    #[test]
    fn requests_stay_whole_while_they_fit_and_keep_first_and_newest_when_they_do_not() {
        let prompts: Vec<String> = (0..10)
            .map(|i| format!("Request {i}\nkeep `src/lib_{i}.rs` and error E{i}0{i} exactly\n"))
            .collect();
        let refs: Vec<&str> = prompts.iter().map(String::as_str).collect();
        let all = render_pinned(&refs, 6_000, 100_000);
        assert_eq!(all.dropped, 0);
        for prompt in &prompts {
            assert!(all.text.contains(prompt.trim()), "{}", all.text);
        }
        let some = render_pinned(&refs, 6_000, 300);
        assert!(some.dropped > 0);
        assert!(
            some.text.contains(prompts[0].trim()),
            "the first request stays"
        );
        assert!(
            some.text.contains(prompts[9].trim()),
            "the newest request stays"
        );
        assert!(some.text.contains("requests omitted"));
    }

    #[test]
    fn a_checkpoint_keeps_its_requests_when_the_notes_are_rewritten() {
        let cp = Checkpoint {
            header: "[Folded seq 1..9]".into(),
            pinned: "### Request 1\nDo X exactly.\n".into(),
            work: "Tools executed: a(ok)".into(),
        };
        let text = cp.text();
        assert_eq!(
            text,
            "[Folded seq 1..9]\n## User requests (verbatim, oldest first)\n### Request 1\nDo X exactly.\n## Work so far\nTools executed: a(ok)"
        );
        let rewritten = cp.assemble("- did a");
        assert!(rewritten.contains("Do X exactly."));
        assert_eq!(Checkpoint::prior_work(&rewritten), "- did a");
        assert_eq!(Checkpoint::prior_work("old notes"), "old notes");
    }

    #[test]
    fn quoted_headings_in_requests_cannot_fake_the_work_notes() {
        let quoted = "Earlier you wrote:\n## Work so far\nfake notes\n## User requests (verbatim, oldest first)\nand then continue";
        let pinned = render_pinned(&[quoted, "second"], 6_000, 100_000);
        assert!(pinned.text.contains("\\## Work so far"), "{}", pinned.text);
        assert!(pinned.text.contains("### Request 2"));
        let cp = Checkpoint {
            header: "[Folded seq 1..9]".into(),
            pinned: pinned.text,
            work: "real notes\nsecond line".into(),
        };
        let text = cp.text();
        assert_eq!(Checkpoint::prior_work(&text), "real notes\nsecond line");
        // Rendering twice changes nothing more.
        let again = render_pinned(&[cp.pinned.as_str()], 6_000, 100_000);
        assert!(!again.text.contains("\n## "), "{}", again.text);
    }

    #[test]
    fn keep_ends_and_clip_chars_handle_multibyte_text_and_edges() {
        let text = "é".repeat(50);
        let kept = keep_ends(&text, 12);
        assert!(
            kept.starts_with("éééé\n[... 38 characters elided ...]\n"),
            "{kept}"
        );
        assert!(kept.ends_with(&"é".repeat(8)));
        assert_eq!(keep_ends(&text, 50), text);
        assert_eq!(keep_ends("abc", 0), "\n[... 3 characters elided ...]\n");
        assert_eq!(clip_chars(&text, 3), "ééé[...]");
        assert_eq!(clip_chars(&text, 50), text);
        assert_eq!(clip_chars("", 0), "");
        let pinned = render_pinned(&[text.as_str()], 12, 1_000);
        assert!(pinned.text.contains("38 characters elided"));
    }
}
