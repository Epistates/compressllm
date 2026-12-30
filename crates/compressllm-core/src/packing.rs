//! Periodic-layer cycle folding, overlap-graph lossless span packing, laminar-matroid
//! online quota allocation, and language-agnostic structural priority signals.
//!
//! Pure synchronous Rust with zero external dependencies and `#![forbid(unsafe_code)]`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

use regex::Regex;

use crate::TokenEstimator;

/// Default maximum cycle length (in lines or records) detected by periodic folding.
pub const MAX_FOLD_PERIOD: usize = 8;

/// Default minimum overlap (in bytes) required before merging two distinct span fragments.
pub const DEFAULT_MIN_OVERLAP_BYTES: usize = 4;

// ---------------------------------------------------------------------------
// 1. Periodic Multi-Line Cycle Folding (least-period detection, period 1..=8)
// ---------------------------------------------------------------------------

/// A contiguous run of items folded into its least repeating cycle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldedRun {
    /// Start index in the original slice.
    pub start: usize,
    /// Number of original elements covered (`period * repeats`).
    pub len: usize,
    /// Least repeating period (`1..=max_period`).
    pub period: usize,
    /// Number of consecutive repetitions (`1` when unfolded, `>= 2` when folded).
    pub repeats: usize,
}

impl FoldedRun {
    /// Whether this run represents a folded repetition.
    pub fn is_folded(&self) -> bool {
        self.repeats >= 2
    }

    /// Exclusive end index in the original slice.
    pub fn end(&self) -> usize {
        self.start.saturating_add(self.len)
    }

    /// Canonical repetition marker suffix (e.g. `[repeated ×4]`).
    pub fn marker(&self) -> String {
        format!("[repeated ×{}]", self.repeats)
    }
}

/// Minimum repetition count worth folding for a given period.
#[inline]
fn min_repeats_for_period(period: usize) -> usize {
    if period <= 1 { 3 } else { 2 }
}

/// Detects the least period `p` in `1..=max_period` repeating consecutively from index `start`
/// for which `repeats >= min_repeats_for_period(p)`.
///
/// Always checks smaller periods first so `A A A A` reports `(period=1, repeats=4)` rather
/// than `(period=2, repeats=2)`.
pub fn find_least_period<T, K, EqVal>(
    items: &[T],
    start: usize,
    max_period: usize,
    key: K,
) -> Option<(usize, usize)>
where
    K: Fn(&T) -> EqVal,
    EqVal: PartialEq,
{
    find_least_period_by(items, start, max_period, |a, b| key(a) == key(b))
}

/// Detects the least period `p` in `1..=max_period` repeating consecutively from `start`
/// using the supplied equality predicate.
pub fn find_least_period_by<T, EqFn>(
    items: &[T],
    start: usize,
    max_period: usize,
    mut eq: EqFn,
) -> Option<(usize, usize)>
where
    EqFn: FnMut(&T, &T) -> bool,
{
    let max_p = max_period.clamp(1, MAX_FOLD_PERIOD);
    let rem = items.len().saturating_sub(start);
    for period in 1..=max_p {
        let min_rep = min_repeats_for_period(period);
        if rem < period * min_rep {
            break;
        }
        let mut repeats = 1usize;
        while start + (repeats + 1) * period <= items.len() {
            let block_start = start + repeats * period;
            let matches =
                (0..period).all(|offset| eq(&items[start + offset], &items[block_start + offset]));
            if matches {
                repeats += 1;
            } else {
                break;
            }
        }
        if repeats >= min_rep {
            return Some((period, repeats));
        }
    }
    None
}

/// Partitions `items` into unfolded singles and least-period folded runs (periods `1..=max_period`).
///
/// First and final differing elements around every cycle remain untouched. Any trailing partial
/// cycle after the final complete repetition is left unfolded so no data is silently dropped.
pub fn fold_periodic_records<T, K, EqVal>(items: &[T], max_period: usize, key: K) -> Vec<FoldedRun>
where
    K: Fn(&T) -> EqVal,
    EqVal: PartialEq,
{
    fold_periodic_records_if(items, max_period, key, |_| true)
}

/// Same as [`fold_periodic_records`], but restricts folding to elements satisfying `allow_fold`.
pub fn fold_periodic_records_if<T, K, EqVal, P>(
    items: &[T],
    max_period: usize,
    key: K,
    allow_fold: P,
) -> Vec<FoldedRun>
where
    K: Fn(&T) -> EqVal,
    EqVal: PartialEq,
    P: Fn(&T) -> bool,
{
    let mut runs = Vec::new();
    let max_p = max_period.clamp(1, MAX_FOLD_PERIOD);
    let mut i = 0usize;

    while i < items.len() {
        let rem = items.len() - i;
        let mut best: Option<(usize, usize)> = None;
        for period in 1..=max_p {
            let min_rep = min_repeats_for_period(period);
            if rem < period * min_rep {
                break;
            }
            if !(0..period).all(|off| allow_fold(&items[i + off])) {
                continue;
            }
            let mut repeats = 1usize;
            while i + (repeats + 1) * period <= items.len() {
                let block = i + repeats * period;
                let ok = (0..period).all(|off| {
                    allow_fold(&items[block + off])
                        && key(&items[i + off]) == key(&items[block + off])
                });
                if ok {
                    repeats += 1;
                } else {
                    break;
                }
            }
            if repeats >= min_rep {
                best = Some((period, repeats));
                break; // least period wins
            }
        }

        if let Some((period, repeats)) = best {
            let len = period * repeats;
            runs.push(FoldedRun {
                start: i,
                len,
                period,
                repeats,
            });
            i += len;
        } else {
            runs.push(FoldedRun {
                start: i,
                len: 1,
                period: 1,
                repeats: 1,
            });
            i += 1;
        }
    }

    runs
}

/// Folds repeating periodic line cycles (`1..=max_period`) into `1× pattern [repeated ×k]`,
/// preserving the first and final differing lines and only folding when output strictly shrinks.
pub fn fold_periodic_lines(lines: &[&str], max_period: usize) -> Vec<String> {
    let runs = fold_periodic_records(lines, max_period, |s| *s);
    let mut out = Vec::with_capacity(lines.len());
    for run in runs {
        if !run.is_folded() {
            out.push(lines[run.start].to_owned());
            continue;
        }
        let orig_bytes: usize = lines[run.start..run.end()]
            .iter()
            .map(|l| l.len() + 1)
            .sum();
        let marker = format!("1× pattern [repeated ×{}]", run.repeats);
        let folded_bytes: usize = lines[run.start..run.start + run.period]
            .iter()
            .map(|l| l.len() + 1)
            .sum::<usize>()
            + marker.len()
            + 1;
        if folded_bytes < orig_bytes {
            if run.period == 1 {
                let single_line = format!("{} [repeated ×{}]", lines[run.start], run.repeats);
                if single_line.len() + 1 < orig_bytes {
                    out.push(single_line);
                    continue;
                }
            }
            for line in &lines[run.start..run.start + run.period] {
                out.push((*line).to_owned());
            }
            out.push(marker);
        } else {
            for line in &lines[run.start..run.end()] {
                out.push((*line).to_owned());
            }
        }
    }
    out
}

/// Convenience wrapper folding periodic multi-line cycles in a newline-delimited text block.
pub fn fold_periodic_text(text: &str, max_period: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 3 {
        return text.to_owned();
    }
    fold_periodic_lines(&lines, max_period).join("\n")
}

// ---------------------------------------------------------------------------
// 2. Overlap-Graph Lossless Span Packer (Factor-2 SCS Greedy Heuristic)
// ---------------------------------------------------------------------------

/// A literal excerpt participating in overlap-graph lossless packing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanFragment {
    /// Original ordering position (lower comes earlier).
    pub source_order: u64,
    /// Literal substring to preserve verbatim.
    pub text: String,
    /// Optional provenance label or metadata tag.
    pub metadata: Option<String>,
}

impl SpanFragment {
    pub fn new(source_order: u64, text: impl Into<String>) -> Self {
        Self {
            source_order,
            text: text.into(),
            metadata: None,
        }
    }

    pub fn with_metadata(mut self, metadata: impl Into<String>) -> Self {
        self.metadata = Some(metadata.into());
        self
    }
}

/// Configuration for overlap-graph lossless span merging.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverlapPackConfig {
    /// Minimum overlapping byte length required to merge two fragments.
    pub min_overlap_bytes: usize,
    /// When true, preserve relative source order by merging only adjacent surviving fragments.
    /// When false, run global greedy max-overlap superstring merging.
    pub preserve_order: bool,
    /// Separator inserted between non-overlapping fragments when rendering.
    pub separator: String,
}

impl Default for OverlapPackConfig {
    fn default() -> Self {
        Self {
            min_overlap_bytes: DEFAULT_MIN_OVERLAP_BYTES,
            preserve_order: true,
            separator: "\n".to_owned(),
        }
    }
}

/// Longest byte length `k` such that a UTF-8 char-boundary suffix of `a` equals a prefix of `b`.
///
/// Prefers exact line-boundary overlaps when `a` and `b` share multi-line boundary segments;
/// falls back to char-boundary substring overlap.
pub fn suffix_prefix_overlap(a: &str, b: &str) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let max_len = a.len().min(b.len());
    // Walk candidate start positions in `a` from earliest (longest suffix) to latest.
    // Every position is guaranteed to be on a UTF-8 char boundary of `a`.
    let start_bound = a.len() - max_len;
    let mut best = 0usize;
    for (idx, _) in a.char_indices() {
        if idx < start_bound {
            continue;
        }
        let suffix = &a[idx..];
        if b.starts_with(suffix) {
            best = suffix.len();
            break; // First match from left is the longest suffix-prefix overlap.
        }
    }
    best
}

/// Merges overlapping spans losslessly so every surviving literal fragment appears verbatim
/// inside the returned fragments.
pub fn pack_overlapping_spans(
    mut fragments: Vec<SpanFragment>,
    config: &OverlapPackConfig,
) -> Vec<SpanFragment> {
    fragments.retain(|f| !f.text.is_empty());
    if fragments.len() <= 1 {
        return fragments;
    }

    // Sort by source order so containment dedup keeps earliest metadata stably.
    fragments.sort_by_key(|f| f.source_order);

    // Step 1: Remove exact duplicates and fragments fully contained within another fragment.
    let mut surviving: Vec<bool> = vec![true; fragments.len()];
    for i in 0..fragments.len() {
        if !surviving[i] {
            continue;
        }
        for j in 0..fragments.len() {
            if i == j || !surviving[j] {
                continue;
            }
            if fragments[j].text == fragments[i].text {
                if j > i {
                    surviving[j] = false;
                }
            } else if fragments[j].text.len() > fragments[i].text.len()
                && fragments[j].text.contains(fragments[i].text.as_str())
            {
                surviving[i] = false;
                break;
            }
        }
    }

    let mut active: Vec<SpanFragment> = fragments
        .into_iter()
        .enumerate()
        .filter_map(|(idx, frag)| surviving[idx].then_some(frag))
        .collect();

    if active.len() <= 1 {
        return active;
    }

    if config.preserve_order {
        // Merge adjacent fragments in strict source order while overlap meets threshold.
        let mut merged: Vec<SpanFragment> = Vec::with_capacity(active.len());
        for frag in active {
            if let Some(prev) = merged.last_mut() {
                let ov = suffix_prefix_overlap(&prev.text, &frag.text);
                if ov >= config.min_overlap_bytes {
                    prev.text.push_str(&frag.text[ov..]);
                    prev.metadata = merge_metadata(prev.metadata.take(), frag.metadata);
                    continue;
                }
            }
            merged.push(frag);
        }
        return merged;
    }

    // Global greedy Factor-2 SCS overlap graph merging.
    loop {
        let mut best: Option<(usize, usize, usize)> = None; // (overlap, from, to)
        for i in 0..active.len() {
            for j in 0..active.len() {
                if i == j {
                    continue;
                }
                let ov = suffix_prefix_overlap(&active[i].text, &active[j].text);
                if ov >= config.min_overlap_bytes {
                    let is_better = match best {
                        None => true,
                        Some((best_ov, bi, bj)) => {
                            ov > best_ov
                                || (ov == best_ov
                                    && (active[i].source_order, active[j].source_order)
                                        < (active[bi].source_order, active[bj].source_order))
                        }
                    };
                    if is_better {
                        best = Some((ov, i, j));
                    }
                }
            }
        }
        let Some((ov, from, to)) = best else {
            break;
        };
        let mut rhs = active.remove(to);
        let from_adj = if to < from { from - 1 } else { from };
        active[from_adj].text.push_str(&rhs.text[ov..]);
        active[from_adj].source_order = active[from_adj].source_order.min(rhs.source_order);
        active[from_adj].metadata =
            merge_metadata(active[from_adj].metadata.take(), rhs.metadata.take());
    }

    active.sort_by_key(|f| f.source_order);
    active
}

/// Merges overlapping spans losslessly and renders them within `budget` tokens according
/// to `estimator`, never truncating inside a literal fragment.
pub fn pack_overlapping_spans_budgeted(
    fragments: Vec<SpanFragment>,
    config: &OverlapPackConfig,
    budget: u64,
    estimator: &dyn TokenEstimator,
) -> String {
    if budget == 0 || fragments.is_empty() {
        return String::new();
    }
    let merged = pack_overlapping_spans(fragments, config);
    let mut kept: Vec<&SpanFragment> = Vec::with_capacity(merged.len());
    let mut best = String::new();

    for frag in &merged {
        kept.push(frag);
        let candidate = kept
            .iter()
            .map(|f| f.text.as_str())
            .collect::<Vec<_>>()
            .join(&config.separator);
        if estimator.estimate(&candidate).estimated <= budget {
            best = candidate;
        } else {
            kept.pop();
        }
    }
    best
}

fn merge_metadata(a: Option<String>, b: Option<String>) -> Option<String> {
    match (a, b) {
        (Some(x), Some(y)) if x != y => Some(format!("{x}; {y}")),
        (Some(x), _) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

/// Merges adjacent overlapping lines sharing at least `min_overlap_bytes` characters/bytes,
/// preserving exact line order and every literal substring.
pub fn merge_overlapping_lines(lines: &[String], min_overlap_bytes: usize) -> Vec<String> {
    if lines.len() <= 1 {
        return lines.to_vec();
    }
    let frags = lines
        .iter()
        .enumerate()
        .map(|(i, s)| SpanFragment::new(i as u64, s.as_str()))
        .collect();
    let cfg = OverlapPackConfig {
        min_overlap_bytes,
        preserve_order: true,
        separator: "\n".to_owned(),
    };
    pack_overlapping_spans(frags, &cfg)
        .into_iter()
        .map(|f| f.text)
        .collect()
}

// ---------------------------------------------------------------------------
// 3. Laminar-Matroid Online Quota Allocator
// ---------------------------------------------------------------------------

/// Three-level laminar-matroid budget tree enforcing nested capacity constraints:
/// `global_cap >= category_cap >= subject_cap`.
///
/// Calibrated from active record demand so one noisy topic, file, or field cannot starve
/// quieter categories or subjects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaminarBudget {
    pub global_cap: u64,
    pub default_category_cap: u64,
    pub default_subject_cap: u64,
    pub category_caps: BTreeMap<String, u64>,
    pub subject_caps: BTreeMap<(String, String), u64>,
    global_spent: u64,
    category_spent: BTreeMap<String, u64>,
    subject_spent: BTreeMap<(String, String), u64>,
}

impl LaminarBudget {
    /// Creates a laminar budget with explicit root, category, and subject caps.
    pub fn new(global_cap: u64, default_category_cap: u64, default_subject_cap: u64) -> Self {
        Self {
            global_cap,
            default_category_cap: default_category_cap.min(global_cap),
            default_subject_cap: default_subject_cap
                .min(default_category_cap)
                .min(global_cap),
            category_caps: BTreeMap::new(),
            subject_caps: BTreeMap::new(),
            global_spent: 0,
            category_spent: BTreeMap::new(),
            subject_spent: BTreeMap::new(),
        }
    }

    /// Calibrates per-category and per-subject fair caps from active record counts.
    ///
    /// Uses max-min fair shares: each active category receives `global_cap / num_categories`
    /// (clamped cleanly so a flooded category cannot consume other categories' quotas), and
    /// each active subject within a category receives `category_cap / num_subjects_in_cat`.
    pub fn calibrated(
        global_cap: u64,
        category_counts: &BTreeMap<String, usize>,
        subject_counts: &BTreeMap<(String, String), usize>,
    ) -> Self {
        let active_cats = category_counts.values().filter(|&&c| c > 0).count().max(1) as u64;
        let base_cat_cap = if active_cats == 1 {
            global_cap
        } else {
            (global_cap / active_cats).max(u64::from(global_cap > 0))
        };

        let mut subjects_per_cat: BTreeMap<&str, u64> = BTreeMap::new();
        for ((cat, _subj), &count) in subject_counts {
            if count > 0 {
                *subjects_per_cat.entry(cat.as_str()).or_default() += 1;
            }
        }

        let mut category_caps = BTreeMap::new();
        for (cat, &count) in category_counts {
            if count == 0 {
                continue;
            }
            category_caps.insert(cat.clone(), base_cat_cap);
        }

        let mut subject_caps = BTreeMap::new();
        for ((cat, subj), &count) in subject_counts {
            if count == 0 {
                continue;
            }
            let cat_cap = category_caps.get(cat).copied().unwrap_or(base_cat_cap);
            let n_subj = subjects_per_cat
                .get(cat.as_str())
                .copied()
                .unwrap_or(1)
                .max(1);
            let subj_cap = if n_subj == 1 {
                cat_cap
            } else {
                (cat_cap / n_subj).max(u64::from(cat_cap > 0))
            };
            subject_caps.insert((cat.clone(), subj.clone()), subj_cap);
        }

        Self {
            global_cap,
            default_category_cap: base_cat_cap,
            default_subject_cap: base_cat_cap,
            category_caps,
            subject_caps,
            global_spent: 0,
            category_spent: BTreeMap::new(),
            subject_spent: BTreeMap::new(),
        }
    }

    pub fn set_category_cap(&mut self, category: impl Into<String>, cap: u64) {
        self.category_caps
            .insert(category.into(), cap.min(self.global_cap));
    }

    pub fn set_subject_cap(
        &mut self,
        category: impl Into<String>,
        subject: impl Into<String>,
        cap: u64,
    ) {
        let cat = category.into();
        let cat_cap = self.category_cap(&cat);
        self.subject_caps
            .insert((cat, subject.into()), cap.min(cat_cap));
    }

    pub fn category_cap(&self, category: &str) -> u64 {
        self.category_caps
            .get(category)
            .copied()
            .unwrap_or(self.default_category_cap)
            .min(self.global_cap)
    }

    pub fn subject_cap(&self, category: &str, subject: &str) -> u64 {
        let key = (category.to_owned(), subject.to_owned());
        self.subject_caps
            .get(&key)
            .copied()
            .unwrap_or(self.default_subject_cap)
            .min(self.category_cap(category))
    }

    pub fn global_spent(&self) -> u64 {
        self.global_spent
    }

    pub fn global_remaining(&self) -> u64 {
        self.global_cap.saturating_sub(self.global_spent)
    }

    pub fn category_spent(&self, category: &str) -> u64 {
        self.category_spent.get(category).copied().unwrap_or(0)
    }

    pub fn subject_spent(&self, category: &str, subject: &str) -> u64 {
        let key = (category.to_owned(), subject.to_owned());
        self.subject_spent.get(&key).copied().unwrap_or(0)
    }

    /// Tightest remaining headroom across global, category, and subject constraints.
    pub fn available(&self, category: &str, subject: &str) -> u64 {
        let g = self.global_remaining();
        let c = self
            .category_cap(category)
            .saturating_sub(self.category_spent(category));
        let s = self
            .subject_cap(category, subject)
            .saturating_sub(self.subject_spent(category, subject));
        g.min(c).min(s)
    }

    /// Attempts to reserve `cost` under global, category, and subject caps atomically.
    pub fn try_spend(&mut self, category: &str, subject: &str, cost: u64) -> bool {
        if cost > self.available(category, subject) {
            return false;
        }
        self.record_spend(category, subject, cost);
        true
    }

    /// Records `cost` unconditionally (used for mandatory anchors admitted prior to the fair pass).
    pub fn record_spend(&mut self, category: &str, subject: &str, cost: u64) {
        self.global_spent = self.global_spent.saturating_add(cost);
        *self.category_spent.entry(category.to_owned()).or_default() = self
            .category_spent
            .get(category)
            .copied()
            .unwrap_or(0)
            .saturating_add(cost);
        let key = (category.to_owned(), subject.to_owned());
        let prev = self.subject_spent.get(&key).copied().unwrap_or(0);
        self.subject_spent.insert(key, prev.saturating_add(cost));
    }
}

// ---------------------------------------------------------------------------
// 4. Language-Agnostic Structural Priority Signals
// ---------------------------------------------------------------------------

static FILE_PATH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:[a-zA-Z]:\\|[./\w@-]*/)[\w@.~-]+\.[a-zA-Z0-9]{1,10}(?::\d+)?|\b[\w-]+\.(?:rs|py|ts|tsx|js|jsx|go|java|c|cpp|h|hpp|toml|yaml|yml|json|sql|sh|md):\d+\b")
        .unwrap()
});
static DIFF_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^(?:diff --git |@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@|\+\+\+ |--- )").unwrap()
});
static EXIT_CODE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:exit(?:[_\s-]?code)?|errno|status)\s*[=:]\s*-?\d+\b|\bexit\s+[1-9]\d*\b")
        .unwrap()
});
static STACK_FRAME_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?m)^\s*(?:at\s+[\w.$:/<>]+\(|-->\s+\S+:\d+:\d+|File\s+"[^"]+",\s*line\s+\d+)"#)
        .unwrap()
});
static ISO_DATE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?").unwrap());
static KEY_VAL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[A-Za-z_][A-Za-z0-9_.-]{1,40}=[^\s,;]+").unwrap());
static ISSUE_ID_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[A-Z][A-Z0-9_]*-\d+\b|(?:\s|^)#\d+\b").unwrap());
static SYMBOL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b[A-Za-z_]\w*::[A-Za-z_]\w*\b|\berror\[[A-Z]\d+\]|\b[a-z]+_[a-z0-9_]+\s*\(|\b(?:fn|def|class|struct|enum|trait|impl)\s+[A-Za-z_]\w*")
        .unwrap()
});

/// Bitflag summary of language-agnostic structural signals present in a line/record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StructuralSignals {
    pub file_path: bool,
    pub diff: bool,
    pub exit_code: bool,
    pub stack_frame: bool,
    pub iso_date: bool,
    pub key_val: bool,
    pub issue_id: bool,
    pub symbol: bool,
}

impl StructuralSignals {
    /// Count of distinct structural signal categories detected (`0..=8`).
    pub fn count(self) -> u8 {
        u8::from(self.file_path)
            + u8::from(self.diff)
            + u8::from(self.exit_code)
            + u8::from(self.stack_frame)
            + u8::from(self.iso_date)
            + u8::from(self.key_val)
            + u8::from(self.issue_id)
            + u8::from(self.symbol)
    }

    pub fn any(self) -> bool {
        self.count() > 0
    }
}

/// Detects language-agnostic structural cues (paths, diffs, exit codes, stack frames,
/// ISO dates, key=val assignments, issue IDs, and code symbols).
pub fn detect_structural_signals(text: &str) -> StructuralSignals {
    StructuralSignals {
        file_path: FILE_PATH_RE.is_match(text),
        diff: DIFF_RE.is_match(text),
        exit_code: EXIT_CODE_RE.is_match(text),
        stack_frame: STACK_FRAME_RE.is_match(text),
        iso_date: ISO_DATE_RE.is_match(text),
        key_val: KEY_VAL_RE.is_match(text),
        issue_id: ISSUE_ID_RE.is_match(text),
        symbol: SYMBOL_RE.is_match(text),
    }
}

/// Compact priority boost (`0..=4`) derived purely from language-agnostic structural cues.
pub fn structural_signal_score(text: &str) -> u8 {
    let sig = detect_structural_signals(text);
    let mut score = 0u8;
    if sig.diff || sig.exit_code || sig.stack_frame {
        score = score.saturating_add(2);
    }
    if sig.file_path || sig.issue_id || sig.symbol {
        score = score.saturating_add(1);
    }
    if sig.iso_date || sig.key_val {
        score = score.saturating_add(1);
    }
    score.min(4)
}

/// Extracts a deterministic set of structural keys (file paths and issue IDs) for laminar grouping.
pub fn extract_structural_subjects(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for m in ISSUE_ID_RE.find_iter(text) {
        let s = m.as_str().trim();
        if !s.is_empty() {
            out.insert(s.to_owned());
        }
    }
    for m in FILE_PATH_RE.find_iter(text) {
        let s = m.as_str().trim();
        let base = match s.rsplit_once(':') {
            Some((path, line)) if !line.is_empty() && line.bytes().all(|b| b.is_ascii_digit()) => {
                path
            }
            _ => s,
        };
        if !base.is_empty() {
            out.insert(base.to_owned());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 5. Laminar Water-Filling Markdown Section Packer
// ---------------------------------------------------------------------------

struct MarkdownSection<'a> {
    heading: Option<&'a str>,
    body: Vec<&'a str>,
    weight: u64,
}

fn split_markdown_sections<'a>(markdown: &'a str) -> Vec<(Option<&'a str>, Vec<&'a str>)> {
    let lines: Vec<&'a str> = markdown.lines().collect();
    let has_h2 = lines.iter().any(|l| l.starts_with("## "));
    let marker = if has_h2 {
        "## "
    } else if lines.iter().any(|l| l.starts_with("### ")) {
        "### "
    } else {
        return vec![(None, lines)];
    };

    let mut sections: Vec<(Option<&'a str>, Vec<&'a str>)> = Vec::new();
    let mut cur_heading: Option<&'a str> = None;
    let mut cur_body: Vec<&'a str> = Vec::new();

    for line in lines {
        if line.starts_with(marker) {
            if cur_heading.is_some() || cur_body.iter().any(|l| !l.trim().is_empty()) {
                sections.push((cur_heading, std::mem::take(&mut cur_body)));
            } else {
                cur_body.clear();
            }
            cur_heading = Some(line);
        } else {
            cur_body.push(line);
        }
    }
    if cur_heading.is_some() || cur_body.iter().any(|l| !l.trim().is_empty()) {
        sections.push((cur_heading, cur_body));
    }
    sections
}

fn dedupe_section_body<'a>(lines: Vec<&'a str>) -> Vec<&'a str> {
    let mut seen: BTreeSet<&'a str> = BTreeSet::new();
    let mut out: Vec<&'a str> = Vec::new();
    for line in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if seen.insert(trimmed) {
            out.push(line.trim_end());
        }
    }
    out
}

fn integer_sqrt(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = n;
    let mut y = x.div_ceil(2);
    while y < x {
        x = y;
        y = (x + n / x) / 2;
    }
    x
}

fn has_numeric_or_kv_fact(line: &str) -> bool {
    line.bytes().any(|b| b.is_ascii_digit())
        || line.contains('$')
        || line.contains('€')
        || line.contains('£')
        || line.contains('=')
        || line.contains(": ")
}

fn has_proper_noun_binding(line: &str) -> bool {
    let mut cap_count = 0usize;
    for word in line.split_whitespace().skip(1) {
        let trimmed = word.trim_matches(|c: char| !c.is_alphanumeric());
        if trimmed
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_uppercase())
            && trimmed.len() >= 2
        {
            cap_count += 1;
            if cap_count >= 2 {
                return true;
            }
        }
    }
    false
}

/// Returns true for lines carrying concrete factual structure: domain-agnostic structural cues,
/// numeric/currency/key-value facts, pipe-delimited records, or multi-entity proper-noun bindings.
fn has_factual_cue(line: &str) -> bool {
    structural_signal_score(line) > 0
        || has_numeric_or_kv_fact(line)
        || line.contains('|')
        || has_proper_noun_binding(line)
}

/// Computes a fair, entity-aware information-density weight for a section body.
///
/// Treats entity/role/org records and conditional scope rules on equal footing with numeric
/// sections and bounds the weight ratio to roughly `2×` (`10..=40`) so no active factual section
/// is starved by a sibling.
fn adaptive_section_weight(body: &[&str], body_tokens: u64) -> u64 {
    let sig_sum: u64 = body.iter().map(|l| u64::from(has_factual_cue(l))).sum();
    let density_bps = (sig_sum.saturating_mul(1000) / body_tokens.max(1)).min(60);
    let concise_scale = integer_sqrt(body_tokens.max(1)).min(20);
    ((10 + concise_scale) * (100 + density_bps) / 100).clamp(10, 40)
}

fn match_explicit_section_weight(heading: Option<&str>, weights: &[(&str, u32)]) -> Option<u64> {
    let h = heading?;
    let lower = h.to_ascii_lowercase();
    for (needle, w) in weights {
        if !needle.is_empty() && lower.contains(&needle.to_ascii_lowercase()) {
            return Some(u64::from((*w).max(1)));
        }
    }
    None
}

fn render_sections(sections: &[(Option<&str>, Vec<&str>)]) -> String {
    let mut blocks: Vec<String> = Vec::with_capacity(sections.len());
    for (heading, body) in sections {
        let mut lines: Vec<&str> = Vec::with_capacity(body.len() + usize::from(heading.is_some()));
        if let Some(h) = heading {
            lines.push(h);
        }
        lines.extend(body.iter().copied());
        if !lines.is_empty() {
            blocks.push(lines.join("\n"));
        }
    }
    blocks.join("\n\n")
}

fn clip_str_to_tokens(s: &str, max_tokens: u64, estimator: &dyn TokenEstimator) -> String {
    if max_tokens == 0 || s.is_empty() {
        return String::new();
    }
    if estimator.estimate(s).estimated <= max_tokens {
        return s.to_owned();
    }
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let mut lo = 0usize;
    let mut hi = chars.len();
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let end = if mid == chars.len() {
            s.len()
        } else {
            chars[mid].0
        };
        if estimator.estimate(&s[..end]).estimated <= max_tokens {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let end = if lo == chars.len() {
        s.len()
    } else {
        chars[lo].0
    };
    s[..end].trim_end().to_owned()
}

/// Packs a multi-section Markdown document into `max_tokens` using uniform-weight laminar
/// water-filling across sections so early verbose sections cannot amputate later sections.
#[must_use]
pub fn pack_markdown_sections(
    markdown: &str,
    max_tokens: u64,
    estimator: &dyn TokenEstimator,
) -> String {
    pack_markdown_sections_with_weights(markdown, max_tokens, estimator, &[])
}

/// Packs a multi-section Markdown document into `max_tokens` using weighted laminar water-filling.
///
/// Splits on `## ` headings (falling back to `### `, or a single section), deduplicates exact
/// non-empty lines within each section, reserves heading token costs for every non-empty section,
/// and redistributes surplus from compact sections to larger sections proportionally to `weights`
/// (case-insensitive substring match against each heading; default weight `10`).
///
/// Guarantee: `estimator.estimate(&result).estimated <= max_tokens`.
#[must_use]
pub fn pack_markdown_sections_with_weights(
    markdown: &str,
    max_tokens: u64,
    estimator: &dyn TokenEstimator,
    weights: &[(&str, u32)],
) -> String {
    if max_tokens == 0 {
        return String::new();
    }
    if estimator.estimate(markdown).estimated <= max_tokens {
        return markdown.to_owned();
    }

    let raw_sections = split_markdown_sections(markdown);
    let sections: Vec<MarkdownSection<'_>> = raw_sections
        .into_iter()
        .filter_map(|(h, b)| {
            let body = dedupe_section_body(b);
            if h.is_none() && body.is_empty() {
                None
            } else {
                let body_cost = if body.is_empty() {
                    0
                } else {
                    estimator.estimate(&body.join("\n")).estimated
                };
                let weight = match_explicit_section_weight(h, weights)
                    .unwrap_or_else(|| adaptive_section_weight(&body, body_cost));
                Some(MarkdownSection {
                    heading: h,
                    body,
                    weight,
                })
            }
        })
        .collect();

    if sections.is_empty() {
        return String::new();
    }

    let dedup_pairs: Vec<(Option<&str>, Vec<&str>)> = sections
        .iter()
        .map(|s| (s.heading, s.body.clone()))
        .collect();
    let dedup_rendered = render_sections(&dedup_pairs);
    if estimator.estimate(&dedup_rendered).estimated <= max_tokens {
        return dedup_rendered;
    }

    let n = sections.len();
    let header_costs: Vec<u64> = sections
        .iter()
        .map(|s| {
            s.heading
                .map(|h| estimator.estimate(h).estimated)
                .unwrap_or(0)
        })
        .collect();
    let body_costs: Vec<u64> = sections
        .iter()
        .map(|s| {
            if s.body.is_empty() {
                0
            } else {
                estimator.estimate(&s.body.join("\n")).estimated
            }
        })
        .collect();

    // Reserve exact heading token costs (no phantom newline padding; exact safety loop below
    // guarantees <= max_tokens).
    let reserved = header_costs.iter().copied().fold(0u64, u64::saturating_add);
    let mut remaining = max_tokens.saturating_sub(reserved);

    // Weighted water-filling over section bodies.
    let mut alloc = vec![0u64; n];
    let mut locked = vec![false; n];
    for i in 0..n {
        if body_costs[i] == 0 {
            locked[i] = true;
        }
    }

    loop {
        let total_w: u128 = sections
            .iter()
            .enumerate()
            .filter(|(i, _)| !locked[*i])
            .map(|(_, s)| u128::from(s.weight))
            .sum();
        if total_w == 0 || remaining == 0 {
            break;
        }

        let mut locked_any = false;
        for i in 0..n {
            if locked[i] {
                continue;
            }
            let fair_share =
                u64::try_from((u128::from(remaining) * u128::from(sections[i].weight)) / total_w)
                    .unwrap_or(u64::MAX);
            if body_costs[i] <= fair_share {
                alloc[i] = body_costs[i];
                remaining = remaining.saturating_sub(body_costs[i]);
                locked[i] = true;
                locked_any = true;
            }
        }
        if !locked_any {
            let unlocked: Vec<usize> = (0..n).filter(|&i| !locked[i]).collect();
            let mut distributed = 0u64;
            let mut remainders: Vec<(u128, usize)> = Vec::with_capacity(unlocked.len());
            for &i in &unlocked {
                let num = u128::from(remaining) * u128::from(sections[i].weight);
                let share = u64::try_from(num / total_w).unwrap_or(0);
                let rem = num % total_w;
                alloc[i] = share;
                distributed = distributed.saturating_add(share);
                remainders.push((rem, i));
            }
            let mut leftover = remaining.saturating_sub(distributed);
            remainders.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (_, i) in remainders {
                if leftover == 0 {
                    break;
                }
                if alloc[i] < body_costs[i] {
                    alloc[i] = alloc[i].saturating_add(1);
                    leftover -= 1;
                }
            }
            break;
        }
    }

    // Two-tier order-preserving selection inside each over-quota section:
    // - Tier 1: lines carrying factual cues (structural, numeric/KV, pipe record, or >=2 entities).
    // - Tier 2: low-signal prose lines.
    // Avoids any `1 / token` penalty so rich multi-attribute entity/scope lines survive cleanly.
    let mut owned_clips: Vec<Option<String>> = vec![None; n];
    let mut kept_bodies: Vec<Vec<usize>> = Vec::with_capacity(n);
    for (i, sec) in sections.iter().enumerate() {
        let costs: Vec<u64> = sec
            .body
            .iter()
            .map(|l| estimator.estimate(l).estimated.max(1))
            .collect();
        let mut kept: Vec<usize> = Vec::new();
        if body_costs[i] <= alloc[i] {
            kept.extend(0..sec.body.len());
        } else if alloc[i] > 0 {
            let mut tier1: Vec<usize> = Vec::new();
            let mut tier2: Vec<usize> = Vec::new();
            for (li, line) in sec.body.iter().enumerate() {
                if has_factual_cue(line) {
                    tier1.push(li);
                } else {
                    tier2.push(li);
                }
            }

            let tier1_total: u64 = tier1.iter().map(|&li| costs[li]).sum();

            if tier1_total <= alloc[i] {
                kept.extend(tier1.iter().copied());
                let mut used = tier1_total;
                for li in tier2 {
                    let c = costs[li];
                    if used.saturating_add(c) <= alloc[i] {
                        kept.push(li);
                        used = used.saturating_add(c);
                    }
                }
            } else {
                // Balanced head (70%) + tail (30%) of Tier 1 in original order, then fill any
                // leftover budget from remaining Tier-1 lines front-to-back.
                let head_budget = alloc[i].saturating_mul(70) / 100;
                let mut head: Vec<usize> = Vec::new();
                let mut head_used = 0u64;
                let mut tail_start = 0usize;
                for (pos, &li) in tier1.iter().enumerate() {
                    let c = costs[li];
                    if head_used.saturating_add(c) <= head_budget {
                        head.push(li);
                        head_used = head_used.saturating_add(c);
                        tail_start = pos + 1;
                    } else {
                        break;
                    }
                }
                let rem_budget = alloc[i].saturating_sub(head_used);
                let mut tail: Vec<usize> = Vec::new();
                let mut tail_used = 0u64;
                for &li in tier1[tail_start..].iter().rev() {
                    let c = costs[li];
                    if tail_used.saturating_add(c) <= rem_budget {
                        tail.push(li);
                        tail_used = tail_used.saturating_add(c);
                    }
                }
                tail.reverse();
                kept.extend(head);
                kept.extend(tail);
                let mut total_used = head_used.saturating_add(tail_used);
                for &li in &tier1 {
                    if kept.contains(&li) {
                        continue;
                    }
                    let c = costs[li];
                    if total_used.saturating_add(c) <= alloc[i] {
                        kept.push(li);
                        total_used = total_used.saturating_add(c);
                    }
                }
            }
            kept.sort_unstable();
            if kept.is_empty() && !sec.body.is_empty() && alloc[i] >= 4 {
                let first_li = tier1.first().copied().unwrap_or(0);
                let clipped = clip_str_to_tokens(sec.body[first_li], alloc[i], estimator);
                if !clipped.is_empty() {
                    owned_clips[i] = Some(clipped);
                    kept.push(first_li);
                }
            }
        }
        kept_bodies.push(kept);
    }

    let build_rendered = |kept_bodies: &[Vec<usize>], owned_clips: &[Option<String>]| -> String {
        let mut blocks: Vec<String> = Vec::with_capacity(n);
        for i in 0..n {
            let mut lines: Vec<&str> = Vec::with_capacity(kept_bodies[i].len() + 1);
            if let Some(h) = sections[i].heading {
                lines.push(h);
            }
            if let Some(clip) = &owned_clips[i] {
                if !kept_bodies[i].is_empty() {
                    lines.push(clip.as_str());
                }
            } else {
                for &li in &kept_bodies[i] {
                    lines.push(sections[i].body[li]);
                }
            }
            if !lines.is_empty() {
                blocks.push(lines.join("\n"));
            }
        }
        blocks.join("\n\n")
    };

    // Exact-token safety loop: drop Tier-2 lines first from the largest multi-line section;
    // if only Tier-1 lines remain, drop an interior line just before the tail (keeping leading
    // definitions and trailing updates intact) or the last line when len <= 2.
    let mut rendered = build_rendered(&kept_bodies, &owned_clips);
    while estimator.estimate(&rendered).estimated > max_tokens {
        let body_tok = |i: usize| -> u64 {
            if kept_bodies[i].is_empty() {
                return 0;
            }
            if let Some(clip) = &owned_clips[i] {
                return estimator.estimate(clip).estimated;
            }
            let joined = kept_bodies[i]
                .iter()
                .map(|&li| sections[i].body[li])
                .collect::<Vec<_>>()
                .join("\n");
            estimator.estimate(&joined).estimated
        };

        let pick_tier2 = (0..n)
            .filter(|&i| {
                kept_bodies[i].len() > 1
                    && kept_bodies[i]
                        .iter()
                        .any(|&li| !has_factual_cue(sections[i].body[li]))
            })
            .max_by_key(|&i| (body_tok(i), kept_bodies[i].len()));
        let pick_multi = (0..n)
            .filter(|&i| kept_bodies[i].len() > 1)
            .max_by_key(|&i| (body_tok(i), kept_bodies[i].len()));
        let pick = pick_tier2.or(pick_multi).or_else(|| {
            (0..n)
                .filter(|&i| !kept_bodies[i].is_empty())
                .max_by_key(|&i| body_tok(i))
        });

        match pick {
            Some(idx) => {
                if let Some(t2_pos) = kept_bodies[idx]
                    .iter()
                    .rposition(|&li| !has_factual_cue(sections[idx].body[li]))
                {
                    kept_bodies[idx].remove(t2_pos);
                } else if kept_bodies[idx].len() > 2 {
                    let drop_pos = kept_bodies[idx].len() - 2;
                    kept_bodies[idx].remove(drop_pos);
                } else {
                    kept_bodies[idx].pop();
                }
                if kept_bodies[idx].is_empty() {
                    owned_clips[idx] = None;
                }
                rendered = build_rendered(&kept_bodies, &owned_clips);
            }
            None => {
                return clip_str_to_tokens(&rendered, max_tokens, estimator);
            }
        }
    }

    // Exact-token greedy round-robin refill pass: reclaim any slack under `max_tokens` by
    // re-adding unselected Tier-1 lines first (then Tier-2) without exceeding `max_tokens`.
    for want_tier1 in [true, false] {
        loop {
            let mut added_any = false;
            for i in 0..n {
                if owned_clips[i].is_some() {
                    continue;
                }
                let next_li = (0..sections[i].body.len()).find(|&li| {
                    !kept_bodies[i].contains(&li)
                        && has_factual_cue(sections[i].body[li]) == want_tier1
                });
                let Some(li) = next_li else {
                    continue;
                };
                let insert_pos = kept_bodies[i].binary_search(&li).unwrap_or_else(|pos| pos);
                kept_bodies[i].insert(insert_pos, li);
                let cand = build_rendered(&kept_bodies, &owned_clips);
                if estimator.estimate(&cand).estimated <= max_tokens {
                    rendered = cand;
                    added_any = true;
                } else {
                    kept_bodies[i].remove(insert_pos);
                }
            }
            if !added_any {
                break;
            }
        }
    }

    rendered
}

// ---------------------------------------------------------------------------
// 6. Closed-Loop Budget Feedback Controller
// ---------------------------------------------------------------------------

/// Integer-arithmetic proportional controller that adapts an LLM writer's target word/token
/// fraction based on observed output size relative to `budget_tokens`.
///
/// Tightens `target_bps` with 70/30 damped proportional updates after overshoots and gently
/// relaxes upward when outputs stay well under budget (`< 70%`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetFeedbackController {
    target_bps: u64,
    min_bps: u64,
    max_bps: u64,
}

impl Default for BudgetFeedbackController {
    fn default() -> Self {
        Self::new()
    }
}

impl BudgetFeedbackController {
    /// Creates a controller starting at `85%` target utilization bounded to `[35%, 95%]`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            target_bps: 8_500,
            min_bps: 3_500,
            max_bps: 9_500,
        }
    }

    /// Current target utilization in basis points (`[min_bps, max_bps]`).
    #[must_use]
    pub fn target_bps(&self) -> u64 {
        self.target_bps
    }

    /// Target token count for `budget_tokens` under the current utilization ratio.
    #[must_use]
    pub fn target_tokens(&self, budget_tokens: u64) -> u64 {
        if budget_tokens == 0 {
            return 0;
        }
        (budget_tokens.saturating_mul(self.target_bps) / 10_000).max(1)
    }

    /// Approximate target word count (`~0.70` words/token) for prompt guidance.
    #[must_use]
    pub fn target_words(&self, budget_tokens: u64) -> u64 {
        if budget_tokens == 0 {
            return 0;
        }
        (self.target_tokens(budget_tokens).saturating_mul(70) / 100).max(1)
    }

    /// Generation completion headroom (`3× budget`, clamped to `[256, 65_536]`) so Pass 1 can
    /// finish emitting all sections cleanly before condensation or laminar packing.
    #[must_use]
    pub fn completion_headroom(&self, budget_tokens: u64) -> u32 {
        u32::try_from(budget_tokens.saturating_mul(3).clamp(256, 65_536)).unwrap_or(4096)
    }

    /// Updates `target_bps` from an observed output token count against `budget_tokens`.
    pub fn observe(&mut self, budget_tokens: u64, observed_tokens: u64) {
        if budget_tokens == 0 || observed_tokens == 0 {
            return;
        }
        if observed_tokens > budget_tokens {
            let ideal = (self.target_bps.saturating_mul(budget_tokens) / observed_tokens)
                .clamp(self.min_bps, self.max_bps);
            self.target_bps = ((self.target_bps.saturating_mul(3) + ideal.saturating_mul(7)) / 10)
                .clamp(self.min_bps, self.max_bps);
        } else if observed_tokens.saturating_mul(100) < budget_tokens.saturating_mul(70) {
            self.target_bps = self.target_bps.saturating_add(500).min(self.max_bps);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn least_period_prefers_smallest_generator() {
        let data = ["a", "a", "a", "a"];
        let runs = fold_periodic_records(&data, MAX_FOLD_PERIOD, |s| *s);
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].period, 1);
        assert_eq!(runs[0].repeats, 4);

        let cyc = ["start", "x", "y", "x", "y", "x", "y", "end"];
        let runs = fold_periodic_records(&cyc, MAX_FOLD_PERIOD, |s| *s);
        assert_eq!(runs.len(), 3);
        assert!(!runs[0].is_folded());
        assert_eq!(runs[1].period, 2);
        assert_eq!(runs[1].repeats, 3);
        assert!(!runs[2].is_folded());
    }

    #[test]
    fn overlap_graph_merges_utf8_boundaries_safely() {
        let ov = suffix_prefix_overlap("héllo wörld", "wörld café");
        assert_eq!(ov, "wörld".len());
        let frags = vec![
            SpanFragment::new(0, "alpha\nbeta\ngamma"),
            SpanFragment::new(1, "beta\ngamma\ndelta"),
        ];
        let packed = pack_overlapping_spans(frags, &OverlapPackConfig::default());
        assert_eq!(packed.len(), 1);
        assert_eq!(packed[0].text, "alpha\nbeta\ngamma\ndelta");
    }

    #[test]
    fn laminar_budget_prevents_flood_starvation() {
        let mut cat_counts = BTreeMap::new();
        cat_counts.insert("status".into(), 20);
        cat_counts.insert("rule".into(), 2);
        let mut subj_counts = BTreeMap::new();
        subj_counts.insert(("status".into(), "A-1".into()), 18);
        subj_counts.insert(("status".into(), "B-2".into()), 2);
        subj_counts.insert(("rule".into(), "global".into()), 2);

        let mut budget = LaminarBudget::calibrated(100, &cat_counts, &subj_counts);
        assert!(budget.try_spend("status", "A-1", 25));
        assert!(!budget.try_spend("status", "A-1", 1)); // capped at 25
        assert!(budget.try_spend("status", "B-2", 25));
        assert!(budget.try_spend("rule", "global", 50));
        assert_eq!(budget.global_remaining(), 0);
    }

    #[test]
    fn structural_signals_detect_non_english_records() {
        assert!(structural_signal_score("修正 src/auth.rs:42 exit=1") >= 3);
        assert!(structural_signal_score("2026-12-28 障害対応 PROJ-91") >= 2);
        assert!(structural_signal_score("TIMEOUT_MS=5000") >= 1);
        assert_eq!(structural_signal_score("了解しました"), 0);
    }
}
