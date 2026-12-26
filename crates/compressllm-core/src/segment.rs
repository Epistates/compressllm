use serde::{Deserialize, Serialize};

use crate::token::{DefaultHeuristicEstimator, TokenEstimator};
use crate::types::{AtomId, BlobId, BlobKind, SourceSpan};

/// Cohesive logical unit within a raw blob (discourse block, AST item, stack trace, or tool pair).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogicalAtom {
    pub atom_id: AtomId,
    pub span: SourceSpan,
    pub text: String,
    pub label: Option<String>,
}

/// Blobs larger than this are not segmented: they become one externalized atom with a preview.
pub const MAX_SEGMENTED_BLOB_BYTES: usize = 32 * 1024 * 1024;
const EXTERNALIZED_PREVIEW_BYTES: usize = 2048;

/// Sentence and line boundaries in plain progress reports. Keep punctuation
/// inside identifiers and decimal numbers. Never assemble a synthetic sentence.
pub(crate) fn statements(text: &str) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut start = 0;
    text.char_indices().filter_map(move |(i, c)| {
        let end = i + c.len_utf8();
        if end != text.len()
            && !matches!(c, '\n' | '\r' | '。' | '！' | '？')
            && !(matches!(c, '.' | '!' | '?') && text[end..].starts_with(char::is_whitespace))
        {
            return None;
        }
        let raw = &text[start..end];
        start = end;
        let part = raw.trim_start();
        (!part.is_empty()).then_some((end - part.len(), end))
    })
}

/// Pure synchronous segmentation trait splitting raw blobs into cohesive `LogicalAtom`s.
pub trait Segmenter: Send + Sync {
    fn segment(
        &self,
        blob_id: BlobId,
        kind: &BlobKind,
        bytes: &[u8],
        page_token_limit: u32,
        estimator: &dyn TokenEstimator,
    ) -> Vec<LogicalAtom>;
}

#[derive(Clone, Debug, Default)]
pub struct DefaultLogicalSegmenter;

impl DefaultLogicalSegmenter {
    pub fn segment_default(
        &self,
        blob_id: BlobId,
        kind: &BlobKind,
        bytes: &[u8],
        page_token_limit: u32,
    ) -> Vec<LogicalAtom> {
        self.segment(
            blob_id,
            kind,
            bytes,
            page_token_limit,
            &DefaultHeuristicEstimator,
        )
    }
}

/// Finds the largest valid UTF-8 boundary `<= idx`.
pub fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut pos = idx.min(s.len());
    while pos > 0 && !s.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}

/// Finds the smallest valid UTF-8 boundary `>= idx`.
pub fn ceil_char_boundary(s: &str, idx: usize) -> usize {
    let mut pos = idx.min(s.len());
    while pos < s.len() && !s.is_char_boundary(pos) {
        pos += 1;
    }
    pos
}

fn line_offsets(text: &str) -> Vec<(usize, usize, u32)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut line_no = 1u32;
    for (idx, b) in text.bytes().enumerate() {
        if b == b'\n' {
            out.push((start, idx + 1, line_no));
            start = idx + 1;
            line_no = line_no.saturating_add(1);
        }
    }
    if start < text.len() {
        out.push((start, text.len(), line_no));
    }
    if out.is_empty() {
        out.push((0, 0, 1));
    }
    out
}

type ByteLineRange = (usize, usize, u32, u32, Option<String>);

fn is_list_or_table_start(trimmed: &str) -> bool {
    if trimmed.starts_with('|') || trimmed.starts_with("- ") || trimmed.starts_with("* ") {
        return true;
    }
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    i > 0 && i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1] == b' '
}

fn split_code_ranges(text: &str) -> Vec<ByteLineRange> {
    let lines = line_offsets(text);
    let mut ranges = Vec::new();
    let mut cur_start = lines[0].0;
    let mut cur_line_start = lines[0].2;
    let mut cur_label: Option<String> = None;

    for i in 0..lines.len() {
        let (ls, le, lno) = lines[i];
        let trimmed = text[ls..le].trim_start();
        let is_boundary = trimmed.starts_with("fn ")
            || trimmed.starts_with("pub fn ")
            || trimmed.starts_with("async fn ")
            || trimmed.starts_with("pub async fn ")
            || trimmed.starts_with("struct ")
            || trimmed.starts_with("pub struct ")
            || trimmed.starts_with("enum ")
            || trimmed.starts_with("pub enum ")
            || trimmed.starts_with("impl ")
            || trimmed.starts_with("trait ")
            || trimmed.starts_with("pub trait ")
            || trimmed.starts_with("mod ")
            || trimmed.starts_with("class ")
            || trimmed.starts_with("def ")
            || trimmed.starts_with("function ")
            || trimmed.starts_with("export function ");

        if is_boundary && ls > cur_start {
            let prev_end = lines[i - 1].1;
            let prev_line_end = lines[i - 1].2 + 1;
            ranges.push((
                cur_start,
                prev_end,
                cur_line_start,
                prev_line_end,
                cur_label.take(),
            ));
            cur_start = ls;
            cur_line_start = lno;
        }
        if is_boundary && cur_label.is_none() {
            cur_label = Some(trimmed.trim_end().chars().take(64).collect());
        }
    }

    let last = lines[lines.len() - 1];
    ranges.push((cur_start, last.1, cur_line_start, last.2 + 1, cur_label));
    ranges
}

fn split_discourse_ranges(text: &str) -> Vec<ByteLineRange> {
    let lines = line_offsets(text);
    let mut ranges = Vec::new();
    let mut cur_start = lines[0].0;
    let mut cur_line_start = lines[0].2;
    let mut cur_label: Option<String> = None;
    let mut in_fence = false;

    for i in 0..lines.len() {
        let (ls, le, lno) = lines[i];
        let trimmed = text[ls..le].trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
        }
        if !in_fence && trimmed.starts_with('#') && ls > cur_start {
            let prev_end = lines[i - 1].1;
            let prev_line_end = lines[i - 1].2 + 1;
            ranges.push((
                cur_start,
                prev_end,
                cur_line_start,
                prev_line_end,
                cur_label.take(),
            ));
            cur_start = ls;
            cur_line_start = lno;
            cur_label = Some(trimmed.chars().take(64).collect());
            continue;
        }
        if cur_label.is_none() && trimmed.starts_with('#') {
            cur_label = Some(trimmed.chars().take(64).collect());
        }
        if !in_fence && trimmed.is_empty() && ls > cur_start {
            let prev_end = lines[i - 1].1;
            let prev_line_end = lines[i - 1].2 + 1;
            ranges.push((
                cur_start,
                prev_end,
                cur_line_start,
                prev_line_end,
                cur_label.take(),
            ));
            cur_start = le;
            cur_line_start = lno + 1;
        }
    }

    let last = lines[lines.len() - 1];
    if cur_start < last.1 || ranges.is_empty() {
        ranges.push((cur_start, last.1, cur_line_start, last.2 + 1, cur_label));
    }
    ranges
}

fn pack_discourse_ranges(
    text: &str,
    ranges: Vec<ByteLineRange>,
    page_token_limit: u32,
    estimator: &dyn TokenEstimator,
) -> Vec<ByteLineRange> {
    let hard_limit = u64::from(page_token_limit.max(16));
    let prose_limit = hard_limit.min(160);
    let mut packed: Vec<ByteLineRange> = Vec::with_capacity(ranges.len());

    for next in ranges {
        let Some((cur_start, cur_end, _cur_ls, cur_le, cur_label)) = packed.last_mut() else {
            packed.push(next);
            continue;
        };
        let (next_start, next_end, _next_ls, next_le, next_label) = next;
        let allow_across_heading = next_label.is_none()
            || (cur_label.is_some()
                && estimator.estimate(&text[*cur_start..*cur_end]).estimated <= 64
                && is_list_or_table_start(text[next_start..next_end].trim_start()));
        let next_is_table = text[next_start..next_end].trim_start().starts_with('|');
        let cur_has_table = text[*cur_start..*cur_end].contains("\n|")
            || text[*cur_start..*cur_end].trim_start().starts_with('|');
        let merge_limit = if next_is_table || cur_has_table {
            hard_limit
        } else {
            prose_limit
        };
        if allow_across_heading
            && estimator.estimate(&text[*cur_start..next_end]).estimated <= merge_limit
        {
            *cur_end = next_end;
            *cur_le = next_le;
        } else {
            packed.push((next_start, next_end, _next_ls, next_le, next_label));
        }
    }

    packed
}

fn split_log_ranges(text: &str) -> Vec<ByteLineRange> {
    let lines = line_offsets(text);
    let mut ranges = Vec::new();
    let mut cur_start = lines[0].0;
    let mut cur_line_start = lines[0].2;
    let mut cur_label: Option<String> = None;

    for i in 0..lines.len() {
        let (ls, le, lno) = lines[i];
        let trimmed = text[ls..le].trim();
        let is_block_header = trimmed.starts_with("test ")
            || trimmed.starts_with("FAILED")
            || trimmed.starts_with("thread '")
            || trimmed.starts_with("error[")
            || trimmed.starts_with("Error:")
            || trimmed.starts_with("PANIC")
            || trimmed.starts_with("Traceback ");
        if is_block_header && ls > cur_start {
            let prev_end = lines[i - 1].1;
            let prev_line_end = lines[i - 1].2 + 1;
            ranges.push((
                cur_start,
                prev_end,
                cur_line_start,
                prev_line_end,
                cur_label.take(),
            ));
            cur_start = ls;
            cur_line_start = lno;
        }
        if is_block_header && cur_label.is_none() {
            cur_label = Some(trimmed.chars().take(64).collect());
        }
    }

    let last = lines[lines.len() - 1];
    ranges.push((cur_start, last.1, cur_line_start, last.2 + 1, cur_label));
    ranges
}

#[allow(clippy::too_many_arguments)]
fn split_mega_atom(
    blob_id: BlobId,
    full_text: &str,
    start: usize,
    end: usize,
    line_start: u32,
    label: Option<String>,
    page_token_limit: u32,
    estimator: &dyn TokenEstimator,
    next_atom_id: &mut u64,
    out: &mut Vec<LogicalAtom>,
) {
    let slice = &full_text[start..end];
    let limit = u64::from(page_token_limit.max(16));
    if estimator.estimate(slice).estimated <= limit {
        let line_count = slice.bytes().filter(|&b| b == b'\n').count() as u32 + 1;
        let id = AtomId(*next_atom_id);
        *next_atom_id += 1;
        let span = SourceSpan::new(
            blob_id,
            (start as u64)..(end as u64),
            line_start..(line_start + line_count),
            Some(id),
        )
        .expect("valid byte/line ranges");
        out.push(LogicalAtom {
            atom_id: id,
            span,
            text: slice.to_owned(),
            label,
        });
        return;
    }

    // Forward scan: each chunk is found by galloping from the previous chunk's size, so no
    // estimate ever covers more than about twice one chunk.
    let mut cur_line = line_start;
    for (chunk_idx, range) in split_by_token_limit(full_text, start, end, limit, estimator)
        .into_iter()
        .enumerate()
    {
        let part = &full_text[range.clone()];
        let lines_in_part = part.bytes().filter(|&b| b == b'\n').count() as u32;
        let end_line = cur_line + lines_in_part.max(1);
        let id = AtomId(*next_atom_id);
        *next_atom_id += 1;
        let part_label = label
            .as_ref()
            .map(|l| format!("{l} (part {})", chunk_idx + 1));
        let span = SourceSpan::new(
            blob_id,
            (range.start as u64)..(range.end as u64),
            cur_line..end_line,
            Some(id),
        )
        .expect("valid mega-atom subspan");
        out.push(LogicalAtom {
            atom_id: id,
            span,
            text: part.to_owned(),
            label: part_label,
        });
        cur_line += lines_in_part;
    }
}

/// Splits `text[start..end]` into consecutive byte ranges whose estimates fit `limit`.
///
/// Work is linear in the text: every chunk is located by doubling from the previous chunk's size
/// and then bisecting, so no estimate covers much more than one chunk. Cuts fall on UTF-8
/// boundaries and prefer a newline in the latter half of the chunk. Every range is non-empty.
pub fn split_by_token_limit(
    text: &str,
    start: usize,
    end: usize,
    limit: u64,
    estimator: &dyn TokenEstimator,
) -> Vec<std::ops::Range<usize>> {
    let mut ranges = Vec::new();
    let mut pos = start;
    let mut hint = usize::try_from(limit)
        .unwrap_or(usize::MAX)
        .clamp(16, 1 << 20);
    while pos < end {
        let cut = next_chunk_end(text, pos, end, limit, hint, |s| {
            estimator.estimate(s).estimated
        });
        hint = (cut - pos).max(16);
        ranges.push(pos..cut);
        pos = cut;
    }
    ranges
}

pub(crate) fn next_chunk_end(
    text: &str,
    pos: usize,
    end: usize,
    limit: u64,
    hint: usize,
    count: impl Fn(&str) -> u64,
) -> usize {
    let est = |to: usize| count(&text[pos..to]);
    let mut good = pos;
    let mut good_est = 0u64;
    let mut window = hint;
    // Gallop forward until a window no longer fits, or the end is reached.
    let (mut bad, mut bad_est) = loop {
        let cand = floor_char_boundary(text, pos.saturating_add(window).min(end));
        if cand > good {
            let e = est(cand);
            if e > limit {
                break (cand, e);
            }
            if cand >= end {
                return end;
            }
            good = cand;
            good_est = e;
        }
        window = window.saturating_mul(2);
    };
    // Narrow [good, bad) by interpolating on the estimate, with a bisection step every other
    // round so a badly non-linear estimator still converges. Stop once the gap is under 1/32 of
    // the chunk: the chunk is then nearly full and further probes would only rescan it.
    let mut round = 0u32;
    while bad - good > 1 && (bad - good) * 32 > (good - pos).max(32) {
        let span = (bad - good) as u128;
        let mut mid = if round.is_multiple_of(2) && bad_est > good_est {
            let num = u128::from(limit - good_est) * span;
            good + (num / u128::from(bad_est - good_est)) as usize
        } else {
            good + (bad - good) / 2
        };
        round += 1;
        mid = floor_char_boundary(text, mid.clamp(good + 1, bad - 1));
        if mid <= good {
            mid = ceil_char_boundary(text, good + 1);
            if mid >= bad {
                break;
            }
        }
        let e = est(mid);
        if e <= limit {
            good = mid;
            good_est = e;
        } else {
            bad = mid;
            bad_est = e;
        }
    }
    if good == pos {
        // Not even one character fits: emit it alone so the scan always advances.
        return ceil_char_boundary(text, pos + 1);
    }
    let sub = &text[pos..good];
    if let Some(nl_rel) = sub.rfind('\n')
        && nl_rel >= sub.len() / 2
    {
        let cut = pos + nl_rel + 1;
        // Shorter than a prefix that fit, so it fits for monotone estimators; check anyway.
        if est(cut) <= limit {
            return cut;
        }
    }
    good
}

impl Segmenter for DefaultLogicalSegmenter {
    fn segment(
        &self,
        blob_id: BlobId,
        kind: &BlobKind,
        bytes: &[u8],
        page_token_limit: u32,
        estimator: &dyn TokenEstimator,
    ) -> Vec<LogicalAtom> {
        let mut next_atom_id = 1u64;

        // Guardrail against binary / non-UTF-8 dumps or redacted tombstones.
        if matches!(kind, BlobKind::Binary { .. } | BlobKind::Redacted { .. })
            || std::str::from_utf8(bytes).is_err()
        {
            let id = AtomId(1);
            let desc = match kind {
                BlobKind::Redacted {
                    original_len,
                    reason,
                } => format!("[REDACTED blob ({original_len} bytes): {reason:?}]"),
                BlobKind::Binary {
                    mime,
                    byte_len,
                    preview_hex,
                } => format!("[BINARY {mime}, {byte_len} bytes, preview={preview_hex}]"),
                _ => format!(
                    "[BINARY / non-UTF-8 payload: {} bytes, header={}]",
                    bytes.len(),
                    hex::encode(&bytes[..bytes.len().min(16)])
                ),
            };
            let span = SourceSpan::new(blob_id, 0..(bytes.len() as u64), 1..2, Some(id))
                .expect("valid binary span");
            return vec![LogicalAtom {
                atom_id: id,
                span,
                text: desc,
                label: Some("binary/redacted".into()),
            }];
        }

        let text = std::str::from_utf8(bytes).expect("checked valid UTF-8 above");
        if text.len() > MAX_SEGMENTED_BLOB_BYTES {
            // Too large to segment at all: one atom spans the blob, carrying only a preview.
            let id = AtomId(1);
            let preview_end = floor_char_boundary(text, EXTERNALIZED_PREVIEW_BYTES);
            let lines = text.bytes().filter(|&b| b == b'\n').count() as u32 + 1;
            let span = SourceSpan::new(blob_id, 0..(bytes.len() as u64), 1..(1 + lines), Some(id))
                .expect("valid externalized span");
            return vec![LogicalAtom {
                atom_id: id,
                span,
                text: format!(
                    "{}\n[externalized: {} bytes; read the blob by handle for the rest]",
                    &text[..preview_end],
                    bytes.len()
                ),
                label: Some("externalized".into()),
            }];
        }
        if text.is_empty() {
            let id = AtomId(1);
            let span = SourceSpan::new(blob_id, 0..0, 1..1, Some(id)).expect("valid empty span");
            return vec![LogicalAtom {
                atom_id: id,
                span,
                text: String::new(),
                label: None,
            }];
        }

        let raw_ranges: Vec<ByteLineRange> = match kind {
            BlobKind::CodeSnapshot { .. } => split_code_ranges(text),
            BlobKind::LogOutput => split_log_ranges(text),
            BlobKind::ToolPair { tool_name } => {
                if estimator.estimate(text).estimated <= u64::from(page_token_limit.max(16)) {
                    let line_cnt = text.bytes().filter(|&b| b == b'\n').count() as u32 + 1;
                    vec![(0, text.len(), 1, 1 + line_cnt, Some(tool_name.clone()))]
                } else {
                    split_log_ranges(text)
                }
            }
            BlobKind::TurnText | BlobKind::StructuredData { .. } | BlobKind::Multimodal { .. } => {
                let initial = split_discourse_ranges(text);
                pack_discourse_ranges(text, initial, page_token_limit, estimator)
            }
            BlobKind::Binary { .. } | BlobKind::Redacted { .. } => unreachable!(),
        };

        let mut atoms = Vec::new();
        for (start, end, line_start, _line_end, label) in raw_ranges {
            split_mega_atom(
                blob_id,
                text,
                start,
                end,
                line_start,
                label,
                page_token_limit,
                estimator,
                &mut next_atom_id,
                &mut atoms,
            );
        }
        atoms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mega_atom_minified_single_line_respects_page_token_limit_and_utf8() {
        let segmenter = DefaultLogicalSegmenter;
        let huge_minified = "你好{key:\"val\",}".repeat(600);
        let blob_id = BlobId([9u8; 32]);
        let limit = 120;
        let atoms = segmenter.segment(
            blob_id,
            &BlobKind::StructuredData {
                format: crate::types::DataFormat::Json,
            },
            huge_minified.as_bytes(),
            limit,
            &DefaultHeuristicEstimator,
        );
        assert!(atoms.len() > 1);
        let mut reconstructed = String::new();
        for atom in &atoms {
            let est = DefaultHeuristicEstimator.estimate(&atom.text).estimated;
            assert!(
                est <= u64::from(limit),
                "atom exceeded limit: {est} > {limit}"
            );
            reconstructed.push_str(&atom.text);
        }
        assert_eq!(reconstructed, huge_minified);
    }

    #[test]
    fn binary_payload_stays_safe() {
        let segmenter = DefaultLogicalSegmenter;
        let bytes = [0xffu8, 0x00, 0xfe, 0x89, 0x50, 0x4e, 0x47];
        let atoms = segmenter.segment(
            BlobId([1u8; 32]),
            &BlobKind::TurnText,
            &bytes,
            1000,
            &DefaultHeuristicEstimator,
        );
        assert_eq!(atoms.len(), 1);
        assert!(atoms[0].text.contains("BINARY"));
    }

    #[test]
    fn discourse_packing_keeps_title_and_markdown_table_cohesive_within_page_limit() {
        let segmenter = DefaultLogicalSegmenter;
        let est = DefaultHeuristicEstimator;
        let payload = concat!(
            "Here is the shift rotation sheet for GM social media agents:\n\n",
            "| Day | 8 am - 4 pm | 12 pm - 8 pm |\n",
            "| --- | --- | --- |\n",
            "| Sunday | Admon | Magdy |\n",
            "| Monday | Mostafa | Nemr |\n\n",
            "Let me know if you want changes."
        );
        let blob_id = BlobId([7u8; 32]);

        let cohesive =
            segmenter.segment(blob_id, &BlobKind::TurnText, payload.as_bytes(), 512, &est);
        assert_eq!(cohesive.len(), 1);
        assert!(
            cohesive[0].text.contains("Shift Rotation Sheet")
                || cohesive[0].text.contains("shift rotation sheet")
        );
        assert!(cohesive[0].text.contains("| Sunday | Admon | Magdy |"));

        let split = segmenter.segment(blob_id, &BlobKind::TurnText, payload.as_bytes(), 32, &est);
        assert!(
            split.len() > 1,
            "expected split when payload exceeds small page limit"
        );
        for atom in &split {
            assert!(est.estimate(&atom.text).estimated <= 32);
        }
    }

    struct CountingEstimator {
        calls: std::sync::atomic::AtomicU64,
        bytes: std::sync::atomic::AtomicU64,
    }

    impl CountingEstimator {
        fn new() -> Self {
            Self {
                calls: Default::default(),
                bytes: Default::default(),
            }
        }
    }

    impl TokenEstimator for CountingEstimator {
        fn id(&self) -> &str {
            "counting"
        }
        fn estimate(&self, text: &str) -> crate::token::TokenEstimate {
            use std::sync::atomic::Ordering::Relaxed;
            self.calls.fetch_add(1, Relaxed);
            self.bytes.fetch_add(text.len() as u64, Relaxed);
            DefaultHeuristicEstimator.estimate(text)
        }
    }

    #[test]
    fn sixteen_mb_single_line_blob_is_segmented_in_linear_work() {
        use std::sync::atomic::Ordering::Relaxed;
        let n = 16 * 1024 * 1024;
        let blob: String = "aB3x".repeat(n / 4);
        let est = CountingEstimator::new();
        let atoms = DefaultLogicalSegmenter.segment(
            BlobId([3u8; 32]),
            &BlobKind::StructuredData {
                format: crate::types::DataFormat::Json,
            },
            blob.as_bytes(),
            512,
            &est,
        );
        assert!(atoms.len() > 1000);
        let total: usize = atoms.iter().map(|a| a.text.len()).sum();
        assert_eq!(total, n);
        let scanned = est.bytes.load(Relaxed);
        assert!(
            scanned <= 12 * n as u64,
            "estimators scanned {scanned} bytes for a {n} byte blob"
        );
        let calls = est.calls.load(Relaxed);
        assert!(
            calls <= 8 * atoms.len() as u64 + 16,
            "{calls} estimator calls for {} atoms",
            atoms.len()
        );
    }

    #[test]
    fn blob_above_the_hard_cap_is_one_externalized_atom_without_scanning() {
        use std::sync::atomic::Ordering::Relaxed;
        let blob = "x".repeat(MAX_SEGMENTED_BLOB_BYTES + 1);
        let est = CountingEstimator::new();
        let atoms = DefaultLogicalSegmenter.segment(
            BlobId([4u8; 32]),
            &BlobKind::TurnText,
            blob.as_bytes(),
            512,
            &est,
        );
        assert_eq!(atoms.len(), 1);
        assert_eq!(atoms[0].label.as_deref(), Some("externalized"));
        assert_eq!(atoms[0].span.byte_range.end, blob.len() as u64);
        assert!(atoms[0].text.len() < 4096);
        assert_eq!(est.bytes.load(Relaxed), 0);
    }

    #[test]
    fn split_by_token_limit_covers_text_exactly_with_multibyte_chars() {
        let text = "héllo wörld 你好\n".repeat(500);
        let ranges = split_by_token_limit(&text, 0, text.len(), 40, &DefaultHeuristicEstimator);
        let mut pos = 0;
        for r in &ranges {
            assert_eq!(r.start, pos);
            assert!(r.end > r.start);
            assert!(
                DefaultHeuristicEstimator
                    .estimate(&text[r.clone()])
                    .estimated
                    <= 40
            );
            pos = r.end;
        }
        assert_eq!(pos, text.len());
    }
}
