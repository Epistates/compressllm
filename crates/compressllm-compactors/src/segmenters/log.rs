use std::sync::LazyLock;

use compressllm_core::{
    BlobId, BlobKind, TokenEstimator, segment::DefaultLogicalSegmenter, segment::LogicalAtom,
    segment::Segmenter,
};
use regex::Regex;

use crate::segmenters::bounds::enforce_mega_atom_bounds;

static ANSI_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\x1b\[[0-9;?]*[ -/]*[@-~]").expect("valid ANSI regex"));

/// Cleans terminal/build logs for display/compaction:
/// strips ANSI escape codes, resolves carriage-return spinner lines, and collapses `>= 3` repeating identical lines.
pub fn clean_log_for_display(raw: &str) -> String {
    let stripped = ANSI_RE.replace_all(raw, "");
    let mut lines: Vec<String> = Vec::new();
    for raw_line in stripped.lines() {
        // Resolve spinner overwrites (`progress 10%\rprogress 20%\rDone`)
        let final_segment = raw_line.rsplit('\r').next().unwrap_or(raw_line);
        lines.push(final_segment.to_owned());
    }

    let mut collapsed = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        let mut j = i + 1;
        while j < lines.len() && lines[j] == lines[i] {
            j += 1;
        }
        let run_len = j - i;
        if run_len >= 3 {
            collapsed.push(lines[i].clone());
            collapsed.push(format!(
                "[... {} identical lines collapsed ...]",
                run_len - 1
            ));
        } else {
            for line in &lines[i..j] {
                collapsed.push(line.clone());
            }
        }
        i = j;
    }

    collapsed.join("\n")
}

/// Structure-aware log segmenter grouping test failures, build steps, and exceptions + stack traces.
#[derive(Clone, Debug, Default)]
pub struct LogSegmenter {
    fallback: DefaultLogicalSegmenter,
}

impl LogSegmenter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn segment_log(
        &self,
        blob_id: BlobId,
        bytes: &[u8],
        page_token_limit: u32,
        estimator: &dyn TokenEstimator,
    ) -> Vec<LogicalAtom> {
        let Ok(text) = std::str::from_utf8(bytes) else {
            return self.fallback.segment(
                blob_id,
                &BlobKind::LogOutput,
                bytes,
                page_token_limit,
                estimator,
            );
        };
        if text.is_empty() {
            return self.fallback.segment(
                blob_id,
                &BlobKind::LogOutput,
                bytes,
                page_token_limit,
                estimator,
            );
        }

        let mut chunks: Vec<(usize, usize, Option<String>)> = Vec::new();
        let mut start = 0usize;
        let mut cur_label: Option<String> = None;
        let mut offset = 0usize;

        for raw_line in text.split_inclusive('\n') {
            let clean_line = ANSI_RE.replace_all(raw_line, "");
            let final_seg = clean_line.rsplit('\r').next().unwrap_or(&clean_line);
            let trimmed = final_seg.trim_start();
            let is_boundary = trimmed.starts_with("test ")
                || trimmed.starts_with("FAILED")
                || trimmed.starts_with("thread '")
                || trimmed.starts_with("error[")
                || trimmed.starts_with("Error:")
                || trimmed.starts_with("PANIC")
                || trimmed.starts_with("Traceback ")
                || trimmed.starts_with("Compiling ");

            if is_boundary && offset > start {
                chunks.push((start, offset, cur_label.take()));
                start = offset;
            }
            if is_boundary && cur_label.is_none() {
                cur_label = Some(trimmed.trim_end().chars().take(64).collect());
            }
            offset += raw_line.len();
        }

        if start < text.len() {
            chunks.push((start, text.len(), cur_label));
        }

        enforce_mega_atom_bounds(blob_id, text, chunks, page_token_limit, estimator)
    }
}
