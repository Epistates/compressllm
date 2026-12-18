use compressllm_core::{
    CompactionDraft, CompactionJob, HandleId, SensitivityTier, TokenEstimator,
    segment::LogicalAtom, segment::Segmenter,
};

use crate::diff::{UnifiedDiffResult, unified_line_diff};
use crate::scrub::{ScrubMode, SecretPiiScrubber};
use crate::segmenters::CompositeSegmenter;
use crate::segmenters::log::clean_log_for_display;
use crate::toc::SmartPage1TocBuilder;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedIngest {
    pub stored_bytes: Vec<u8>,
    pub sensitivity: SensitivityTier,
    pub prompt_text: String,
    pub raw_tokens: u32,
    pub was_deduped: bool,
    pub was_externalized: bool,
    pub scrubbed_findings: usize,
}

/// Deterministic zero-LLM Tier 0 engine (`<1-2ms` ingest optimization + guaranteed extractive compaction).
#[derive(Clone, Debug)]
pub struct Tier0Deterministic {
    pub segmenter: CompositeSegmenter,
    pub scrubber: SecretPiiScrubber,
    pub externalize_above_tokens: u32,
    pub max_diff_hunk_lines: usize,
}

impl Default for Tier0Deterministic {
    fn default() -> Self {
        Self {
            segmenter: CompositeSegmenter::new(),
            scrubber: SecretPiiScrubber::new(ScrubMode::Redact),
            externalize_above_tokens: 4_000,
            max_diff_hunk_lines: 24,
        }
    }
}

impl Tier0Deterministic {
    pub fn new(scrub_mode: ScrubMode, externalize_above_tokens: u32) -> Self {
        Self {
            segmenter: CompositeSegmenter::new(),
            scrubber: SecretPiiScrubber::new(scrub_mode),
            externalize_above_tokens,
            max_diff_hunk_lines: 24,
        }
    }

    /// Runs pre-ingest scrubbing, log cleaning, forward-only file-read dedup, and pre-`L0` externalization.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_ingest(
        &self,
        uri: Option<&str>,
        previous_snapshot: Option<(&str, HandleId)>,
        kind: &compressllm_core::BlobKind,
        raw_bytes: &[u8],
        base_sensitivity: SensitivityTier,
        handle: HandleId,
        page_token_limit: u32,
        estimator: &dyn TokenEstimator,
        atoms: &[LogicalAtom],
    ) -> PreparedIngest {
        let scrub = self.scrubber.scan_and_apply(raw_bytes, base_sensitivity);
        let stored_bytes = scrub.bytes;
        let scrubbed_findings = scrub.findings.len();
        let sensitivity = scrub.effective_sensitivity;

        let Ok(utf8) = std::str::from_utf8(&stored_bytes) else {
            let prompt_text = format!(
                "[Binary payload ({} bytes) {}]",
                stored_bytes.len(),
                handle.format_rendered(1, page_token_limit, Some("bin"))
            );
            return PreparedIngest {
                stored_bytes,
                sensitivity,
                prompt_text,
                raw_tokens: 1,
                was_deduped: false,
                was_externalized: true,
                scrubbed_findings,
            };
        };

        let display_text = if matches!(kind, compressllm_core::BlobKind::LogOutput) {
            clean_log_for_display(utf8)
        } else {
            utf8.to_owned()
        };

        let raw_tokens =
            u32::try_from(estimator.estimate(utf8).estimated.max(1)).unwrap_or(u32::MAX);
        let rendered_handle =
            handle.format_rendered(raw_tokens, page_token_limit, kind.short_glyph());

        // Forward-only file-read deduplication (never mutates earlier L0 read -> 0 prefix cache break!)
        if let (Some(path), Some((prev_text, prev_handle))) = (uri, previous_snapshot) {
            match unified_line_diff(prev_text, utf8, self.max_diff_hunk_lines) {
                UnifiedDiffResult::Unchanged => {
                    return PreparedIngest {
                        stored_bytes,
                        sensitivity,
                        prompt_text: format!(
                            "[Unchanged snapshot {path} (identical to {prev_handle}) {rendered_handle}]"
                        ),
                        raw_tokens,
                        was_deduped: true,
                        was_externalized: false,
                        scrubbed_findings,
                    };
                }
                UnifiedDiffResult::Changed {
                    added,
                    removed,
                    diff_text,
                } => {
                    return PreparedIngest {
                        stored_bytes,
                        sensitivity,
                        prompt_text: format!(
                            "[Forward diff {path} (+{added}/-{removed} vs {prev_handle}) {rendered_handle}]\n{diff_text}"
                        ),
                        raw_tokens,
                        was_deduped: true,
                        was_externalized: false,
                        scrubbed_findings,
                    };
                }
            }
        }

        // Pre-L0 huge-output externalization with Smart Page-1 Structural ToC
        let cleaned_tokens = estimator.estimate(&display_text).estimated;
        if cleaned_tokens > u64::from(self.externalize_above_tokens) {
            let toc = SmartPage1TocBuilder::build(atoms, page_token_limit, estimator, 6)
                .unwrap_or_default();
            let head: String = display_text.lines().take(6).collect::<Vec<_>>().join("\n");
            let prompt_text = format!(
                "[Externalized output {rendered_handle}]\n{toc}\n{head}\n[... rest externalized; call recall({handle}) ...]"
            );
            return PreparedIngest {
                stored_bytes,
                sensitivity,
                prompt_text,
                raw_tokens,
                was_deduped: false,
                was_externalized: true,
                scrubbed_findings,
            };
        }

        PreparedIngest {
            stored_bytes,
            sensitivity,
            prompt_text: display_text,
            raw_tokens,
            was_deduped: false,
            was_externalized: false,
            scrubbed_findings,
        }
    }

    /// Segments bytes using `CompositeSegmenter` (tree-sitter AST, log/ANSI, structured, fallback).
    pub fn segment(
        &self,
        blob_id: compressllm_core::BlobId,
        kind: &compressllm_core::BlobKind,
        bytes: &[u8],
        page_token_limit: u32,
        estimator: &dyn TokenEstimator,
    ) -> Vec<LogicalAtom> {
        self.segmenter
            .segment(blob_id, kind, bytes, page_token_limit, estimator)
    }

    /// Zero-LLM extractive compaction preserving error polarity, exit codes, modified resources,
    /// and explicit `[tag]` citations so `SpanAligner` binds cleanly with `ExactCitation`.
    pub fn compact_job_deterministic(&self, job: &CompactionJob) -> CompactionDraft {
        let mut lines = Vec::new();

        // Priority 1: Preserve all failure / panic / non-zero exit lines first (never flip polarity).
        for ta in &job.tagged_atoms {
            let cleaned = clean_log_for_display(&ta.atom.text);
            for raw_line in cleaned.lines() {
                let l = raw_line.trim();
                if l.contains("FAILED")
                    || l.contains("PANIC")
                    || l.contains("error[")
                    || l.contains("Error:")
                    || l.contains("exit=")
                    || l.contains("exit code")
                {
                    let excerpt: String = l.chars().take(120).collect();
                    lines.push(format!("{excerpt} [{}]", ta.tag_index));
                    break;
                }
            }
            if lines.len() >= 4 {
                break;
            }
        }

        // Priority 2: Representative claims from remaining atoms up to 6 lines total.
        for ta in &job.tagged_atoms {
            if lines.len() >= 6 {
                break;
            }
            let tag_suffix = format!("[{}]", ta.tag_index);
            if lines.iter().any(|l| l.ends_with(&tag_suffix)) {
                continue;
            }
            let headline = ta
                .atom
                .label
                .as_deref()
                .or_else(|| ta.atom.text.lines().next())
                .unwrap_or("turn data")
                .trim();
            if !headline.is_empty() {
                let excerpt: String = headline.chars().take(96).collect();
                lines.push(format!("{excerpt} {tag_suffix}"));
            }
        }

        if lines.is_empty() {
            lines.push("Archived epoch turns [1]".to_owned());
        }

        CompactionDraft {
            text: lines.join("\n"),
            fact_slot_updates: Vec::new(),
        }
    }
}
