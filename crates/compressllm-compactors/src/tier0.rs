use compressllm_core::{
    CompactionDraft, CompactionJob, HandleId, SensitivityTier, TokenCalibrator, TokenEstimator,
    assembler::fit_text_to_tokens, evidence::Evidence, segment::LogicalAtom, segment::Segmenter,
};

use crate::scrub::{ScrubMode, SecretPiiScrubber};
use crate::segmenters::CompositeSegmenter;
use crate::segmenters::log::clean_log_for_display;
use compressllm_core::diff::{UnifiedDiffResult, unified_line_diff};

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

/// Deterministic zero-LLM ingest and extractive compaction.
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
        _atoms: &[LogicalAtom],
    ) -> PreparedIngest {
        let scrub = self.scrubber.scan_and_apply(raw_bytes, base_sensitivity);
        let stored_bytes = scrub.bytes;
        let scrubbed_findings = scrub.findings.len();
        let mut sensitivity = scrub.effective_sensitivity;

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
            let previous = self
                .scrubber
                .scan_and_apply(prev_text.as_bytes(), base_sensitivity);
            sensitivity = sensitivity.join(previous.effective_sensitivity);
            let previous_text = String::from_utf8_lossy(&previous.bytes);
            let path = compressllm_core::clip_chars(path, 160);
            match unified_line_diff(&previous_text, utf8, self.max_diff_hunk_lines) {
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
                    let diff_text = fit_text_to_tokens(
                        &diff_text,
                        u64::from(page_token_limit.min(384)),
                        estimator,
                        &TokenCalibrator::new(),
                    );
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

        // Only use text after scrubbing, including in the preview.
        let cleaned_tokens = if matches!(kind, compressllm_core::BlobKind::LogOutput) {
            estimator.estimate(&display_text).estimated
        } else {
            u64::from(raw_tokens)
        };
        if cleaned_tokens > u64::from(self.externalize_above_tokens) {
            let mut evidence = Evidence::default();
            evidence.push(&display_text, None, false);
            let preview = evidence.render(u64::from(page_token_limit.min(192)), estimator);
            let prompt_text = format!("[Externalized output {rendered_handle}]\n{preview}");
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
    /// and explicit `[tag]` citations using the supplied [`TokenEstimator`].
    pub fn compact_job_deterministic_with(
        &self,
        job: &CompactionJob,
        estimator: &dyn TokenEstimator,
    ) -> CompactionDraft {
        CompactionDraft {
            text: compressllm_core::evidence::summarize(
                &job.tagged_atoms,
                true,
                job.budget_tokens,
                estimator,
            ),
            fact_slot_updates: Vec::new(),
        }
    }

    /// Zero-LLM extractive compaction preserving error polarity, exit codes, modified resources,
    /// and explicit `[tag]` citations so `SpanAligner` binds cleanly with `ExactCitation`.
    pub fn compact_job_deterministic(&self, job: &CompactionJob) -> CompactionDraft {
        self.compact_job_deterministic_with(job, &compressllm_core::DefaultHeuristicEstimator)
    }
}
