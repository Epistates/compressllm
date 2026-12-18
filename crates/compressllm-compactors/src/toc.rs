use compressllm_core::{TokenEstimator, segment::LogicalAtom};

/// Builds bounded Smart Page-1 Structural Tables of Contents with 1-indexed page numbers.
pub struct SmartPage1TocBuilder;

impl SmartPage1TocBuilder {
    pub fn build(
        atoms: &[LogicalAtom],
        page_token_limit: u32,
        estimator: &dyn TokenEstimator,
        max_entries: usize,
    ) -> Option<String> {
        if atoms.is_empty() {
            return None;
        }
        let limit = u64::from(page_token_limit.max(64));
        let mut page = 1u32;
        let mut page_tokens = 0u64;
        let mut entries = Vec::new();

        for (idx, atom) in atoms.iter().enumerate() {
            let toks = estimator.estimate(&atom.text).estimated.max(1);
            if page_tokens > 0 && page_tokens.saturating_add(toks) > limit {
                page = page.saturating_add(1);
                page_tokens = 0;
            }
            page_tokens = page_tokens.saturating_add(toks);

            if let Some(ref label) = atom.label {
                if entries.len() < max_entries.max(1) {
                    entries.push(format!(
                        "p{page}: {label} (L{})",
                        atom.span.line_range.start
                    ));
                }
            } else if idx == 0 && entries.len() < max_entries.max(1) {
                entries.push(format!(
                    "p{page}: atom #1 (L{})",
                    atom.span.line_range.start
                ));
            }
        }

        if entries.is_empty() {
            Some(format!("[ToC: {} pages, {} atoms]", page, atoms.len()))
        } else {
            Some(format!(
                "[ToC ({} pages, {} atoms): {}]",
                page,
                atoms.len(),
                entries.join(" | ")
            ))
        }
    }
}
