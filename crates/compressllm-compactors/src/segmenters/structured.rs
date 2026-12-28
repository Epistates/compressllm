use compressllm_core::{
    BlobId, BlobKind, DataFormat, TokenEstimator, segment::DefaultLogicalSegmenter,
    segment::LogicalAtom, segment::Segmenter,
};

use crate::segmenters::bounds::enforce_mega_atom_bounds;

/// Segments structured JSON/YAML/CSV/Markdown-table blobs while preserving headers/key labels.
#[derive(Clone, Debug, Default)]
pub struct StructuredSegmenter {
    fallback: DefaultLogicalSegmenter,
}

impl StructuredSegmenter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn segment_structured(
        &self,
        blob_id: BlobId,
        format: &DataFormat,
        bytes: &[u8],
        page_token_limit: u32,
        estimator: &dyn TokenEstimator,
    ) -> Vec<LogicalAtom> {
        let Ok(text) = std::str::from_utf8(bytes) else {
            return self.fallback.segment(
                blob_id,
                &BlobKind::StructuredData {
                    format: format.clone(),
                },
                bytes,
                page_token_limit,
                estimator,
            );
        };
        if text.is_empty() {
            return self.fallback.segment(
                blob_id,
                &BlobKind::StructuredData {
                    format: format.clone(),
                },
                bytes,
                page_token_limit,
                estimator,
            );
        }

        let chunks = match format {
            DataFormat::MarkdownTable | DataFormat::Csv => split_table_or_csv_chunks(text),
            DataFormat::Yaml | DataFormat::Json => split_top_level_key_chunks(text),
            _ => vec![(0, text.len(), Some("data".into()))],
        };

        enforce_mega_atom_bounds(blob_id, text, chunks, page_token_limit, estimator)
    }
}

fn split_table_or_csv_chunks(text: &str) -> Vec<(usize, usize, Option<String>)> {
    let mut lines = text.split_inclusive('\n');
    let Some(header_line) = lines.next() else {
        return vec![(0, text.len(), None)];
    };
    let header_label = header_line.trim().chars().take(72).collect::<String>();
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut offset = header_line.len();
    let mut row_in_chunk = 1usize;

    for line in lines {
        offset += line.len();
        row_in_chunk += 1;
        if row_in_chunk >= 12 {
            chunks.push((start, offset, Some(format!("table({header_label})"))));
            start = offset;
            row_in_chunk = 0;
        }
    }
    if start < text.len() {
        chunks.push((start, text.len(), Some(format!("table({header_label})"))));
    }
    chunks
}

fn split_top_level_key_chunks(text: &str) -> Vec<(usize, usize, Option<String>)> {
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut cur_label: Option<String> = None;
    let mut offset = 0usize;

    for line in text.split_inclusive('\n') {
        let is_top_key = !line.starts_with(' ')
            && !line.starts_with('\t')
            && (line.contains(':') || line.trim_start().starts_with("- "))
            && line.trim() != "{"
            && line.trim() != "}";
        if is_top_key && offset > start {
            chunks.push((start, offset, cur_label.take()));
            start = offset;
        }
        if is_top_key && cur_label.is_none() {
            cur_label = Some(line.trim().chars().take(64).collect());
        }
        offset += line.len();
    }
    if start < text.len() {
        chunks.push((start, text.len(), cur_label));
    }
    if chunks.is_empty() {
        chunks.push((0, text.len(), Some("structured".into())));
    }
    chunks
}
