#[cfg(feature = "ast")]
pub mod ast;
pub mod bounds;
pub mod log;
pub mod structured;

use compressllm_core::{
    BlobId, BlobKind, TokenEstimator, segment::DefaultLogicalSegmenter, segment::LogicalAtom,
    segment::MAX_SEGMENTED_BLOB_BYTES, segment::Segmenter,
};

#[cfg(feature = "ast")]
use self::ast::AstCodeSegmenter;
use self::log::LogSegmenter;
use self::structured::StructuredSegmenter;

/// Unified structure-aware `Segmenter` dispatching by `BlobKind` and source file extension.
#[derive(Clone, Debug, Default)]
pub struct CompositeSegmenter {
    #[cfg(feature = "ast")]
    ast: AstCodeSegmenter,
    log: LogSegmenter,
    structured: StructuredSegmenter,
    fallback: DefaultLogicalSegmenter,
}

impl CompositeSegmenter {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Segmenter for CompositeSegmenter {
    fn segment(
        &self,
        blob_id: BlobId,
        kind: &BlobKind,
        bytes: &[u8],
        page_token_limit: u32,
        estimator: &dyn TokenEstimator,
    ) -> Vec<LogicalAtom> {
        if bytes.len() > MAX_SEGMENTED_BLOB_BYTES {
            // The default segmenter stores an oversized blob as one externalized atom.
            return self
                .fallback
                .segment(blob_id, kind, bytes, page_token_limit, estimator);
        }
        match kind {
            #[cfg(feature = "ast")]
            BlobKind::CodeSnapshot { uri, .. } => {
                self.ast
                    .segment_code(blob_id, uri, bytes, page_token_limit, estimator)
            }
            #[cfg(not(feature = "ast"))]
            BlobKind::CodeSnapshot { .. } => {
                self.fallback
                    .segment(blob_id, kind, bytes, page_token_limit, estimator)
            }
            BlobKind::LogOutput => {
                self.log
                    .segment_log(blob_id, bytes, page_token_limit, estimator)
            }
            BlobKind::StructuredData { format } => self.structured.segment_structured(
                blob_id,
                format,
                bytes,
                page_token_limit,
                estimator,
            ),
            _ => self
                .fallback
                .segment(blob_id, kind, bytes, page_token_limit, estimator),
        }
    }
}
