use crate::error::KernelError;
use crate::token::{TokenEstimate, TokenEstimator, content_upper_bound};

/// Supported exact BPE encodings via `tiktoken-rs` (feature-gated behind `bpe`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TiktokenEncoding {
    O200kBase,
    Cl100kBase,
}

/// Exact BPE tokenizer estimator for high-precision turn-1 token budgeting alongside `TokenCalibrator`.
pub struct TiktokenEstimator {
    encoding: TiktokenEncoding,
    bpe: tiktoken_rs::CoreBPE,
}

impl std::fmt::Debug for TiktokenEstimator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TiktokenEstimator")
            .field("encoding", &self.encoding)
            .finish_non_exhaustive()
    }
}

impl TiktokenEstimator {
    pub fn new(encoding: TiktokenEncoding) -> Result<Self, KernelError> {
        let bpe = match encoding {
            TiktokenEncoding::O200kBase => tiktoken_rs::o200k_base(),
            TiktokenEncoding::Cl100kBase => tiktoken_rs::cl100k_base(),
        }
        .map_err(|e| KernelError::InvariantViolation(format!("tiktoken init failed: {e}")))?;
        Ok(Self { encoding, bpe })
    }

    pub fn o200k_base() -> Result<Self, KernelError> {
        Self::new(TiktokenEncoding::O200kBase)
    }

    pub fn cl100k_base() -> Result<Self, KernelError> {
        Self::new(TiktokenEncoding::Cl100kBase)
    }
}

impl TokenEstimator for TiktokenEstimator {
    fn id(&self) -> &str {
        match self.encoding {
            TiktokenEncoding::O200kBase => "tiktoken.o200k_base",
            TiktokenEncoding::Cl100kBase => "tiktoken.cl100k_base",
        }
    }

    fn estimate(&self, text: &str) -> TokenEstimate {
        if text.is_empty() {
            return TokenEstimate::ZERO;
        }
        // Message content is ordinary text. Sentinel-like substrings in source code
        // or transcripts are not tokenizer control tokens.
        let exact = self.bpe.encode_ordinary(text).len() as u64;
        TokenEstimate {
            estimated: exact,
            // The count is exact for this tokenizer, not for the model that receives the prompt.
            // Claude's tokenizer counts more than `o200k_base` for the same text (1.1x to 1.4x
            // on prose and code in practice), and this estimator does not know the target, so
            // the bound assumes up to 1.5x. Dense text (base64, CJK, minified) can be worse for
            // some tokenizers, so it is also at least the content bound.
            worst_case_upper_bound: exact
                .saturating_add(exact / 2)
                .max(content_upper_bound(text)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiktoken_estimator_counts_exact_tokens_across_encodings() {
        let o200k = TiktokenEstimator::o200k_base().unwrap();
        let cl100k = TiktokenEstimator::cl100k_base().unwrap();
        assert_eq!(o200k.id(), "tiktoken.o200k_base");
        assert_eq!(cl100k.id(), "tiktoken.cl100k_base");

        assert!(o200k.estimate("<|endoftext|>").estimated > 1);
        assert!(cl100k.estimate("<|endoftext|>").estimated > 1);
        assert_eq!(o200k.estimate(""), TokenEstimate::ZERO);
        assert_eq!(cl100k.estimate(""), TokenEstimate::ZERO);

        let prose = o200k.estimate("CompressLLM preserves KV-cache prefix hits cleanly.");
        let code = o200k.estimate("pub fn validate_jwt(skew_ms: u64) -> bool { skew_ms <= 300 }");
        let json_sample = cl100k.estimate(r#"{"status":429,"endpoint":"/v1/auth"}"#);
        let cjk = o200k.estimate("高速コンテキスト圧縮と正確なトークン計算");

        assert!(prose.estimated > 5 && prose.estimated < prose.worst_case_upper_bound + 1);
        assert!(code.estimated >= 10);
        assert!(json_sample.estimated >= 8);
        assert!(cjk.estimated >= 5);
    }
}
