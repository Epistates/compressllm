use serde::{Deserialize, Serialize};

use crate::algebra::TrustMask;
use crate::error::KernelError;
use crate::overlay::{CausalOverlay, ConstraintRegister};
use crate::piece::Piece;
use crate::segment::floor_char_boundary;
use crate::sum_tree::SumTree;
use crate::token::{TokenBudget, TokenCalibrator, TokenEstimator};
use crate::types::{BlobId, LsmLevel, TurnRole};
use crate::wire::{CanonicalEncoder, TenantKey, hash_prefix};
use std::collections::BTreeSet;

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[non_exhaustive]
pub enum ProviderCacheProfile {
    #[default]
    Anthropic,
    OpenAi,
    Gemini,
    VllmRadix,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedBlock {
    pub role: TurnRole,
    pub text: String,
    pub trust_mask: TrustMask,
    pub level: LsmLevel,
    pub calibrated_tokens: u64,
    /// The count the hard fit check used for this block (see [`guard_tokens`]). It is never below
    /// `calibrated_tokens`; `0` in data written before it existed means the same as
    /// `calibrated_tokens`.
    #[serde(default)]
    pub guard_tokens: u64,
    pub cache_breakpoint: bool,
    /// The turn a verbatim block shows, so a host that holds the original message for that turn
    /// can send it in place of the text. `None` for summaries, constraints and tail notes.
    #[serde(default)]
    pub source_turn: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderPayload {
    pub profile: ProviderCacheProfile,
    pub system_blocks: Vec<String>,
    pub history_blocks: Vec<RenderedBlock>,
    pub cache_breakpoints: Vec<usize>,
    pub prompt_cache_key: String,
    pub tool_schema_hash: [u8; 32],
}

/// Grammar & cache-control adapter enforcing strict `system`-vs-history channel isolation.
pub trait ProviderRenderer: Send + Sync {
    fn render(&self, assembled: &AssembledPrompt) -> Result<ProviderPayload, KernelError>;
}

#[derive(Clone, Debug, Default)]
pub struct DefaultProviderRenderer {
    pub profile: ProviderCacheProfile,
}

impl ProviderRenderer for DefaultProviderRenderer {
    fn render(&self, assembled: &AssembledPrompt) -> Result<ProviderPayload, KernelError> {
        let mut system_blocks = Vec::with_capacity(assembled.system_l_pin.len());
        for blk in &assembled.system_l_pin {
            if !blk.trust_mask.is_high_integrity() || blk.level != LsmLevel::LPin {
                return Err(KernelError::ChannelIsolationViolation(
                    "system prompt channel attempted to include non-L-Pin data".into(),
                ));
            }
            system_blocks.push(blk.text.clone());
        }

        let mut history_blocks = Vec::new();
        let mut cache_breakpoints = Vec::new();

        for blk in assembled
            .history_l3
            .iter()
            .chain(assembled.history_l2.iter())
            .chain(assembled.history_l1.iter())
            .chain(assembled.history_l0.iter())
            .chain(assembled.ephemeral_post_turn_tail.iter())
        {
            if blk.cache_breakpoint {
                // Breakpoint index into combined history stream.
                cache_breakpoints.push(history_blocks.len());
            }
            history_blocks.push(blk.clone());
        }

        // Enforce provider limits (Anthropic supports at most 4 cache_control breakpoints total;
        // reserve 1 for system_l_pin when present, leaving <= 3 in history).
        if self.profile == ProviderCacheProfile::Anthropic {
            let system_bp = usize::from(!system_blocks.is_empty());
            let max_history_bps = 4usize.saturating_sub(system_bp);
            while cache_breakpoints.len() > max_history_bps {
                cache_breakpoints.remove(0);
            }
        }

        Ok(ProviderPayload {
            profile: self.profile,
            system_blocks,
            history_blocks,
            cache_breakpoints,
            prompt_cache_key: assembled.cache_key_material.clone(),
            tool_schema_hash: assembled.tool_schema_hash,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EphemeralTailEntry {
    pub text: String,
    pub remaining_ttl: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssembledPrompt {
    pub system_l_pin: Vec<RenderedBlock>,
    pub history_l3: Vec<RenderedBlock>,
    pub history_l2: Vec<RenderedBlock>,
    pub history_l1: Vec<RenderedBlock>,
    pub history_l0: Vec<RenderedBlock>,
    /// Strictly AFTER `history_l0` (after active user turn) -> zero prefix shift on Turn N+1.
    pub ephemeral_post_turn_tail: Vec<RenderedBlock>,
    /// Hash strictly over `(tool_schema_hash, system_l_pin, history_l3, history_l2, history_l1, history_l0)`.
    pub prefix_hash: [u8; 32],
    pub total_calibrated_tokens: u64,
    /// The same total as the hard fit check counted it. It equals `total_calibrated_tokens` once
    /// the calibrator has real provider readings, and is larger before (see [`guard_tokens`]).
    /// It never exceeds `effective_limit`.
    #[serde(default)]
    pub total_guard_tokens: u64,
    pub effective_limit: u64,
    pub tool_schema_hash: [u8; 32],
    pub cache_key_material: String,
}

/// Deterministic LSM prompt assembler guaranteeing `I3` (channel isolation), `I4` (prefix stability), and `I5` (hard token cap).
pub struct LsmPromptAssembler;

impl LsmPromptAssembler {
    #[allow(clippy::too_many_arguments)]
    pub fn assemble(
        tenant: &TenantKey,
        session_tag: &str,
        constraints: &ConstraintRegister,
        l3: &SumTree,
        l2: &SumTree,
        l1: &SumTree,
        l0: &SumTree,
        tail_entries: &[EphemeralTailEntry],
        _overlay: &CausalOverlay,
        redacted_blobs: &BTreeSet<BlobId>,
        tool_schema_hash: [u8; 32],
        budget: &TokenBudget,
        estimator: &dyn TokenEstimator,
        calibrator: &TokenCalibrator,
    ) -> Result<AssembledPrompt, KernelError> {
        let effective_limit = budget.effective_limit(calibrator);
        let mut remaining_budget = effective_limit;

        // 1. High-Integrity Track (`L-Pin` ONLY in `system` role)
        let mut system_l_pin = Vec::new();
        for c in constraints.active_constraints() {
            if !c.authority.is_high_integrity() || !c.trust_mask.is_high_integrity() {
                return Err(KernelError::ChannelIsolationViolation(format!(
                    "non-high-integrity constraint {:?} found in ConstraintRegister",
                    c.constraint_id
                )));
            }
            if redacted_blobs.contains(&c.span.blob_id) {
                continue;
            }
            let fitted = fit_text_with(&c.text, remaining_budget, |t| {
                guard_tokens(t, estimator, calibrator)
            });
            let toks = calibrated_tokens(&fitted, estimator, calibrator);
            let guard = guard_tokens(&fitted, estimator, calibrator);
            if guard == 0 && !fitted.is_empty() {
                continue;
            }
            remaining_budget = remaining_budget.saturating_sub(guard);
            if !fitted.is_empty() {
                system_l_pin.push(RenderedBlock {
                    role: TurnRole::System,
                    text: fitted,
                    trust_mask: c.trust_mask,
                    level: LsmLevel::LPin,
                    calibrated_tokens: toks,
                    guard_tokens: guard,
                    cache_breakpoint: false,
                    source_turn: None,
                });
            }
        }
        if let Some(last) = system_l_pin.last_mut() {
            last.cache_breakpoint = true;
        }

        // Prepare candidate blocks for L3, L2, L1, L0, Tail (scrubbing any `Revoked` redacted spans).
        let l3_raw = render_tree_blocks(l3, redacted_blobs, estimator, calibrator);
        let l2_raw = render_tree_blocks(l2, redacted_blobs, estimator, calibrator);
        let l1_raw = render_tree_blocks(l1, redacted_blobs, estimator, calibrator);
        let l0_raw = render_tree_blocks(l0, redacted_blobs, estimator, calibrator);
        let tail_raw: Vec<RenderedBlock> = tail_entries
            .iter()
            .filter(|e| !e.text.trim().is_empty())
            .map(|e| RenderedBlock {
                role: TurnRole::User,
                text: e.text.clone(),
                trust_mask: TrustMask::from_tier(crate::algebra::AuthorityTier::Assistant),
                level: LsmLevel::L0,
                calibrated_tokens: calibrated_tokens(&e.text, estimator, calibrator),
                guard_tokens: guard_tokens(&e.text, estimator, calibrator),
                cache_breakpoint: false,
                source_turn: None,
            })
            .collect();

        let sum_tokens =
            |v: &[RenderedBlock]| -> u64 { v.iter().map(|b| b.calibrated_tokens).sum() };
        let sum_guard = |v: &[RenderedBlock]| -> u64 { v.iter().map(RenderedBlock::guard).sum() };

        // The fit check counts the guard, not the calibrated estimate.
        let all_prefix_tokens =
            sum_guard(&l3_raw) + sum_guard(&l2_raw) + sum_guard(&l1_raw) + sum_guard(&l0_raw);
        let all_tail_tokens = sum_guard(&tail_raw);

        let (history_l3, history_l2, history_l1, history_l0, ephemeral_post_turn_tail) =
            if all_prefix_tokens.saturating_add(all_tail_tokens) <= remaining_budget {
                // Happy fast-path: everything fits untouched -> 100% prefix stability!
                let mut l2 = l2_raw;
                let mut l1 = l1_raw;
                let mut l0 = l0_raw;
                if let Some(last) = l2.last_mut() {
                    last.cache_breakpoint = true;
                }
                if let Some(last) = l1.last_mut() {
                    last.cache_breakpoint = true;
                }
                if let Some(last) = l0.last_mut() {
                    last.cache_breakpoint = true;
                }
                (l3_raw, l2, l1, l0, tail_raw)
            } else {
                // Hard token cap path (I5): allocate budget by priority without ever overflowing:
                // L0 (newest first) -> L1 -> L2 -> L3 -> Tail (last so optional tail yields before history).
                let l0_kept =
                    fit_blocks_from_tail(&l0_raw, &mut remaining_budget, estimator, calibrator);
                let l1_kept =
                    fit_blocks_from_tail(&l1_raw, &mut remaining_budget, estimator, calibrator);
                let l2_kept =
                    fit_blocks_from_tail(&l2_raw, &mut remaining_budget, estimator, calibrator);
                let l3_kept =
                    fit_blocks_from_tail(&l3_raw, &mut remaining_budget, estimator, calibrator);
                let tail_kept =
                    fit_blocks_from_tail(&tail_raw, &mut remaining_budget, estimator, calibrator);
                (l3_kept, l2_kept, l1_kept, l0_kept, tail_kept)
            };

        let prefix_hash = compute_prefix_hash(
            tenant,
            tool_schema_hash,
            &system_l_pin,
            &history_l3,
            &history_l2,
            &history_l1,
            &history_l0,
        );

        let total_calibrated_tokens = sum_tokens(&system_l_pin)
            + sum_tokens(&history_l3)
            + sum_tokens(&history_l2)
            + sum_tokens(&history_l1)
            + sum_tokens(&history_l0)
            + sum_tokens(&ephemeral_post_turn_tail);
        let total_guard_tokens = sum_guard(&system_l_pin)
            + sum_guard(&history_l3)
            + sum_guard(&history_l2)
            + sum_guard(&history_l1)
            + sum_guard(&history_l0)
            + sum_guard(&ephemeral_post_turn_tail);

        let l_pin_hash = hex::encode(&prefix_hash[..8]);
        let cache_key_material = format!("{session_tag}:{l_pin_hash}");

        Ok(AssembledPrompt {
            system_l_pin,
            history_l3,
            history_l2,
            history_l1,
            history_l0,
            ephemeral_post_turn_tail,
            prefix_hash,
            total_calibrated_tokens,
            total_guard_tokens,
            effective_limit,
            tool_schema_hash,
            cache_key_material,
        })
    }
}

fn render_tree_blocks(
    tree: &SumTree,
    redacted_blobs: &BTreeSet<BlobId>,
    estimator: &dyn TokenEstimator,
    calibrator: &TokenCalibrator,
) -> Vec<RenderedBlock> {
    tree.to_vec()
        .into_iter()
        .map(|piece| {
            let is_revoked = piece
                .all_source_spans()
                .iter()
                .any(|s| redacted_blobs.contains(&s.blob_id));
            let text = if is_revoked {
                "[REDACTED]".to_owned()
            } else {
                piece.render_text()
            };
            let source_turn = match &piece {
                Piece::Verbatim(v) if !is_revoked => Some(v.turn_seq),
                _ => None,
            };
            let role = match &piece {
                Piece::Verbatim(v) => match v.role {
                    // Never allow non-L-Pin pieces to masquerade as System channel.
                    TurnRole::System => TurnRole::User,
                    other => other,
                },
                Piece::Compacted(_) => TurnRole::Assistant,
                Piece::PinnedConstraint(_) => TurnRole::User,
            };
            let guard = guard_tokens(&text, estimator, calibrator);
            let calibrated_tokens = calibrated_tokens(&text, estimator, calibrator);
            RenderedBlock {
                role,
                text,
                trust_mask: piece.trust_mask(),
                level: piece.level(),
                calibrated_tokens,
                guard_tokens: guard,
                cache_breakpoint: false,
                source_turn,
            }
        })
        .collect()
}

fn fit_blocks_from_tail(
    blocks: &[RenderedBlock],
    remaining: &mut u64,
    estimator: &dyn TokenEstimator,
    calibrator: &TokenCalibrator,
) -> Vec<RenderedBlock> {
    let mut selected_rev = Vec::new();
    for blk in blocks.iter().rev() {
        if *remaining == 0 {
            break;
        }
        if blk.guard() <= *remaining {
            *remaining -= blk.guard();
            selected_rev.push(blk.clone());
        } else {
            let truncated = fit_text_with(&blk.text, *remaining, |t| {
                guard_tokens(t, estimator, calibrator)
            });
            let guard = guard_tokens(&truncated, estimator, calibrator);
            if !truncated.is_empty() && guard <= *remaining {
                *remaining -= guard;
                let mut cloned = blk.clone();
                cloned.calibrated_tokens = calibrated_tokens(&truncated, estimator, calibrator);
                cloned.guard_tokens = guard;
                cloned.text = truncated;
                selected_rev.push(cloned);
            }
            break;
        }
    }
    selected_rev.reverse();
    selected_rev
}

pub fn calibrated_tokens(
    text: &str,
    estimator: &dyn TokenEstimator,
    calibrator: &TokenCalibrator,
) -> u64 {
    calibrator.calibrate(estimator.estimate(text).estimated)
}

/// The count the hard fit check uses for `text`: the calibrated estimate once `calibrator` has
/// real provider readings, and before that at least the estimator's worst-case upper bound, so
/// the first request on an uncalibrated model cannot overflow on base64, CJK or minified input.
/// The soft compaction thresholds keep using [`calibrated_tokens`].
pub fn guard_tokens(
    text: &str,
    estimator: &dyn TokenEstimator,
    calibrator: &TokenCalibrator,
) -> u64 {
    let est = estimator.estimate(text);
    let calibrated = calibrator.calibrate(est.estimated);
    if calibrator.is_calibrated() {
        calibrated
    } else {
        calibrated.max(est.worst_case_upper_bound)
    }
}

impl RenderedBlock {
    /// The count the hard fit check uses for this block.
    fn guard(&self) -> u64 {
        self.guard_tokens.max(self.calibrated_tokens)
    }
}

/// Truncates `text` cleanly at a valid UTF-8 boundary so calibrated token count never exceeds `max_tokens`.
pub fn fit_text_to_tokens(
    text: &str,
    max_tokens: u64,
    estimator: &dyn TokenEstimator,
    calibrator: &TokenCalibrator,
) -> String {
    fit_text_with(text, max_tokens, |t| {
        calibrated_tokens(t, estimator, calibrator)
    })
}

/// Truncates `text` at a valid UTF-8 boundary so that `count` of the result stays within
/// `max_tokens`. `count` must not shrink when text is appended.
fn fit_text_with(text: &str, max_tokens: u64, count: impl Fn(&str) -> u64) -> String {
    if max_tokens == 0 || text.is_empty() {
        return String::new();
    }
    if count(text) <= max_tokens {
        return text.to_owned();
    }

    let boundaries: Vec<usize> = text
        .char_indices()
        .map(|(i, _)| i)
        .chain(std::iter::once(text.len()))
        .collect();

    let suffix = "...";
    let suffix_toks = count(suffix);
    let append_suffix = max_tokens > suffix_toks;

    let mut lo = 0usize;
    let mut hi = boundaries.len() - 1;
    let mut best_idx = 0usize;

    while lo <= hi {
        let mid_idx = lo + (hi - lo) / 2;
        let byte_end = boundaries[mid_idx];
        let mut candidate = text[..byte_end].to_owned();
        if append_suffix && byte_end < text.len() {
            candidate.push_str(suffix);
        }
        if count(&candidate) <= max_tokens {
            best_idx = mid_idx;
            if mid_idx == boundaries.len() - 1 {
                break;
            }
            lo = mid_idx + 1;
        } else {
            if mid_idx == 0 {
                break;
            }
            hi = mid_idx - 1;
        }
    }

    let byte_end = boundaries[best_idx];
    let mut out = text[..byte_end].to_owned();
    if append_suffix && byte_end < text.len() {
        out.push_str(suffix);
    }
    while !out.is_empty() && count(&out) > max_tokens {
        let new_len = floor_char_boundary(&out, out.len().saturating_sub(1));
        out.truncate(new_len);
    }
    out
}

fn compute_prefix_hash(
    tenant: &TenantKey,
    tool_schema_hash: [u8; 32],
    system_l_pin: &[RenderedBlock],
    l3: &[RenderedBlock],
    l2: &[RenderedBlock],
    l1: &[RenderedBlock],
    l0: &[RenderedBlock],
) -> [u8; 32] {
    let mut enc = CanonicalEncoder::with_version_v1();
    enc.write_fixed(&tool_schema_hash);
    for section in [system_l_pin, l3, l2, l1, l0] {
        enc.write_u32(u32::try_from(section.len()).unwrap_or(u32::MAX));
        for blk in section {
            enc.write_u8(blk.role as u8);
            enc.write_str(&blk.text);
        }
    }
    hash_prefix(tenant, &enc.finish())
}

#[cfg(test)]
mod guard_tests {
    use super::*;
    use crate::token::DefaultHeuristicEstimator;

    fn block(text: &str, est: &dyn TokenEstimator, cal: &TokenCalibrator) -> RenderedBlock {
        RenderedBlock {
            role: TurnRole::User,
            text: text.to_owned(),
            trust_mask: TrustMask::from_tier(crate::algebra::AuthorityTier::Assistant),
            level: LsmLevel::L0,
            calibrated_tokens: calibrated_tokens(text, est, cal),
            guard_tokens: guard_tokens(text, est, cal),
            cache_breakpoint: false,
            source_turn: None,
        }
    }

    fn calibrated() -> TokenCalibrator {
        let mut cal = TokenCalibrator::new();
        for _ in 0..3 {
            cal.observe_provider_usage(100, 100);
        }
        cal
    }

    /// Dense, unbroken text: the heuristic counts half a token per byte, a real tokenizer may
    /// need one.
    fn base64ish(n: usize) -> String {
        "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo0MTIz"
            .chars()
            .cycle()
            .take(n)
            .collect()
    }

    #[test]
    fn before_calibration_the_guard_is_the_upper_bound_and_after_it_the_calibrated_estimate() {
        let est = DefaultHeuristicEstimator;
        let text = base64ish(4_000);
        let e = est.estimate(&text);
        assert!(e.worst_case_upper_bound >= 2 * e.estimated - 1);

        let fresh = TokenCalibrator::new();
        assert!(!fresh.is_calibrated());
        assert_eq!(guard_tokens(&text, &est, &fresh), e.worst_case_upper_bound);

        let cal = calibrated();
        assert!(cal.is_calibrated());
        assert_eq!(guard_tokens(&text, &est, &cal), cal.calibrate(e.estimated));

        // Two readings are not enough, one overflow reply is.
        let mut two = TokenCalibrator::new();
        two.observe_provider_usage(100, 100);
        two.observe_provider_usage(100, 100);
        assert!(!two.is_calibrated());
        let mut hit = TokenCalibrator::new();
        hit.observe_overflow(100, 150);
        assert!(hit.is_calibrated());
    }

    #[test]
    fn the_estimate_the_soft_thresholds_read_does_not_change() {
        let est = DefaultHeuristicEstimator;
        let prose = "The quick brown fox jumps over the lazy dog. ".repeat(40);
        let fresh = TokenCalibrator::new();
        let b = block(&prose, &est, &fresh);
        assert_eq!(b.calibrated_tokens, est.estimate(&prose).estimated);
        assert_eq!(
            b.calibrated_tokens,
            block(&prose, &est, &calibrated()).calibrated_tokens
        );
        assert!(b.guard_tokens > b.calibrated_tokens);
    }

    #[test]
    fn an_uncalibrated_request_cannot_overflow_on_dense_input_but_a_calibrated_one_keeps_it() {
        let est = DefaultHeuristicEstimator;
        let text = base64ish(4_000);
        // The estimate says 2,000 tokens. The window left is 3,000, so the estimate fits and the
        // upper bound (4,000) does not.
        let fresh = TokenCalibrator::new();
        let blocks = [block(&text, &est, &fresh)];
        let mut left = 3_000;
        let kept = fit_blocks_from_tail(&blocks, &mut left, &est, &fresh);
        let kept_guard: u64 = kept.iter().map(RenderedBlock::guard).sum();
        assert!(kept_guard <= 3_000, "{kept_guard}");
        assert!(kept[0].text.len() < text.len(), "the block was cut to fit");

        let cal = calibrated();
        let blocks = [block(&text, &est, &cal)];
        let mut left = 3_000;
        let kept = fit_blocks_from_tail(&blocks, &mut left, &est, &cal);
        assert_eq!(kept[0].text, text);
        assert_eq!(left, 1_000);
    }

    #[test]
    fn prose_that_fit_before_still_fits_uncalibrated_while_cjk_and_base64_are_guarded() {
        let est = DefaultHeuristicEstimator;
        let fresh = TokenCalibrator::new();
        // About 70% of the window by the estimate: it passed before this check existed.
        let prose = "The quick brown fox jumps over the lazy dog while the committee reviewed it. "
            .repeat(80);
        let window = est.estimate(&prose).estimated * 10 / 7;
        let blocks = [block(&prose, &est, &fresh)];
        let mut left = window;
        let kept = fit_blocks_from_tail(&blocks, &mut left, &est, &fresh);
        assert_eq!(kept[0].text, prose, "prose is not cut");

        for dense in [
            "高速コンテキスト圧縮と正確なトークン計算".repeat(80),
            base64ish(4_000),
        ] {
            let window = est.estimate(&dense).estimated * 5 / 4;
            let blocks = [block(&dense, &est, &fresh)];
            let mut left = window;
            let kept = fit_blocks_from_tail(&blocks, &mut left, &est, &fresh);
            let guard: u64 = kept.iter().map(RenderedBlock::guard).sum();
            assert!(guard <= window);
            assert!(kept[0].text.len() < dense.len(), "{:.20} is cut", dense);
        }
    }
}
