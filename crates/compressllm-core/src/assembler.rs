mod update;
pub(crate) use update::{counted_runs, expand};

use serde::{Deserialize, Serialize};

use crate::algebra::TrustMask;
use crate::error::KernelError;
use crate::kernel::{BranchState, PrefixPolicy, Projection, SessionKernel};
use crate::piece::Piece;
use crate::segment::floor_char_boundary;
use crate::sum_tree::SumTree;
use crate::token::{TokenBudget, TokenCalibrator, TokenEstimator};
use crate::types::{HandleId, LsmLevel, TurnRole};
use crate::wire::{CanonicalEncoder, TenantKey, hash_prefix};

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
    /// Hard fit cost, always at least the calibrated count.
    pub guard_tokens: u64,
    pub cache_breakpoint: bool,
    /// The turn a verbatim block shows, so a host that holds the original message for that turn
    /// can send it in place of the text. `None` for summaries, constraints and tail notes.
    pub source_turn: Option<u64>,
    /// Unambiguous lineage across forks. Only intact source blocks are
    /// eligible for substitution with a native provider message.
    pub source_handle: Option<HandleId>,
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
    /// Sum of per-block hard fit costs, at most the effective limit.
    pub total_guard_tokens: u64,
    pub effective_limit: u64,
    pub tool_schema_hash: [u8; 32],
    pub cache_key_material: String,
}

// Both views share a projection. Compare each candidate by index, so identical
// text in a different record cannot stand in for omitted evidence.
#[derive(Clone, Copy, Default)]
pub(crate) struct Coverage {
    /// None for an omission, zero for a reference, otherwise the visible text length.
    pub bytes: Option<usize>,
    pub trigger_named: bool,
}

pub(crate) struct CompiledView {
    pub prompt: AssembledPrompt,
    coverage: smallvec::SmallVec<Coverage, 8>,
}

impl CompiledView {
    pub fn preserves(&self, full: &Self) -> bool {
        self.prompt.system_l_pin == full.prompt.system_l_pin
            && self.prompt.ephemeral_post_turn_tail == full.prompt.ephemeral_post_turn_tail
            && self.prompt.history_l0.last() == full.prompt.history_l0.last()
            && self.coverage.len() == full.coverage.len()
            && self
                .coverage
                .iter()
                .zip(&full.coverage)
                .all(|(kept, required)| {
                    kept.bytes >= required.bytes && (!required.trigger_named || kept.trigger_named)
                })
    }
}

impl SessionKernel {
    pub(crate) fn render_view(
        &self,
        branch: &BranchState,
        plan: &Projection<'_>,
        budget: &TokenBudget,
        estimator: &dyn TokenEstimator,
        read: Option<&mut crate::kernel::RecallRead<'_>>,
    ) -> Result<CompiledView, KernelError> {
        let calibrator = self.calibrator();
        let redacted_blobs = self.redacted_blobs();
        let overlay = branch.overlay();
        let tool_schema_hash = self.config().tool_schema_hash;
        let effective_limit = budget.effective_limit(calibrator);
        let mut remaining_budget = effective_limit;

        // 1. High-Integrity Track (`L-Pin` ONLY in `system` role)
        let mut system_l_pin = Vec::new();
        for c in branch.constraints().active_constraints() {
            if !c.authority.is_high_integrity() || !c.trust_mask.is_high_integrity() {
                return Err(KernelError::ChannelIsolationViolation(format!(
                    "non-high-integrity constraint {:?} found in ConstraintRegister",
                    c.constraint_id
                )));
            }
            if redacted_blobs.contains(&c.span.blob_id) {
                continue;
            }
            let (toks, guard) = counts(&c.text, estimator, calibrator);
            // A partial instruction can reverse its meaning. Let the host adjust the budget.
            if guard > remaining_budget {
                return Err(KernelError::BudgetExceeded {
                    required: (effective_limit - remaining_budget).saturating_add(guard),
                    limit: effective_limit,
                });
            }
            remaining_budget -= guard;
            if !c.text.is_empty() {
                system_l_pin.push(RenderedBlock {
                    role: TurnRole::System,
                    text: c.text.to_string(),
                    trust_mask: c.trust_mask,
                    level: LsmLevel::LPin,
                    calibrated_tokens: toks,
                    guard_tokens: guard,
                    cache_breakpoint: false,
                    source_turn: None,
                    source_handle: None,
                });
            }
        }
        if let Some(last) = system_l_pin.last_mut() {
            last.cache_breakpoint = true;
        }

        let strict = self.config().prefix_policy == PrefixPolicy::StrictAppendOnly;
        let fit_tree = |tree: &SumTree, remaining: &mut u64, stale_banners: &mut Vec<String>| {
            let visible = tree.iter_rev().filter(|piece| match piece {
                Piece::Verbatim(v) if v.span.verification => {
                    v.handle.is_some_and(|h| plan.live_checks.contains(&h))
                }
                _ => true,
            });
            let newest_first = visible.map(|piece| {
                let plain = matches!(piece, Piece::Verbatim(v)
                    if v.role == TurnRole::Assistant && v.trust == crate::AuthorityTier::Assistant
                        && v.kind == crate::BlobKind::TurnText
                        && v.span.byte_range == (0..v.prompt_text.len() as u64));
                let revoked = !redacted_blobs.is_empty()
                    && piece
                        .all_source_spans()
                        .iter()
                        .any(|s| redacted_blobs.contains(&s.blob_id));
                let obsolete = match piece {
                    Piece::Verbatim(v) => v
                        .handle
                        .is_some_and(|id| plan.retired.contains(&id) || plan.stale.contains(&id)),
                    _ => false,
                };
                let conflict = overlay.contradicted_by.contains_key(&piece.id());
                let stale_compacted = match piece {
                    Piece::Compacted(cp) => {
                        cp.deps
                            .0
                            .iter()
                            .any(|(entity, v)| branch.clock().get(entity) > *v)
                            || overlay.superseded_by.contains_key(&cp.id)
                            || plan.has_outdated_in(cp.turn_range.clone())
                    }
                    _ => false,
                };
                let (role, source_turn, source_handle) = match piece {
                    Piece::Verbatim(v) => (
                        if v.role == TurnRole::System {
                            TurnRole::User
                        } else {
                            v.role
                        },
                        if strict {
                            (!revoked).then_some(v.turn_seq)
                        } else {
                            (!revoked && !obsolete && !conflict).then_some(v.turn_seq)
                        },
                        if strict {
                            v.handle.filter(|_| !revoked)
                        } else {
                            v.handle.filter(|_| !revoked && !obsolete)
                        },
                    ),
                    Piece::Compacted(_) => (TurnRole::Assistant, None, None),
                    Piece::PinnedConstraint(_) => (TurnRole::User, None, None),
                };
                let text = if revoked {
                    "[REDACTED]".to_owned()
                } else if strict {
                    if obsolete {
                        let ref_label = match piece {
                            Piece::Verbatim(v) => v
                                .handle
                                .map(|h| h.to_string())
                                .unwrap_or_else(|| format!("turn {}", v.turn_seq)),
                            _ => format!("turns {:?}", piece.turn_range()),
                        };
                        stale_banners.push(format!("[Stale: {ref_label} superseded or stale]"));
                    } else if conflict {
                        let ref_label = match piece {
                            Piece::Verbatim(v) => v
                                .handle
                                .map(|h| h.to_string())
                                .unwrap_or_else(|| format!("turn {}", v.turn_seq)),
                            _ => format!(
                                "{} turns {}..{}",
                                piece.level().as_str(),
                                piece.turn_range().start,
                                piece.turn_range().end
                            ),
                        };
                        stale_banners.push(format!(
                            "[Conflict: {ref_label} contradicted by newer evidence]"
                        ));
                    } else if stale_compacted {
                        let tr = piece.turn_range();
                        stale_banners.push(format!(
                            "[Recheck: {} turns {}..{} predates current state]",
                            piece.level().as_str(),
                            tr.start,
                            tr.end
                        ));
                    }
                    piece.render_text()
                } else if obsolete {
                    "[Historical observation superseded or stale]".into()
                } else if conflict {
                    format!("[Conflicting evidence] {}", piece.render_text())
                } else if stale_compacted {
                    format!(
                        "[Historical summary, recheck current state] {}",
                        piece.render_text()
                    )
                } else {
                    piece.render_text()
                };
                let block = RenderedBlock {
                    role,
                    source_turn,
                    source_handle,
                    text,
                    trust_mask: piece.trust_mask(),
                    level: piece.level(),
                    calibrated_tokens: 0,
                    guard_tokens: 0,
                    cache_breakpoint: false,
                };
                (block, plain)
            });
            fit_blocks_from_tail(newest_first, remaining, estimator, calibrator, Some(plan))
        };

        let (history_l3, history_l2, history_l1, history_l0, ephemeral_post_turn_tail, coverage) =
            if strict {
                let budgets = partition_strict_budgets(remaining_budget, self.config());
                let mut l3_rem = budgets.l3_cap;
                let mut l2_rem = budgets.l2_cap;
                let mut l1_rem = budgets.l1_cap;
                let mut l0_rem = budgets.l0_cap;
                let mut tail_rem = budgets.tail_cap;
                let mut stale_banners: Vec<String> = Vec::new();

                let history_l3 = fit_tree(branch.l3(), &mut l3_rem, &mut stale_banners);
                let mut history_l2 = fit_tree(branch.l2(), &mut l2_rem, &mut stale_banners);
                let mut history_l1 = fit_tree(branch.l1(), &mut l1_rem, &mut stale_banners);
                let mut history_l0 = fit_tree(branch.l0(), &mut l0_rem, &mut stale_banners);

                // Run plan.select against a scratch copy of history_l0 so it can deduplicate
                // already-visible L0 items without ever draining blocks from the front of L0.
                let mut l0_scratch = history_l0.clone();
                let mut select_rem = tail_rem;
                let (state_candidates, coverage) =
                    plan.select(&mut l0_scratch, &mut select_rem, estimator, calibrator);

                for blocks in [&mut history_l0, &mut history_l1, &mut history_l2] {
                    if let Some(last) = blocks.last_mut() {
                        last.cache_breakpoint = true;
                    }
                }

                // Build ephemeral_post_turn_tail strictly within tail_cap:
                // 1) dynamic state from plan.select (with room for recall expansions),
                // 2) compact staleness/invalidation/conflict banners (never mutating prefix blocks),
                // 3) active_tail entries.
                let mut tail_blocks: Vec<RenderedBlock> = Vec::new();
                for mut blk in state_candidates {
                    if blk.guard_tokens <= tail_rem {
                        tail_rem -= blk.guard_tokens;
                        blk.cache_breakpoint = false;
                        tail_blocks.push(blk);
                    }
                }
                let state_len = tail_blocks.len();

                // Reverse so banners emitted during newest-first tree walks read chronologically.
                stale_banners.reverse();
                for text in stale_banners {
                    let (toks, guard) = counts(&text, estimator, calibrator);
                    if guard <= tail_rem {
                        tail_rem -= guard;
                        tail_blocks.push(RenderedBlock {
                            role: TurnRole::User,
                            text,
                            trust_mask: TrustMask::from_tier(
                                crate::algebra::AuthorityTier::Assistant,
                            ),
                            level: LsmLevel::L0,
                            calibrated_tokens: toks,
                            guard_tokens: guard,
                            cache_breakpoint: false,
                            source_turn: None,
                            source_handle: None,
                        });
                    }
                }

                let active_tail_iter = branch
                    .active_tail()
                    .iter()
                    .rev()
                    .filter(|e| !e.text.trim().is_empty())
                    .map(|e| {
                        (
                            RenderedBlock {
                                role: TurnRole::User,
                                text: e.text.clone(),
                                trust_mask: TrustMask::from_tier(
                                    crate::algebra::AuthorityTier::Assistant,
                                ),
                                level: LsmLevel::L0,
                                calibrated_tokens: 0,
                                guard_tokens: 0,
                                cache_breakpoint: false,
                                source_turn: None,
                                source_handle: None,
                            },
                            false,
                        )
                    });
                tail_blocks.extend(fit_blocks_from_tail(
                    active_tail_iter,
                    &mut tail_rem,
                    estimator,
                    calibrator,
                    None,
                ));

                // Recall expansions operate strictly inside ephemeral_post_turn_tail (never L1)
                // and may spend unused slack after the fixed L3/L2/L1/L0 reservations without
                // ever shrinking or altering any prefix tier.
                if let Some(read) = read {
                    let used = history_l3
                        .iter()
                        .chain(&history_l2)
                        .chain(&history_l1)
                        .chain(&history_l0)
                        .chain(&tail_blocks)
                        .map(|b| b.guard_tokens)
                        .sum::<u64>();
                    let mut recall_rem = remaining_budget.saturating_sub(used);
                    read.expand(
                        self,
                        branch,
                        plan,
                        &mut tail_blocks[..state_len],
                        &mut recall_rem,
                        estimator,
                    )?;
                }

                (
                    history_l3,
                    history_l2,
                    history_l1,
                    history_l0,
                    tail_blocks,
                    coverage,
                )
            } else {
                let mut unused_banners = Vec::new();
                let mut history_l0 =
                    fit_tree(branch.l0(), &mut remaining_budget, &mut unused_banners);
                let (state, coverage) = plan.select(
                    &mut history_l0,
                    &mut remaining_budget,
                    estimator,
                    calibrator,
                );
                let mut history_l1 =
                    fit_tree(branch.l1(), &mut remaining_budget, &mut unused_banners);
                history_l1.extend(state);
                let mut history_l2 =
                    fit_tree(branch.l2(), &mut remaining_budget, &mut unused_banners);
                let history_l3 = fit_tree(branch.l3(), &mut remaining_budget, &mut unused_banners);
                for blocks in [&mut history_l0, &mut history_l1, &mut history_l2] {
                    if let Some(last) = blocks.last_mut() {
                        last.cache_breakpoint = true;
                    }
                }
                let tail = branch
                    .active_tail()
                    .iter()
                    .rev()
                    .filter(|e| !e.text.trim().is_empty())
                    .map(|e| RenderedBlock {
                        role: TurnRole::User,
                        text: e.text.clone(),
                        trust_mask: TrustMask::from_tier(crate::algebra::AuthorityTier::Assistant),
                        level: LsmLevel::L0,
                        calibrated_tokens: 0,
                        guard_tokens: 0,
                        cache_breakpoint: false,
                        source_turn: None,
                        source_handle: None,
                    });
                let ephemeral_post_turn_tail = fit_blocks_from_tail(
                    tail.map(|block| (block, false)),
                    &mut remaining_budget,
                    estimator,
                    calibrator,
                    None,
                );
                // Recall can only use space left after the entire ordinary view.
                if let Some(read) = read {
                    read.expand(
                        self,
                        branch,
                        plan,
                        &mut history_l1,
                        &mut remaining_budget,
                        estimator,
                    )?;
                }
                (
                    history_l3,
                    history_l2,
                    history_l1,
                    history_l0,
                    ephemeral_post_turn_tail,
                    coverage,
                )
            };
        let sum_tokens =
            |v: &[RenderedBlock]| -> u64 { v.iter().map(|b| b.calibrated_tokens).sum() };
        let sum_guard = |v: &[RenderedBlock]| -> u64 { v.iter().map(|b| b.guard_tokens).sum() };

        let prefix_hash = compute_prefix_hash(
            self.tenant(),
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
        let total_guard_tokens = if strict {
            sum_guard(&system_l_pin)
                + sum_guard(&history_l3)
                + sum_guard(&history_l2)
                + sum_guard(&history_l1)
                + sum_guard(&history_l0)
                + sum_guard(&ephemeral_post_turn_tail)
        } else {
            effective_limit - remaining_budget
        };

        let l_pin_hash = hex::encode(&prefix_hash[..8]);
        let cache_key_material = format!("{}:{l_pin_hash}", self.config().session_tag);

        Ok(CompiledView {
            coverage,
            prompt: AssembledPrompt {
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
            },
        })
    }
}

struct TierBudgets {
    l3_cap: u64,
    l2_cap: u64,
    l1_cap: u64,
    l0_cap: u64,
    tail_cap: u64,
}

/// Fixed deterministic tier budget partition derived solely from `after_pin` and `SessionConfig`.
/// Appending new turns to `L0` never shrinks `L3`/`L2`/`L1`/`tail` budgets between compaction rolls.
fn partition_strict_budgets(after_pin: u64, cfg: &crate::kernel::SessionConfig) -> TierBudgets {
    let l0_bps = cfg.l0_soft_watermark_bps.clamp(3_000, 7_000);
    let tail_bps = 1_500u64;
    let remaining_bps = 10_000u64.saturating_sub(l0_bps + tail_bps);
    let w1 = (cfg.max_l1_blocks as u64).max(1);
    let w2 = (cfg.max_l2_episodes as u64).max(1);
    let w3 = 2u64;
    let wsum = w1 + w2 + w3;
    let l1_bps = remaining_bps * w1 / wsum;
    let l2_bps = remaining_bps * w2 / wsum;
    let l3_bps = remaining_bps.saturating_sub(l1_bps + l2_bps);

    let l3_cap = after_pin.saturating_mul(l3_bps) / 10_000;
    let l2_cap = after_pin.saturating_mul(l2_bps) / 10_000;
    let l1_cap = after_pin.saturating_mul(l1_bps) / 10_000;
    let tail_cap = after_pin.saturating_mul(tail_bps) / 10_000;
    let l0_cap = after_pin.saturating_sub(l3_cap + l2_cap + l1_cap + tail_cap);

    TierBudgets {
        l3_cap,
        l2_cap,
        l1_cap,
        l0_cap,
        tail_cap,
    }
}

/// Only consider an already oversized observation. Work from the visible
/// representation so a masked result cannot be rehydrated by this path.
fn tool_excerpt(
    block: &RenderedBlock,
    limit: u64,
    estimator: &dyn TokenEstimator,
    calibrator: &TokenCalibrator,
    plan: &Projection<'_>,
) -> Option<(String, u64, u64)> {
    if block.role != TurnRole::Tool || block.level != LsmLevel::L0 || block.source_turn.is_none() {
        return None;
    }
    let handle = block.source_handle?;
    let guard = GuardEstimator::new(estimator, calibrator);
    let label = format!("[tool excerpts {handle}]\n");
    let room = limit.checked_sub(guard.estimate(&label).estimated)?;
    let reserve = plan.competing_cost(handle, room, &guard);
    let mut evidence = crate::evidence::Evidence::default();
    evidence.push(&block.text, None, false);
    if reserve == 0 && !evidence.has_outcome() {
        // No result to rescue and no competing evidence. Keep the normal prefix.
        return None;
    }
    let body = evidence.render_with_reserve(room, &guard, reserve);
    if body.is_empty() {
        return None;
    }
    let rendered = label + &body;
    let (tokens, cost) = counts(&rendered, estimator, calibrator);
    (cost <= limit).then_some((rendered, tokens, cost))
}

fn fit_blocks_from_tail(
    mut newest_first: impl Iterator<Item = (RenderedBlock, bool)>,
    remaining: &mut u64,
    estimator: &dyn TokenEstimator,
    calibrator: &TokenCalibrator,
    context: Option<&Projection<'_>>,
) -> Vec<RenderedBlock> {
    let mut selected = Vec::new();
    while *remaining > 0 {
        let Some((mut block, plain)) = newest_first.next() else {
            break;
        };
        (block.calibrated_tokens, block.guard_tokens) = counts(&block.text, estimator, calibrator);
        if selected.is_empty()
            && block.guard_tokens > *remaining
            && let Some(plan) = context
            && let Some((text, tokens, cost)) =
                tool_excerpt(&block, *remaining, estimator, calibrator, plan)
        {
            block.text = text;
            // Never substitute the original provider payload for a projection.
            block.source_turn = None;
            block.calibrated_tokens = tokens;
            block.guard_tokens = cost;
        }
        let truncate = block.guard_tokens > *remaining;
        if truncate {
            // A native message would restore bytes deliberately removed to fit.
            let original = block.source_turn.take().is_some();
            // Make room for the leading check and any linked reminder.
            // Leave user turns and fitted text intact.
            let cost = |t: &str| guard_tokens(t, estimator, calibrator);
            block.text = if block.level == LsmLevel::L0
                && block.role == TurnRole::Assistant
                && let Some(plan) = context
            {
                let (minimum, preferred) = if selected.is_empty() {
                    plan.status_reserve(*remaining, estimator, calibrator)
                } else {
                    (0, 0)
                };
                if original
                    && plain
                    && let Some(handle) = block.source_handle
                {
                    update::fit(
                        &block.text,
                        handle,
                        // A secondary instruction should not redirect the
                        // clipped portion of a previous turn.
                        plan.query
                            .as_ref()
                            .filter(|q| selected.is_empty() || q.is_single_statement()),
                        *remaining - preferred,
                        *remaining - minimum,
                        cost,
                    )
                } else {
                    fit_text_with(&block.text, *remaining - minimum, cost)
                }
            } else {
                fit_text_with(&block.text, *remaining, cost)
            };
            if block.text.is_empty() {
                break;
            }
            (block.calibrated_tokens, block.guard_tokens) =
                counts(&block.text, estimator, calibrator);
        }
        *remaining -= block.guard_tokens;
        selected.push(block);
        if truncate {
            break;
        }
    }
    selected.reverse();
    selected
}

/// Cache the sum of per-block guards, including rounding on every block.
pub(crate) struct GuardEstimator<'a> {
    inner: &'a dyn TokenEstimator,
    cal: &'a TokenCalibrator,
    id: String,
}

impl<'a> GuardEstimator<'a> {
    pub fn new(inner: &'a dyn TokenEstimator, cal: &'a TokenCalibrator) -> Self {
        Self {
            inner,
            cal,
            id: format!(
                "guard/{}/{}/{}",
                cal.is_calibrated(),
                cal.multiplier_bps,
                inner.id()
            ),
        }
    }
}

impl TokenEstimator for GuardEstimator<'_> {
    fn id(&self) -> &str {
        &self.id
    }
    fn estimate(&self, text: &str) -> crate::TokenEstimate {
        let cost = guard_tokens(text, self.inner, self.cal);
        crate::TokenEstimate {
            estimated: cost,
            worst_case_upper_bound: cost,
        }
    }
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
    counts(text, estimator, calibrator).1
}

pub(crate) fn counts(
    text: &str,
    estimator: &dyn TokenEstimator,
    calibrator: &TokenCalibrator,
) -> (u64, u64) {
    let est = estimator.estimate(text);
    let calibrated = calibrator.calibrate(est.estimated);
    let guard = if calibrator.is_calibrated() {
        calibrated
    } else {
        calibrated.max(est.worst_case_upper_bound)
    };
    (calibrated, guard)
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

    // Only return a prefix that was actually measured, including the marker.
    // BPE merges can occasionally make a longer prefix cheaper.
    let marker = if count("...") < max_tokens { "..." } else { "" };
    let (mut lo, mut hi) = (0, text.len());
    let mut candidate = String::new();
    while hi - lo > 1 {
        let mid = floor_char_boundary(text, lo + (hi - lo) / 2);
        let mid = if mid == lo {
            crate::segment::ceil_char_boundary(text, lo + 1)
        } else {
            mid
        };
        if mid >= hi {
            break;
        }
        candidate.clear();
        candidate.push_str(&text[..mid]);
        candidate.push_str(marker);
        if count(&candidate) <= max_tokens {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    candidate.clear();
    candidate.push_str(&text[..lo]);
    candidate.push_str(marker);
    candidate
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
    let mut enc = CanonicalEncoder::with_version();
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
            source_handle: None,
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
        let kept = fit_blocks_from_tail(
            blocks.into_iter().rev().map(|b| (b, false)),
            &mut left,
            &est,
            &fresh,
            None,
        );
        let kept_guard: u64 = kept.iter().map(|b| b.guard_tokens).sum();
        assert!(kept_guard <= 3_000, "{kept_guard}");
        assert!(kept[0].text.len() < text.len(), "the block was cut to fit");

        let cal = calibrated();
        let blocks = [block(&text, &est, &cal)];
        let mut left = 3_000;
        let kept = fit_blocks_from_tail(
            blocks.into_iter().rev().map(|b| (b, false)),
            &mut left,
            &est,
            &cal,
            None,
        );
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
        let kept = fit_blocks_from_tail(
            blocks.into_iter().rev().map(|b| (b, false)),
            &mut left,
            &est,
            &fresh,
            None,
        );
        assert_eq!(kept[0].text, prose, "prose is not cut");

        for dense in [
            "高速コンテキスト圧縮と正確なトークン計算".repeat(80),
            base64ish(4_000),
        ] {
            let window = est.estimate(&dense).estimated * 5 / 4;
            let blocks = [block(&dense, &est, &fresh)];
            let mut left = window;
            let kept = fit_blocks_from_tail(
                blocks.into_iter().rev().map(|b| (b, false)),
                &mut left,
                &est,
                &fresh,
                None,
            );
            let guard: u64 = kept.iter().map(|b| b.guard_tokens).sum();
            assert!(guard <= window);
            assert!(kept[0].text.len() < dense.len(), "{:.20} is cut", dense);
        }
    }
}
