use serde::{Deserialize, Serialize};

/// Decision returned by [`PrefixCacheScheduler::evaluate`] for a candidate compaction roll.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RollDecision {
    /// Prefix cache is healthy; keep the cached prefix untouched.
    KeepCached,
    /// Pressure is elevated, but rolling now would cost more than routing dynamic updates into
    /// `ephemeral_post_turn_tail` while preserving the cached prefix.
    DeferToTail,
    /// Amortized future token savings over `horizon_turns` exceed immediate prefix-rewrite miss
    /// cost (or the hard cap was hit).
    CompactAndRoll { expected_net_savings_tokens: u64 },
}

/// Configuration for [`PrefixCacheScheduler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerConfig {
    /// Provider cached-input token price in basis points of full uncached input price
    /// (e.g., `1_000` = 10% for Anthropic cache reads, `5_000` = 50% for OpenAI).
    pub cached_price_bps: u16,
    /// Expected number of subsequent turns over which the newly rolled prefix will be reused.
    pub horizon_turns: u32,
    /// Minimum accumulated drift/pressure potential required before considering a non-forced roll.
    pub potential_threshold: u64,
    /// Hard upper bound on accumulated drift/pressure potential.
    pub potential_cap: u64,
    /// Extra hysteresis margin (in full-price-equivalent tokens) savings must exceed past
    /// break-even before authorizing a prefix-breaking roll.
    pub hysteresis_margin_tokens: u64,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            cached_price_bps: 1_000,
            horizon_turns: 8,
            potential_threshold: 2_000,
            potential_cap: 20_000,
            hysteresis_margin_tokens: 256,
        }
    }
}

/// Potential-filtered k-server prefix cache scheduler.
///
/// Models the asymmetric suffix-invalidation cost `(N - i) * (10_000 - cached_price_bps)` incurred
/// when mutating or compacting at prefix offset `i` inside an `N`-token cached prefix. Uses a
/// bounded drift/pressure potential with hysteresis to prevent prefix thrashing between rolls.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixCacheScheduler {
    config: SchedulerConfig,
    potential: u64,
    rolls_authorized: u64,
    deferred_count: u64,
}

impl Default for PrefixCacheScheduler {
    fn default() -> Self {
        Self::new(SchedulerConfig::default())
    }
}

impl PrefixCacheScheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            potential: 0,
            rolls_authorized: 0,
            deferred_count: 0,
        }
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    pub fn potential(&self) -> u64 {
        self.potential
    }

    pub fn rolls_authorized(&self) -> u64 {
        self.rolls_authorized
    }

    pub fn deferred_count(&self) -> u64 {
        self.deferred_count
    }

    /// Computes the asymmetric suffix-invalidation miss cost (scaled by `10_000` bps) of mutating
    /// at offset `mutation_offset_tokens` inside a `prefix_tokens`-token cached prefix:
    ///
    /// `(N - i) * (10_000 - cached_price_bps)`
    pub fn suffix_invalidation_cost_bps_tokens(
        prefix_tokens: u64,
        mutation_offset_tokens: u64,
        cached_price_bps: u16,
    ) -> u128 {
        let invalidated_suffix = prefix_tokens.saturating_sub(mutation_offset_tokens);
        let miss_penalty_bps = 10_000u64.saturating_sub(u64::from(cached_price_bps.min(10_000)));
        u128::from(invalidated_suffix).saturating_mul(u128::from(miss_penalty_bps))
    }

    /// Same cost as [`Self::suffix_invalidation_cost_bps_tokens`], expressed in whole
    /// full-price-equivalent tokens (rounded up on non-zero remainder).
    pub fn suffix_invalidation_cost_tokens(
        prefix_tokens: u64,
        mutation_offset_tokens: u64,
        cached_price_bps: u16,
    ) -> u64 {
        let bps = Self::suffix_invalidation_cost_bps_tokens(
            prefix_tokens,
            mutation_offset_tokens,
            cached_price_bps,
        );
        u64::try_from(bps.saturating_add(9_999) / 10_000).unwrap_or(u64::MAX)
    }

    /// Evaluates whether to keep the cached prefix, defer dynamic state to the ephemeral tail, or
    /// authorize a prefix-breaking compaction roll.
    ///
    /// - `prefix_tokens`: current cached prefix length `N`.
    /// - `mutation_offset_tokens`: offset `i` where compaction/mutation would alter the prefix.
    /// - `expected_saved_tokens`: tokens removed from the repeated prefix per future turn.
    /// - `drift_tokens`: newly accumulated uncached drift/pressure tokens added to the potential.
    /// - `hard_cap_hit`: if `true`, forces `CompactAndRoll` immediately regardless of cost.
    pub fn evaluate(
        &mut self,
        prefix_tokens: u64,
        mutation_offset_tokens: u64,
        expected_saved_tokens: u64,
        drift_tokens: u64,
        hard_cap_hit: bool,
    ) -> RollDecision {
        // Bounded potential accumulation.
        self.potential = self
            .potential
            .saturating_add(drift_tokens)
            .min(self.config.potential_cap);

        let miss_cost_bps = Self::suffix_invalidation_cost_bps_tokens(
            prefix_tokens,
            mutation_offset_tokens,
            self.config.cached_price_bps,
        );
        let cached_bps = u128::from(self.config.cached_price_bps.min(10_000));
        let future_savings_bps = u128::from(self.config.horizon_turns)
            .saturating_mul(u128::from(expected_saved_tokens))
            .saturating_mul(cached_bps);

        if hard_cap_hit {
            let net_tokens =
                u64::try_from(future_savings_bps.saturating_sub(miss_cost_bps) / 10_000)
                    .unwrap_or(u64::MAX);
            self.potential = 0;
            self.rolls_authorized = self.rolls_authorized.saturating_add(1);
            return RollDecision::CompactAndRoll {
                expected_net_savings_tokens: net_tokens,
            };
        }

        let keep_cutoff = self.config.potential_threshold / 2;
        if self.potential < keep_cutoff {
            return RollDecision::KeepCached;
        }

        if self.potential < self.config.potential_threshold || expected_saved_tokens == 0 {
            self.deferred_count = self.deferred_count.saturating_add(1);
            return RollDecision::DeferToTail;
        }

        let margin_bps = u128::from(self.config.hysteresis_margin_tokens).saturating_mul(10_000);
        if future_savings_bps > miss_cost_bps.saturating_add(margin_bps) {
            let net_tokens =
                u64::try_from(future_savings_bps.saturating_sub(miss_cost_bps) / 10_000)
                    .unwrap_or(u64::MAX);
            self.potential = 0;
            self.rolls_authorized = self.rolls_authorized.saturating_add(1);
            RollDecision::CompactAndRoll {
                expected_net_savings_tokens: net_tokens,
            }
        } else {
            self.deferred_count = self.deferred_count.saturating_add(1);
            RollDecision::DeferToTail
        }
    }

    /// Reduces the accumulated drift/pressure potential (e.g. after natural cache expiry or tail
    /// pruning).
    pub fn decay_potential(&mut self, amount: u64) {
        self.potential = self.potential.saturating_sub(amount);
    }

    /// Resets potential and counters.
    pub fn reset(&mut self) {
        self.potential = 0;
        self.rolls_authorized = 0;
        self.deferred_count = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_invalidation_cost_is_asymmetric_in_offset_and_cache_price() {
        // Mutating at offset 0 of a 10_000-token prefix with 10% cached read price:
        // (10_000 - 0) * (10_000 - 1_000) = 90_000_000 bps-tokens = 9_000 full tokens.
        assert_eq!(
            PrefixCacheScheduler::suffix_invalidation_cost_bps_tokens(10_000, 0, 1_000),
            90_000_000
        );
        assert_eq!(
            PrefixCacheScheduler::suffix_invalidation_cost_tokens(10_000, 0, 1_000),
            9_000
        );

        // Mutating at offset 8_000 only invalidates 2_000 suffix tokens -> 1_800 full tokens.
        assert_eq!(
            PrefixCacheScheduler::suffix_invalidation_cost_tokens(10_000, 8_000, 1_000),
            1_800
        );

        // Offset past prefix saturates to zero.
        assert_eq!(
            PrefixCacheScheduler::suffix_invalidation_cost_bps_tokens(10_000, 12_000, 1_000),
            0
        );
    }

    #[test]
    fn small_drift_causes_zero_prefix_thrashing() {
        let mut sched = PrefixCacheScheduler::new(SchedulerConfig {
            cached_price_bps: 1_000,
            horizon_turns: 8,
            potential_threshold: 1_500,
            potential_cap: 10_000,
            hysteresis_margin_tokens: 256,
        });

        for _ in 0..100 {
            let decision = sched.evaluate(
                20_000, // large cached prefix
                0,      // would invalidate entire prefix
                1_000,  // tiny savings relative to rewrite miss cost
                300,    // steady drift each turn
                false,
            );
            assert_ne!(
                decision,
                RollDecision::CompactAndRoll {
                    expected_net_savings_tokens: 0
                }
            );
            assert!(
                !matches!(decision, RollDecision::CompactAndRoll { .. }),
                "expected zero prefix-breaking rolls for unprofitable mutation, got {decision:?}"
            );
            assert!(sched.potential() <= 10_000);
        }

        assert_eq!(sched.rolls_authorized(), 0);
        assert!(sched.deferred_count() > 0);
        assert_eq!(
            sched.potential(),
            10_000,
            "potential must be bounded at cap"
        );
    }

    #[test]
    fn profitable_tail_roll_authorizes_once_and_resets_potential() {
        let mut sched = PrefixCacheScheduler::new(SchedulerConfig {
            cached_price_bps: 5_000,
            horizon_turns: 10,
            potential_threshold: 1_000,
            potential_cap: 10_000,
            hysteresis_margin_tokens: 200,
        });

        // Below threshold -> DeferToTail (potential 600 >= 500).
        assert_eq!(
            sched.evaluate(10_000, 8_000, 3_000, 600, false),
            RollDecision::DeferToTail
        );

        // Crosses threshold (potential 1_200 >= 1_000).
        // Miss cost = (10_000 - 8_000) * 0.5 = 1_000 tokens.
        // Future savings = 10 * 3_000 * 0.5 = 15_000 tokens.
        // Net = 14_000 tokens.
        assert_eq!(
            sched.evaluate(10_000, 8_000, 3_000, 600, false),
            RollDecision::CompactAndRoll {
                expected_net_savings_tokens: 14_000
            }
        );
        assert_eq!(sched.potential(), 0);
        assert_eq!(sched.rolls_authorized(), 1);

        // Next turn with small drift must NOT thrash back into another roll.
        assert_eq!(
            sched.evaluate(10_000, 8_000, 3_000, 200, false),
            RollDecision::KeepCached
        );
        assert_eq!(sched.rolls_authorized(), 1);
    }

    #[test]
    fn hard_cap_forces_roll_regardless_of_miss_cost() {
        let mut sched = PrefixCacheScheduler::default();
        let decision = sched.evaluate(100_000, 0, 500, 10, true);
        assert!(matches!(decision, RollDecision::CompactAndRoll { .. }));
        assert_eq!(sched.potential(), 0);
        assert_eq!(sched.rolls_authorized(), 1);
    }
}
