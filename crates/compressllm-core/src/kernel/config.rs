use super::*;

/// Serializes payload bytes as a hex string: half the size of a JSON number array.
pub(super) mod hex_bytes {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&hex::encode(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        let text = String::deserialize(d)?;
        hex::decode(text).map_err(serde::de::Error::custom)
    }
}

/// `value * bps / 10_000` without overflow, for any `u64` value and any `bps`.
pub(super) fn scale_bps(value: u64, bps: u64) -> u64 {
    u64::try_from(u128::from(value) * u128::from(bps) / 10_000).unwrap_or(u64::MAX)
}

/// Controls whether prompt assembly may rewrite older tier blocks or shrink their budgets between
/// compaction rolls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum PrefixPolicy {
    /// Legacy view assembly behavior (default in `SessionConfig::new`).
    #[default]
    LegacyView,
    /// Strictly append-only prefix stability:
    /// - Never mutates `L3`/`L2`/`L1`/`L0` block text for staleness, obsolescence, or conflict
    ///   (only `[REDACTED]` for DLP redactions replaces bytes).
    /// - Places dynamic `state` from `plan.select` and recall expansions strictly inside
    ///   `ephemeral_post_turn_tail` after `history_l0`.
    /// - Partitions `effective_limit` (after `system_l_pin`) into fixed deterministic tier budgets.
    StrictAppendOnly,
}

/// Configuration policy knobs governing compaction, KV-caching, DLP egress, and circuit breaking.
///
/// Build one with [`SessionConfig::new`] and set fields; new knobs may be added without a break.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SessionConfig {
    pub tenant: TenantKey,
    pub session_tag: String,
    pub budget: TokenBudget,
    /// Keep short sessions intact while their guarded prompt fits.
    pub defer_first_roll: bool,
    /// Enable only with host-controlled tool names and structured exit codes.
    pub auto_work: bool,
    /// Keep a bounded searchable window for query-driven views and later compaction.
    pub index_history: bool,
    pub l0_soft_watermark_bps: u64,
    pub l0_hard_cap_bps: u64,
    pub drain_fraction_bps: u64,
    pub max_l1_blocks: usize,
    pub max_l2_episodes: usize,
    pub max_blob_bytes: usize,
    pub externalize_above_tokens: u32,
    pub l0_tool_mask_after_turns: Option<u64>,
    pub l0_tool_mask_min_tokens: u32,
    pub compactor_stage_max_sensitivity: SensitivityTier,
    pub verifier_stage_max_sensitivity: SensitivityTier,
    pub circuit_breaker_threshold: u32,
    pub tail_ttl_turns: u64,
    pub retention: RetentionPolicy,
    pub cache_profile: ProviderCacheProfile,
    pub tool_schema_hash: [u8; 32],
    #[serde(default)]
    pub prefix_policy: PrefixPolicy,
}

impl SessionConfig {
    /// Builds a config with default policy knobs for `tenant`. There is deliberately no default
    /// tenant: the tenant key roots every hash and encryption key, so the host must supply one.
    pub fn new(tenant: TenantKey) -> Self {
        Self {
            tenant,
            session_tag: "default-session".into(),
            budget: TokenBudget::default(),
            defer_first_roll: true,
            auto_work: false,
            index_history: false,
            l0_soft_watermark_bps: 6_000,
            l0_hard_cap_bps: 9_000,
            drain_fraction_bps: 8_000, // Deep drain hysteresis (~80%)
            max_l1_blocks: 4,
            max_l2_episodes: 8,
            max_blob_bytes: 2 * 1024 * 1024,
            externalize_above_tokens: 4_000,
            l0_tool_mask_after_turns: None,
            l0_tool_mask_min_tokens: 128,
            compactor_stage_max_sensitivity: SensitivityTier::Internal,
            verifier_stage_max_sensitivity: SensitivityTier::Internal,
            circuit_breaker_threshold: 3,
            tail_ttl_turns: 1,
            retention: RetentionPolicy::Ephemeral,
            cache_profile: ProviderCacheProfile::Anthropic,
            tool_schema_hash: [0u8; 32],
            prefix_policy: PrefixPolicy::LegacyView,
        }
    }

    /// Sets the prefix-cache stability policy for prompt assembly.
    #[must_use]
    pub fn with_prefix_policy(mut self, policy: PrefixPolicy) -> Self {
        self.prefix_policy = policy;
        self
    }

    /// Convenience builder toggling [`PrefixPolicy::StrictAppendOnly`].
    #[must_use]
    pub fn with_strict_prefix_cache(mut self, enabled: bool) -> Self {
        self.prefix_policy = if enabled {
            PrefixPolicy::StrictAppendOnly
        } else {
            PrefixPolicy::LegacyView
        };
        self
    }

    /// Sets the session tag.
    #[must_use]
    pub fn with_session_tag(mut self, tag: impl Into<String>) -> Self {
        self.session_tag = tag.into();
        self
    }

    /// Sets the token budget.
    #[must_use]
    pub fn with_budget(mut self, budget: TokenBudget) -> Self {
        self.budget = budget;
        self
    }

    /// Sets the provider cache profile the prompt is laid out for.
    #[must_use]
    pub fn with_cache_profile(mut self, profile: ProviderCacheProfile) -> Self {
        self.cache_profile = profile;
        self
    }

    /// Sets the retention policy for stored blobs.
    #[must_use]
    pub fn with_retention(mut self, retention: RetentionPolicy) -> Self {
        self.retention = retention;
        self
    }

    /// Rejects values that would make the kernel's budget arithmetic meaningless or overflow.
    pub fn validate(&self) -> Result<(), KernelError> {
        fn bad(msg: &str) -> Result<(), KernelError> {
            Err(KernelError::InvalidConfig(msg.to_owned()))
        }
        let b = &self.budget;
        if b.max_tokens == 0 {
            return bad("budget.max_tokens must be greater than zero");
        }
        if b.max_tokens > MAX_CONFIG_TOKENS {
            return bad("budget.max_tokens is above the supported maximum");
        }
        if b.safety_margin_tokens > MAX_CONFIG_TOKENS {
            return bad("budget.safety_margin_tokens is above the supported maximum");
        }
        if b.safety_margin_bps > 10_000 {
            return bad("budget.safety_margin_bps must be at most 10000");
        }
        if b.page_token_limit == 0 {
            return bad("budget.page_token_limit must be greater than zero");
        }
        for (name, v) in [
            ("l0_soft_watermark_bps", self.l0_soft_watermark_bps),
            ("l0_hard_cap_bps", self.l0_hard_cap_bps),
            ("drain_fraction_bps", self.drain_fraction_bps),
        ] {
            if v == 0 || v > 10_000 {
                return Err(KernelError::InvalidConfig(format!(
                    "{name} must be between 1 and 10000"
                )));
            }
        }
        if self.l0_soft_watermark_bps > self.l0_hard_cap_bps {
            return bad("l0_soft_watermark_bps must not exceed l0_hard_cap_bps");
        }
        if self.max_blob_bytes == 0 {
            return bad("max_blob_bytes must be greater than zero");
        }
        Ok(())
    }
}

/// Largest token count accepted in a config. Keeps all budget products far from `u64` overflow.
pub const MAX_CONFIG_TOKENS: u64 = 1 << 40;

#[cfg(test)]
impl Default for SessionConfig {
    fn default() -> Self {
        Self::new(TenantKey::from_bytes([0x5a; 32]))
    }
}
