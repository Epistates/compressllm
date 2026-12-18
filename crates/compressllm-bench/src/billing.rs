use compressllm_runtime::providers::CacheUnit;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PricingProfile {
    AnthropicSonnet5m,
    AnthropicSonnet1h,
    OpenAiGpt4o,
    Gemini25Pro,
    VllmRadixLocal,
    CatalogMicros {
        input_micros_per_1m: u64,
        cache_write_micros_per_1m: u64,
        cache_read_micros_per_1m: u64,
        output_micros_per_1m: u64,
        block_granularity: u64,
    },
}

impl PricingProfile {
    /// Returns `(uncached_input_usd_per_m, cache_write_usd_per_m, cache_read_usd_per_m, output_usd_per_m)`.
    pub fn rates_per_million_usd(self) -> (f64, f64, f64, f64) {
        match self {
            Self::AnthropicSonnet5m => (3.00, 3.75, 0.30, 15.00),
            Self::AnthropicSonnet1h => (3.00, 6.00, 0.30, 15.00),
            Self::OpenAiGpt4o => (2.50, 2.50, 1.25, 10.00),
            Self::Gemini25Pro => (1.25, 1.25, 0.3125, 10.00),
            Self::VllmRadixLocal => (0.20, 0.20, 0.02, 0.60),
            Self::CatalogMicros {
                input_micros_per_1m,
                cache_write_micros_per_1m,
                cache_read_micros_per_1m,
                output_micros_per_1m,
                ..
            } => (
                input_micros_per_1m as f64 / 1_000_000.0,
                cache_write_micros_per_1m as f64 / 1_000_000.0,
                cache_read_micros_per_1m as f64 / 1_000_000.0,
                output_micros_per_1m as f64 / 1_000_000.0,
            ),
        }
    }

    pub fn block_granularity(self) -> u64 {
        match self {
            Self::OpenAiGpt4o => 128,
            Self::CatalogMicros {
                block_granularity, ..
            } => block_granularity.max(1),
            _ => 1,
        }
    }

    #[cfg(feature = "connectllm")]
    pub fn from_model_pricing(
        pricing: &connectllm::core::ModelPricing,
        cache_ttl: connectllm::core::CacheTtl,
        block_granularity: u64,
    ) -> Self {
        let cache_read_micros_per_1m = pricing
            .cache_read_micros_per_1m
            .unwrap_or(pricing.input_micros_per_1m);
        let cache_write_micros_per_1m = match cache_ttl {
            connectllm::core::CacheTtl::Ephemeral1h => pricing
                .cache_write_1h_micros_per_1m
                .or(pricing.cache_write_5m_micros_per_1m)
                .unwrap_or(pricing.input_micros_per_1m),
            _ => pricing
                .cache_write_5m_micros_per_1m
                .unwrap_or(pricing.input_micros_per_1m),
        };
        Self::CatalogMicros {
            input_micros_per_1m: pricing.input_micros_per_1m,
            cache_write_micros_per_1m,
            cache_read_micros_per_1m,
            output_micros_per_1m: pricing.output_micros_per_1m,
            block_granularity: block_granularity.max(1),
        }
    }

    #[cfg(feature = "connectllm")]
    pub fn from_catalog(
        catalog: &connectllm::engine::catalog::Catalog,
        model_id_or_alias: &str,
        cache_ttl: connectllm::core::CacheTtl,
    ) -> Option<Self> {
        let entry = catalog.resolve(model_id_or_alias)?;
        let granularity = if entry.provider_family == "openai" {
            128
        } else {
            1
        };
        // A model with no known price has no profile; it is never treated as free.
        Some(Self::from_model_pricing(
            entry.pricing.as_ref()?,
            cache_ttl,
            granularity,
        ))
    }

    #[cfg(feature = "connectllm")]
    pub fn from_builtin_catalog(model_id_or_alias: &str) -> Option<Self> {
        let catalog = connectllm::engine::catalog::Catalog::builtin();
        Self::from_catalog(
            &catalog,
            model_id_or_alias,
            connectllm::core::CacheTtl::Ephemeral5m,
        )
    }
}

/// Provider-faithful KV-cache and billing accumulator across multi-turn agent traces.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BillingAccumulator {
    pub profile: PricingProfile,
    pub uncached_input_tokens: u64,
    pub cache_write_tokens: u64,
    pub cache_read_tokens: u64,
    pub output_tokens: u64,
    pub compactor_llm_tokens: u64,
    pub ecc_llm_tokens: u64,
    pub total_ttft_ms: f64,
    pub sync_stall_ms: f64,
    pub tool_roundtrip_ms: f64,
    pub turns: u64,
    pub peak_active_tokens: u64,
    #[serde(skip)]
    cached_prefixes: Vec<([u8; 32], Vec<CacheUnit>)>,
}

impl BillingAccumulator {
    pub fn new(profile: PricingProfile) -> Self {
        Self {
            profile,
            uncached_input_tokens: 0,
            cache_write_tokens: 0,
            cache_read_tokens: 0,
            output_tokens: 0,
            compactor_llm_tokens: 0,
            ecc_llm_tokens: 0,
            total_ttft_ms: 0.0,
            sync_stall_ms: 0.0,
            tool_roundtrip_ms: 0.0,
            turns: 0,
            peak_active_tokens: 0,
            cached_prefixes: Vec::new(),
        }
    }

    pub fn observe_turn(
        &mut self,
        units: &[CacheUnit],
        tool_schema_hash: [u8; 32],
        output_tokens: u64,
        sync_stall_ms: f64,
        tool_roundtrip_ms: f64,
    ) {
        let mut best_hit = 0u64;
        for (schema, prev_units) in &self.cached_prefixes {
            if *schema != tool_schema_hash {
                continue;
            }
            let mut hit = 0u64;
            for (cur, prev) in units.iter().zip(prev_units.iter()) {
                if cur.role == prev.role && cur.text == prev.text && !cur.is_ephemeral_tail {
                    hit = hit.saturating_add(cur.tokens);
                } else {
                    break;
                }
            }
            if hit > best_hit {
                best_hit = hit;
            }
        }

        let gran = self.profile.block_granularity();
        let aligned_hit = if gran > 1 {
            (best_hit / gran) * gran
        } else {
            best_hit
        };

        let cacheable_tokens: u64 = units
            .iter()
            .filter(|u| !u.is_ephemeral_tail)
            .map(|u| u.tokens)
            .sum();
        let ephemeral_tokens: u64 = units
            .iter()
            .filter(|u| u.is_ephemeral_tail)
            .map(|u| u.tokens)
            .sum();
        let total_turn_tokens = cacheable_tokens.saturating_add(ephemeral_tokens);

        let write_tokens = cacheable_tokens.saturating_sub(aligned_hit);
        let uncached_tokens = ephemeral_tokens;

        self.cache_read_tokens = self.cache_read_tokens.saturating_add(aligned_hit);
        self.cache_write_tokens = self.cache_write_tokens.saturating_add(write_tokens);
        self.uncached_input_tokens = self.uncached_input_tokens.saturating_add(uncached_tokens);
        self.output_tokens = self.output_tokens.saturating_add(output_tokens);
        self.peak_active_tokens = self.peak_active_tokens.max(total_turn_tokens);

        let turn_ttft = 45.0
            + (aligned_hit as f64) * 0.002
            + ((write_tokens + uncached_tokens) as f64) * 0.04
            + sync_stall_ms
            + tool_roundtrip_ms;
        self.total_ttft_ms += turn_ttft;
        self.sync_stall_ms += sync_stall_ms;
        self.tool_roundtrip_ms += tool_roundtrip_ms;
        self.turns += 1;

        let cacheable_units: Vec<CacheUnit> = units
            .iter()
            .filter(|u| !u.is_ephemeral_tail)
            .cloned()
            .collect();
        self.cached_prefixes
            .push((tool_schema_hash, cacheable_units));
    }

    pub fn observe_aux_compactor(&mut self, tokens: u64) {
        self.compactor_llm_tokens = self.compactor_llm_tokens.saturating_add(tokens);
    }

    pub fn observe_aux_ecc(&mut self, tokens: u64) {
        self.ecc_llm_tokens = self.ecc_llm_tokens.saturating_add(tokens);
    }

    pub fn total_input_tokens(&self) -> u64 {
        self.cache_read_tokens
            .saturating_add(self.cache_write_tokens)
            .saturating_add(self.uncached_input_tokens)
    }

    pub fn kv_cache_hit_ratio(&self) -> f64 {
        let total = self.total_input_tokens();
        if total == 0 {
            0.0
        } else {
            self.cache_read_tokens as f64 / total as f64
        }
    }

    pub fn avg_ttft_ms(&self) -> f64 {
        if self.turns == 0 {
            0.0
        } else {
            self.total_ttft_ms / self.turns as f64
        }
    }

    pub fn total_cost_usd(&self) -> f64 {
        let (uncached_r, write_r, read_r, out_r) = self.profile.rates_per_million_usd();
        let main_cost = (self.uncached_input_tokens as f64 * uncached_r
            + self.cache_write_tokens as f64 * write_r
            + self.cache_read_tokens as f64 * read_r
            + self.output_tokens as f64 * out_r)
            / 1_000_000.0;
        // Fast/Flash auxiliary compactor & ECC billed at $0.30/M blended.
        let aux_cost =
            ((self.compactor_llm_tokens + self.ecc_llm_tokens) as f64 * 0.30) / 1_000_000.0;
        ((main_cost + aux_cost) * 100_000.0).round() / 100_000.0
    }
}

#[cfg(all(test, feature = "connectllm"))]
mod tests {
    use super::*;

    #[test]
    fn pricing_profile_resolves_builtin_connectllm_catalog() {
        let sonnet = PricingProfile::from_builtin_catalog("claude-sonnet-4-6")
            .expect("claude-sonnet-4-6 in builtin catalog");
        assert_eq!(sonnet.block_granularity(), 1);
        let (in_r, write_r, read_r, out_r) = sonnet.rates_per_million_usd();
        assert!(in_r > 0.0 && out_r > in_r && read_r < in_r && write_r >= in_r);

        let gpt54 =
            PricingProfile::from_builtin_catalog("gpt-5.4").expect("gpt-5.4 in builtin catalog");
        assert_eq!(gpt54.block_granularity(), 128);

        let mut acc = BillingAccumulator::new(gpt54);
        acc.observe_turn(
            &[CacheUnit {
                role: "user".into(),
                text: "hello".into(),
                tokens: 1_000_000,
                is_ephemeral_tail: false,
            }],
            [0u8; 32],
            1_000_000,
            0.0,
            0.0,
        );
        // 1M uncached/write at $2.50 + 1M output at $15.00 = $17.50
        assert!((acc.total_cost_usd() - 17.50).abs() < 1e-4);
    }
}
