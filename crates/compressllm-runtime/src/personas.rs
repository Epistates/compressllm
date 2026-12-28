use compressllm_compactors::ScrubMode;
use compressllm_core::{
    EstimatorChoice, KernelError, PrefixPolicy, ProviderCacheProfile, RetentionPolicy,
    SensitivityTier, SessionConfig, TenantKey, TokenBudget,
};
use compressllm_store::DurabilityMode;
use serde::{Deserialize, Serialize};

use crate::error::RuntimeError;
use crate::surface::{SurfaceMode, tool_schema_hash};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum PersonaPreset {
    CodingAgentHarness,
    MultiAgentSwarm,
    EnterpriseRegulated,
    PersonalMcpAssistant,
    LocalEdgeSmallWindow,
    MlBenchmarkResearcher,
}

fn default_true() -> bool {
    true
}

/// How often the runtime snapshots the kernel and sweeps the store.
///
/// Between snapshots only new events are appended to the encrypted log. A snapshot serializes the
/// whole live session, so snapshotting at a fixed turn interval costs work quadratic in session
/// length. The default cadence is proportional instead: a snapshot is due once the log written
/// since the last one reaches `snapshot_log_fraction_bps` of the last snapshot's size, bounded
/// below by `snapshot_floor_bytes` and above by `snapshot_ceiling_bytes`. Total snapshot work
/// then grows linearly with the session, and a crash replays at most that much log. Compaction,
/// redaction, shutdown and `snapshot_now` snapshot regardless.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
#[serde(default)]
pub struct PersistencePolicy {
    /// Also snapshot after this many ingested turns since the last snapshot. 0 (the default)
    /// leaves the cadence to the byte rule alone.
    pub checkpoint_every_turns: u64,
    /// Snapshot once the log since the last snapshot reaches this share of the last snapshot's
    /// size, in basis points (5_000 is half). Larger means fewer snapshots and a longer replay.
    pub snapshot_log_fraction_bps: u64,
    /// Never snapshot on the byte rule before this many bytes of log have accumulated, however
    /// small the last snapshot was.
    pub snapshot_floor_bytes: u64,
    /// Always snapshot on the byte rule once this many bytes of log have accumulated, however
    /// large the last snapshot was. This bounds crash replay.
    pub snapshot_ceiling_bytes: u64,
    /// Minimum seconds between scheduled GC sweeps (checked when a snapshot is written). 0 turns
    /// scheduled sweeps off; `run_gc` still works.
    pub gc_interval_secs: u64,
    /// Blobs younger than this are never swept, so a blob stored just before its checkpoint
    /// survives a sweep that runs in between.
    pub gc_grace_secs: u64,
}

impl Default for PersistencePolicy {
    fn default() -> Self {
        Self {
            checkpoint_every_turns: 0,
            snapshot_log_fraction_bps: 5_000,
            snapshot_floor_bytes: 256 * 1024,
            snapshot_ceiling_bytes: 64 * 1024 * 1024,
            gc_interval_secs: 300,
            gc_grace_secs: 600,
        }
    }
}

impl PersistencePolicy {
    /// Largest accepted `snapshot_log_fraction_bps` (10x the last snapshot).
    pub const MAX_LOG_FRACTION_BPS: u64 = 100_000;

    /// Rejects values that would stall or thrash snapshotting.
    pub fn validate(&self) -> Result<(), RuntimeError> {
        let bad = |m: String| Err(RuntimeError::Core(KernelError::InvalidConfig(m)));
        if self.snapshot_log_fraction_bps == 0
            || self.snapshot_log_fraction_bps > Self::MAX_LOG_FRACTION_BPS
        {
            return bad(format!(
                "snapshot_log_fraction_bps must be 1..={}, got {}",
                Self::MAX_LOG_FRACTION_BPS,
                self.snapshot_log_fraction_bps
            ));
        }
        if self.snapshot_ceiling_bytes == 0 {
            return bad("snapshot_ceiling_bytes must be at least 1".into());
        }
        if self.snapshot_floor_bytes > self.snapshot_ceiling_bytes {
            return bad(format!(
                "snapshot_floor_bytes ({}) must not exceed snapshot_ceiling_bytes ({})",
                self.snapshot_floor_bytes, self.snapshot_ceiling_bytes
            ));
        }
        Ok(())
    }

    #[must_use]
    pub fn with_checkpoint_every_turns(mut self, turns: u64) -> Self {
        self.checkpoint_every_turns = turns;
        self
    }

    /// Sets the byte rule: fraction in basis points, floor and ceiling in bytes.
    #[must_use]
    pub fn with_snapshot_cadence(mut self, fraction_bps: u64, floor: u64, ceiling: u64) -> Self {
        self.snapshot_log_fraction_bps = fraction_bps;
        self.snapshot_floor_bytes = floor;
        self.snapshot_ceiling_bytes = ceiling;
        self
    }

    #[must_use]
    pub fn with_gc(mut self, interval_secs: u64, grace_secs: u64) -> Self {
        self.gc_interval_secs = interval_secs;
        self.gc_grace_secs = grace_secs;
        self
    }

    /// True when `log_bytes` of log since the last snapshot of `last_snapshot_bytes` is enough to
    /// snapshot again.
    pub(crate) fn byte_rule_due(&self, log_bytes: u64, last_snapshot_bytes: u64) -> bool {
        let proportional = u128::from(last_snapshot_bytes)
            .saturating_mul(u128::from(self.snapshot_log_fraction_bps))
            / 10_000;
        let threshold = u64::try_from(proportional)
            .unwrap_or(u64::MAX)
            .clamp(self.snapshot_floor_bytes, self.snapshot_ceiling_bytes);
        log_bytes >= threshold
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RuntimePolicy {
    pub surface_mode: SurfaceMode,
    pub durability: DurabilityMode,
    pub scrub_mode: ScrubMode,
    pub auto_prefetch: bool,
    pub sync_compaction: bool,
    pub enable_llm_ecc: bool,
    #[serde(default = "default_true")]
    pub auto_embed_on_ingest: bool,
    #[serde(default)]
    pub persistence: PersistencePolicy,
    /// Which token estimator the session uses unless the builder is given one.
    #[serde(default)]
    pub estimator: EstimatorChoice,
}

impl RuntimePolicy {
    /// Checks every knob. The session builder calls this, so a bad value fails at build time.
    pub fn validate(&self) -> Result<(), RuntimeError> {
        self.persistence.validate()
    }

    #[must_use]
    pub fn with_surface_mode(mut self, mode: SurfaceMode) -> Self {
        self.surface_mode = mode;
        self
    }

    #[must_use]
    pub fn with_durability(mut self, durability: DurabilityMode) -> Self {
        self.durability = durability;
        self
    }

    #[must_use]
    pub fn with_scrub_mode(mut self, mode: ScrubMode) -> Self {
        self.scrub_mode = mode;
        self
    }

    #[must_use]
    pub fn with_auto_prefetch(mut self, on: bool) -> Self {
        self.auto_prefetch = on;
        self
    }

    #[must_use]
    pub fn with_sync_compaction(mut self, on: bool) -> Self {
        self.sync_compaction = on;
        self
    }

    #[must_use]
    pub fn with_enable_llm_ecc(mut self, on: bool) -> Self {
        self.enable_llm_ecc = on;
        self
    }

    #[must_use]
    pub fn with_auto_embed_on_ingest(mut self, on: bool) -> Self {
        self.auto_embed_on_ingest = on;
        self
    }

    #[must_use]
    pub fn with_persistence(mut self, persistence: PersistencePolicy) -> Self {
        self.persistence = persistence;
        self
    }

    #[must_use]
    pub fn with_estimator(mut self, estimator: EstimatorChoice) -> Self {
        self.estimator = estimator;
        self
    }
}

pub struct RuntimeConfig;

impl RuntimeConfig {
    pub fn from_persona(
        preset: PersonaPreset,
        tenant: TenantKey,
        session_tag: impl Into<String>,
    ) -> (SessionConfig, RuntimePolicy) {
        let session_tag = session_tag.into();
        match preset {
            PersonaPreset::CodingAgentHarness => {
                let mode = SurfaceMode::Mode1bSplitReadSearch;
                (
                    {
                        let mut cfg = SessionConfig::new(tenant);
                        cfg.session_tag = session_tag;
                        cfg.budget = TokenBudget::default();
                        cfg.drain_fraction_bps = 8_000;
                        cfg.l0_tool_mask_after_turns = Some(4);
                        cfg.compactor_stage_max_sensitivity = SensitivityTier::Internal;
                        cfg.verifier_stage_max_sensitivity = SensitivityTier::Internal;
                        cfg.cache_profile = ProviderCacheProfile::Anthropic;
                        cfg.tool_schema_hash = tool_schema_hash(mode);
                        cfg.prefix_policy = PrefixPolicy::StrictAppendOnly;
                        cfg
                    },
                    RuntimePolicy {
                        surface_mode: mode,
                        durability: DurabilityMode::Normal,
                        scrub_mode: ScrubMode::Redact,
                        auto_prefetch: false,
                        sync_compaction: false,
                        enable_llm_ecc: true,
                        auto_embed_on_ingest: true,
                        persistence: PersistencePolicy::default(),
                        estimator: EstimatorChoice::Auto,
                    },
                )
            }
            PersonaPreset::MultiAgentSwarm => {
                let mode = SurfaceMode::Mode2ExtendedMcp;
                (
                    {
                        let mut cfg = SessionConfig::new(tenant);
                        cfg.session_tag = session_tag;
                        cfg.budget = TokenBudget::new(128_000)
                            .with_safety_margin(4_096, 500)
                            .with_page_token_limit(1_200);
                        cfg.l0_tool_mask_after_turns = Some(4);
                        cfg.cache_profile = ProviderCacheProfile::VllmRadix;
                        cfg.tool_schema_hash = tool_schema_hash(mode);
                        cfg.prefix_policy = PrefixPolicy::StrictAppendOnly;
                        cfg
                    },
                    RuntimePolicy {
                        surface_mode: mode,
                        durability: DurabilityMode::StrictFsync,
                        scrub_mode: ScrubMode::Redact,
                        auto_prefetch: false,
                        sync_compaction: false,
                        enable_llm_ecc: true,
                        auto_embed_on_ingest: true,
                        persistence: PersistencePolicy::default(),
                        estimator: EstimatorChoice::Auto,
                    },
                )
            }
            PersonaPreset::EnterpriseRegulated => {
                let mode = SurfaceMode::Mode1bSplitReadSearch;
                (
                    {
                        let mut cfg = SessionConfig::new(tenant);
                        cfg.session_tag = session_tag;
                        cfg.compactor_stage_max_sensitivity = SensitivityTier::Confidential;
                        cfg.verifier_stage_max_sensitivity = SensitivityTier::Confidential;
                        cfg.retention = RetentionPolicy::TtlSecs(30 * 86_400);
                        cfg.cache_profile = ProviderCacheProfile::Anthropic;
                        cfg.tool_schema_hash = tool_schema_hash(mode);
                        cfg.prefix_policy = PrefixPolicy::StrictAppendOnly;
                        cfg
                    },
                    RuntimePolicy {
                        surface_mode: mode,
                        durability: DurabilityMode::StrictFsync,
                        scrub_mode: ScrubMode::EscalateToRestricted,
                        auto_prefetch: false,
                        sync_compaction: false,
                        enable_llm_ecc: true,
                        auto_embed_on_ingest: true,
                        persistence: PersistencePolicy::default(),
                        estimator: EstimatorChoice::Auto,
                    },
                )
            }
            PersonaPreset::PersonalMcpAssistant => {
                let mode = SurfaceMode::Mode1aUnifiedRecall;
                (
                    {
                        let mut cfg = SessionConfig::new(tenant);
                        cfg.session_tag = session_tag;
                        cfg.cache_profile = ProviderCacheProfile::OpenAi;
                        cfg.tool_schema_hash = tool_schema_hash(mode);
                        cfg
                    },
                    RuntimePolicy {
                        surface_mode: mode,
                        durability: DurabilityMode::Normal,
                        scrub_mode: ScrubMode::Redact,
                        auto_prefetch: false,
                        sync_compaction: false,
                        enable_llm_ecc: false,
                        auto_embed_on_ingest: true,
                        persistence: PersistencePolicy::default(),
                        estimator: EstimatorChoice::Auto,
                    },
                )
            }
            PersonaPreset::LocalEdgeSmallWindow => {
                let mode = SurfaceMode::Mode0Transparent;
                (
                    {
                        let mut cfg = SessionConfig::new(tenant);
                        cfg.session_tag = session_tag;
                        cfg.budget = TokenBudget::new(16_384)
                            .with_safety_margin(512, 500)
                            .with_page_token_limit(600);
                        cfg.drain_fraction_bps = 8_500;
                        cfg.externalize_above_tokens = 1_200;
                        cfg.max_l1_blocks = 3;
                        cfg.max_l2_episodes = 4;
                        cfg.compactor_stage_max_sensitivity = SensitivityTier::Restricted;
                        cfg.verifier_stage_max_sensitivity = SensitivityTier::Restricted;
                        cfg.cache_profile = ProviderCacheProfile::VllmRadix;
                        cfg.tool_schema_hash = tool_schema_hash(mode);
                        cfg
                    },
                    RuntimePolicy {
                        surface_mode: mode,
                        durability: DurabilityMode::Normal,
                        scrub_mode: ScrubMode::Redact,
                        auto_prefetch: true,
                        sync_compaction: true,
                        enable_llm_ecc: false,
                        auto_embed_on_ingest: true,
                        persistence: PersistencePolicy::default(),
                        estimator: EstimatorChoice::Auto,
                    },
                )
            }
            PersonaPreset::MlBenchmarkResearcher => {
                let mode = SurfaceMode::Mode1aUnifiedRecall;
                (
                    {
                        let mut cfg = SessionConfig::new(tenant);
                        cfg.session_tag = session_tag;
                        cfg.cache_profile = ProviderCacheProfile::Anthropic;
                        cfg.tool_schema_hash = tool_schema_hash(mode);
                        cfg
                    },
                    RuntimePolicy {
                        surface_mode: mode,
                        durability: DurabilityMode::Normal,
                        scrub_mode: ScrubMode::Redact,
                        auto_prefetch: true,
                        sync_compaction: true,
                        enable_llm_ecc: true,
                        auto_embed_on_ingest: true,
                        persistence: PersistencePolicy::default(),
                        estimator: EstimatorChoice::Auto,
                    },
                )
            }
        }
    }
}
