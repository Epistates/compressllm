//! Command-line flags for the runtime policy of the `compressllm-mcp` binary.
//!
//! Each flag sets one field of [`RuntimePolicy`] or [`compressllm_runtime::PersistencePolicy`]. A flag with a bad
//! value is an error that names the flag, the value and what was expected.

use compressllm_compactors::ScrubMode;
use compressllm_core::EstimatorChoice;
use compressllm_runtime::RuntimePolicy;
use compressllm_store::DurabilityMode;

/// The flags this module handles, with their value forms, for `--help` text and the README.
pub const POLICY_FLAGS_HELP: &str = "\
  --estimator <auto|heuristic|o200k_base|cl100k_base>   token estimator (default auto)
  --scrub <redact|escalate>                              secret/PII handling on ingest
  --durability <strict|normal>                           SQLite fsync mode
  --auto-prefetch <true|false>                           mount likely recalls ahead of the model
  --sync-compaction <true|false>                         compact inline instead of in the background
  --auto-embed <true|false>                              embed turns on ingest
  --checkpoint-every-turns <N>                           also snapshot every N turns (0 = off)
  --snapshot-log-fraction-bps <1..=100000>               snapshot when log reaches this share of the last snapshot
  --snapshot-floor-bytes <N>                             least log bytes before a byte-rule snapshot
  --snapshot-ceiling-bytes <N>                           most log bytes before a byte-rule snapshot
  --gc-interval-secs <N>                                 seconds between scheduled GC sweeps (0 = off)
  --gc-grace-secs <N>                                    blobs younger than this are never swept";

/// True for the flags [`apply_policy_flag`] handles. They all take a value.
pub fn is_policy_flag(flag: &str) -> bool {
    matches!(
        flag,
        "--estimator"
            | "--scrub"
            | "--durability"
            | "--auto-prefetch"
            | "--sync-compaction"
            | "--auto-embed"
            | "--checkpoint-every-turns"
            | "--snapshot-log-fraction-bps"
            | "--snapshot-floor-bytes"
            | "--snapshot-ceiling-bytes"
            | "--gc-interval-secs"
            | "--gc-grace-secs"
    )
}

fn parse_bool(flag: &str, value: &str) -> Result<bool, String> {
    match value {
        "true" | "on" | "yes" | "1" => Ok(true),
        "false" | "off" | "no" | "0" => Ok(false),
        _ => Err(format!("{flag}: expected true or false, got `{value}`")),
    }
}

fn parse_u64(flag: &str, value: &str) -> Result<u64, String> {
    value
        .parse::<u64>()
        .map_err(|_| format!("{flag}: expected a non-negative whole number, got `{value}`"))
}

/// Applies one policy flag to `policy`. Fails on an unknown value; call
/// [`RuntimePolicy::validate`] after the last flag to check the combination.
pub fn apply_policy_flag(
    policy: &mut RuntimePolicy,
    flag: &str,
    value: &str,
) -> Result<(), String> {
    match flag {
        "--estimator" => {
            policy.estimator = value
                .parse::<EstimatorChoice>()
                .map_err(|e| format!("{flag}: {e}"))?;
        }
        "--scrub" => {
            policy.scrub_mode = match value {
                "redact" => ScrubMode::Redact,
                "escalate" => ScrubMode::EscalateToRestricted,
                _ => {
                    return Err(format!(
                        "{flag}: expected redact or escalate, got `{value}`"
                    ));
                }
            };
        }
        "--durability" => {
            policy.durability = match value {
                "strict" => DurabilityMode::StrictFsync,
                "normal" => DurabilityMode::Normal,
                _ => return Err(format!("{flag}: expected strict or normal, got `{value}`")),
            };
        }
        "--auto-prefetch" => policy.auto_prefetch = parse_bool(flag, value)?,
        "--sync-compaction" => policy.sync_compaction = parse_bool(flag, value)?,
        "--auto-embed" => policy.auto_embed_on_ingest = parse_bool(flag, value)?,
        "--checkpoint-every-turns" => {
            policy.persistence.checkpoint_every_turns = parse_u64(flag, value)?;
        }
        "--snapshot-log-fraction-bps" => {
            policy.persistence.snapshot_log_fraction_bps = parse_u64(flag, value)?;
        }
        "--snapshot-floor-bytes" => {
            policy.persistence.snapshot_floor_bytes = parse_u64(flag, value)?;
        }
        "--snapshot-ceiling-bytes" => {
            policy.persistence.snapshot_ceiling_bytes = parse_u64(flag, value)?;
        }
        "--gc-interval-secs" => policy.persistence.gc_interval_secs = parse_u64(flag, value)?,
        "--gc-grace-secs" => policy.persistence.gc_grace_secs = parse_u64(flag, value)?,
        _ => return Err(format!("unknown policy flag {flag}")),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use compressllm_core::TenantKey;
    use compressllm_runtime::{PersonaPreset, RuntimeConfig};

    fn policy() -> RuntimePolicy {
        RuntimeConfig::from_persona(
            PersonaPreset::CodingAgentHarness,
            TenantKey::from_bytes([1; 32]),
            "t",
        )
        .1
    }

    #[test]
    fn flags_set_the_policy_fields() {
        let mut p = policy();
        for (f, v) in [
            ("--estimator", "heuristic"),
            ("--scrub", "escalate"),
            ("--durability", "normal"),
            ("--auto-prefetch", "true"),
            ("--sync-compaction", "yes"),
            ("--auto-embed", "off"),
            ("--checkpoint-every-turns", "50"),
            ("--snapshot-log-fraction-bps", "2500"),
            ("--snapshot-floor-bytes", "1000"),
            ("--snapshot-ceiling-bytes", "2000000"),
            ("--gc-interval-secs", "0"),
            ("--gc-grace-secs", "30"),
        ] {
            assert!(is_policy_flag(f));
            apply_policy_flag(&mut p, f, v).unwrap();
        }
        assert_eq!(p.estimator, EstimatorChoice::Heuristic);
        assert_eq!(p.scrub_mode, ScrubMode::EscalateToRestricted);
        assert_eq!(p.durability, DurabilityMode::Normal);
        assert!(p.auto_prefetch && p.sync_compaction && !p.auto_embed_on_ingest);
        assert_eq!(p.persistence.checkpoint_every_turns, 50);
        assert_eq!(p.persistence.snapshot_log_fraction_bps, 2_500);
        assert_eq!(p.persistence.snapshot_floor_bytes, 1_000);
        assert_eq!(p.persistence.snapshot_ceiling_bytes, 2_000_000);
        assert_eq!(p.persistence.gc_interval_secs, 0);
        assert_eq!(p.persistence.gc_grace_secs, 30);
        p.validate().unwrap();
    }

    #[test]
    fn bad_values_name_the_flag() {
        let mut p = policy();
        for (f, v) in [
            ("--estimator", "gpt9"),
            ("--scrub", "mask"),
            ("--durability", "fast"),
            ("--auto-prefetch", "maybe"),
            ("--checkpoint-every-turns", "-1"),
            ("--snapshot-floor-bytes", "1e6"),
        ] {
            let e = apply_policy_flag(&mut p, f, v).unwrap_err();
            assert!(e.starts_with(f) && e.contains(v), "{e}");
        }
    }

    #[test]
    fn a_bad_combination_fails_validation() {
        let mut p = policy();
        apply_policy_flag(&mut p, "--snapshot-floor-bytes", "9000").unwrap();
        apply_policy_flag(&mut p, "--snapshot-ceiling-bytes", "100").unwrap();
        assert!(p.validate().unwrap_err().to_string().contains("floor"));
        let mut p = policy();
        apply_policy_flag(&mut p, "--snapshot-log-fraction-bps", "0").unwrap();
        assert!(p.validate().is_err());
    }
}
