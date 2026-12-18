use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use compressllm_core::{
    AssembledPrompt, AuditEvent, BranchId, RootHash, TenantKey, wire::CanonicalEncoder,
    wire::hash_prefix,
};
use serde::{Deserialize, Serialize};

use crate::error::RuntimeError;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnAuditRecord {
    pub turn_seq: u64,
    pub branch_id: BranchId,
    pub root_hash: RootHash,
    pub policy_hash: [u8; 32],
    pub prefix_hash: [u8; 32],
    pub assembled_hash: [u8; 32],
    pub tool_schema_hash: [u8; 32],
    pub estimated_tokens: u64,
    pub cache_hit_tokens: u64,
    pub audit_events: Vec<AuditEvent>,
}

pub fn compute_assembled_hash(tenant: &TenantKey, assembled: &AssembledPrompt) -> [u8; 32] {
    let mut enc = CanonicalEncoder::with_version_v1();
    enc.write_fixed(&assembled.prefix_hash);
    enc.write_fixed(&assembled.tool_schema_hash);
    for section in [
        &assembled.system_l_pin,
        &assembled.history_l3,
        &assembled.history_l2,
        &assembled.history_l1,
        &assembled.history_l0,
        &assembled.ephemeral_post_turn_tail,
    ] {
        enc.write_u32(u32::try_from(section.len()).unwrap_or(u32::MAX));
        for blk in section {
            enc.write_u8(blk.role as u8);
            enc.write_str(&blk.text);
        }
    }
    hash_prefix(tenant, &enc.finish())
}

/// Forensic append-only turn ledger enabling byte-exact replay verification.
#[derive(Clone, Default)]
pub struct AuditLog {
    records: BTreeMap<(BranchId, u64), TurnAuditRecord>,
    /// Keys recorded since the last `take_unpersisted`, in order.
    unpersisted: Vec<(BranchId, u64)>,
}

impl AuditLog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, rec: TurnAuditRecord) {
        let key = (rec.branch_id, rec.turn_seq);
        self.records.insert(key, rec);
        self.unpersisted.push(key);
    }

    /// Records added since the last call. The runtime appends these to the event log.
    pub fn take_unpersisted(&mut self) -> Vec<TurnAuditRecord> {
        std::mem::take(&mut self.unpersisted)
            .into_iter()
            .filter_map(|k| self.records.get(&k).cloned())
            .collect()
    }

    pub fn get(&self, branch_id: BranchId, turn_seq: u64) -> Option<&TurnAuditRecord> {
        self.records.get(&(branch_id, turn_seq))
    }

    /// Forgets every record of `branch_id` (the branch was dropped). Returns how many went.
    pub fn forget_branch(&mut self, branch_id: BranchId) -> usize {
        let before = self.records.len();
        self.records.retain(|(b, _), _| *b != branch_id);
        self.unpersisted.retain(|(b, _)| *b != branch_id);
        before - self.records.len()
    }

    /// Keeps only records of branches `keep` accepts.
    pub fn retain_branches(&mut self, keep: impl Fn(BranchId) -> bool) {
        self.records.retain(|(b, _), _| keep(*b));
        self.unpersisted.retain(|(b, _)| keep(*b));
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn export_records(&self) -> Vec<TurnAuditRecord> {
        self.records.values().cloned().collect()
    }

    pub fn import_records(&mut self, records: Vec<TurnAuditRecord>) {
        for rec in records {
            self.records.insert((rec.branch_id, rec.turn_seq), rec);
        }
    }

    /// Verifies that a replayed `AssembledPrompt` matches the forensic audit hashes bit-for-bit.
    pub fn verify_replay(
        &self,
        tenant: &TenantKey,
        branch_id: BranchId,
        turn_seq: u64,
        assembled: &AssembledPrompt,
    ) -> Result<(), RuntimeError> {
        let Some(rec) = self.get(branch_id, turn_seq) else {
            return Err(RuntimeError::AuditReplayMismatch {
                turn_seq,
                reason: format!("missing TurnAuditRecord for {branch_id:?}"),
            });
        };
        if rec.prefix_hash != assembled.prefix_hash {
            return Err(RuntimeError::AuditReplayMismatch {
                turn_seq,
                reason: "prefix_hash mismatch".into(),
            });
        }
        let actual_assembled = compute_assembled_hash(tenant, assembled);
        if rec.assembled_hash != actual_assembled {
            return Err(RuntimeError::AuditReplayMismatch {
                turn_seq,
                reason: "assembled_hash mismatch".into(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Default)]
pub struct RuntimeMetrics {
    pub assemble_count: AtomicU64,
    pub tier0_fallback_count: AtomicU64,
    pub emergency_upgrade_count: AtomicU64,
    pub ecc_reject_count: AtomicU64,
    pub egress_blocked_count: AtomicU64,
    pub recall_calls: AtomicU64,
    pub total_prompt_tokens: AtomicU64,
    pub cache_hit_tokens: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MetricsSnapshot {
    pub assemble_count: u64,
    pub tier0_fallback_count: u64,
    pub emergency_upgrade_count: u64,
    pub ecc_reject_count: u64,
    pub egress_blocked_count: u64,
    pub recall_calls: u64,
    pub total_prompt_tokens: u64,
    pub cache_hit_tokens: u64,
}

impl RuntimeMetrics {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn record_audit_event(&self, ev: &AuditEvent) {
        match ev {
            AuditEvent::Tier0EmergencyRoll { .. } | AuditEvent::Tier0FallbackCompaction { .. } => {
                self.tier0_fallback_count.fetch_add(1, Ordering::Relaxed);
            }
            AuditEvent::OptimisticRebaseCommitted {
                upgraded_emergency: true,
                ..
            } => {
                self.emergency_upgrade_count.fetch_add(1, Ordering::Relaxed);
            }
            AuditEvent::EccRejectedToTier0 { .. } => {
                self.ecc_reject_count.fetch_add(1, Ordering::Relaxed);
            }
            AuditEvent::EgressBlocked { .. } => {
                self.egress_blocked_count.fetch_add(1, Ordering::Relaxed);
            }
            _ => {}
        }
    }

    pub fn snapshot(&self) -> MetricsSnapshot {
        MetricsSnapshot {
            assemble_count: self.assemble_count.load(Ordering::Relaxed),
            tier0_fallback_count: self.tier0_fallback_count.load(Ordering::Relaxed),
            emergency_upgrade_count: self.emergency_upgrade_count.load(Ordering::Relaxed),
            ecc_reject_count: self.ecc_reject_count.load(Ordering::Relaxed),
            egress_blocked_count: self.egress_blocked_count.load(Ordering::Relaxed),
            recall_calls: self.recall_calls.load(Ordering::Relaxed),
            total_prompt_tokens: self.total_prompt_tokens.load(Ordering::Relaxed),
            cache_hit_tokens: self.cache_hit_tokens.load(Ordering::Relaxed),
        }
    }
}
