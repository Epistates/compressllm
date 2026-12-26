//! Durable session state: periodic kernel snapshots plus an append-only event log.
//!
//! Every state-changing kernel event is appended to the log, encrypted, before the call that caused
//! it returns. A full snapshot is written only on a turn cadence, after a compaction or redaction,
//! on shutdown and on demand; it supersedes the previous snapshot and the log records it covers, and
//! both are deleted. Resume loads the latest snapshot and replays the log after it.
//!
//! Per-turn work is therefore proportional to the turn, not to the session, and disk use is one
//! snapshot plus at most one cadence of log records.

use std::collections::BTreeMap;
use std::sync::Arc;

use compressllm_core::{BlobId, BranchId, Clock, KernelEvent, KernelSnapshot, RootHash, TenantKey};
use compressllm_store::{
    BlobStore, BranchHeadRecord, FtsIndex, GcStats, RefStore, StoredNode,
    crypto::decrypt_tenant_bytes, crypto::encrypt_tenant_bytes,
};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tracing::{debug, warn};

use crate::audit::{AuditLog, TurnAuditRecord};
use crate::error::RuntimeError;
use crate::personas::PersistencePolicy;
use crate::scope::{PromotedFact, ScopeStore};
use compressllm_core::SessionKernel;

const CHECKPOINT_CONTEXT: &[u8] = b"ctx.v1.kernel-checkpoint";

/// One record in the append-only log.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum LogRecord {
    Event(KernelEvent),
    Audit(TurnAuditRecord),
    Scopes(Vec<PromotedFact>),
}

/// What a snapshot node holds: the kernel plus the last log sequence it already includes.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct PersistedCheckpoint {
    pub log_seq: u64,
    pub kernel: KernelSnapshot,
}

/// Counters of what persistence has written during this session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct PersistStats {
    /// Snapshots written.
    pub snapshots: u64,
    /// Total bytes of snapshots written (before encryption).
    pub snapshot_bytes: u64,
    /// Total bytes of log records appended (before encryption).
    pub log_bytes: u64,
}

#[derive(Default)]
pub(crate) struct PersistIo {
    // A cancellation or error after draining must not let an idempotent
    // retry acknowledge a receipt that never reached the log.
    needs_snapshot: bool,
    /// Sequence number of the last log record appended or covered by the head snapshot.
    pub last_seq: u64,
    /// Highest sequence number seen in the log, including records resume chose not to replay.
    pub max_seen_seq: u64,
    pub ingests_since_snapshot: u64,
    /// Approximate bytes of log written since the last snapshot.
    pub log_bytes_since_snapshot: u64,
    /// Size of the last snapshot written, before encryption.
    pub last_snapshot_bytes: u64,
    pub stats: PersistStats,
    pub head: Option<RootHash>,
    pub last_scopes_hash: Option<[u8; 32]>,
    pub last_gc_ns: u64,
}

/// Shared persistence state of one session.
pub(crate) struct Persist {
    pub io: Mutex<PersistIo>,
    pub clock: Arc<dyn Clock>,
    /// Key of this session's snapshot head and event log in the store.
    pub stream: BranchId,
    pub policy: PersistencePolicy,
    ingest_gates: std::sync::Mutex<BTreeMap<BranchId, Arc<Mutex<()>>>>,
}

impl Persist {
    pub fn new(
        clock: Arc<dyn Clock>,
        anchor: BranchId,
        session_tag: &str,
        policy: PersistencePolicy,
    ) -> Self {
        Self {
            io: Mutex::new(PersistIo::default()),
            clock,
            stream: stream_id(session_tag, anchor),
            policy,
            ingest_gates: std::sync::Mutex::new(BTreeMap::new()),
        }
    }

    /// Forgets the ingest gate of a dropped branch.
    pub fn forget_branch(&self, branch: BranchId) {
        self.ingest_gates
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&branch);
    }

    /// Serializes ingests on one branch, so each is indexed under the turn the kernel will assign.
    pub async fn lock_branch(&self, branch: BranchId) -> tokio::sync::OwnedMutexGuard<()> {
        let gate = {
            let mut gates = self
                .ingest_gates
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Arc::clone(gates.entry(branch).or_default())
        };
        gate.lock_owned().await
    }
}

/// Heads and logs are keyed per session, so two sessions of one tenant in one store never share a
/// snapshot. The id is a hash of the session tag and anchor branch, not a kernel branch id.
pub(crate) fn stream_id(session_tag: &str, anchor: BranchId) -> BranchId {
    let mut h = blake3::Hasher::new();
    h.update(b"ctx.v1 session-stream");
    h.update(session_tag.as_bytes());
    h.update(&anchor.0.to_le_bytes());
    let digest = h.finalize();
    let mut b = [0u8; 8];
    b.copy_from_slice(&digest.as_bytes()[..8]);
    // Stay within i64 so the SQLite INTEGER column holds it.
    BranchId(u64::from_le_bytes(b) >> 1)
}

fn log_context(stream: BranchId, seq: u64) -> Vec<u8> {
    format!("ctx.v1.event-log:{}:{seq}", stream.0).into_bytes()
}

/// A cheap estimate of an event's size once serialized (payload bytes are hex encoded).
fn approx_event_bytes(ev: &KernelEvent) -> u64 {
    const FRAME: u64 = 160;
    let payload = match ev {
        KernelEvent::IngestVerification { turn, check } => {
            turn.bytes.len() as u64 * 2 + serde_json::to_vec(check).map_or(0, |v| v.len() as u64)
        }
        KernelEvent::IngestTurn { bytes, .. } => bytes.len() as u64 * 2,
        KernelEvent::CommitEdits(batch) => serde_json::to_vec(batch).map_or(0, |v| v.len() as u64),
        KernelEvent::RecoverNote(repair) => {
            serde_json::to_vec(repair).map_or(0, |v| v.len() as u64)
        }
        KernelEvent::Curate { update, .. } => {
            serde_json::to_vec(update).map_or(0, |v| v.len() as u64)
        }
        KernelEvent::FlagCorrections {
            ticket, flagged, ..
        } => serde_json::to_vec(&(ticket, flagged)).map_or(0, |v| v.len() as u64),
        KernelEvent::RecordWork { update, .. } => {
            update.key.len() as u64
                + update
                    .depends_on
                    .iter()
                    .map(|e| e.label().len() as u64 + 32)
                    .sum::<u64>()
        }
        KernelEvent::PinConstraint { text, .. } | KernelEvent::AttachEphemeralTail { text, .. } => {
            text.len() as u64
        }
        KernelEvent::CompleteCompaction { result: Ok(d), .. } => {
            d.text.len() as u64
                + d.fact_slot_updates
                    .iter()
                    .map(|(k, v)| (k.len() + v.len()) as u64)
                    .sum::<u64>()
        }
        _ => 0,
    };
    FRAME + payload
}

fn to_runtime<E: std::fmt::Display>(e: E) -> RuntimeError {
    RuntimeError::CompactionFailed(e.to_string())
}

/// Writes whatever is new since the last call and, when due, a snapshot (then prunes and may run GC).
///
/// `force_snapshot` writes a snapshot regardless of cadence.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn persist<S>(
    store: &S,
    kernel: &Mutex<SessionKernel>,
    audit_log: &Mutex<AuditLog>,
    scopes: &ScopeStore,
    p: &Persist,
    force_snapshot: bool,
) -> Result<RootHash, RuntimeError>
where
    S: BlobStore + RefStore + FtsIndex,
{
    // The io lock is taken before draining so records reach the log in kernel order.
    let mut io = p.io.lock().await;
    let now = p.clock.now_ns();

    struct Cut {
        tenant: TenantKey,
        session_tag: String,
        retention: compressllm_core::RetentionPolicy,
        events: Vec<KernelEvent>,
        snapshot: Option<(KernelSnapshot, Vec<BlobId>)>,
    }
    let cut = {
        let mut k = kernel.lock().await;
        let events = k.drain_event_log();
        let ingests = events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    KernelEvent::IngestTurn { .. } | KernelEvent::IngestVerification { .. }
                )
            })
            .count() as u64;
        let heavy = events.iter().any(|e| {
            matches!(
                e,
                KernelEvent::CompleteCompaction { .. } | KernelEvent::RedactBlob { .. }
            )
        });
        let event_bytes: u64 = events.iter().map(approx_event_bytes).sum();
        let turns_due = p.policy.checkpoint_every_turns > 0
            && io.ingests_since_snapshot + ingests >= p.policy.checkpoint_every_turns;
        let bytes_due = p.policy.byte_rule_due(
            io.log_bytes_since_snapshot + event_bytes,
            io.last_snapshot_bytes,
        );
        let due = force_snapshot
            || io.needs_snapshot
            || io.head.is_none()
            || heavy
            || turns_due
            || bytes_due;
        io.needs_snapshot = true;
        io.ingests_since_snapshot += ingests;
        io.log_bytes_since_snapshot += event_bytes;
        let snapshot = due.then(|| {
            let blob_refs: Vec<BlobId> = k.blobs().keys().copied().collect();
            (k.to_snapshot(true), blob_refs)
        });
        Cut {
            tenant: k.tenant().clone(),
            session_tag: k.config().session_tag.clone(),
            retention: k.config().retention.clone(),
            events,
            snapshot,
        }
    };
    let tenant = &cut.tenant;
    let stream = p.stream;

    let new_audit = {
        let mut log = audit_log.lock().await;
        log.take_unpersisted()
    };
    let promoted = scopes.export_facts(tenant)?;
    let scopes_json = serde_json::to_vec(&promoted).map_err(to_runtime)?;
    let scopes_hash = *blake3::hash(&scopes_json).as_bytes();

    let Some((snapshot, blob_refs)) = cut.snapshot else {
        // Cheap path: append only what is new.
        let mut records: Vec<LogRecord> = cut.events.into_iter().map(LogRecord::Event).collect();
        records.extend(new_audit.into_iter().map(LogRecord::Audit));
        if io.last_scopes_hash != Some(scopes_hash) {
            records.push(LogRecord::Scopes(promoted));
            io.last_scopes_hash = Some(scopes_hash);
        }
        for rec in records {
            let seq = io.last_seq + 1;
            let plain = serde_json::to_vec(&rec).map_err(to_runtime)?;
            let enc = encrypt_tenant_bytes(tenant, &log_context(stream, seq), &plain)?;
            store.append_log(tenant, stream, seq, &enc).await?;
            io.last_seq = seq;
            io.max_seen_seq = io.max_seen_seq.max(seq);
            io.stats.log_bytes += plain.len() as u64;
        }
        io.needs_snapshot = false;
        return io.head.ok_or_else(|| {
            RuntimeError::CompactionFailed("no snapshot head after first persist".into())
        });
    };

    // Snapshot path. Everything drained above is inside the snapshot, so none of it is logged.
    let covered_seq = io.last_seq;
    let plain = serde_json::to_vec(&PersistedCheckpoint {
        log_seq: covered_seq,
        kernel: snapshot,
    })
    .map_err(to_runtime)?;
    let root = RootHash(compressllm_core::wire::hash_node(tenant, &plain));
    let enc = encrypt_tenant_bytes(tenant, CHECKPOINT_CONTEXT, &plain)?;
    store
        .put_node(
            tenant,
            &StoredNode {
                node_hash: root.0,
                canonical_bytes: enc,
                child_hashes: Vec::new(),
                blob_refs,
            },
        )
        .await?;

    store
        .put_state_kv(tenant, "scopes:v1", &scopes_json)
        .await?;
    let audit_records = {
        let log = audit_log.lock().await;
        log.export_records()
    };
    let audit_json = serde_json::to_vec(&audit_records).map_err(to_runtime)?;
    store
        .put_state_kv(tenant, &format!("audit:{}", cut.session_tag), &audit_json)
        .await?;
    drop(new_audit);

    let expires_at_ns = match cut.retention {
        compressllm_core::RetentionPolicy::TtlSecs(secs) => {
            Some(now.saturating_add(secs.saturating_mul(1_000_000_000)))
        }
        _ => None,
    };
    let held = matches!(
        cut.retention,
        compressllm_core::RetentionPolicy::LegalHold { .. }
    );
    // A session that never resumed (a fresh `build`) replaces whatever head the store holds. A
    // resumed or running one expects its own last head, so a second writer is detected.
    let previous = match io.head {
        Some(h) => Some(h),
        None => store
            .get_branch_head(tenant, stream)
            .await?
            .map(|h| h.root_hash),
    };
    let moved = store
        .cas_branch_head(
            tenant,
            stream,
            previous,
            BranchHeadRecord {
                branch_id: stream,
                root_hash: root,
                retention: cut.retention,
                expires_at_ns,
            },
        )
        .await?;
    if !moved {
        // Preserve our expected head. Retrying must not overwrite the winner.
        return Err(RuntimeError::CompactionFailed(
            "snapshot head moved underneath this session; another writer shares the store".into(),
        ));
    }

    // The pointer moved. If cleanup fails a retry must compare against
    // this head, and cover the drained events in a fresh snapshot.
    io.head = Some(root);
    // Superseded state goes: the log records the snapshot covers, and the old snapshot node.
    store
        .prune_log(tenant, stream, io.max_seen_seq.max(covered_seq))
        .await?;
    if let Some(old) = previous
        && old != root
        && !held
    {
        store.delete_node(tenant, old.0).await?;
    }
    io.needs_snapshot = false;
    io.last_seq = covered_seq;
    io.max_seen_seq = covered_seq;
    io.ingests_since_snapshot = 0;
    io.log_bytes_since_snapshot = 0;
    io.last_snapshot_bytes = plain.len() as u64;
    io.stats.snapshots += 1;
    io.stats.snapshot_bytes += plain.len() as u64;
    io.last_scopes_hash = Some(scopes_hash);

    maybe_gc(store, tenant, p, &mut io, now).await;
    Ok(root)
}

async fn maybe_gc<S: RefStore + ?Sized>(
    store: &S,
    tenant: &TenantKey,
    p: &Persist,
    io: &mut PersistIo,
    now: u64,
) {
    let interval = p.policy.gc_interval_secs.saturating_mul(1_000_000_000);
    if p.policy.gc_interval_secs == 0 || now.saturating_sub(io.last_gc_ns) < interval {
        return;
    }
    io.last_gc_ns = now;
    let grace = p.policy.gc_grace_secs.saturating_mul(1_000_000_000);
    match store.gc_sweep_with_grace(tenant, now, grace).await {
        Ok(stats) => debug!(?stats, "scheduled gc sweep"),
        Err(e) => warn!(error = %e, "scheduled gc sweep failed"),
    }
}

/// Snapshot, then sweep with the configured grace period. The snapshot makes every blob the kernel
/// holds reachable first, so only genuinely dead data goes.
pub(crate) async fn run_gc<S>(
    store: &S,
    kernel: &Mutex<SessionKernel>,
    audit_log: &Mutex<AuditLog>,
    scopes: &ScopeStore,
    p: &Persist,
) -> Result<GcStats, RuntimeError>
where
    S: BlobStore + RefStore + FtsIndex,
{
    persist(store, kernel, audit_log, scopes, p, true).await?;
    let tenant = kernel.lock().await.tenant().clone();
    let now = p.clock.now_ns();
    let grace = p.policy.gc_grace_secs.saturating_mul(1_000_000_000);
    let stats = store.gc_sweep_with_grace(&tenant, now, grace).await?;
    p.io.lock().await.last_gc_ns = now;
    Ok(stats)
}

/// What resume found.
pub(crate) struct Resumed {
    pub kernel: SessionKernel,
    pub head: RootHash,
    pub last_seq: u64,
    pub max_seen_seq: u64,
    pub replayed_ingests: u64,
    /// Size of the snapshot that was loaded, before encryption.
    pub snapshot_bytes: u64,
    /// Approximate bytes of the log records that were replayed on top of it.
    pub replayed_log_bytes: u64,
    pub audit: Vec<TurnAuditRecord>,
    pub scopes: Vec<PromotedFact>,
    /// True when the log stopped early (gap or unreadable record) so a clean snapshot is needed.
    pub log_truncated: bool,
}

/// Loads the latest snapshot and replays the log after it. `None` when no snapshot exists.
pub(crate) async fn resume<S>(
    store: &S,
    tenant: &TenantKey,
    stream: BranchId,
    estimator: &dyn compressllm_core::TokenEstimator,
) -> Result<Option<Resumed>, RuntimeError>
where
    S: BlobStore + RefStore + FtsIndex,
{
    let Some(head) = store.get_branch_head(tenant, stream).await? else {
        return Ok(None);
    };
    let Some(node) = store.get_node(tenant, head.root_hash.0).await? else {
        return Err(RuntimeError::CompactionFailed(format!(
            "branch head points at a missing snapshot node {}",
            hex::encode(head.root_hash.0)
        )));
    };
    let plain = decrypt_tenant_bytes(tenant, CHECKPOINT_CONTEXT, &node.canonical_bytes)?;
    let checkpoint: PersistedCheckpoint = serde_json::from_slice(&plain).map_err(to_runtime)?;
    let mut kernel = SessionKernel::from_snapshot(checkpoint.kernel)?;

    let mut expected = checkpoint.log_seq + 1;
    let mut max_seen = checkpoint.log_seq;
    let mut audit = Vec::new();
    let mut scopes = Vec::new();
    let mut replayed_ingests = 0u64;
    let mut truncated = false;
    let mut events = Vec::new();

    for (seq, enc) in store.read_log(tenant, stream, checkpoint.log_seq).await? {
        max_seen = max_seen.max(seq);
        if truncated {
            continue;
        }
        if seq != expected {
            warn!(
                expected,
                found = seq,
                "event log has a gap; stopping replay"
            );
            truncated = true;
            continue;
        }
        let rec = decrypt_tenant_bytes(tenant, &log_context(stream, seq), &enc)
            .map_err(RuntimeError::from)
            .and_then(|plain| serde_json::from_slice::<LogRecord>(&plain).map_err(to_runtime));
        match rec {
            Ok(LogRecord::Event(ev)) => {
                if matches!(
                    ev,
                    KernelEvent::IngestTurn { .. } | KernelEvent::IngestVerification { .. }
                ) {
                    replayed_ingests += 1;
                }
                events.push(ev);
            }
            Ok(LogRecord::Audit(a)) => audit.push(a),
            Ok(LogRecord::Scopes(s)) => scopes = s,
            Err(e) => {
                warn!(seq, error = %e, "unreadable event log record; stopping replay");
                truncated = true;
                continue;
            }
        }
        expected = seq + 1;
    }
    let last_seq = expected - 1;
    let replayed_log_bytes = events.iter().map(approx_event_bytes).sum();
    kernel.replay_events(events, estimator)?;

    Ok(Some(Resumed {
        kernel,
        head: head.root_hash,
        last_seq,
        max_seen_seq: max_seen,
        replayed_ingests,
        snapshot_bytes: plain.len() as u64,
        replayed_log_bytes,
        audit,
        scopes,
        log_truncated: truncated,
    }))
}
