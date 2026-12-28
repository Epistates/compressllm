use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::algebra::{
    AuthorityTier, EntityId, Provenanced, SensitivityTier, SpanMap, SpanMapping, StalenessState,
    StateClock, TrustMask, VersionVector,
};
use crate::align::{SpanAligner, TaggedAtom};
use crate::assembler::{
    AssembledPrompt, EphemeralTailEntry, ProviderCacheProfile, fit_text_to_tokens,
};
use crate::ecc::{DeterministicEcc, EccGateDecision, EccSyndrome, apply_ecc_kernel_gate};
use crate::error::KernelError;
use crate::overlay::{CausalEdge, CausalOverlay, ConstraintRegister, IsolatedSupersedingInput};
use crate::piece::{CompactedPiece, ConstraintPiece, Piece, VerbatimPiece, VerifiedParityNote};
use crate::segment::{DefaultLogicalSegmenter, LogicalAtom, Segmenter};
use crate::sum_tree::{SumTree, TokenIndex};
use crate::token::{TokenBudget, TokenCalibrator, TokenEstimator};
use crate::types::{
    BlobId, BlobKind, BranchId, ConstraintId, HandleEntry, HandleId, HandleTable, JobId, LsmLevel,
    PieceId, RedactionReason, RetentionPolicy, RootHash, SourceSpan, TurnRole,
};
use crate::wire::{CanonicalEncode, CanonicalEncoder, TenantKey, hash_blob, hash_root};

/// Lossy-decodes at most `max_chars` characters from the front of `bytes` without copying the rest.
fn utf8_preview(bytes: &[u8], max_chars: usize) -> String {
    // Four bytes is the longest UTF-8 character, so this window always holds `max_chars` of them.
    let window = &bytes[..bytes.len().min(max_chars.saturating_mul(4))];
    String::from_utf8_lossy(window)
        .chars()
        .take(max_chars)
        .collect()
}


const SNAPSHOT_VERSION: u16 = 9;


mod config;
pub use config::{MAX_CONFIG_TOKENS, PrefixPolicy, SessionConfig};
use config::{hex_bytes, scale_bps};
mod types;
pub use types::{
    AuditEvent, BranchSnapshot, BranchState, CompactionDraft, CompactionFailure, CompactionJob,
    ConstraintInput, DraftLink, DroppedBranch, Effect, EventReport, InFlightCompaction,
    KernelEvent, KernelOutput, KernelSnapshot, OverflowObservation, RecallPage, StoredBlob,
    TurnInput, ViewOptions,
};
mod compaction;
mod entities;
use entities::{
    collect_speakers_from_atoms, extract_clause_subject_entity, is_entity_fact_grounded_in_atoms,
};
pub use entities::{extract_deterministic_entities, extract_salient_proper_nouns};
mod lifecycle;

mod commits;
pub use commits::{
    AnchorMatch, Commit, CommitHead, CommitKind, DeltaStop, EditBatch, FileEdit, JournalSnapshot,
    WorkspaceDelta,
};
use commits::{Journal, Workspace};
mod conditions;
pub use conditions::{ConditionDraft, ConditionRequest};
mod decision;
pub use decision::{
    DecisionGuard, DecisionRequest, DecisionVerdict, DecisionView, FieldCondition, FieldTest,
    ObservationField, RuleSelector, ToolObservation,
};
mod history;
pub use history::{EvidenceView, HistoryEntry};
mod notes;
pub use notes::{
    AmendmentRequest, AmendmentView, CorrectionOffer, CorrectionTarget, CorrectionTicket,
    InlineNote, LivingSummary, NoteEdit, NoteOffer, NoteRef, NoteUpdate, PriorEvidence, Recovery,
    RecoveryOffer, RecoveryTicket,
};
mod recall;
mod work;
use recall::PageIndex;
pub(crate) use work::{Projection, RecallRead};
pub use work::{
    Verification, WorkItem, WorkKind, WorkState, WorkStatus, WorkUpdate, WorkspaceRevision,
};


/// Pure synchronous Sans-I/O kernel implementing the CompressLLM session state machine.
pub struct SessionKernel {
    journal: Journal,
    config: SessionConfig,
    blobs: BTreeMap<BlobId, StoredBlob>,
    redacted_blobs: BTreeSet<BlobId>,
    branches: BTreeMap<BranchId, BranchState>,
    calibrator: TokenCalibrator,
    token_index: TokenIndex,
    last_pages: std::sync::Mutex<Option<PageIndex>>,
    segmenter: DefaultLogicalSegmenter,
    aligner: SpanAligner,
    consecutive_ml_failures: u32,
    circuit_breaker_open: bool,
    /// When `Some`, every state-changing event handled by `step` is queued here for the host.
    event_log: Option<Vec<KernelEvent>>,
    next_job_id: u64,
    next_branch_id: u64,
}


impl SessionKernel {
    /// Creates a kernel after validating `config`.
    pub fn new(config: SessionConfig) -> Result<Self, KernelError> {
        config.validate()?;
        let mut branches = BTreeMap::new();
        branches.insert(
            BranchId::MAIN,
            BranchState::new(BranchId::MAIN, config.tenant.clone()),
        );
        Ok(Self {
            config,
            journal: Journal::default(),
            blobs: BTreeMap::new(),
            redacted_blobs: BTreeSet::new(),
            branches,
            calibrator: TokenCalibrator::new(),
            token_index: TokenIndex::new(),
            last_pages: std::sync::Mutex::default(),
            segmenter: DefaultLogicalSegmenter,
            aligner: SpanAligner::default(),
            consecutive_ml_failures: 0,
            circuit_breaker_open: false,
            event_log: None,
            next_job_id: 1,
            next_branch_id: 1,
        })
    }

    /// The session configuration (the token budget can shrink after a context overflow).
    pub fn config(&self) -> &SessionConfig {
        &self.config
    }

    /// The tenant key every hash and encryption key derives from.
    pub fn tenant(&self) -> &TenantKey {
        &self.config.tenant
    }

    /// All stored blobs by id.
    pub fn blobs(&self) -> &BTreeMap<BlobId, StoredBlob> {
        &self.blobs
    }

    /// One stored blob, if the kernel has seen it.
    pub fn blob(&self, id: &BlobId) -> Option<&StoredBlob> {
        self.blobs.get(id)
    }

    /// Blobs whose bytes were redacted.
    pub fn redacted_blobs(&self) -> &BTreeSet<BlobId> {
        &self.redacted_blobs
    }

    /// All branches by id.
    pub fn branches(&self) -> &BTreeMap<BranchId, BranchState> {
        &self.branches
    }

    /// Records a causal edge on a branch without going through an event.
    ///
    /// For importing facts that were learned outside the session. The edge is not written to the
    /// event log, so a resume from snapshot plus log does not replay it.
    pub fn record_causal_edge(
        &mut self,
        branch_id: BranchId,
        edge: CausalEdge,
    ) -> Result<(), KernelError> {
        let b = self
            .branches
            .get_mut(&branch_id)
            .ok_or_else(|| KernelError::UnknownBranch(format!("{branch_id:?}")))?;
        b.overlay.record_edge(edge);
        Ok(())
    }

    /// Compaction jobs that were handed to the host and have not completed. After a restore, the
    /// host must run these again (or let a replayed completion settle them).
    pub fn in_flight_jobs(&self) -> Vec<CompactionJob> {
        self.branches
            .values()
            .filter_map(|b| b.in_flight_compaction.as_ref().map(|c| c.job.clone()))
            .collect()
    }

    /// The provider-usage token calibrator.
    pub fn calibrator(&self) -> &TokenCalibrator {
        &self.calibrator
    }

    /// True once repeated ML compaction failures have tripped the circuit breaker.
    pub fn circuit_breaker_open(&self) -> bool {
        self.circuit_breaker_open
    }

    /// Consecutive ML compaction failures since the last success.
    pub fn consecutive_ml_failures(&self) -> u32 {
        self.consecutive_ml_failures
    }

    pub fn branch(&self, id: BranchId) -> Result<&BranchState, KernelError> {
        self.branches
            .get(&id)
            .ok_or_else(|| KernelError::UnknownBranch(format!("{id:?}")))
    }

    pub fn canonical_root_hash(&self, branch_id: BranchId) -> Result<RootHash, KernelError> {
        Ok(self
            .branch(branch_id)?
            .canonical_root_hash(&self.config.tenant))
    }


    pub fn assemble(
        &self,
        branch_id: BranchId,
        estimator: &dyn TokenEstimator,
    ) -> Result<AssembledPrompt, KernelError> {
        self.compile(
            branch_id,
            &self.config.budget,
            estimator,
            ViewOptions::default(),
        )
    }

    /// Render a task-focused view without rolling, recalibrating or changing the
    /// session budget. The host may narrow the available text budget per request.
    pub fn compile(
        &self,
        branch_id: BranchId,
        budget: &TokenBudget,
        estimator: &dyn TokenEstimator,
        options: ViewOptions<'_>,
    ) -> Result<AssembledPrompt, KernelError> {
        self.compile_inner(branch_id, budget, estimator, options, None)
    }

    /// Compile normally, then spend spare space on one already selected
    /// historical assistant quote. If cold, return the ordinary view and a
    /// single blob request. Retry once with the requested bytes. Selection
    /// and eligibility are recomputed, and the bytes never enter the kernel.
    pub fn compile_with_recall(
        &self,
        branch: BranchId,
        budget: &TokenBudget,
        estimator: &dyn TokenEstimator,
        options: ViewOptions<'_>,
        fetched: Option<(BlobId, &[u8])>,
    ) -> Result<(AssembledPrompt, Option<BlobId>), KernelError> {
        let mut read = RecallRead {
            fetched,
            request: None,
        };
        let prompt = self.compile_inner(branch, budget, estimator, options, Some(&mut read))?;
        Ok((prompt, read.request))
    }

    fn compile_inner(
        &self,
        branch_id: BranchId,
        budget: &TokenBudget,
        estimator: &dyn TokenEstimator,
        options: ViewOptions<'_>,
        read: Option<&mut RecallRead<'_>>,
    ) -> Result<AssembledPrompt, KernelError> {
        if budget.max_tokens == 0
            || budget.max_tokens > MAX_CONFIG_TOKENS
            || budget.safety_margin_bps > 10_000
        {
            return Err(KernelError::InvalidConfig("invalid view budget".into()));
        }
        if budget.effective_limit(&self.calibrator)
            > self.config.budget.effective_limit(&self.calibrator)
        {
            return Err(KernelError::InvalidConfig(
                "view exceeds configured prompt budget".into(),
            ));
        }
        let b = self.branch(branch_id)?;
        let plan = self.projection(b, options)?;
        Ok(self.render_view(b, &plan, budget, estimator, read)?.prompt)
    }

    /// Render the configured view and, when useful, a smaller alternative from
    /// the very same projection. Reject reductions that lose selected evidence.
    pub fn provider_views(
        &self,
        branch_id: BranchId,
        estimator: &dyn TokenEstimator,
        options: ViewOptions<'_>,
        compact_tokens: Option<u64>,
    ) -> Result<(AssembledPrompt, Option<AssembledPrompt>), KernelError> {
        let b = self.branch(branch_id)?;
        let plan = self.projection(b, options)?;
        let full = self.render_view(b, &plan, &self.config.budget, estimator, None)?;
        let compact = compact_tokens
            .filter(|&n| n > 0 && n < full.prompt.total_guard_tokens)
            .and_then(|n| {
                let budget = TokenBudget::new(n).with_safety_margin(0, 0);
                self.render_view(b, &plan, &budget, estimator, None).ok()
            })
            .filter(|small| small.preserves(&full))
            .map(|view| view.prompt);
        Ok((full.prompt, compact))
    }


    /// Starts queueing every state-changing event for [`SessionKernel::drain_event_log`].
    ///
    /// Persist drained events in order alongside the snapshot they follow.
    pub fn enable_event_log(&mut self) {
        self.event_log.get_or_insert_with(Vec::new);
    }

    /// Takes the queued events, oldest first. Empty if the log is not enabled.
    pub fn drain_event_log(&mut self) -> Vec<KernelEvent> {
        self.event_log
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// Stop on the first rejected event. Discard the partially replayed kernel on error.
    pub fn replay_events(
        &mut self,
        events: impl IntoIterator<Item = KernelEvent>,
        estimator: &dyn TokenEstimator,
    ) -> Result<(), KernelError> {
        for ev in events {
            self.step(ev, estimator)?;
        }
        Ok(())
    }

    fn log_event(&mut self, make: impl FnOnce() -> KernelEvent) {
        if let Some(log) = self.event_log.as_mut() {
            log.push(make());
        }
    }

    /// Applies one event. This is the replay and event-sourcing path: it dispatches to the typed
    /// method for the event, so both paths run the same code and write the same event log.
    pub fn step(
        &mut self,
        event: KernelEvent,
        estimator: &dyn TokenEstimator,
    ) -> Result<KernelOutput, KernelError> {
        match event {
            KernelEvent::CommitEdits(batch) => {
                self.commit_edits(batch).map(|_| KernelOutput::empty())
            }
            KernelEvent::FlagCorrections {
                branch_id,
                ticket,
                flagged,
            } => self
                .flag_corrections(branch_id, ticket, flagged)
                .map(|_| KernelOutput::empty()),
            KernelEvent::RecoverNote(repair) => {
                self.recover_note(repair).map(|_| KernelOutput::empty())
            }
            KernelEvent::Curate { branch_id, update } => self
                .curate(branch_id, update, estimator)
                .map(|_| KernelOutput::empty()),
            KernelEvent::RecordWork { branch_id, update } => self
                .record_work(branch_id, update)
                .map(|_| KernelOutput::empty()),
            KernelEvent::IngestVerification { turn, check } => self
                .ingest_verification(*turn, check, estimator)
                .map(EventReport::into_output),
            KernelEvent::IngestTurn {
                branch_id,
                role,
                authority,
                sensitivity,
                kind,
                bytes,
                entities,
                timestamp_ns,
            } => self
                .ingest_turn(
                    TurnInput {
                        branch_id,
                        role,
                        authority,
                        sensitivity,
                        kind,
                        bytes,
                        entities,
                        timestamp_ns,
                    },
                    estimator,
                )
                .map(EventReport::into_output),
            KernelEvent::ObserveEntity { branch_id, entity } => self
                .observe_entity(branch_id, entity)
                .map(|()| KernelOutput::empty()),
            KernelEvent::PinConstraint {
                branch_id,
                authority,
                sensitivity,
                text,
                supersede_id,
                timestamp_ns,
            } => self
                .pin_constraint(
                    ConstraintInput {
                        branch_id,
                        authority,
                        sensitivity,
                        text,
                        supersede_id,
                        timestamp_ns,
                    },
                    estimator,
                )
                .map(EventReport::into_output),
            KernelEvent::UntrustedConstraintAttempt {
                branch_id,
                authority,
                target_id,
            } => self
                .untrusted_constraint_attempt(branch_id, authority, target_id)
                .map(|()| KernelOutput::empty()),
            KernelEvent::CompleteCompaction { job_id, result } => self
                .complete_compaction(job_id, result, estimator)
                .map(EventReport::into_output),
            KernelEvent::CompleteEcc {
                branch_id,
                candidate_piece_id,
                syndrome,
            } => self
                .complete_ecc(branch_id, candidate_piece_id, syndrome, estimator)
                .map(EventReport::into_output),
            KernelEvent::Recall {
                branch_id,
                target_handle,
                query,
                page,
            } => self
                .recall(branch_id, target_handle, query, page, estimator)
                .map(|page| KernelOutput {
                    recall_result: Some(page),
                    ..KernelOutput::empty()
                }),
            KernelEvent::ForkBranch {
                source_branch,
                new_branch_id,
            } => self
                .fork_branch(source_branch, new_branch_id)
                .map(|_| KernelOutput::empty()),
            KernelEvent::MergeBranch {
                source_branch,
                target_branch,
            } => self
                .merge_branch(source_branch, target_branch)
                .map(EventReport::into_output),
            KernelEvent::DropBranch { branch_id } => {
                self.drop_branch(branch_id).map(DroppedBranch::into_output)
            }
            KernelEvent::RedactBlob { blob_id, reason } => self
                .redact_blob(blob_id, reason)
                .map(EventReport::into_output),
            KernelEvent::ObserveProviderUsage {
                estimated_tokens,
                actual_tokens,
            } => {
                self.observe_provider_usage(estimated_tokens, actual_tokens);
                Ok(KernelOutput::empty())
            }
            KernelEvent::AttachEphemeralTail { branch_id, text } => self
                .attach_ephemeral_tail(branch_id, text)
                .map(|()| KernelOutput::empty()),
            KernelEvent::MaskStaleToolOutputs { branch_id } => self
                .mask_stale_tool_outputs(branch_id, estimator)
                .map(|_| KernelOutput::empty()),
            KernelEvent::RecoverContextOverflow {
                branch_id,
                estimated_tokens,
                reported_requested_tokens,
                reported_limit_tokens,
                reserve_output_tokens,
            } => self
                .recover_context_overflow(
                    branch_id,
                    OverflowObservation {
                        estimated_tokens,
                        reported_requested_tokens,
                        reported_limit_tokens,
                        reserve_output_tokens,
                    },
                    estimator,
                )
                .map(EventReport::into_output),
        }
    }

    /// Ingests one turn: segments it, stores the blob, and may schedule a compaction.
    pub fn ingest_turn(
        &mut self,
        turn: TurnInput,
        estimator: &dyn TokenEstimator,
    ) -> Result<EventReport, KernelError> {
        self.branch(turn.branch_id)?;
        self.journal.ensure_capacity()?;
        self.log_event(|| KernelEvent::IngestTurn {
            branch_id: turn.branch_id,
            role: turn.role,
            authority: turn.authority,
            sensitivity: turn.sensitivity,
            kind: turn.kind.clone(),
            bytes: turn.bytes.clone(),
            entities: turn.entities.clone(),
            timestamp_ns: turn.timestamp_ns,
        });
        self.handle_ingest(turn, None, estimator)
            .map(EventReport::from)
    }

    /// Preflight the role and adapter before indexing a manual tool reply.
    pub fn validate_verification_source(&self, turn: &TurnInput) -> Result<(), KernelError> {
        if turn.role != TurnRole::Tool
            || turn.authority != AuthorityTier::ToolOutput
            || work::Signal::parse(
                turn.role,
                turn.authority,
                &turn.kind,
                &turn.bytes,
                self.config.auto_work,
            )
            .is_some()
        {
            return Err(KernelError::InvalidConfig(
                "expected a host tool result without an automatic action".into(),
            ));
        }
        Ok(())
    }

    /// Archive a tool reply and bind its verdict before evaluating roll watermarks.
    /// Check EventReport::stale_verification before relying on the new result.
    pub fn ingest_verification(
        &mut self,
        turn: TurnInput,
        check: Verification,
        estimator: &dyn TokenEstimator,
    ) -> Result<EventReport, KernelError> {
        self.branch(turn.branch_id)?;
        WorkUpdate::validate(
            &check.key,
            &WorkKind::Verification {
                revision: check.revision,
                passed: check.passed,
            },
            check.depends_on.len(),
        )?;
        self.validate_verification_source(&turn)?;
        self.journal.ensure_capacity()?;
        self.log_event(|| KernelEvent::IngestVerification {
            turn: Box::new(turn.clone()),
            check: check.clone(),
        });
        self.handle_ingest(turn, Some(check), estimator)
            .map(EventReport::from)
    }

    /// Bumps the state clock for an entity seen on a branch.
    pub fn observe_entity(
        &mut self,
        branch_id: BranchId,
        entity: EntityId,
    ) -> Result<(), KernelError> {
        self.branch(branch_id)?;
        self.log_event(|| KernelEvent::ObserveEntity {
            branch_id,
            entity: entity.clone(),
        });
        let b = self
            .branches
            .get_mut(&branch_id)
            .ok_or_else(|| KernelError::UnknownBranch(format!("{branch_id:?}")))?;
        b.work.invalidate_latest();
        b.work.advance_revision();
        b.clock.bump(entity);
        Ok(())
    }

    /// Pins a constraint into the always-kept region. Only high-integrity authorities may pin.
    pub fn pin_constraint(
        &mut self,
        constraint: ConstraintInput,
        estimator: &dyn TokenEstimator,
    ) -> Result<EventReport, KernelError> {
        // Reject invalid supersessions before advancing the sequence, recording
        // a blob or appending an event that would fail on every subsequent replay.
        let branch = self.branch(constraint.branch_id)?;
        if !constraint.authority.is_high_integrity() {
            return Err(KernelError::AuthorityViolation(
                "only user or system can pin".into(),
            ));
        }
        if let Some(id) = constraint.supersede_id {
            let current = branch
                .constraints
                .active_constraints()
                .find(|c| c.constraint_id == id)
                .ok_or_else(|| {
                    KernelError::UnknownBlob(format!("unknown active constraint {id:?}"))
                })?;
            if constraint.authority < current.authority {
                return Err(KernelError::AuthorityViolation(
                    "cannot supersede higher authority".into(),
                ));
            }
        }
        self.journal.ensure_capacity()?;
        self.log_event(|| KernelEvent::PinConstraint {
            branch_id: constraint.branch_id,
            authority: constraint.authority,
            sensitivity: constraint.sensitivity,
            text: constraint.text.clone(),
            supersede_id: constraint.supersede_id,
            timestamp_ns: constraint.timestamp_ns,
        });
        let ConstraintInput {
            branch_id,
            authority,
            sensitivity,
            text,
            supersede_id,
            timestamp_ns,
        } = constraint;
        self.handle_pin_constraint(
            branch_id,
            authority,
            sensitivity,
            text,
            supersede_id,
            timestamp_ns,
            estimator,
        )
        .map(EventReport::from)
    }

    /// Records an attempt by a low-authority source to remove a constraint. Refused with an error
    /// unless `authority` is allowed to remove it.
    pub fn untrusted_constraint_attempt(
        &mut self,
        branch_id: BranchId,
        authority: AuthorityTier,
        target_id: ConstraintId,
    ) -> Result<(), KernelError> {
        let b = self
            .branches
            .get_mut(&branch_id)
            .ok_or_else(|| KernelError::UnknownBranch(format!("{branch_id:?}")))?;
        b.constraints.remove_by_authority(target_id, authority)?;
        self.log_event(|| KernelEvent::UntrustedConstraintAttempt {
            branch_id,
            authority,
            target_id,
        });
        Ok(())
    }

    /// Settles a compaction job the host ran, with the draft or the failure.
    pub fn complete_compaction(
        &mut self,
        job_id: JobId,
        result: Result<CompactionDraft, CompactionFailure>,
        estimator: &dyn TokenEstimator,
    ) -> Result<EventReport, KernelError> {
        self.log_event(|| KernelEvent::CompleteCompaction {
            job_id,
            result: result.clone(),
        });
        self.handle_complete_compaction(job_id, result, estimator)
            .map(EventReport::from)
    }

    /// Settles an ECC check the host ran on a candidate piece.
    pub fn complete_ecc(
        &mut self,
        branch_id: BranchId,
        candidate_piece_id: PieceId,
        syndrome: Result<EccSyndrome, CompactionFailure>,
        estimator: &dyn TokenEstimator,
    ) -> Result<EventReport, KernelError> {
        self.branch(branch_id)?;
        self.log_event(|| KernelEvent::CompleteEcc {
            branch_id,
            candidate_piece_id,
            syndrome: syndrome.clone(),
        });
        self.handle_complete_ecc(branch_id, candidate_piece_id, syndrome, estimator)
            .map(EventReport::from)
    }

    /// Reads one page of recalled content. Read-only, so it is not written to the event log.
    pub fn recall(
        &self,
        branch_id: BranchId,
        target_handle: Option<HandleId>,
        query: Option<String>,
        page: u32,
        estimator: &dyn TokenEstimator,
    ) -> Result<RecallPage, KernelError> {
        self.handle_recall(branch_id, target_handle, query, page, estimator)?
            .recall_result
            .ok_or_else(|| KernelError::InvariantViolation("recall produced no page".into()))
    }

    /// Allocate a fresh branch. Explicit IDs must increase to keep handles
    /// unique even after a branch is merged and subsequently dropped.
    pub fn fork_branch(
        &mut self,
        source_branch: BranchId,
        new_branch_id: Option<BranchId>,
    ) -> Result<BranchId, KernelError> {
        self.journal.ensure_capacity()?;
        let id = self.handle_fork_branch(source_branch, new_branch_id)?;
        self.log_event(|| KernelEvent::ForkBranch {
            source_branch,
            new_branch_id,
        });
        Ok(id)
    }

    /// Merges one branch into another.
    pub fn merge_branch(
        &mut self,
        source_branch: BranchId,
        target_branch: BranchId,
    ) -> Result<EventReport, KernelError> {
        self.journal.ensure_capacity()?;
        let source = self.branch(source_branch)?;
        let target = self.branch(target_branch)?;
        if source_branch == target_branch {
            return Err(KernelError::InvalidConfig(
                "cannot merge a branch into itself".into(),
            ));
        }
        if !source.workspace.matches(&target.workspace) {
            return Err(KernelError::InvalidConfig(
                "different workspaces require an explicit merge receipt".into(),
            ));
        }
        let source = source.commit_head();
        let output = self.merge_context(source_branch, target_branch)?;
        self.append_commit(target_branch, CommitKind::Merge { source });
        self.log_event(|| KernelEvent::MergeBranch {
            source_branch,
            target_branch,
        });
        Ok(output.into())
    }

    /// Deletes a branch and lets go of the blobs only it referenced.
    ///
    /// Refused with [`KernelError::BranchNotDroppable`] for the main branch and for a branch with
    /// a compaction in flight (let the job finish, or complete it, first). Branches forked from
    /// this one stay valid: a fork copies the persistent trees, so it shares structure but does
    /// not point back at its parent. Blobs that any surviving branch still references stay;
    /// redaction marks are kept. The event is logged, so replay reproduces the drop.
    pub fn drop_branch(&mut self, branch_id: BranchId) -> Result<DroppedBranch, KernelError> {
        let dropped = self.handle_drop_branch(branch_id)?;
        self.log_event(|| KernelEvent::DropBranch { branch_id });
        Ok(dropped)
    }

    /// Crypto-shreds a blob's bytes from kernel memory and marks it redacted.
    pub fn redact_blob(
        &mut self,
        blob_id: BlobId,
        reason: RedactionReason,
    ) -> Result<EventReport, KernelError> {
        self.log_event(|| KernelEvent::RedactBlob {
            blob_id,
            reason: reason.clone(),
        });
        self.handle_redact(blob_id, reason).map(EventReport::from)
    }

    /// Feeds one provider usage reading (our estimate and the provider's count) to the calibrator.
    pub fn observe_provider_usage(&mut self, estimated_tokens: u64, actual_tokens: u64) {
        self.log_event(|| KernelEvent::ObserveProviderUsage {
            estimated_tokens,
            actual_tokens,
        });
        self.calibrator
            .observe_provider_usage(estimated_tokens, actual_tokens);
    }

    /// Adds a note that renders on the next turn and then expires.
    pub fn attach_ephemeral_tail(
        &mut self,
        branch_id: BranchId,
        text: String,
    ) -> Result<(), KernelError> {
        self.branch(branch_id)?;
        self.log_event(|| KernelEvent::AttachEphemeralTail {
            branch_id,
            text: text.clone(),
        });
        let remaining_ttl = self.config.tail_ttl_turns.max(1);
        let b = self
            .branches
            .get_mut(&branch_id)
            .ok_or_else(|| KernelError::UnknownBranch(format!("{branch_id:?}")))?;
        b.active_tail.push(EphemeralTailEntry {
            text,
            remaining_ttl,
        });
        Ok(())
    }

    /// Masks stale tool outputs in L0 with recall stubs. Returns how many blobs were masked.
    pub fn mask_stale_tool_outputs(
        &mut self,
        branch_id: BranchId,
        estimator: &dyn TokenEstimator,
    ) -> Result<usize, KernelError> {
        self.branch(branch_id)?;
        self.log_event(|| KernelEvent::MaskStaleToolOutputs { branch_id });
        self.mask_stale_l0_tool_outputs(branch_id, estimator)
    }

    /// Recovers from a provider's context-overflow refusal: tightens the budget and the
    /// calibrator, and rolls L0.
    pub fn recover_context_overflow(
        &mut self,
        branch_id: BranchId,
        overflow: OverflowObservation,
        estimator: &dyn TokenEstimator,
    ) -> Result<EventReport, KernelError> {
        self.branch(branch_id)?;
        self.log_event(|| KernelEvent::RecoverContextOverflow {
            branch_id,
            estimated_tokens: overflow.estimated_tokens,
            reported_requested_tokens: overflow.reported_requested_tokens,
            reported_limit_tokens: overflow.reported_limit_tokens,
            reserve_output_tokens: overflow.reserve_output_tokens,
        });
        self.handle_recover_context_overflow(
            branch_id,
            overflow.estimated_tokens,
            overflow.reported_requested_tokens,
            overflow.reported_limit_tokens,
            overflow.reserve_output_tokens,
            estimator,
        )
        .map(EventReport::from)
    }

    fn handle_ingest(
        &mut self,
        turn: TurnInput,
        check: Option<Verification>,
        estimator: &dyn TokenEstimator,
    ) -> Result<KernelOutput, KernelError> {
        let TurnInput {
            branch_id,
            role,
            authority,
            sensitivity,
            mut kind,
            bytes,
            mut entities,
            timestamp_ns,
        } = turn;
        // Classify before a binary payload can discard the original tool name.
        let signal = check
            .map(work::Signal::Test)
            .or_else(|| work::Signal::parse(role, authority, &kind, &bytes, self.config.auto_work));
        let verification = matches!(
            signal,
            Some(work::Signal::Test(_) | work::Signal::InvalidTest)
        );
        // Guardrail: auto-tag non-UTF-8 payloads as Binary.
        if !matches!(kind, BlobKind::Binary { .. } | BlobKind::Redacted { .. })
            && std::str::from_utf8(&bytes).is_err()
        {
            kind = BlobKind::Binary {
                mime: "application/octet-stream".into(),
                byte_len: bytes.len() as u64,
                preview_hex: hex::encode(&bytes[..bytes.len().min(16)]),
            };
        }

        let caller_supplied_entities = !entities.is_empty();
        if verification {
            // Log paths are observations, never edits to those files.
            entities.clear();
        } else if !caller_supplied_entities {
            if let Ok(text_utf8) = std::str::from_utf8(&bytes) {
                entities = extract_deterministic_entities(text_utf8, &kind);
            }
        } else if let BlobKind::CodeSnapshot { ref uri, .. } = kind {
            let ent = EntityId::Resource(uri.clone());
            if !entities.contains(&ent) {
                entities.push(ent);
            }
        }

        let kind_bytes = kind.to_canonical_bytes();
        let blob_id = hash_blob(&self.config.tenant, &kind_bytes, &bytes);
        let page_limit = self.config.budget.page_token_limit;

        let turn_seq = {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            b.turn_seq = b.turn_seq.saturating_add(1);
            // Strip expired ephemeral tail items from prior turn (I4/I6).
            b.active_tail.retain_mut(|entry| {
                if entry.remaining_ttl <= 1 {
                    false
                } else {
                    entry.remaining_ttl -= 1;
                    true
                }
            });
            b.turn_seq
        };

        // A repeated blob reuses its segmentation unless its payload was evicted from memory.
        let atoms = match self.blobs.get(&blob_id) {
            Some(b) if !b.payload_evicted => b.atoms.clone(),
            _ => self
                .segmenter
                .segment(blob_id, &kind, &bytes, page_limit, estimator),
        };
        let byte_len = bytes.len();
        let preview_str = utf8_preview(&bytes, 160);

        let line_count = atoms
            .last()
            .map(|a| a.span.line_range.end)
            .unwrap_or(2)
            .max(1);
        let mut full_span = SourceSpan::new(blob_id, 0..(byte_len as u64), 1..line_count, None)?;
        full_span.verification = verification;

        let mut output = KernelOutput::empty();
        output.audit_events.push(AuditEvent::TurnIngested {
            branch_id,
            turn_seq,
            blob_id,
        });

        self.append_commit(
            branch_id,
            CommitKind::Turn {
                blob: blob_id,
                role,
                authority,
                sensitivity,
            },
        );

        // System-authority system instructions go directly to High-Integrity Track (L-Pin).
        if role == TurnRole::System && authority == AuthorityTier::System {
            let text = String::from_utf8_lossy(&bytes).into_owned();
            let b = self.branches.get_mut(&branch_id).expect("checked");
            let cid = b.constraints.alloc_id();
            let c = ConstraintPiece::new(
                &self.config.tenant,
                cid,
                text,
                authority,
                TrustMask::from_tier(authority),
                sensitivity,
                full_span,
                turn_seq,
                timestamp_ns,
            )?;
            b.constraints.register(c)?;
            self.record_blob(
                blob_id,
                kind,
                bytes,
                atoms,
                preview_str,
                sensitivity,
                authority,
                turn_seq,
            );
            return Ok(output);
        }

        // Isolated constraint extraction effect for verbatim User turns only (`I3`).
        if role == TurnRole::User
            && authority == AuthorityTier::User
            && let Ok(text_utf8) = std::str::from_utf8(&bytes)
        {
            let b = self.branches.get(&branch_id).expect("checked");
            let mut isolated_input = b
                .constraints
                .isolated_superseding_input(text_utf8, authority)?;
            if !self.redacted_blobs.is_empty() {
                let visible: BTreeSet<_> = b
                    .constraints
                    .active_constraints()
                    .filter(|c| !self.redacted_blobs.contains(&c.span.blob_id))
                    .map(|c| c.constraint_id)
                    .collect();
                isolated_input
                    .active_constraints
                    .retain(|(id, _, _)| visible.contains(id));
            }
            output.effects.push(Effect::RunConstraintClassifier {
                branch_id,
                turn_seq,
                isolated_input,
            });
        }

        // Mint immutable branch-monotonic handle for recallability.
        let raw_tokens = u32::try_from(
            atoms
                .iter()
                .map(|a| estimator.estimate(&a.text).estimated)
                .sum::<u64>()
                .max(1),
        )
        .unwrap_or(u32::MAX);

        let handle = {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            b.handles.mint(
                branch_id,
                smallvec::SmallVec::from([full_span.clone()]),
                kind.clone(),
                raw_tokens,
                sensitivity,
                turn_seq,
            )?
        };

        // Determine bounded prompt_text (binary guardrail, forward-only dedup, pre-L0 externalizer).
        let mut prev_superseded: Option<(PieceId, EntityId)> = None;
        let prompt_text = if matches!(kind, BlobKind::Binary { .. })
            || bytes.len() > self.config.max_blob_bytes
        {
            let rendered = handle.format_rendered(raw_tokens, page_limit, kind.short_glyph());
            format!(
                "[Large/binary payload externalized ({} bytes) {rendered}]",
                bytes.len()
            )
        } else {
            let text_utf8 = std::str::from_utf8(&bytes).unwrap_or("[binary]");
            let previous = if let BlobKind::CodeSnapshot { ref uri, .. } = kind {
                self.branches[&branch_id]
                    .latest_resource_snapshot
                    .get(uri)
                    .map(|(pid, bid, h)| {
                        prev_superseded = Some((*pid, EntityId::Resource(uri.clone())));
                        (uri, bid, h)
                    })
            } else {
                None
            };
            let rendered = handle.format_rendered(raw_tokens, page_limit, kind.short_glyph());
            if let Some((uri, bid, prev_handle)) = previous
                && let Some(prev) = self.blobs.get(bid)
                && prev.sensitivity <= sensitivity
                && !self.redacted_blobs.contains(bid)
            {
                let summary = if *bid == blob_id {
                    "(unchanged)".to_owned()
                } else if prev.payload_evicted {
                    "(previous snapshot archived; compare handles for changes)".to_owned()
                } else {
                    let old = std::str::from_utf8(&prev.bytes).unwrap_or_default();
                    match crate::diff::unified_line_diff(old, text_utf8, 16) {
                        crate::diff::UnifiedDiffResult::Unchanged => "(unchanged)".to_owned(),
                        crate::diff::UnifiedDiffResult::Changed { diff_text, .. } => {
                            fit_text_to_tokens(
                                &diff_text,
                                u64::from(page_limit.min(384)),
                                estimator,
                                &self.calibrator,
                            )
                        }
                    }
                };
                format!(
                    "[Updated snapshot {} (forward diff vs {prev_handle}) {rendered}]\n{summary}",
                    crate::clip_chars(uri, 160)
                )
            } else if estimator.estimate(text_utf8).estimated
                > u64::from(self.config.externalize_above_tokens)
            {
                let mut evidence = crate::evidence::Evidence::default();
                evidence.push(text_utf8, None, false);
                let preview = evidence.render(u64::from(page_limit.min(192)), estimator);
                format!("[Externalized large output {rendered}]\n{preview}")
            } else {
                text_utf8.to_owned()
            }
        };

        let piece = VerbatimPiece::new(
            &self.config.tenant,
            turn_seq,
            timestamp_ns,
            role,
            authority,
            sensitivity,
            full_span,
            kind.clone(),
            Some(handle),
            entities.clone(),
            prompt_text,
        );
        self.branches
            .get_mut(&branch_id)
            .expect("checked")
            .work
            .observe(handle, role, authority, &kind, &preview_str);
        let new_pid = piece.id;
        self.record_blob(
            blob_id,
            kind.clone(),
            bytes,
            atoms,
            preview_str,
            sensitivity,
            authority,
            turn_seq,
        );

        {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            b.l0 = b.l0.push_back(Piece::Verbatim(piece));

            // Record entity touches and bump StateClock cleanly without touching historical L0/L1/L2 prefixes.
            let mut matched_historical = false;
            for ent in &entities {
                b.clock.bump(ent.clone());
                if !b.overlay.entity_timeline(ent).is_empty() {
                    matched_historical = true;
                }
                b.overlay.record_edge(CausalEdge::TouchesEntity {
                    piece: new_pid,
                    entity: ent.clone(),
                    turn_seq,
                });
            }

            if !verification
                && self.config.index_history
                && !self.redacted_blobs.contains(&blob_id)
                && self.blobs[&blob_id]
                    .sensitivity
                    .can_egress_to(self.config.compactor_stage_max_sensitivity)
                && entities.len() <= 32
            {
                b.index_turn(handle, role, authority, &entities, &self.blobs[&blob_id]);
            }

            if let Some(signal) = signal {
                if matches!(signal, work::Signal::Test(_)) && self.redacted_blobs.contains(&blob_id)
                {
                    output.audit_events.push(AuditEvent::StaleVerification {
                        branch_id,
                        source: handle,
                    });
                } else {
                    b.apply_signal(signal, handle, blob_id, &mut output.audit_events);
                }
            }
            if let Some((old_pid, ent)) = prev_superseded {
                b.overlay.record_edge(CausalEdge::Supersedes {
                    old: old_pid,
                    new: new_pid,
                    entity: Some(ent),
                    reason: "forward-only snapshot update".into(),
                });
            }

            if let BlobKind::CodeSnapshot { uri, .. } = &kind {
                b.latest_resource_snapshot
                    .insert(uri.clone(), (new_pid, blob_id, handle));
            }

            if caller_supplied_entities
                && matched_historical
                && let Some(first_ent) = entities.first()
            {
                let timeline = b.overlay.entity_timeline(first_ent);
                if timeline.len() > 1 {
                    b.active_tail.push(EphemeralTailEntry {
                        text: format!(
                            "[hint: {} has {} earlier entries; inspect via recall if needed]",
                            first_ent.label(),
                            timeline.len() - 1
                        ),
                        remaining_ttl: 1,
                    });
                }
            }
        }

        // Check two-watermark L0 -> L1 roll ladder!
        self.evaluate_roll_watermarks(branch_id, estimator, &mut output)?;
        Ok(output)
    }

    /// Stores a blob, or merges a repeat into the existing entry.
    ///
    /// A repeat keeps the highest sensitivity and the lowest authority seen for the content, so
    /// later reads of the blob never see a weaker DLP tier than any ingest of it carried. If the
    /// payload had been evicted from memory, the fresh bytes and atoms restore it.
    #[allow(clippy::too_many_arguments)]
    fn record_blob(
        &mut self,
        blob_id: BlobId,
        kind: BlobKind,
        bytes: Vec<u8>,
        atoms: Vec<LogicalAtom>,
        preview: String,
        sensitivity: SensitivityTier,
        authority: AuthorityTier,
        turn_seq: u64,
    ) {
        match self.blobs.entry(blob_id) {
            std::collections::btree_map::Entry::Vacant(v) => {
                v.insert(StoredBlob {
                    id: blob_id,
                    kind,
                    original_byte_len: bytes.len(),
                    bytes,
                    sensitivity,
                    authority,
                    ingested_turn: turn_seq,
                    atoms,
                    payload_evicted: false,
                    preview,
                });
            }
            std::collections::btree_map::Entry::Occupied(mut o) => {
                let b = o.get_mut();
                b.sensitivity = b.sensitivity.max(sensitivity);
                b.authority = b.authority.min(authority);
                if b.payload_evicted {
                    b.original_byte_len = bytes.len();
                    b.bytes = bytes;
                    b.atoms = atoms;
                    b.payload_evicted = false;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_pin_constraint(
        &mut self,
        branch_id: BranchId,
        authority: AuthorityTier,
        sensitivity: SensitivityTier,
        text: String,
        supersede_id: Option<ConstraintId>,
        timestamp_ns: u64,
        estimator: &dyn TokenEstimator,
    ) -> Result<KernelOutput, KernelError> {
        let bytes = text.as_bytes().to_vec();
        let kind = BlobKind::TurnText;
        let blob_id = hash_blob(&self.config.tenant, &kind.to_canonical_bytes(), &bytes);
        let turn_seq = {
            let b = self
                .branches
                .get_mut(&branch_id)
                .ok_or_else(|| KernelError::UnknownBranch(format!("{branch_id:?}")))?;
            b.turn_seq = b.turn_seq.saturating_add(1);
            b.turn_seq
        };
        self.append_commit(
            branch_id,
            CommitKind::Pin {
                blob: blob_id,
                authority,
                sensitivity,
            },
        );

        let atoms = self.segmenter.segment(
            blob_id,
            &kind,
            &bytes,
            self.config.budget.page_token_limit,
            estimator,
        );
        let span = SourceSpan::new(blob_id, 0..(bytes.len() as u64), 1..2, None)?;
        let preview = utf8_preview(&bytes, 160);
        self.record_blob(
            blob_id,
            kind,
            bytes,
            atoms,
            preview,
            sensitivity,
            authority,
            turn_seq,
        );
        let b = self.branches.get_mut(&branch_id).expect("checked");
        let cid = b.constraints.alloc_id();
        let piece = ConstraintPiece::new(
            &self.config.tenant,
            cid,
            text,
            authority,
            TrustMask::from_tier(authority),
            sensitivity,
            span,
            turn_seq,
            timestamp_ns,
        )?;
        match supersede_id {
            Some(old_id) => {
                b.constraints.supersede(old_id, piece, authority)?;
            }
            None => {
                b.constraints.register(piece)?;
            }
        }
        Ok(KernelOutput::empty())
    }

}

#[cfg(test)]
mod tests;
