use super::*;

impl SessionKernel {
    fn hot_blob_ids(&self) -> BTreeSet<BlobId> {
        let mut hot = BTreeSet::new();
        for b in self.branches.values() {
            hot.extend(b.notes.blobs());
            hot.extend(b.history.blobs());
            for piece in b.l0.iter() {
                for span in piece.all_source_spans() {
                    hot.insert(span.blob_id);
                }
            }
            for c in b.constraints.active_constraints() {
                hot.insert(c.span.blob_id);
            }
            if let Some(ref inf) = b.in_flight_compaction {
                for atom in &inf.job.tagged_atoms {
                    hot.insert(atom.atom.span.blob_id);
                }
            }
        }
        hot
    }

    /// Payloads required for current turns, pins and in-flight work after replay.
    pub fn missing_hot_blobs(&self) -> Vec<BlobId> {
        self.hot_blob_ids()
            .into_iter()
            .filter(|id| {
                !self.redacted_blobs.contains(id)
                    && self.blobs.get(id).is_some_and(|b| b.payload_evicted)
            })
            .collect()
    }

    /// Evicts cold blob payloads & atom vectors from memory once persisted externally in `BlobStore`,
    /// keeping metadata (`id`, `kind`, `sensitivity`, `authority`, `original_byte_len`) and hot `L0` blobs.
    pub fn evict_cold_blob_payloads(&mut self) -> usize {
        let hot = self.hot_blob_ids();
        let mut evicted = 0usize;
        for (blob_id, blob) in &mut self.blobs {
            if hot.contains(blob_id) || blob.payload_evicted {
                continue;
            }
            blob.bytes.clear();
            blob.bytes.shrink_to_fit();
            blob.atoms.clear();
            blob.atoms.shrink_to_fit();
            blob.payload_evicted = true;
            evicted += 1;
        }
        evicted
    }

    /// Returns evicted non-redacted `BlobId`s needed to materialize `handle_id`.
    pub fn evicted_blobs_for_handle(
        &self,
        branch_id: BranchId,
        handle_id: HandleId,
    ) -> Result<Vec<BlobId>, KernelError> {
        let b = self.branch(branch_id)?;
        let entry = b
            .handles
            .get(&handle_id)
            .ok_or_else(|| KernelError::DanglingHandle(format!("{handle_id}")))?;
        let mut seen = BTreeSet::new();
        let mut missing = Vec::new();
        for src in &entry.sources {
            if self.redacted_blobs.contains(&src.blob_id) {
                continue;
            }
            if let Some(blob) = self.blobs.get(&src.blob_id)
                && blob.payload_evicted
                && seen.insert(src.blob_id)
            {
                missing.push(src.blob_id);
            }
        }
        Ok(missing)
    }

    /// Re-hydrates an evicted cold blob payload fetched lazily from `BlobStore` and re-segments its atoms.
    pub fn hydrate_blob_payload(
        &mut self,
        blob_id: BlobId,
        bytes: Vec<u8>,
        estimator: &dyn TokenEstimator,
    ) -> Result<(), KernelError> {
        let blob = self
            .blobs
            .get_mut(&blob_id)
            .ok_or_else(|| KernelError::UnknownBlob(blob_id.to_string()))?;
        if self.redacted_blobs.contains(&blob_id) {
            return Err(KernelError::UnknownBlob(blob_id.to_string()));
        }
        if bytes.len() != blob.original_byte_len
            || hash_blob(&self.config.tenant, &blob.kind.to_canonical_bytes(), &bytes) != blob_id
        {
            return Err(KernelError::LineageViolation(
                "payload does not match blob id".into(),
            ));
        }
        let atoms = self.segmenter.segment(
            blob_id,
            &blob.kind,
            &bytes,
            self.config.budget.page_token_limit,
            estimator,
        );
        blob.bytes = bytes;
        blob.atoms = atoms;
        blob.payload_evicted = false;
        Ok(())
    }

    /// Total raw payload bytes currently held in memory across `self.blobs`.
    pub fn in_memory_blob_bytes(&self) -> usize {
        self.blobs.values().map(|b| b.bytes.len()).sum()
    }

    /// Exports a portable JSON-serializable `KernelSnapshot`.
    /// This contains sensitive plaintext, including the tenant key and edit journal.
    /// When `strip_cold_payloads` is true, cold blob byte buffers/atoms are omitted from the snapshot
    /// (`payload_evicted = true`) because they live encrypted in `BlobStore`.
    pub fn to_snapshot(&self, strip_cold_payloads: bool) -> KernelSnapshot {
        let hot = strip_cold_payloads.then(|| self.hot_blob_ids());
        let blobs = self
            .blobs
            .values()
            .map(|b| {
                if !b.payload_evicted && hot.as_ref().is_some_and(|ids| !ids.contains(&b.id)) {
                    StoredBlob {
                        id: b.id,
                        kind: b.kind.clone(),
                        bytes: Vec::new(),
                        sensitivity: b.sensitivity,
                        authority: b.authority,
                        ingested_turn: b.ingested_turn,
                        atoms: Vec::new(),
                        original_byte_len: b.original_byte_len,
                        payload_evicted: true,
                        preview: b.preview.clone(),
                    }
                } else {
                    b.clone()
                }
            })
            .collect();

        let branches = self
            .branches
            .values()
            .map(|b| {
                let (active_constraints, constraint_history, constraint_next_id) =
                    b.constraints.to_snapshot();
                BranchSnapshot {
                    history: b.history.snapshot(),
                    notes: b.notes.clone(),
                    work: b.work.clone(),
                    id: b.id,
                    l3_pieces: b.l3.to_vec(),
                    l2_pieces: b.l2.to_vec(),
                    l1_pieces: b.l1.to_vec(),
                    l0_pieces: b.l0.to_vec(),
                    active_constraints,
                    constraint_history,
                    constraint_next_id,
                    causal_edges: b.overlay.edges.clone(),
                    clock: b.clock.0.iter().map(|(k, &v)| (k.clone(), v)).collect(),
                    handle_entries: b.handles.iter().map(|(_, entry)| entry.clone()).collect(),
                    latest_resource_snapshot: b
                        .latest_resource_snapshot
                        .iter()
                        .map(|(k, v)| (k.clone(), *v))
                        .collect(),
                    active_tail: b.active_tail.clone(),
                    commit_root: b.workspace.root,
                    turn_seq: b.turn_seq,
                    in_flight_compaction: b.in_flight_compaction.clone(),
                }
            })
            .collect();

        KernelSnapshot {
            snapshot_version: SNAPSHOT_VERSION,
            journal: self.journal.snapshot(),
            config: self.config.clone(),
            blobs,
            redacted_blobs: self.redacted_blobs.clone(),
            branches,
            calibrator: self.calibrator.clone(),
            consecutive_ml_failures: self.consecutive_ml_failures,
            circuit_breaker_open: self.circuit_breaker_open,
            next_job_id: self.next_job_id,
            next_branch_id: self.next_branch_id,
        }
    }

    /// Restores a `SessionKernel` deterministically from a validated `KernelSnapshot`.
    pub fn from_snapshot(snap: KernelSnapshot) -> Result<Self, KernelError> {
        if snap.snapshot_version != SNAPSHOT_VERSION {
            return Err(KernelError::WireDecodeError(format!(
                "unsupported snapshot version {}",
                snap.snapshot_version
            )));
        }
        snap.config.validate()?;
        let tenant = snap.config.tenant.clone();
        let mut blobs = BTreeMap::new();
        for blob in snap.blobs {
            if (!blob.payload_evicted && blob.bytes.len() != blob.original_byte_len)
                || (blob.payload_evicted && (!blob.bytes.is_empty() || !blob.atoms.is_empty()))
                || blobs.insert(blob.id, blob).is_some()
            {
                return Err(KernelError::WireDecodeError(
                    "invalid or duplicate snapshot blob".into(),
                ));
            }
        }
        let mut branches = BTreeMap::new();
        for bs in snap.branches {
            let mut state = BranchState {
                history: history::History::default(),
                notes: bs.notes,
                note_terms: BTreeMap::new(),
                work: bs.work,
                id: bs.id,
                l3: SumTree::from_pieces(tenant.clone(), bs.l3_pieces),
                l2: SumTree::from_pieces(tenant.clone(), bs.l2_pieces),
                l1: SumTree::from_pieces(tenant.clone(), bs.l1_pieces),
                l0: SumTree::from_pieces(tenant.clone(), bs.l0_pieces),
                constraints: ConstraintRegister::from_snapshot(
                    bs.active_constraints,
                    bs.constraint_history,
                    bs.constraint_next_id,
                ),
                overlay: CausalOverlay::from_edges(bs.causal_edges),
                clock: StateClock(bs.clock.into_iter().collect()),
                handles: HandleTable::from_snapshot(bs.handle_entries)?,
                latest_resource_snapshot: bs.latest_resource_snapshot.into_iter().collect(),
                active_tail: bs.active_tail,
                ingested_order: Vec::new(),
                workspace: Workspace::restoring(bs.commit_root),
                in_flight_compaction: bs.in_flight_compaction,
                turn_seq: bs.turn_seq,
            };
            if state.id.0 >= snap.next_branch_id
                || state.handles.iter().any(|(id, entry)| {
                    id.branch.0 >= snap.next_branch_id
                        || entry
                            .sources
                            .iter()
                            .any(|src| !blobs.contains_key(&src.blob_id))
                })
            {
                return Err(KernelError::WireDecodeError(
                    "invalid snapshot branch sequence or handle source".into(),
                ));
            }
            state.validate_work(&blobs)?;
            state.restore_history(bs.history, &blobs, &snap.redacted_blobs, &snap.config)?;
            state.validate_notes(&blobs, &snap.redacted_blobs, &tenant)?;
            if branches.insert(state.id, state).is_some() {
                return Err(KernelError::WireDecodeError(
                    "duplicate snapshot branch".into(),
                ));
            }
        }
        if !branches.contains_key(&BranchId::MAIN) {
            return Err(KernelError::WireDecodeError("missing main branch".into()));
        }
        let journal = Journal::restore(
            snap.journal,
            &snap.config,
            snap.next_branch_id,
            &mut branches,
            &blobs,
            &snap.redacted_blobs,
        )?;
        Ok(Self {
            journal,
            config: snap.config,
            blobs,
            redacted_blobs: snap.redacted_blobs,
            branches,
            calibrator: snap.calibrator,
            token_index: TokenIndex::new(),
            last_pages: std::sync::Mutex::default(),
            segmenter: DefaultLogicalSegmenter,
            aligner: SpanAligner::default(),
            consecutive_ml_failures: snap.consecutive_ml_failures,
            circuit_breaker_open: snap.circuit_breaker_open,
            event_log: None,
            next_job_id: snap.next_job_id,
            next_branch_id: snap.next_branch_id,
        })
    }

    /// Reconstructs the exact raw ingested byte stream in order while proving Merkle reachability (`I1`).
    pub fn reconstruct_raw(&self, branch_id: BranchId) -> Result<Vec<u8>, KernelError> {
        let b = self.branch(branch_id)?;
        // Merged pins are historical evidence only. Their commitment is
        // in the journal, without granting them authority on the target.
        let mut reachable_blobs = self.journal.historical_pins(b);
        for c in b.constraints.active_constraints() {
            reachable_blobs.insert(c.span.blob_id);
        }
        for c in b.constraints.history() {
            reachable_blobs.insert(c.span.blob_id);
        }
        for tree in [&b.l3, &b.l2, &b.l1, &b.l0] {
            for piece in tree.iter() {
                for span in piece.all_source_spans() {
                    reachable_blobs.insert(span.blob_id);
                }
            }
        }

        let mut out = Vec::new();
        for blob_id in &b.ingested_order {
            if self.redacted_blobs.contains(blob_id) {
                continue;
            }
            if !reachable_blobs.contains(blob_id) {
                return Err(KernelError::InvariantViolation(format!(
                    "blob {blob_id} is unreachable from committed Merkle trees"
                )));
            }
            let blob = self
                .blobs
                .get(blob_id)
                .ok_or_else(|| KernelError::UnknownBlob(format!("{blob_id}")))?;
            if blob.payload_evicted {
                return Err(KernelError::UnknownBlob(format!(
                    "blob {blob_id} payload evicted from RAM; hydrate via BlobStore"
                )));
            }
            out.extend_from_slice(&blob.bytes);
        }
        Ok(out)
    }

    /// Returns evicted non-redacted `BlobId`s across all ingested turns in `branch_id`.
    pub fn evicted_blobs_for_branch(
        &self,
        branch_id: BranchId,
    ) -> Result<Vec<BlobId>, KernelError> {
        let b = self.branch(branch_id)?;
        let mut seen = BTreeSet::new();
        let mut missing = Vec::new();
        for blob_id in &b.ingested_order {
            if self.redacted_blobs.contains(blob_id) {
                continue;
            }
            if let Some(blob) = self.blobs.get(blob_id)
                && blob.payload_evicted
                && seen.insert(*blob_id)
            {
                missing.push(*blob_id);
            }
        }
        Ok(missing)
    }

    pub(super) fn handle_fork_branch(
        &mut self,
        source_branch: BranchId,
        new_branch_id: Option<BranchId>,
    ) -> Result<BranchId, KernelError> {
        let new_id = new_branch_id.unwrap_or(BranchId(self.next_branch_id));
        if new_id.0 < self.next_branch_id || new_id.0 == u64::MAX {
            return Err(KernelError::InvalidConfig(format!(
                "branch ID must be in {}..{}",
                self.next_branch_id,
                u64::MAX
            )));
        }
        let mut forked = self.branch(source_branch)?.clone();
        let parent_root = forked.canonical_root_hash(&self.config.tenant);
        self.next_branch_id = new_id.0 + 1;
        forked.id = new_id;
        forked.in_flight_compaction = None;
        forked.overlay.record_edge(CausalEdge::BranchedFrom {
            child_branch: new_id,
            parent_root,
        });
        self.branches.insert(new_id, forked);
        self.append_commit(
            new_id,
            CommitKind::Fork {
                source: source_branch,
            },
        );
        Ok(new_id)
    }

    pub(super) fn handle_drop_branch(
        &mut self,
        branch_id: BranchId,
    ) -> Result<DroppedBranch, KernelError> {
        if branch_id == BranchId::MAIN {
            return Err(KernelError::BranchNotDroppable(
                "the main branch is the session's own".into(),
            ));
        }
        let branch = self.branch(branch_id)?;
        if branch.in_flight_compaction.is_some() {
            return Err(KernelError::BranchNotDroppable(format!(
                "{branch_id:?} has a compaction in flight"
            )));
        }
        let candidates = branch.referenced_blobs();
        self.branches.remove(&branch_id);
        self.journal.prune(&self.branches);
        let mut still_referenced = BTreeSet::new();
        for b in self.branches.values() {
            still_referenced.extend(b.referenced_blobs());
        }
        let released_blobs: Vec<BlobId> = candidates
            .into_iter()
            .filter(|id| !still_referenced.contains(id))
            .collect();
        for id in &released_blobs {
            self.blobs.remove(id);
        }
        Ok(DroppedBranch {
            branch_id,
            audit_events: vec![AuditEvent::BranchDropped {
                branch_id,
                released_blobs: released_blobs.len(),
            }],
            released_blobs,
        })
    }

    /// Merges `source_branch` clock/overlay/new tail pieces into `target_branch`.
    /// Deterministically advances `StateClock` so stale summaries on `target_branch` evaluate to `PartiallyStale`.
    pub(super) fn merge_context(
        &mut self,
        source_branch: BranchId,
        target_branch: BranchId,
    ) -> Result<KernelOutput, KernelError> {
        let src = self.branch(source_branch)?.clone();
        let dst = self
            .branches
            .get_mut(&target_branch)
            .ok_or_else(|| KernelError::UnknownBranch(format!("{target_branch:?}")))?;

        // CRDT merge of StateClock + CausalOverlay + disjoint Handles!
        dst.work.invalidate_latest();
        dst.clock.merge(&src.clock);
        dst.work.invalidate_all_checks();
        dst.overlay.merge(&src.overlay);
        dst.handles.merge_disjoint(&src.handles);

        // Collect all blobs currently reachable in target's committed Merkle trees.
        let mut dst_reachable_blobs = BTreeSet::new();
        for c in dst.constraints.active_constraints() {
            dst_reachable_blobs.insert(c.span.blob_id);
        }
        for c in dst.constraints.history() {
            dst_reachable_blobs.insert(c.span.blob_id);
        }
        for tree in [&dst.l3, &dst.l2, &dst.l1, &dst.l0] {
            for piece in tree.iter() {
                for span in piece.all_source_spans() {
                    dst_reachable_blobs.insert(span.blob_id);
                }
            }
        }

        // Bring over any piece from `src` (across L3, L2, L1, L0) covering blobs not yet reachable on `dst`.
        let mut merge_tier = |src_tree: &SumTree, dst_tree: &mut SumTree| {
            let existing_pids: BTreeSet<PieceId> = dst_tree.iter().map(|p| p.id()).collect();
            for piece in src_tree.to_vec() {
                let introduces_new_blob = piece
                    .all_source_spans()
                    .iter()
                    .any(|s| !dst_reachable_blobs.contains(&s.blob_id));
                if !existing_pids.contains(&piece.id()) && introduces_new_blob {
                    for span in piece.all_source_spans() {
                        dst_reachable_blobs.insert(span.blob_id);
                    }
                    *dst_tree = dst_tree.push_back(piece);
                }
            }
        };
        merge_tier(&src.l3, &mut dst.l3);
        merge_tier(&src.l2, &mut dst.l2);
        merge_tier(&src.l1, &mut dst.l1);
        merge_tier(&src.l0, &mut dst.l0);

        let mut out = KernelOutput::empty();
        out.audit_events.push(AuditEvent::BranchMerged {
            source: source_branch,
            target: target_branch,
        });
        Ok(out)
    }

    pub(super) fn handle_redact(
        &mut self,
        blob_id: BlobId,
        reason: RedactionReason,
    ) -> Result<KernelOutput, KernelError> {
        let original_len = self
            .blobs
            .get(&blob_id)
            .map(|b| b.original_byte_len as u64)
            .unwrap_or(0);
        if let Some(blob) = self.blobs.get_mut(&blob_id) {
            blob.bytes.clear();
            blob.kind = BlobKind::Redacted {
                original_len,
                reason: reason.clone(),
            };
            blob.atoms.clear();
            blob.preview.clear();
            blob.payload_evicted = true;
        }
        self.redacted_blobs.insert(blob_id);
        self.journal.redact(blob_id, &mut self.branches);
        for branch in self.branches.values_mut() {
            branch.redact_notes(blob_id);
            branch.history.redact(blob_id);
        }

        let mut out = KernelOutput::empty();
        out.audit_events
            .push(AuditEvent::BlobRedacted { blob_id, reason });
        Ok(out)
    }

    pub(super) fn handle_recover_context_overflow(
        &mut self,
        branch_id: BranchId,
        estimated_tokens: u64,
        reported_requested_tokens: Option<u64>,
        reported_limit_tokens: Option<u64>,
        reserve_output_tokens: u64,
        estimator: &dyn TokenEstimator,
    ) -> Result<KernelOutput, KernelError> {
        let _ = self.branch(branch_id)?;
        let prev_effective = self.config.budget.effective_limit(&self.calibrator);

        if let Some(limit) = reported_limit_tokens.filter(|&l| l > 0) {
            let new_max = limit.saturating_sub(reserve_output_tokens).max(512);
            if new_max < self.config.budget.max_tokens {
                self.config.budget.max_tokens = new_max;
                self.config.budget.safety_margin_tokens =
                    self.config.budget.safety_margin_tokens.min(new_max / 4);
            }
        }

        if let Some(actual) = reported_requested_tokens.filter(|&a| a > 0)
            && estimated_tokens > 0
            && actual > estimated_tokens
        {
            let scaled_actual = actual
                .saturating_mul(self.calibrator.multiplier_bps.max(10_000))
                .div_ceil(10_000);
            self.calibrator
                .observe_overflow(estimated_tokens, scaled_actual);
        }

        if self.config.budget.effective_limit(&self.calibrator) >= prev_effective {
            if self.calibrator.multiplier_bps < 40_000 {
                let target_bps = self
                    .calibrator
                    .multiplier_bps
                    .saturating_mul(3)
                    .div_ceil(2)
                    .clamp(15_000, 40_000);
                self.calibrator.observe_overflow(10_000, target_bps);
            }
            if self.config.budget.effective_limit(&self.calibrator) >= prev_effective {
                let shrunk = scale_bps(self.config.budget.max_tokens, 7_000).max(512);
                if shrunk < self.config.budget.max_tokens {
                    self.config.budget.max_tokens = shrunk;
                    self.config.budget.safety_margin_tokens =
                        self.config.budget.safety_margin_tokens.min(shrunk / 4);
                }
            }
        }

        let new_effective = self.config.budget.effective_limit(&self.calibrator);
        let mut output = KernelOutput::empty();
        output
            .audit_events
            .push(AuditEvent::ContextOverflowRecovered {
                branch_id,
                previous_effective_limit: prev_effective,
                new_effective_limit: new_effective,
                reported_limit_tokens,
                reported_requested_tokens,
            });
        self.evaluate_roll_watermarks(branch_id, estimator, &mut output)?;
        Ok(output)
    }
}
