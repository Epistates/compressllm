use super::*;

// Rewriting text invalidates every parent-local byte offset. Preserve all
// recall handles, but only claim episode-level provenance for the new text.
fn archive_map(mut entries: Vec<SpanMapping>, text: &str) -> Result<SpanMap, KernelError> {
    let end = u32::try_from(text.len())
        .map_err(|_| KernelError::InvalidSpan("archive text exceeds span range".into()))?;
    for mapping in &mut entries {
        mapping.local_range = if mapping.sources.iter().all(|s| s.verification) {
            end..end
        } else {
            0..end
        };
        mapping.confidence = crate::algebra::ProvenanceConfidence::EpochFallback;
    }
    SpanMap::new(entries)
}


impl SessionKernel {
    pub(super) fn evaluate_roll_watermarks(
        &mut self,
        branch_id: BranchId,
        estimator: &dyn TokenEstimator,
        output: &mut KernelOutput,
    ) -> Result<(), KernelError> {
        let eff_limit = self.config.budget.effective_limit(&self.calibrator);
        let l0_budget = scale_bps(eff_limit, 5_500).max(eff_limit.min(128)).max(16);
        let soft_cap = scale_bps(l0_budget, self.config.l0_soft_watermark_bps).max(16);
        let hard_cap = scale_bps(l0_budget, self.config.l0_hard_cap_bps).max(soft_cap);

        let (l0_tokens, raw, l0_len, has_in_flight) = {
            let b = self.branches.get(&branch_id).expect("checked");
            let est = b.l0.total_tokens(estimator, &mut self.token_index);
            (
                self.calibrator.calibrate(est.estimated),
                est.estimated,
                b.l0.len(),
                b.in_flight_compaction.is_some(),
            )
        };

        // Never turn the current user request into an assistant summary.
        if l0_len == 0
            || l0_tokens < soft_cap
            || (l0_len == 1
                && matches!(self.branches[&branch_id].l0.get(0), Some(Piece::Verbatim(v)) if v.role == TurnRole::User))
        {
            return Ok(());
        }

        // Do not trade a cacheable, intact transcript for a summary that
        // cannot improve coverage. Once history is tiered, use the usual
        // watermarks to make space for older evidence and asynchronous work.
        let b = &self.branches[&branch_id];
        if self.config.defer_first_roll
            && !has_in_flight
            && b.l1.is_empty()
            && b.l2.is_empty()
            && b.l3.is_empty()
            && l0_tokens <= eff_limit
        {
            let pins = b
                .constraints
                .active_constraints()
                .filter(|c| !self.redacted_blobs.contains(&c.span.blob_id))
                .fold(0u64, |sum, c| {
                    sum.saturating_add(crate::assembler::guard_tokens(
                        &c.text,
                        estimator,
                        &self.calibrator,
                    ))
                });
            let guarded_tokens = if self.calibrator.is_calibrated()
                && self.calibrator.multiplier_bps == 10_000
            {
                raw
            } else {
                let guarded = crate::assembler::GuardEstimator::new(estimator, &self.calibrator);
                b.l0.total_tokens(&guarded, &mut self.token_index).estimated
            };
            if pins.saturating_add(guarded_tokens) <= eff_limit {
                return Ok(());
            }
        }

        // Drain by token mass. One large observation may account for nearly the
        // entire working set. Keep the newest piece whenever an older one exists.
        let target = scale_bps(raw, self.config.drain_fraction_bps).max(1);
        let drain_count =
            b.l0.prefix_covering_tokens(target, estimator, &mut self.token_index)
                .clamp(1, l0_len.saturating_sub(1).max(1));

        // Prefer a complete exchange at the start of the retained suffix. If a
        // single long tool loop spans the cut, keep the token-based boundary.
        let drain_count = (1..=drain_count).rev().take(4).find(|&idx| {
            matches!(b.l0.get(idx), Some(Piece::Verbatim(v)) if v.role == TurnRole::User)
        }).unwrap_or(drain_count);

        // A check-only prefix has nothing for a summarizer to write. Preserve
        // its lineage locally without starting or replacing a provider job.
        if b.l0
            .iter()
            .take(drain_count)
            .all(|p| matches!(p, Piece::Verbatim(v) if v.span.verification))
        {
            self.execute_tier0_l0_roll(branch_id, drain_count, false, estimator)?;
            self.cascade_l1_l2_l3(branch_id, estimator)?;
            return Ok(());
        }

        if l0_tokens >= hard_cap {
            // Emergency synchronous Tier 0 roll guarantees Liveness (`I8`) & Token Bounds (`I5`).
            // Only reuse an existing in-flight compaction if it has not already claimed an emergency
            // stub and matches `drain_count`; otherwise build a fresh upgrade job for `stub_id` so
            // no emergency Tier-0 stub is left orphaned without an LLM upgrade.
            let in_flight_matches_drain = self
                .branches
                .get(&branch_id)
                .expect("checked")
                .in_flight_compaction
                .as_ref()
                .is_some_and(|c| {
                    c.emergency_stub_piece_id.is_none()
                        && c.job.covered_piece_ids.len() == drain_count
                });
            let new_job = if !in_flight_matches_drain {
                Some(self.build_compaction_job(branch_id, drain_count, estimator)?)
            } else {
                None
            };
            let stub_id = match &new_job {
                Some(job) => self.execute_tier0_l0_roll_from_job(
                    branch_id,
                    job,
                    drain_count,
                    true,
                    estimator,
                )?,
                None => self.execute_tier0_l0_roll(branch_id, drain_count, true, estimator)?,
            };
            output.audit_events.push(AuditEvent::Tier0EmergencyRoll {
                branch_id,
                piece_id: stub_id,
            });
            if let Some(job) = new_job {
                if !self.circuit_breaker_open
                    && job
                        .max_sensitivity
                        .can_egress_to(self.config.compactor_stage_max_sensitivity)
                {
                    let b = self.branches.get_mut(&branch_id).expect("checked");
                    b.in_flight_compaction = Some(InFlightCompaction {
                        job: job.clone(),
                        coalesced_pending: false,
                        emergency_stub_piece_id: Some(stub_id),
                    });
                    output.effects.push(Effect::RunCompactionJob(Box::new(job)));
                } else {
                    let b = self.branches.get_mut(&branch_id).expect("checked");
                    b.in_flight_compaction = None;
                }
            } else {
                let b = self.branches.get_mut(&branch_id).expect("checked");
                if let Some(in_flight) = &mut b.in_flight_compaction {
                    in_flight.emergency_stub_piece_id = Some(stub_id);
                }
            }
            self.cascade_l1_l2_l3(branch_id, estimator)?;
            return Ok(());
        }

        if l0_tokens >= soft_cap {
            if has_in_flight {
                let b = self.branches.get_mut(&branch_id).expect("checked");
                if let Some(in_flight) = &mut b.in_flight_compaction {
                    in_flight.coalesced_pending = true;
                }
                return Ok(());
            }

            let job = self.build_compaction_job(branch_id, drain_count, estimator)?;
            if self.circuit_breaker_open {
                let _ = self.execute_tier0_l0_roll_from_job(
                    branch_id,
                    &job,
                    drain_count,
                    false,
                    estimator,
                )?;
                output
                    .audit_events
                    .push(AuditEvent::Tier0FallbackCompaction {
                        branch_id,
                        reason: "circuit breaker open".into(),
                    });
                self.cascade_l1_l2_l3(branch_id, estimator)?;
                return Ok(());
            }

            if !job
                .max_sensitivity
                .can_egress_to(self.config.compactor_stage_max_sensitivity)
            {
                output.audit_events.push(AuditEvent::EgressBlocked {
                    branch_id,
                    data_sensitivity: job.max_sensitivity,
                    stage_limit: self.config.compactor_stage_max_sensitivity,
                    fallback: "Tier0Deterministic".into(),
                });
                let _ = self.execute_tier0_l0_roll_from_job(
                    branch_id,
                    &job,
                    drain_count,
                    false,
                    estimator,
                )?;
                self.cascade_l1_l2_l3(branch_id, estimator)?;
                return Ok(());
            }

            let b = self.branches.get_mut(&branch_id).expect("checked");
            b.in_flight_compaction = Some(InFlightCompaction {
                job: job.clone(),
                coalesced_pending: false,
                emergency_stub_piece_id: None,
            });
            output.effects.push(Effect::RunCompactionJob(Box::new(job)));
        }

        Ok(())
    }

    fn build_compaction_job(
        &mut self,
        branch_id: BranchId,
        drain_count: usize,
        estimator: &dyn TokenEstimator,
    ) -> Result<CompactionJob, KernelError> {
        let b = self.branch(branch_id)?;
        let mut covered_piece_ids = Vec::with_capacity(drain_count.min(b.l0.len()));
        let mut tagged_atoms = Vec::new();
        let mut verification_handles = Vec::new();
        let mut deps = VersionVector::new();
        let mut entities: SmallVec<EntityId, 4> = SmallVec::new();
        let mut trust_mask = TrustMask::EMPTY;
        let mut max_sensitivity = SensitivityTier::Public;
        let mut turn_start = u64::MAX;
        let mut turn_end = 0u64;
        let mut min_ts = u64::MAX;
        let mut max_ts = 0u64;
        let mut next_tag = 1u32;

        for piece in b.l0.iter().take(drain_count) {
            covered_piece_ids.push(piece.id());
            let authority = piece
                .trust_mask()
                .lowest_tier()
                .unwrap_or(AuthorityTier::UntrustedExternal);
            let tr = piece.turn_range();
            turn_start = turn_start.min(tr.start);
            turn_end = turn_end.max(tr.end);
            let (ts0, ts1) = piece.time_range();
            min_ts = min_ts.min(ts0);
            max_ts = max_ts.max(ts1);
            trust_mask = trust_mask.union(piece.trust_mask());
            max_sensitivity = max_sensitivity.join(piece.sensitivity());
            for e in piece.entities() {
                if !entities.contains(e) && entities.len() < 8 {
                    entities.push(e.clone());
                }
                deps.insert_max(e.clone(), b.clock.get(e));
            }

            if let Piece::Verbatim(v) = piece
                && v.span.verification
            {
                verification_handles.push(v.handle.ok_or_else(|| {
                    KernelError::LineageViolation("verification missing handle".into())
                })?);
                continue;
            }
            for span in piece.all_source_spans() {
                if let Some(blob) = self.blobs.get(&span.blob_id) {
                    if self.redacted_blobs.contains(&span.blob_id) {
                        tagged_atoms.push(TaggedAtom {
                            tag_index: next_tag,
                            authority,
                            raw_tokens: 1,
                            atom: LogicalAtom {
                                atom_id: crate::AtomId(1),
                                span,
                                text: "[REDACTED]".into(),
                                label: None,
                            },
                            kind: blob.kind.clone(),
                            entities: SmallVec::new(),
                            deps: VersionVector::new(),
                        });
                        next_tag = next_tag.saturating_add(1);
                        continue;
                    }
                    max_sensitivity = max_sensitivity.join(blob.sensitivity);
                    for atom in &blob.atoms {
                        let raw_tokens =
                            u32::try_from(estimator.estimate(&atom.text).estimated.max(1))
                                .unwrap_or(u32::MAX);
                        tagged_atoms.push(TaggedAtom {
                            tag_index: next_tag,
                            authority,
                            atom: atom.clone(),
                            raw_tokens,
                            kind: blob.kind.clone(),
                            entities: piece.entities().iter().cloned().collect(),
                            deps: deps.clone(),
                        });
                        next_tag = next_tag.saturating_add(1);
                    }
                }
            }
        }

        let prior = self.job_evidence(b, &tagged_atoms, turn_start, max_sensitivity, estimator);
        let job_id = JobId(self.next_job_id);
        self.next_job_id = self.next_job_id.saturating_add(1);

        Ok(CompactionJob {
            prior,
            job_id,
            branch_id,
            target_level: LsmLevel::L1,
            generation: 1,
            covered_piece_ids,
            turn_range: turn_start..turn_end,
            timestamp_range: (min_ts, max_ts),
            tagged_atoms,
            verification_handles,
            deps,
            entities,
            trust_mask,
            max_sensitivity,
            budget_tokens: self.config.budget.page_token_limit as u64,
        })
    }

    /// Attach immutable check handles as archive references. No substring
    /// of the summary claims to represent a verification.
    fn attach_verifications(
        branch: &BranchState,
        job: &CompactionJob,
        map: &mut SpanMap,
        text: &str,
    ) -> Result<(), KernelError> {
        let end = u32::try_from(text.len())
            .map_err(|_| KernelError::InvalidSpan("compaction exceeds span range".into()))?;
        for &handle in &job.verification_handles {
            let entry = branch
                .handles
                .get(&handle)
                .filter(|entry| matches!(entry.sources.as_slice(), [span] if span.verification))
                .ok_or_else(|| {
                    KernelError::LineageViolation("invalid verification handle".into())
                })?;
            map.entries.push(SpanMapping {
                local_range: end..end,
                handle,
                sources: entry.sources.clone(),
                raw_total_tokens: entry.raw_total_tokens,
                confidence: crate::algebra::ProvenanceConfidence::EpochFallback,
            });
        }
        Ok(())
    }

    /// Pure deterministic Tier 0 extractive compaction (`0` LLM cost, guaranteed lossless spans).
    fn execute_tier0_l0_roll(
        &mut self,
        branch_id: BranchId,
        drain_count: usize,
        is_emergency: bool,
        estimator: &dyn TokenEstimator,
    ) -> Result<PieceId, KernelError> {
        let job = self.build_compaction_job(branch_id, drain_count, estimator)?;
        self.execute_tier0_l0_roll_from_job(branch_id, &job, drain_count, is_emergency, estimator)
    }

    fn execute_tier0_l0_roll_from_job(
        &mut self,
        branch_id: BranchId,
        job: &CompactionJob,
        drain_count: usize,
        is_emergency: bool,
        estimator: &dyn TokenEstimator,
    ) -> Result<PieceId, KernelError> {
        let compacted = self.build_tier0_piece_from_job(job, is_emergency, estimator)?;
        let pid = compacted.id;

        {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            let (_, remaining_l0) = b.l0.split_at(drain_count);
            b.l0 = remaining_l0;
            b.overlay.record_edge(CausalEdge::DerivedFrom {
                compacted: pid,
                raw_spans: compacted.span_map.all_sources(),
            });
            b.l1 = b.l1.push_back(Piece::Compacted(compacted));
        }
        self.mask_stale_l0_tool_outputs(branch_id, estimator)?;
        Ok(pid)
    }

    fn build_tier0_piece_from_job(
        &mut self,
        job: &CompactionJob,
        is_emergency: bool,
        estimator: &dyn TokenEstimator,
    ) -> Result<CompactedPiece, KernelError> {
        let b = self.branches.get_mut(&job.branch_id).expect("checked");
        let page_limit = self.config.budget.page_token_limit;

        let mut sources: SmallVec<SourceSpan, 2> = SmallVec::new();
        let mut raw_tokens = 0u32;
        for ta in &job.tagged_atoms {
            sources.push(ta.atom.span.clone());
            raw_tokens = raw_tokens.saturating_add(ta.raw_tokens);
        }
        let mut header = format!("Turns {}..{}", job.turn_range.start, job.turn_range.end);
        let mut span_map = SpanMap::default();
        if !sources.is_empty() {
            let handle = b.handles.mint(
                b.id,
                sources.clone(),
                BlobKind::TurnText,
                raw_tokens.max(1),
                job.max_sensitivity,
                job.turn_range.end.saturating_sub(1),
            )?;
            header.push(' ');
            header.push_str(&handle.format_rendered(raw_tokens, page_limit, None));
            span_map.entries.push(SpanMapping {
                local_range: 0..0,
                handle,
                sources,
                raw_total_tokens: raw_tokens.max(1),
                confidence: crate::algebra::ProvenanceConfidence::EpochFallback,
            });
        } else if let Some(last) = job.verification_handles.last() {
            header.push_str(&format!(" [archived checks {last}]"));
        } else {
            return Err(KernelError::LineageViolation("empty compaction".into()));
        }
        let available = job
            .budget_tokens
            .saturating_sub(estimator.estimate(&header).estimated + 1);
        let excerpts = crate::evidence::summarize(&job.tagged_atoms, false, available, estimator);
        let headline = if excerpts.is_empty() {
            header
        } else {
            format!("{header}\n{excerpts}")
        };
        if let Some(mapping) = span_map.entries.first_mut() {
            mapping.local_range.end = u32::try_from(headline.len()).unwrap_or(u32::MAX);
        }
        Self::attach_verifications(b, job, &mut span_map, &headline)?;

        CompactedPiece::new(
            &self.config.tenant,
            LsmLevel::L1,
            0, // Tier 0 deterministic has generation 0
            job.turn_range.clone(),
            job.timestamp_range,
            headline,
            span_map,
            SmallVec::from(job.covered_piece_ids.as_slice()),
            job.deps.clone(),
            job.entities.clone(),
            job.trust_mask,
            job.max_sensitivity,
            Vec::new(),
            is_emergency,
        )
    }

    pub(super) fn handle_complete_compaction(
        &mut self,
        job_id: JobId,
        result: Result<CompactionDraft, CompactionFailure>,
        estimator: &dyn TokenEstimator,
    ) -> Result<KernelOutput, KernelError> {
        let Some((branch_id, in_flight)) = self.take_matching_in_flight(job_id) else {
            // Diverged or superseded branch: discard cleanly!
            let mut out = KernelOutput::empty();
            out.audit_events.push(AuditEvent::StaleCompactionDiscarded {
                branch_id: BranchId::MAIN,
                job_id,
            });
            return Ok(out);
        };

        let mut output = KernelOutput::empty();
        let job = in_flight.job;

        // A concurrent edit invalidates the model's input but is not a
        // provider failure. Keep the emergency stub or roll the local prefix.
        let draft = match result {
            _ if !self.prior_is_current(&job, estimator) => {
                output
                    .audit_events
                    .push(AuditEvent::StaleCompactionDiscarded { branch_id, job_id });
                Err("linked evidence changed".to_owned())
            }
            Ok(d) => {
                self.consecutive_ml_failures = 0;
                Ok(d)
            }
            Err(fail) => {
                self.consecutive_ml_failures = self.consecutive_ml_failures.saturating_add(1);
                if self.consecutive_ml_failures >= self.config.circuit_breaker_threshold {
                    self.circuit_breaker_open = true;
                    output.audit_events.push(AuditEvent::CircuitBreakerTripped {
                        consecutive_failures: self.consecutive_ml_failures,
                    });
                }
                Err(format!("compactor failure: {fail:?}"))
            }
        };
        let draft = match draft {
            Ok(d) => d,
            Err(reason) => {
                if in_flight.emergency_stub_piece_id.is_none()
                    && self.l0_prefix_matches(branch_id, &job.covered_piece_ids)
                {
                    self.execute_tier0_l0_roll_from_job(
                        branch_id,
                        &job,
                        job.covered_piece_ids.len(),
                        false,
                        estimator,
                    )?;
                    output
                        .audit_events
                        .push(AuditEvent::Tier0FallbackCompaction { branch_id, reason });
                }
                self.cascade_l1_l2_l3(branch_id, estimator)?;
                if in_flight.coalesced_pending {
                    self.evaluate_roll_watermarks(branch_id, estimator, &mut output)?;
                }
                return Ok(output);
            }
        };

        // Validate lineage match for Optimistic Rebase!
        let upgrade_target_idx = if let Some(stub_id) = in_flight.emergency_stub_piece_id {
            let b = self.branch(branch_id)?;
            b.l1.iter().position(|p| p.id() == stub_id)
        } else {
            None
        };

        let normal_prefix_ok = upgrade_target_idx.is_none()
            && self.l0_prefix_matches(branch_id, &job.covered_piece_ids);

        if !normal_prefix_ok && upgrade_target_idx.is_none() {
            output
                .audit_events
                .push(AuditEvent::StaleCompactionDiscarded { branch_id, job_id });
            return Ok(output);
        }

        // Step 1: Honest 3-step SpanAligner
        let (active_constraints_snapshot, page_limit) = {
            let b = self.branch(branch_id)?;
            (
                b.constraints
                    .active_constraints()
                    .cloned()
                    .collect::<Vec<_>>(),
                self.config.budget.page_token_limit,
            )
        };

        let align_res = {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            self.aligner.align(
                &draft.text,
                &job.tagged_atoms,
                branch_id,
                &mut b.handles,
                job.max_sensitivity,
                job.turn_range.end.saturating_sub(1),
                page_limit,
            )
        };

        let aligned = match align_res {
            Ok(a) => a,
            Err(reason) => {
                // Empty/invalid ML output degrades safely to Tier 0!
                let piece = self.build_tier0_piece_from_job(&job, false, estimator)?;
                self.commit_l1_piece(
                    branch_id,
                    piece,
                    upgrade_target_idx,
                    job.covered_piece_ids.len(),
                    estimator,
                )?;
                output
                    .audit_events
                    .push(AuditEvent::Tier0FallbackCompaction {
                        branch_id,
                        reason: format!("aligner fallback: {reason}"),
                    });
                self.cascade_l1_l2_l3(branch_id, estimator)?;
                return Ok(output);
            }
        };

        // Ensure EVERY source span in `job.tagged_atoms` stays covered in `SpanMap` (guaranteeing I1 across L1->L2->L3).
        let final_span_map = self.ensure_full_span_coverage(
            branch_id,
            aligned.span_map,
            &job.tagged_atoms,
            job.max_sensitivity,
            job.turn_range.end.saturating_sub(1),
        )?;

        // Check `Provenanced::combine` conservation laws!
        let input_provs: Vec<Provenanced<()>> = job
            .tagged_atoms
            .iter()
            .map(|ta| {
                let mut sm_sources = SmallVec::new();
                sm_sources.push(ta.atom.span.clone());
                let sm = SpanMap::new(vec![SpanMapping {
                    local_range: 0..1,
                    handle: HandleId::main(ta.tag_index),
                    sources: sm_sources,
                    raw_total_tokens: ta.raw_tokens.max(1),
                    confidence: crate::algebra::ProvenanceConfidence::ExactCitation,
                }])
                .expect("valid input spanmap");
                Provenanced::pure((), sm, ta.deps.clone(), job.trust_mask, job.max_sensitivity)
            })
            .collect();
        let input_refs: Vec<&Provenanced<()>> = input_provs.iter().collect();
        let mut combined = Provenanced::combine(&input_refs, aligned.text.clone(), final_span_map)?;
        Self::attach_verifications(
            self.branch(branch_id)?,
            &job,
            &mut combined.spans,
            &combined.value,
        )?;

        // Always-on <1ms DeterministicEcc + Rust Kernel Gate.
        let raw_atoms: Vec<LogicalAtom> =
            job.tagged_atoms.iter().map(|ta| ta.atom.clone()).collect();
        let det_syndrome =
            DeterministicEcc::verify(&raw_atoms, &combined.value, &active_constraints_snapshot);
        let gate = apply_ecc_kernel_gate(&raw_atoms, &det_syndrome, &active_constraints_snapshot);
        let is_accepted = matches!(gate, EccGateDecision::Accepted { .. });
        let grounded_fact_updates: Vec<(String, String)> = if is_accepted {
            draft
                .fact_slot_updates
                .iter()
                .filter(|(slot, val)| {
                    if let Some(rest) = slot.strip_prefix("entity:") {
                        let Some((subj, _attr)) = rest.split_once('|') else {
                            return false;
                        };
                        is_entity_fact_grounded_in_atoms(subj, val, &raw_atoms)
                    } else {
                        true
                    }
                })
                .cloned()
                .collect()
        } else {
            Vec::new()
        };

        let piece = match gate {
            EccGateDecision::RejectedToTier0 { reason } => {
                let fallback = self.build_tier0_piece_from_job(&job, false, estimator)?;
                output.audit_events.push(AuditEvent::EccRejectedToTier0 {
                    branch_id,
                    piece_id: fallback.id,
                    reason,
                });
                fallback
            }
            EccGateDecision::Accepted { verified_parity } => {
                // Apply grounded FactSlot updates from Tier 1 structured delta.
                let mut deps = combined.deps.clone();
                let mut entities = job.entities.clone();
                let b = self.branches.get_mut(&branch_id).expect("checked");
                for (slot, _val) in &grounded_fact_updates {
                    let ent = EntityId::FactSlot(slot.clone());
                    let v = b.clock.bump(ent.clone());
                    deps.insert_max(ent.clone(), v);
                    if !entities.contains(&ent) && entities.len() < 8 {
                        entities.push(ent);
                    }
                }

                CompactedPiece::new(
                    &self.config.tenant,
                    LsmLevel::L1,
                    1,
                    job.turn_range.clone(),
                    job.timestamp_range,
                    combined.value,
                    combined.spans,
                    SmallVec::from(job.covered_piece_ids.as_slice()),
                    deps,
                    entities,
                    combined.trust_mask,
                    combined.sensitivity,
                    verified_parity,
                    false,
                )?
            }
        };

        let pid = piece.id;
        let committed_text: String = if is_accepted {
            piece.text.to_string()
        } else {
            String::new()
        };
        let upgraded = upgrade_target_idx.is_some();
        self.commit_l1_piece(
            branch_id,
            piece,
            upgrade_target_idx,
            job.covered_piece_ids.len(),
            estimator,
        )?;

        if is_accepted {
            let turn_seq = job.turn_range.end.saturating_sub(1);
            let job_speakers = collect_speakers_from_atoms(&raw_atoms);
            let b = self.branches.get_mut(&branch_id).expect("checked");
            for (slot, val) in &grounded_fact_updates {
                if !slot.trim().is_empty() && !val.trim().is_empty() {
                    b.overlay.record_edge(CausalEdge::FactUpdated {
                        slot: slot.clone(),
                        value: val.clone(),
                        piece: pid,
                        turn_seq,
                    });
                }
            }
            for raw_line in committed_text.lines() {
                let clean_line = raw_line.trim().trim_start_matches(['-', '*']).trim();
                if clean_line.is_empty() {
                    continue;
                }
                for raw_clause in clean_line.split([';']) {
                    for clause in raw_clause.split(". ") {
                        let clause = clause.trim();
                        if clause.is_empty() {
                            continue;
                        }
                        let subject = extract_clause_subject_entity(clause);
                        for ent in extract_salient_proper_nouns(clause).into_iter().take(3) {
                            let ent_low = ent.to_ascii_lowercase();
                            if job_speakers.contains(&ent_low)
                                && subject
                                    .as_deref()
                                    .is_some_and(|s| !s.eq_ignore_ascii_case(&ent))
                            {
                                continue;
                            }
                            b.overlay
                                .record_edge(CausalEdge::EntityObservationRecorded {
                                    entity: ent,
                                    text: clause.to_owned(),
                                    piece: pid,
                                    turn_seq,
                                });
                        }
                    }
                }
            }
        }

        output
            .audit_events
            .push(AuditEvent::OptimisticRebaseCommitted {
                branch_id,
                job_id,
                upgraded_emergency: upgraded,
            });

        // Risk-triggered async SmallLlmEcc (gated by SensitivityTier!).
        if DeterministicEcc::should_trigger_llm_ecc(&raw_atoms, aligned.has_epoch_fallback) {
            if job
                .max_sensitivity
                .can_egress_to(self.config.verifier_stage_max_sensitivity)
            {
                let ecc_job_id = JobId(self.next_job_id);
                self.next_job_id = self.next_job_id.saturating_add(1);
                let b = self.branch(branch_id)?;
                let candidate_text =
                    b.l1.iter()
                        .find(|p| p.id() == pid)
                        .map(|p| p.render_text())
                        .unwrap_or_default();
                output.effects.push(Effect::RunEccCheck {
                    job_id: ecc_job_id,
                    branch_id,
                    candidate_piece_id: pid,
                    raw_atoms,
                    candidate_text,
                    max_sensitivity: job.max_sensitivity,
                });
            } else {
                output.audit_events.push(AuditEvent::EgressBlocked {
                    branch_id,
                    data_sensitivity: job.max_sensitivity,
                    stage_limit: self.config.verifier_stage_max_sensitivity,
                    fallback: "DeterministicEccOnly".into(),
                });
            }
        }

        self.cascade_l1_l2_l3(branch_id, estimator)?;

        if in_flight.coalesced_pending {
            self.evaluate_roll_watermarks(branch_id, estimator, &mut output)?;
        }

        Ok(output)
    }

    fn ensure_full_span_coverage(
        &mut self,
        branch_id: BranchId,
        mut span_map: SpanMap,
        atoms: &[TaggedAtom],
        sensitivity: SensitivityTier,
        created_turn: u64,
    ) -> Result<SpanMap, KernelError> {
        let covered: Vec<SourceSpan> = span_map.all_sources();
        let mut uncovered: SmallVec<SourceSpan, 2> = SmallVec::new();
        let mut uncovered_tokens = 0u32;

        for ta in atoms {
            if !covered
                .iter()
                .any(|c| ta.atom.span.is_subspan_of(c) || c == &ta.atom.span)
            {
                uncovered.push(ta.atom.span.clone());
                uncovered_tokens = uncovered_tokens.saturating_add(ta.raw_tokens.max(1));
            }
        }

        if !uncovered.is_empty() {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            let handle = b.handles.mint(
                b.id,
                uncovered.clone(),
                BlobKind::TurnText,
                uncovered_tokens.max(1),
                sensitivity,
                created_turn,
            )?;
            let end_pos = span_map
                .entries
                .last()
                .map(|e| e.local_range.end)
                .unwrap_or(0);
            span_map.entries.push(SpanMapping {
                local_range: end_pos..end_pos,
                handle,
                sources: uncovered,
                raw_total_tokens: uncovered_tokens.max(1),
                confidence: crate::algebra::ProvenanceConfidence::EpochFallback,
            });
        }
        Ok(span_map)
    }

    fn commit_l1_piece(
        &mut self,
        branch_id: BranchId,
        piece: CompactedPiece,
        upgrade_target_idx: Option<usize>,
        l0_prefix_count: usize,
        estimator: &dyn TokenEstimator,
    ) -> Result<(), KernelError> {
        let pid = piece.id;
        let spans = piece.span_map.all_sources();
        {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            b.overlay.record_edge(CausalEdge::DerivedFrom {
                compacted: pid,
                raw_spans: spans,
            });

            if let Some(idx) = upgrade_target_idx {
                let (left, right) = b.l1.split_at(idx);
                let (_, after) = right.split_at(1);
                b.l1 = left.push_back(Piece::Compacted(piece)).concat(&after);
            } else {
                let (_, remaining_l0) = b.l0.split_at(l0_prefix_count);
                b.l0 = remaining_l0;
                b.l1 = b.l1.push_back(Piece::Compacted(piece));
            }
        }
        if upgrade_target_idx.is_none() {
            self.mask_stale_l0_tool_outputs(branch_id, estimator)?;
        }
        Ok(())
    }

    pub(super) fn mask_stale_l0_tool_outputs(
        &mut self,
        branch_id: BranchId,
        estimator: &dyn TokenEstimator,
    ) -> Result<usize, KernelError> {
        let Some(after_turns) = self.config.l0_tool_mask_after_turns else {
            return Ok(0);
        };
        let min_tok = u64::from(self.config.l0_tool_mask_min_tokens.max(16));
        let page_limit = self.config.budget.page_token_limit;
        let tenant = self.config.tenant.clone();

        let (current_turn, l0_pieces) = {
            let b = self.branch(branch_id)?;
            (b.turn_seq, b.l0.to_vec())
        };

        let mut masked_count = 0usize;
        let mut updated = Vec::with_capacity(l0_pieces.len());
        {
            let b = self.branch(branch_id)?;
            for piece in l0_pieces {
                let next_piece = match piece {
                    Piece::Verbatim(v)
                        if (v.role == TurnRole::Tool
                            || matches!(
                                v.kind,
                                BlobKind::ToolPair { .. } | BlobKind::LogOutput
                            ))
                            && v.turn_seq.saturating_add(after_turns) <= current_turn
                            && !v.prompt_text.starts_with("[ToolOutput masked ")
                            && estimator.estimate(&v.prompt_text).estimated >= min_tok =>
                    {
                        let rendered_handle = v
                            .handle
                            .map(|h| {
                                let raw_tokens = b
                                    .handles
                                    .get(&h)
                                    .map(|e| e.raw_total_tokens)
                                    .unwrap_or(min_tok as u32);
                                h.format_rendered(raw_tokens, page_limit, v.kind.short_glyph())
                            })
                            .unwrap_or_else(|| "[#0]".to_owned());
                        let mut evidence = crate::evidence::Evidence::default();
                        evidence.push(&v.prompt_text, None, false);
                        let excerpts = evidence.render(64, estimator);
                        let masked_text =
                            format!("[ToolOutput masked {rendered_handle}]\n{excerpts}");
                        if estimator.estimate(&masked_text).estimated
                            >= estimator.estimate(&v.prompt_text).estimated
                        {
                            updated.push(Piece::Verbatim(v));
                            continue;
                        }
                        masked_count += 1;
                        Piece::Verbatim(VerbatimPiece::new(
                            &tenant,
                            v.turn_seq,
                            v.timestamp_ns,
                            v.role,
                            v.trust,
                            v.sensitivity,
                            v.span,
                            v.kind,
                            v.handle,
                            v.entities,
                            masked_text,
                        ))
                    }
                    other => other,
                };
                updated.push(next_piece);
            }
        }

        if masked_count > 0 {
            let b = self.branches.get_mut(&branch_id).expect("checked");
            b.l0 = SumTree::from_pieces(tenant, updated);
        }
        Ok(masked_count)
    }

    /// Returns `true` when `pieces` still have enough tree-reconstruction capacity to permit
    /// another lossy LLM rewrite without violating the fidelity resistance floor.
    ///
    /// Once cumulative resistance exceeds the hard floor (or any compacted piece has reached
    /// `generation >= 2`), further compaction must remain extractive (`generation = 0`) and
    /// handle-preserving.
    pub fn can_lossy_compact(&self, pieces: &[Piece]) -> bool {
        const MAX_CUMULATIVE_RESISTANCE_MILLI: u64 = 8_000;
        let mut total_resistance: u64 = 0;
        for piece in pieces {
            if let Piece::Compacted(cp) = piece {
                if cp.generation >= 2 {
                    return false;
                }
                total_resistance =
                    total_resistance.saturating_add(cp.cumulative_resistance_milli());
                if total_resistance > MAX_CUMULATIVE_RESISTANCE_MILLI {
                    return false;
                }
            }
        }
        true
    }

    /// Consolidates `L1 -> L2` (strictly append-only, `generation <= 2`) and demotes oldest `L2 -> L3` (`generation == 0` extractive).
    fn cascade_l1_l2_l3(
        &mut self,
        branch_id: BranchId,
        estimator: &dyn TokenEstimator,
    ) -> Result<(), KernelError> {
        let l2_token_cap = u64::from(self.config.budget.page_token_limit).max(256);

        // 1. L1 -> L2 when L1 exceeds cap
        loop {
            let (l1_len, pieces, tail_stub_id) = {
                let b = self.branch(branch_id)?;
                (
                    b.l1.len(),
                    b.l1.to_vec(),
                    b.in_flight_compaction
                        .as_ref()
                        .and_then(|c| c.emergency_stub_piece_id),
                )
            };
            if l1_len <= self.config.max_l1_blocks {
                break;
            }
            let mut consolidate_cnt = (l1_len / 2).max(2).min(l1_len);
            // Leave an active emergency stub in L1 when possible so its async ML upgrade can land in-place.
            if tail_stub_id.is_some_and(|sid| pieces.last().is_some_and(|p| p.id() == sid))
                && consolidate_cnt >= l1_len
                && l1_len >= 3
            {
                consolidate_cnt = l1_len - 1;
            }
            let slice = &pieces[..consolidate_cnt];

            let mut parents: SmallVec<PieceId, 4> = SmallVec::new();
            let mut mappings = Vec::new();
            let mut deps = VersionVector::new();
            let mut entities: SmallVec<EntityId, 4> = SmallVec::new();
            let mut trust_mask = TrustMask::EMPTY;
            let mut max_sens = SensitivityTier::Public;
            let mut parity_notes: Vec<VerifiedParityNote> = Vec::new();
            let mut max_in_gen = 0u8;
            let mut turn_start = u64::MAX;
            let mut turn_end = 0u64;
            let mut ts0 = u64::MAX;
            let mut ts1 = 0u64;
            let mut evidence = crate::evidence::Evidence::default();

            for p in slice {
                parents.push(p.id());
                let tr = p.turn_range();
                turn_start = turn_start.min(tr.start);
                turn_end = turn_end.max(tr.end);
                let (p0, p1) = p.time_range();
                ts0 = ts0.min(p0);
                ts1 = ts1.max(p1);
                trust_mask = trust_mask.union(p.trust_mask());
                max_sens = max_sens.join(p.sensitivity());
                for e in p.entities() {
                    if !entities.contains(e) && entities.len() < 8 {
                        entities.push(e.clone());
                    }
                }
                if let Piece::Compacted(cp) = p {
                    deps = deps.join(&cp.deps);
                    max_in_gen = max_in_gen.max(cp.generation);
                    parity_notes.extend(cp.ecc_parity.iter().cloned());
                    evidence.push(&cp.text, None, false);
                    mappings.extend(cp.span_map.entries.clone());
                }
            }

            let mut text = evidence.render(l2_token_cap, estimator);
            if text.is_empty() {
                text = format!("Episode turns {turn_start}..{turn_end}");
            }
            let generation = if max_in_gen == 0 || !self.can_lossy_compact(slice) {
                0
            } else {
                max_in_gen.saturating_add(1).min(2)
            };
            let span_map = archive_map(mappings, &text)?;
            let ep = CompactedPiece::new(
                &self.config.tenant,
                LsmLevel::L2,
                generation,
                turn_start..turn_end,
                (ts0, ts1),
                text,
                span_map,
                parents,
                deps,
                entities,
                trust_mask,
                max_sens,
                parity_notes,
                false,
            )?;

            let b = self.branches.get_mut(&branch_id).expect("checked");
            let (_, rem_l1) = b.l1.split_at(consolidate_cnt);
            b.l1 = rem_l1;
            b.l2 = b.l2.push_back(Piece::Compacted(ep));
        }

        // 2. L2 -> L3 demotion: strictly ZERO-LLM extractive manifest (`generation = 0`)
        loop {
            let l2_len = self.branch(branch_id)?.l2.len();
            if l2_len <= self.config.max_l2_episodes {
                break;
            }
            let oldest = self
                .branch(branch_id)?
                .l2
                .get(0)
                .cloned()
                .ok_or_else(|| KernelError::InvariantViolation("missing L2[0]".into()))?;
            let Piece::Compacted(ep) = oldest else {
                return Err(KernelError::InvariantViolation(
                    "L2 leaf must be CompactedPiece".into(),
                ));
            };

            let first_handle = ep
                .span_map
                .entries
                .first()
                .map(|m| {
                    m.handle.format_rendered(
                        m.raw_total_tokens,
                        self.config.budget.page_token_limit,
                        None,
                    )
                })
                .unwrap_or_else(|| "[#0]".into());
            let ent_list = if ep.entities.is_empty() {
                "general".into()
            } else {
                ep.entities
                    .iter()
                    .take(3)
                    .map(EntityId::label)
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let joined_headline = ep
                .text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .take(2)
                .collect::<Vec<_>>()
                .join(" ; ");
            let headline: String = if joined_headline.is_empty() {
                "archived episode".into()
            } else {
                joined_headline.chars().take(220).collect()
            };
            let manifest_line = format!(
                "{first_handle} Turns {}..{} | {ent_list} | {headline}",
                ep.turn_range.start, ep.turn_range.end
            );

            let span_map = archive_map(ep.span_map.entries, &manifest_line)?;
            let manifest = CompactedPiece::new(
                &self.config.tenant,
                LsmLevel::L3,
                0, // Strictly zero-LLM extractive!
                ep.turn_range,
                ep.timestamp_range,
                manifest_line,
                span_map,
                SmallVec::from([ep.id]),
                ep.deps,
                ep.entities,
                ep.trust_mask,
                ep.sensitivity,
                ep.ecc_parity,
                false,
            )?;

            let b = self.branches.get_mut(&branch_id).expect("checked");
            let (_, rem_l2) = b.l2.split_at(1);
            b.l2 = rem_l2;
            b.l3 = b.l3.push_back(Piece::Compacted(manifest));
        }

        Ok(())
    }

    pub(super) fn handle_complete_ecc(
        &mut self,
        branch_id: BranchId,
        candidate_piece_id: PieceId,
        syndrome: Result<EccSyndrome, CompactionFailure>,
        estimator: &dyn TokenEstimator,
    ) -> Result<KernelOutput, KernelError> {
        let Ok(syn) = syndrome else {
            return Ok(KernelOutput::empty());
        };
        let b = self.branch(branch_id)?;
        let Some((idx, Piece::Compacted(cp))) =
            b.l1.iter()
                .enumerate()
                .find(|(_, p)| p.id() == candidate_piece_id)
        else {
            return Ok(KernelOutput::empty());
        };

        // An aligned summary may cite many atoms from the same blob. Read each
        // source once in ingestion order, even when the draft reordered claims.
        let sources = cp.span_map.all_sources();
        let mut seen = BTreeSet::new();
        let mut raw_atoms = Vec::new();
        let start = cp.turn_range.start.saturating_sub(1) as usize;
        let len = cp.turn_range.end.saturating_sub(cp.turn_range.start) as usize;
        let cited: BTreeSet<_> = sources
            .iter()
            .filter(|s| !s.verification)
            .map(|s| s.blob_id)
            .collect();
        for bid in b
            .ingested_order
            .iter()
            .skip(start)
            .take(len)
            .chain(sources.iter().map(|s| &s.blob_id))
        {
            if cited.contains(bid)
                && seen.insert(*bid)
                && !self.redacted_blobs.contains(bid)
                && let Some(blob) = self.blobs.get(bid)
            {
                raw_atoms.extend(blob.atoms.iter().cloned());
            }
        }
        let active_constraints: Vec<_> = b.constraints.active_constraints().cloned().collect();
        let mut out = KernelOutput::empty();

        match apply_ecc_kernel_gate(&raw_atoms, &syn, &active_constraints) {
            EccGateDecision::RejectedToTier0 { reason } => {
                // Rebuild from source. A verifier's rejection reason belongs in
                // the audit log, never in the conversation as a factual summary.
                let mut evidence = crate::evidence::Evidence::default();
                for atom in &raw_atoms {
                    evidence.push(&atom.text, None, false);
                }
                let handle = cp.span_map.entries[0].handle;
                let header = format!(
                    "Turns {}..{} archived {handle}",
                    cp.turn_range.start, cp.turn_range.end
                );
                let budget = u64::from(self.config.budget.page_token_limit)
                    .saturating_sub(estimator.estimate(&header).estimated + 1);
                let fallback_text = format!("{header}\n{}", evidence.render(budget, estimator));
                let span_map = archive_map(cp.span_map.entries.clone(), &fallback_text)?;
                let replacement = CompactedPiece::new(
                    &self.config.tenant,
                    cp.level,
                    0,
                    cp.turn_range.clone(),
                    cp.timestamp_range,
                    fallback_text,
                    span_map,
                    cp.parents.clone(),
                    cp.deps.clone(),
                    cp.entities.clone(),
                    cp.trust_mask,
                    cp.sensitivity,
                    Vec::new(),
                    false,
                )?;
                let new_id = replacement.id;
                let b_mut = self.branches.get_mut(&branch_id).expect("checked");
                let (left, right) = b_mut.l1.split_at(idx);
                let (_, after) = right.split_at(1);
                b_mut.l1 = left.push_back(Piece::Compacted(replacement)).concat(&after);
                out.audit_events.push(AuditEvent::EccRejectedToTier0 {
                    branch_id,
                    piece_id: new_id,
                    reason,
                });
            }
            EccGateDecision::Accepted { verified_parity } => {
                if !verified_parity.is_empty() {
                    let mut merged_parity = cp.ecc_parity.clone();
                    for note in verified_parity {
                        if !merged_parity.iter().any(|p| p.literal == note.literal) {
                            merged_parity.push(note);
                        }
                    }
                    let updated = CompactedPiece::new(
                        &self.config.tenant,
                        cp.level,
                        cp.generation,
                        cp.turn_range.clone(),
                        cp.timestamp_range,
                        cp.text.clone(),
                        cp.span_map.clone(),
                        cp.parents.clone(),
                        cp.deps.clone(),
                        cp.entities.clone(),
                        cp.trust_mask,
                        cp.sensitivity,
                        merged_parity,
                        cp.is_tier0_emergency,
                    )?;
                    let b_mut = self.branches.get_mut(&branch_id).expect("checked");
                    let (left, right) = b_mut.l1.split_at(idx);
                    let (_, after) = right.split_at(1);
                    b_mut.l1 = left.push_back(Piece::Compacted(updated)).concat(&after);
                }
            }
        }

        Ok(out)
    }


    pub fn eval_piece_staleness(
        &self,
        branch_id: BranchId,
        piece: &Piece,
    ) -> Result<StalenessState, KernelError> {
        let b = self.branch(branch_id)?;
        Ok(b.overlay
            .eval_staleness(piece, &b.clock, &self.redacted_blobs))
    }

    fn take_matching_in_flight(&mut self, job_id: JobId) -> Option<(BranchId, InFlightCompaction)> {
        let found_branch = self
            .branches
            .iter()
            .find(|(_, b)| {
                b.in_flight_compaction
                    .as_ref()
                    .is_some_and(|inf| inf.job.job_id == job_id)
            })
            .map(|(&id, _)| id)?;
        let inf = self
            .branches
            .get_mut(&found_branch)?
            .in_flight_compaction
            .take()?;
        Some((found_branch, inf))
    }

    fn l0_prefix_matches(&self, branch_id: BranchId, expected_ids: &[PieceId]) -> bool {
        let Ok(b) = self.branch(branch_id) else {
            return false;
        };
        if b.l0.len() < expected_ids.len() {
            return false;
        }
        let actual = b.l0.to_vec();
        actual
            .iter()
            .take(expected_ids.len())
            .map(Piece::id)
            .eq(expected_ids.iter().copied())
    }
}
