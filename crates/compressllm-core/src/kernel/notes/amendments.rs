//! Ordered user edits on a held selection. Never project a draft as a user rule.
use super::*;

const MAX_CHANGES: usize = 3;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Change {
    pub source: HandleId,
    pub blob: BlobId,
    pub deps: VersionVector,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AmendmentRequest {
    pub key: String,
    #[serde(with = "rendered")]
    pub evidence: HandleId,
    #[serde(with = "rendered")]
    pub latest: HandleId,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum AmendmentView {
    Review { text: String, estimated_tokens: u64 },
    Recheck,
}

impl Record {
    pub(super) fn blobs(&self) -> impl Iterator<Item = BlobId> + '_ {
        std::iter::once(self.blob).chain(self.amendments.iter().map(|c| c.blob))
    }
}

impl BranchState {
    pub(super) fn validate_amendments(
        &self,
        r: &Record,
        blobs: &BTreeMap<BlobId, StoredBlob>,
        revoked: &BTreeSet<BlobId>,
        tenant: &TenantKey,
        verified: &mut BTreeSet<BlobId>,
    ) -> Result<(), KernelError> {
        if r.amendments.len() > MAX_CHANGES
            || r.amendments
                .first()
                .is_some_and(|c| Some(c.source) != r.flagged_by)
        {
            return Err(invalid());
        }
        let mut turn = self
            .handles
            .get(&r.source)
            .ok_or_else(invalid)?
            .created_turn;
        for c in &r.amendments {
            let entry = self.handles.get(&c.source).ok_or_else(invalid)?;
            let blob = blobs.get(&c.blob).ok_or_else(invalid)?;
            let [span] = entry.sources.as_slice() else {
                return Err(invalid());
            };
            if r.authority != AuthorityTier::User
                || entry.created_turn <= turn
                || entry.created_turn > self.turn_seq
                || c.deps.0.len() > 32
                || entry.kind != BlobKind::TurnText
                || entry.kind != blob.kind
                || entry.sensitivity > blob.sensitivity
                || span.blob_id != c.blob
                || span.byte_range != (0..blob.bytes.len() as u64)
                || revoked.contains(&c.blob)
                || blob.payload_evicted
                || blob.original_byte_len != blob.bytes.len()
                || blob.bytes.len() > MAX_SOURCE
                || std::str::from_utf8(&blob.bytes).map_or(true, |s| s.trim().is_empty())
                || (verified.insert(c.blob)
                    && hash_blob(tenant, &blob.kind.to_canonical_bytes(), &blob.bytes) != c.blob)
            {
                return Err(invalid());
            }
            turn = entry.created_turn;
        }
        Ok(())
    }
}

impl SessionKernel {
    fn reviewable(&self, b: &BranchState, r: &Record, limit: SensitivityTier) -> bool {
        let user = |item: &Record| {
            item.authority == AuthorityTier::User
                && self.visible(item, limit)
                && self.blobs[&item.blob].kind == BlobKind::TurnText
        };
        r.flagged_by.is_some()
            && user(r)
            && b.sources_current(r)
            && r.requires.keys().all(|key| user(&b.notes.entries[key]))
            && r.amendments.iter().all(|c| {
                !b.work.obsolete(c.source, &b.clock)
                    && c.deps.0.iter().all(|(e, v)| b.clock.get(e) == *v)
            })
    }

    pub(super) fn validate_change(
        &self,
        b: &BranchState,
        key: &str,
        evidence: HandleId,
        previous: HandleId,
    ) -> Result<Change, KernelError> {
        let r = b.notes.entries.get(key).ok_or_else(invalid)?;
        let (v, blob) = self.note_source(b)?;
        let source = v.handle.ok_or_else(invalid)?;
        let prior = r.amendments.last().map_or(r.evidence, |c| c.source);
        if !inline_source(v)
            || blob.payload_evicted
            || blob.bytes.len() > MAX_SOURCE
            || std::str::from_utf8(&blob.bytes).map_or(true, |s| s.trim().is_empty())
            || !self.reviewable(b, r, v.sensitivity)
            || b.work.obsolete(source, &b.clock)
            || r.evidence != evidence
            || prior != previous
            || r.amendments.len() >= MAX_CHANGES
            || (r.amendments.is_empty() && r.flagged_by != Some(source))
            || b.handles.get(&prior).ok_or_else(invalid)?.created_turn >= b.turn_seq
            || b.notes
                .blobs()
                .chain([blob.id])
                .collect::<BTreeSet<_>>()
                .iter()
                .map(|id| self.blobs[id].original_byte_len)
                .sum::<usize>()
                > MAX_PINNED_BYTES
        {
            return Err(invalid());
        }
        Ok(Change {
            source,
            blob: blob.id,
            deps: VersionVector(
                v.entities
                    .iter()
                    .map(|e| (e.clone(), b.clock.get(e)))
                    .collect(),
            ),
        })
    }

    /// Read complete stored turns for a host-approved amendment review.
    /// The old rule and its dependents remain unavailable for decisions.
    pub fn amendment_evidence(
        &self,
        branch: BranchId,
        request: &AmendmentRequest,
        max_tokens: u64,
        est: &dyn TokenEstimator,
    ) -> Result<AmendmentView, KernelError> {
        let b = self.branch(branch)?;
        if !work::valid_key(&request.key)
            || max_tokens == 0
            || max_tokens > self.config.budget.max_tokens
        {
            return Err(KernelError::InvalidConfig(
                "invalid amendment request or budget".into(),
            ));
        }
        let Some(r) = b.notes.entries.get(&request.key).filter(|r| {
            r.evidence == request.evidence
                && r.amendments
                    .last()
                    .is_some_and(|c| c.source == request.latest)
                && self.reviewable(b, r, self.config.compactor_stage_max_sensitivity)
        }) else {
            return Ok(AmendmentView::Recheck);
        };
        let quote = |handle| -> Result<PriorEvidence, KernelError> {
            Ok(PriorEvidence {
                handle,
                authority: AuthorityTier::User,
                text: Some(self.handle_text(branch, handle)?.into_owned()),
            })
        };
        let original = quote(r.source)?;
        let selection = quote(r.evidence)?;
        let changes = r
            .amendments
            .iter()
            .map(|c| quote(c.source))
            .collect::<Result<Vec<_>, _>>()?;
        let prerequisites = r
            .requires
            .keys()
            .map(|k| quote(b.notes.entries[k].source))
            .collect::<Result<Vec<_>, _>>()?;
        let mut packet = serde_json::json!({"historical":original, "amendments":changes, "prerequisites":prerequisites});
        if selection.text != original.text {
            packet["historical_selection"] = serde_json::json!(selection);
        }
        let text = packet.to_string();
        let estimated_tokens = est.estimate(&text).estimated;
        if estimated_tokens > max_tokens {
            return Err(KernelError::BudgetExceeded {
                required: estimated_tokens,
                limit: max_tokens,
            });
        }
        Ok(AmendmentView::Review {
            text,
            estimated_tokens,
        })
    }
}
