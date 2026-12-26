//! Independent, read-only discovery followed by a host-approved repair.
//! A candidate is always a complete retained user turn, never generated text.
use super::*;

/// Host metadata. An existing key can only be widened from its own source.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecoveryTicket {
    pub branch: BranchId,
    pub root: RootHash,
    #[serde(with = "rendered")]
    pub source: HandleId,
    pub existing: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recovery {
    pub ticket: RecoveryTicket,
    pub key: String,
}

/// Only send `text` to the reviewer. It is a JSON array of untrusted quotes in
/// the same order as the tickets, or empty when no whole quote fits.
#[derive(Clone, Debug, Serialize)]
pub struct RecoveryOffer {
    pub text: String,
    pub estimated_tokens: u64,
    pub tickets: Vec<RecoveryTicket>,
    /// Matching eligible sources before applying the display limits.
    pub matched: usize,
}

pub(super) fn whole_turn(blob: &StoredBlob) -> Option<&str> {
    if blob.kind != BlobKind::TurnText || blob.payload_evicted || blob.bytes.len() > MAX_QUOTE {
        return None;
    }
    let text = std::str::from_utf8(&blob.bytes).ok()?;
    (!text.trim().is_empty()).then_some(text)
}

struct Candidate<'a> {
    source: HandleId,
    turn: u64,
    blob: BlobId,
    deps: &'a VersionVector,
    existing: Option<&'a str>,
    text: &'a str,
}

impl RecoveryOffer {
    fn empty(matched: usize) -> Self {
        Self {
            text: String::new(),
            estimated_tokens: 0,
            tickets: Vec::new(),
            matched,
        }
    }

    fn push<'a>(
        &mut self,
        quotes: &mut Vec<&'a str>,
        c: Candidate<'a>,
        head: (BranchId, RootHash),
        max_tokens: u64,
        estimator: &dyn TokenEstimator,
    ) -> bool {
        quotes.push(c.text);
        let text = serde_json::to_string(quotes).expect("string array");
        let tokens = estimator.estimate(&text).estimated;
        if tokens > max_tokens {
            quotes.pop();
            return false;
        }
        self.text = text;
        self.estimated_tokens = tokens;
        self.tickets.push(RecoveryTicket {
            branch: head.0,
            root: head.1,
            source: c.source,
            existing: c.existing.map(str::to_owned),
        });
        true
    }
}

impl SessionKernel {
    fn candidates<'a>(&'a self, b: &'a BranchState) -> impl Iterator<Item = Candidate<'a>> {
        let limit = self.config.compactor_stage_max_sensitivity;
        // Never widen one sibling into another or bypass a hold. The host must
        // review a multi-key turn through its explicit source handles instead.
        let partial = b.notes.entries.iter().filter_map(move |(key, r)| {
            if r.shared_source
                || r.source == r.evidence
                || r.authority != AuthorityTier::User
                || !b.current(r)
                || !self.visible(r, limit)
                || r.requires
                    .keys()
                    .any(|k| !self.visible(&b.notes.entries[k], limit))
            {
                return None;
            }
            Some((r.source, &r.deps, Some(key.as_str())))
        });
        let unlinked = b.history.user_sources().map(|(id, deps)| (id, deps, None));
        let obsolete = b.work.obsolete_sources(&b.clock);
        partial
            .chain(unlinked)
            .filter_map(move |(source, deps, existing)| {
                let handle = b.handles.get(&source)?;
                let [span] = handle.sources.as_slice() else {
                    return None;
                };
                let blob = self.blobs.get(&span.blob_id)?;
                if self.redacted_blobs.contains(&blob.id)
                    || !blob.sensitivity.can_egress_to(limit)
                    || b.work.retired.contains(&source)
                    || obsolete.contains(&source)
                    || deps.0.iter().any(|(e, v)| b.clock.get(e) != *v)
                {
                    return None;
                }
                let text = whole_turn(blob)?;
                if let Some(key) = existing {
                    let selected = self.handle_text(b.id, b.notes.entries[key].evidence).ok()?;
                    if selected.split_whitespace().eq(text.split_whitespace()) {
                        return None;
                    }
                }
                Some(Candidate {
                    source,
                    turn: handle.created_turn,
                    blob: blob.id,
                    deps,
                    existing,
                    text,
                })
            })
    }

    /// Review omissions independently of normal note selection. An empty query
    /// audits newest first. A nonempty query requires at least one shared term.
    pub fn recovery_offer(
        &self,
        branch: BranchId,
        query: &str,
        max_tokens: u64,
        estimator: &dyn TokenEstimator,
    ) -> Result<RecoveryOffer, KernelError> {
        let b = self.branch(branch)?;
        if query.len() > MAX_SOURCE || max_tokens == 0 || max_tokens > self.config.budget.max_tokens
        {
            return Err(KernelError::InvalidConfig(
                "invalid recovery budget or query".into(),
            ));
        }
        let words: BTreeMap<_, _> = terms(query)
            .take(64)
            .enumerate()
            .map(|(i, word)| (word, 1u64 << i))
            .collect();
        let audit = query.trim().is_empty();
        let mut ranked = Vec::new();
        for candidate in self.candidates(b) {
            let hits = if audit {
                0
            } else {
                terms(candidate.text)
                    .filter_map(|t| words.get(&t).copied())
                    .fold(0, |a, b| a | b)
            };
            if !audit && hits == 0 {
                continue;
            }
            ranked.push((hits, candidate));
        }
        // Greedy coverage of distinct query terms. An extra occurrence of an
        // already represented word cannot crowd out all the other subjects.
        let mut remaining = u64::MAX;
        let root = b.canonical_root_hash(&self.config.tenant);
        let mut offer = RecoveryOffer::empty(ranked.len());
        let mut quotes = Vec::new();
        while !ranked.is_empty() && quotes.len() < INLINE_LIMIT {
            ranked.sort_unstable_by_key(|(hits, c)| {
                ((hits & remaining).count_ones(), hits.count_ones(), c.turn)
            });
            // A rejected quote cannot change the ranking. Continue down the
            // sorted list without repeating a full scan for every budget miss.
            while let Some((hits, c)) = ranked.pop() {
                if offer.push(&mut quotes, c, (branch, root), max_tokens, estimator) {
                    remaining &= !hits;
                    break;
                }
            }
        }
        Ok(offer)
    }

    /// Inspect the next eligible user sources after a host-held ticket, even
    /// when a follow-up shares no search terms. This is a prefix of eligible
    /// evidence, not a contiguous transcript. Stop at the first budget miss.
    /// Reuse the last returned ticket to continue on the same branch revision.
    pub fn recovery_after(
        &self,
        anchor: &RecoveryTicket,
        max_tokens: u64,
        estimator: &dyn TokenEstimator,
    ) -> Result<RecoveryOffer, KernelError> {
        self.followups(anchor, |_| true, max_tokens, estimator)
    }

    /// Page through later eligible sources in a host-supplied set. Filtering
    /// precedes both the page limit and token accounting. The anchor need not
    /// be in the set, but must still be eligible on this exact revision.
    /// `matched` excludes unavailable sources. Reconcile returned IDs with the
    /// host's task history before treating a page sequence as complete.
    pub fn recovery_after_in(
        &self,
        anchor: &RecoveryTicket,
        sources: &BTreeSet<HandleId>,
        max_tokens: u64,
        estimator: &dyn TokenEstimator,
    ) -> Result<RecoveryOffer, KernelError> {
        self.followups(anchor, |id| sources.contains(&id), max_tokens, estimator)
    }

    fn followups(
        &self,
        anchor: &RecoveryTicket,
        include: impl Fn(HandleId) -> bool,
        max_tokens: u64,
        estimator: &dyn TokenEstimator,
    ) -> Result<RecoveryOffer, KernelError> {
        let b = self.branch(anchor.branch)?;
        if max_tokens == 0 || max_tokens > self.config.budget.max_tokens {
            return Err(KernelError::InvalidConfig("invalid recovery budget".into()));
        }
        if b.canonical_root_hash(&self.config.tenant) != anchor.root {
            return Err(KernelError::StaleHead);
        }
        let turn = b
            .handles
            .get(&anchor.source)
            .ok_or_else(invalid)?
            .created_turn;
        let mut found = false;
        // Keep only the earliest page, even when the index is full.
        let mut next = BTreeMap::new();
        let mut matched = 0;
        for c in self.candidates(b) {
            if c.source == anchor.source && c.existing == anchor.existing.as_deref() {
                found = true;
            }
            if c.turn > turn && include(c.source) {
                matched += 1;
                next.insert(c.turn, c);
                if next.len() > INLINE_LIMIT {
                    next.pop_last();
                }
            }
        }
        if !found {
            return Err(invalid());
        }
        let mut offer = RecoveryOffer::empty(matched);
        let mut quotes = Vec::new();
        for c in next.into_values() {
            if !offer.push(
                &mut quotes,
                c,
                (anchor.branch, anchor.root),
                max_tokens,
                estimator,
            ) {
                break;
            }
        }
        Ok(offer)
    }

    /// Host-only decision. A repaired note remains historical evidence. This
    /// cannot update a pin, authorize an operation or silently retarget a dependent.
    pub fn recover_note(&mut self, repair: Recovery) -> Result<(), KernelError> {
        let Recovery { ticket, key } = &repair;
        let b = self.branch(ticket.branch)?;
        if b.canonical_root_hash(&self.config.tenant) != ticket.root {
            return Err(KernelError::StaleHead);
        }
        let c = self
            .candidates(b)
            .find(|c| c.source == ticket.source)
            .ok_or_else(invalid)?;
        if !work::valid_key(key) || c.existing != ticket.existing.as_deref() {
            return Err(invalid());
        }
        let record = match c.existing {
            Some(name) if name == key => {
                let mut record = b.notes.entries[name].clone();
                record.evidence = c.source;
                record
            }
            None if !b.notes.entries.contains_key(key) && b.notes.entries.len() < MAX_RECORDS => {
                let pinned = b.notes.blobs().chain([c.blob]).collect::<BTreeSet<_>>();
                if pinned
                    .iter()
                    .map(|id| self.blobs[id].original_byte_len)
                    .sum::<usize>()
                    > MAX_PINNED_BYTES
                {
                    return Err(invalid());
                }
                Record {
                    shared_source: false,
                    flagged_by: None,
                    amendments: vec![],
                    cue: String::new(),
                    source: c.source,
                    evidence: c.source,
                    blob: c.blob,
                    authority: AuthorityTier::User,
                    deps: c.deps.clone(),
                    requires: BTreeMap::new(),
                }
            }
            _ => return Err(invalid()),
        };
        let next = b.notes.revision.checked_add(1).ok_or_else(invalid)?;
        let words = index_terms(key, &record.cue, c.text);
        let turn = c.turn;
        let b = self
            .branches
            .get_mut(&ticket.branch)
            .expect("validated branch");
        b.history.remove(turn);
        b.note_terms.insert(key.clone(), words);
        b.notes.entries.insert(key.clone(), record);
        b.notes.revision = next;
        self.log_event(|| KernelEvent::RecoverNote(repair));
        Ok(())
    }
}
