//! Narrow, host-enabled review of earlier links when a new user message arrives.
//! A proposal can withhold evidence. It cannot install, delete or authorize anything.
use super::*;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorrectionTarget {
    pub key: String,
    #[serde(with = "rendered")]
    pub evidence: HandleId,
}

/// Keep on the host. Even an empty response must refer to this exact offer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorrectionTicket {
    #[serde(with = "rendered")]
    pub source: HandleId,
    pub revision: u64,
    pub targets: Vec<CorrectionTarget>,
}

/// Only the latest user turn and numbered earlier excerpts go to the reviewer.
#[derive(Clone, Debug, Serialize)]
pub struct CorrectionOffer {
    pub ticket: CorrectionTicket,
    pub latest: String,
    pub earlier: Vec<String>,
    /// Size of the first page. The rest is available for a bounded second read.
    pub initial: usize,
    /// Number of live, visible earlier selections before the offer limit.
    pub eligible: usize,
}

// Space-delimited words miss repeated phrases in unsegmented Han text.
// Compare adjacent characters within runs without crossing punctuation.
fn features(text: &str) -> BTreeSet<String> {
    let mut words: BTreeSet<_> = terms(text).collect();
    if !text.is_ascii() {
        let mut previous = None;
        for ch in text.chars() {
            if matches!(ch, '㐀'..='䶿' | '一'..='鿿') {
                if let Some(prev) = previous {
                    words.insert(format!("{prev}{ch}"));
                }
                previous = Some(ch);
            } else {
                previous = None;
            }
        }
    }
    words
}

impl SessionKernel {
    /// Rank live user quotes by shared terms, then recency. A single recent
    /// selection is available for indirect references even with no term hit.
    pub fn correction_offer(&self, branch: BranchId) -> Result<CorrectionOffer, KernelError> {
        let b = self.branch(branch)?;
        let (v, blob) = self.note_source(b)?;
        let source = v.handle.ok_or_else(invalid)?;
        if !inline_source(v)
            || blob.payload_evicted
            || blob.bytes.len() > MAX_SOURCE
            || b.work.obsolete(source, &b.clock)
        {
            return Err(invalid());
        }
        let latest = std::str::from_utf8(&blob.bytes).map_err(|_| invalid())?;
        if latest.trim().is_empty() {
            return Err(invalid());
        }
        let words = features(latest);
        let mut ranked = Vec::new();
        for (key, r) in &b.notes.entries {
            if r.authority != AuthorityTier::User
                || !self.visible(r, v.sensitivity)
                || self.blobs[&r.blob].kind != BlobKind::TurnText
                || !b.current(r)
            {
                continue;
            }
            let turn = b.handles.get(&r.evidence).ok_or_else(invalid)?.created_turn;
            if turn >= b.turn_seq {
                continue;
            }
            let text = self.handle_text(branch, r.evidence)?;
            let hits = features(&text).intersection(&words).count();
            ranked.push((std::cmp::Reverse((hits, turn)), key, r.evidence));
        }
        ranked.sort_unstable();
        let eligible = ranked.len();
        let mut initial = 0;
        let mut targets = Vec::new();
        let mut earlier = Vec::new();
        for (std::cmp::Reverse((hits, _)), key, evidence) in ranked.into_iter().take(INLINE_LIMIT) {
            if initial < MAX_GROUP && (hits > 0 || initial == 0) {
                initial += 1;
            }
            earlier.push(self.handle_text(branch, evidence)?.into_owned());
            targets.push(CorrectionTarget {
                key: key.clone(),
                evidence,
            });
        }
        Ok(CorrectionOffer {
            ticket: CorrectionTicket {
                source,
                revision: b.notes.revision,
                targets,
            },
            latest: latest.to_owned(),
            earlier,
            initial,
            eligible,
        })
    }

    /// Flag one-based positions in ascending order, atomically. Rebuild the
    /// entire offer under the write lock before interpreting any position.
    /// An empty set validates freshness without recording a mutation.
    pub fn flag_corrections(
        &mut self,
        branch_id: BranchId,
        ticket: CorrectionTicket,
        flagged: Vec<u16>,
    ) -> Result<(), KernelError> {
        if ticket.targets.len() > INLINE_LIMIT
            || flagged.len() > ticket.targets.len()
            || flagged.windows(2).any(|w| w[0] >= w[1])
            || flagged
                .iter()
                .any(|&id| id == 0 || usize::from(id) > ticket.targets.len())
            || self.correction_offer(branch_id)?.ticket != ticket
        {
            return Err(invalid());
        }
        if flagged.is_empty() {
            return Ok(());
        }
        let next = ticket.revision.checked_add(1).ok_or_else(invalid)?;
        let b = self.branches.get_mut(&branch_id).expect("checked");
        for &id in &flagged {
            let key = &ticket.targets[usize::from(id) - 1].key;
            b.notes.entries.get_mut(key).expect("checked").flagged_by = Some(ticket.source);
        }
        b.notes.revision = next;
        self.log_event(|| KernelEvent::FlagCorrections {
            branch_id,
            ticket,
            flagged,
        });
        Ok(())
    }
}
