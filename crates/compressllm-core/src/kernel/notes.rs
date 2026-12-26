//! Branch-local model annotations. Source spans carry evidence. Cues only affect selection.
use super::*;
use crate::ranking::terms;

mod amendments;
mod corrections;
mod recovery;
pub use amendments::{AmendmentRequest, AmendmentView};
pub use corrections::{CorrectionOffer, CorrectionTarget, CorrectionTicket};
pub use recovery::{Recovery, RecoveryOffer, RecoveryTicket};

const MAX_SOURCE: usize = 16 * 1024;
const MAX_RECORDS: usize = 512;
const MAX_PINNED_BYTES: usize = 1 << 20;
const MAX_QUOTE: usize = 1024;
const MAX_GROUP: usize = 4;
const INLINE_LIMIT: usize = 8;

/// The host keeps the source and revision. Only passages and related keys
/// belong in an authorized model request.
#[derive(Clone, Debug, Serialize)]
pub struct NoteOffer {
    #[serde(with = "rendered")]
    pub source: HandleId,
    pub revision: u64,
    pub passages: BTreeMap<u16, String>,
    pub related: Vec<String>,
}

/// Optional links returned alongside a working agent's normal response.
/// The agent cannot supply the source, the speaker or a retirement operation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InlineNote {
    pub key: String,
    pub passages: Vec<u16>,
    #[serde(default)]
    pub cue: String,
    #[serde(default)]
    pub requires: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoteUpdate {
    pub source: HandleId,
    pub revision: u64,
    pub edits: Vec<NoteEdit>,
}

/// Host edits. Use [InlineNote] for unattended model proposals.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum NoteEdit {
    Set {
        key: String,
        passages: Vec<u16>,
        #[serde(default)]
        cue: String,
        /// Earlier keys whose current versions govern this entry.
        #[serde(default)]
        requires: Vec<String>,
    },
    Retire {
        key: String,
    },
    /// Host-approved association only. Keep the rule on hold for review.
    Amend {
        key: String,
        #[serde(with = "rendered")]
        evidence: HandleId,
        #[serde(with = "rendered")]
        previous: HandleId,
    },
}

impl NoteEdit {
    fn key(&self) -> &str {
        match self {
            Self::Set { key, .. } | Self::Retire { key } | Self::Amend { key, .. } => key,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct NoteRef {
    pub key: String,
    pub cue: String,
    pub source: HandleId,
    pub evidence: HandleId,
    pub stale: bool,
    /// This selection itself was flagged by a correction check.
    pub flagged: bool,
    /// Latest attached amendment. The evidence handle remains the original selection.
    pub amendment: Option<HandleId>,
}

/// Historical data. Missing text means the reference requires review.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PriorEvidence {
    #[serde(with = "rendered")]
    pub handle: HandleId,
    pub authority: AuthorityTier,
    pub text: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Record {
    // Sticky even after a sibling is retired. Widening would expose that sibling again.
    shared_source: bool,
    flagged_by: Option<HandleId>,
    amendments: Vec<amendments::Change>,
    cue: String,
    source: HandleId,
    evidence: HandleId,
    blob: BlobId,
    authority: AuthorityTier,
    deps: VersionVector,
    // Transitive closure at write time. Each edge pins an earlier immutable version.
    requires: BTreeMap<String, HandleId>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LivingSummary {
    revision: u64,
    entries: BTreeMap<String, Record>,
}

pub(super) mod rendered {
    use super::*;
    pub fn serialize<S: serde::Serializer>(handle: &HandleId, s: S) -> Result<S::Ok, S::Error> {
        s.collect_str(handle)
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<HandleId, D::Error> {
        let s = String::deserialize(d)?;
        HandleId::parse_rendered(&s)
            .filter(|h| h.to_string() == s)
            .ok_or_else(|| serde::de::Error::custom("invalid evidence handle"))
    }
}

fn index_terms(key: &str, cue: &str, text: &str) -> BTreeSet<String> {
    terms(key).chain(terms(cue)).chain(terms(text)).collect()
}

fn invalid() -> KernelError {
    KernelError::InvalidSpan("invalid or stale note edit".into())
}

fn inline_source(v: &VerbatimPiece) -> bool {
    v.role == TurnRole::User && v.trust == AuthorityTier::User && v.kind == BlobKind::TurnText
}

fn valid_cue(cue: &str) -> bool {
    cue.len() <= 160 && !cue.chars().any(char::is_control)
}

// Resolve coordinated paths independently. Matching the union of query
// terms would invent cross-pairs (a/x + b/y could also match a/y + b/x).
// Allow a bare sibling name to inherit only the last explicit parent.
fn coordinated<'a>(
    query: &str,
    entries: &'a BTreeMap<String, Record>,
    eligible: impl Fn(&Record) -> bool,
) -> Option<Vec<&'a Record>> {
    // A compile query may be arbitrarily long. Keep the auxiliary parsing
    // space bounded even when it comes directly from the host.
    if query.len() > MAX_SOURCE {
        return None;
    }
    let lower = query.to_ascii_lowercase();
    let compare = lower.split_whitespace().any(|w| w == "compare");
    let mut parts = vec![Vec::new()];
    for w in lower.split_whitespace() {
        if matches!(w, "or" | "except" | "without" | "not") {
            return None;
        }
        if matches!(w, "and" | "&" | "vs" | "versus") || (compare && w == "with") {
            if parts.len() == MAX_GROUP {
                return None;
            }
            parts.push(Vec::new());
        } else {
            parts.last_mut()?.push(w);
        }
    }
    if parts.len() < 2 {
        return None;
    }
    let mut roots = Vec::new();
    let mut previous = None;
    for part in parts {
        let words: BTreeSet<_> = part.into_iter().flat_map(terms).take(64).collect();
        let mut candidates = entries.iter().filter_map(|(key, record)| {
            let (parent, name) = key.rsplit_once('/')?;
            let child: BTreeSet<_> = terms(name).collect();
            if child.is_empty() || !child.is_subset(&words) {
                return None;
            }
            let mut scope = terms(parent).peekable();
            let named = scope.peek().is_some() && scope.all(|t| words.contains(&t));
            let sibling = previous == Some(parent) && child == words;
            ((named || sibling) && eligible(record)).then_some((parent, record))
        });
        let (scope, record) = candidates.next()?;
        if candidates.next().is_some() {
            return None;
        }
        previous = Some(scope);
        roots.push(record);
    }
    Some(roots)
}

fn reference(r: &Record) -> PriorEvidence {
    PriorEvidence {
        handle: r.evidence,
        authority: r.authority,
        text: None,
    }
}

impl LivingSummary {
    pub(super) fn blobs(&self) -> impl Iterator<Item = BlobId> + '_ {
        self.entries.values().flat_map(Record::blobs)
    }

    pub(super) fn commit_root(&self, enc: &mut CanonicalEncoder, b: &BranchState) {
        if self.revision == 0 {
            return;
        }
        enc.write_u64(self.revision);
        enc.write_u64(self.entries.len() as u64);
        for (key, r) in &self.entries {
            enc.write_str(key);
            enc.write_bool(r.shared_source);
            enc.write_option(&r.flagged_by);
            enc.write_u64(r.amendments.len() as u64);
            for change in &r.amendments {
                change.source.encode_canonical(enc);
                change.blob.encode_canonical(enc);
                change.deps.encode_canonical(enc);
                for entity in change.deps.0.keys() {
                    enc.write_u64(b.clock.get(entity));
                }
            }
            enc.write_str(&r.cue);
            r.source.encode_canonical(enc);
            r.evidence.encode_canonical(enc);
            r.authority.encode_canonical(enc);
            enc.write_slice(&b.handles.get(&r.evidence).expect("validated note").sources);
            r.deps.encode_canonical(enc);
            for entity in r.deps.0.keys() {
                enc.write_u64(b.clock.get(entity));
            }
            enc.write_u64(r.requires.len() as u64);
            for (name, id) in &r.requires {
                enc.write_str(name);
                id.encode_canonical(enc);
            }
        }
    }
}

impl BranchState {
    fn current(&self, r: &Record) -> bool {
        r.flagged_by.is_none() && self.sources_current(r)
    }

    fn sources_current(&self, r: &Record) -> bool {
        let fresh = |record: &Record| {
            !self.work.obsolete(record.source, &self.clock)
                && record.deps.0.iter().all(|(e, v)| self.clock.get(e) == *v)
        };
        fresh(r)
            && r.requires.iter().all(|(key, id)| {
                self.notes
                    .entries
                    .get(key)
                    .is_some_and(|d| d.evidence == *id && d.flagged_by.is_none() && fresh(d))
            })
    }

    pub(super) fn user_note_sources(&self) -> impl Iterator<Item = HandleId> + '_ {
        self.notes
            .entries
            .values()
            .filter(|r| r.authority == AuthorityTier::User)
            .map(|r| r.source)
    }

    pub(super) fn redact_notes(&mut self, blob: BlobId) {
        let before = self.notes.entries.len();
        self.notes
            .entries
            .retain(|_, r| !r.blobs().any(|id| id == blob));
        if self.notes.entries.len() != before {
            self.note_terms
                .retain(|k, _| self.notes.entries.contains_key(k));
            self.notes.revision = self.notes.revision.saturating_add(1);
        }
        if let Some(in_flight) = &mut self.in_flight_compaction
            && in_flight.job.prior.iter().any(|p| {
                self.handles
                    .get(&p.handle)
                    .is_some_and(|e| e.sources[0].blob_id == blob)
            })
        {
            // Preserve the IDs so a late result fails the commit check.
            for p in &mut in_flight.job.prior {
                p.text = None;
            }
        }
    }

    pub(super) fn validate_notes(
        &mut self,
        blobs: &BTreeMap<BlobId, StoredBlob>,
        revoked: &BTreeSet<BlobId>,
        tenant: &TenantKey,
    ) -> Result<(), KernelError> {
        if self.notes.entries.len() > MAX_RECORDS
            || self.notes.revision == 0 && !self.notes.entries.is_empty()
        {
            return Err(invalid());
        }
        let mut verified = BTreeSet::new();
        for (key, r) in &self.notes.entries {
            let source = self.handles.get(&r.source).ok_or_else(invalid)?;
            let evidence = self.handles.get(&r.evidence).ok_or_else(invalid)?;
            let blob = blobs.get(&r.blob).ok_or_else(invalid)?;
            if !work::valid_key(key)
                || !valid_cue(&r.cue)
                || r.requires.len() >= MAX_GROUP
                || r.deps.0.len() > 32
                || revoked.contains(&r.blob)
                || source.created_turn != evidence.created_turn
                || source.created_turn > self.turn_seq
                || source.sources.len() != 1
                || blob.original_byte_len != blob.bytes.len()
                || source.sources[0].byte_range != (0..blob.original_byte_len as u64)
                || source.sensitivity > blob.sensitivity
                || r.source.branch != r.evidence.branch
                || r.source.seq > r.evidence.seq
                || source.sources[0].blob_id != r.blob
                || source.kind != blob.kind
                || evidence.kind != blob.kind
                || source.sensitivity != evidence.sensitivity
                || evidence.sources.len() > 4
                || r.requires.iter().any(|(k, id)| {
                    !work::valid_key(k) || k == key || self.handles.get(id).is_none()
                })
                || blob.payload_evicted
                || blob.bytes.len() > MAX_SOURCE
                || (verified.insert(r.blob)
                    && hash_blob(tenant, &blob.kind.to_canonical_bytes(), &blob.bytes) != r.blob)
            {
                return Err(invalid());
            }
            self.validate_amendments(r, blobs, revoked, tenant, &mut verified)?;
            // A recovery links the original full turn directly, without a second handle.
            if r.source == r.evidence {
                let text = recovery::whole_turn(blob).ok_or_else(invalid)?;
                if r.authority != AuthorityTier::User {
                    return Err(invalid());
                }
                self.note_terms
                    .insert(key.clone(), index_terms(key, &r.cue, text));
                continue;
            }
            let menu = passages(blob)?;
            let mut ids = Vec::new();
            for span in &evidence.sources {
                let id = menu
                    .iter()
                    .position(|p| p.span == *span)
                    .ok_or_else(invalid)?;
                ids.push((id + 1) as u16);
            }
            let (spans, text) = select_passages(&menu, &ids)?;
            if spans != evidence.sources
                || !spans.iter().all(|s| s.is_subspan_of(&source.sources[0]))
            {
                return Err(invalid());
            }
            self.note_terms
                .insert(key.clone(), index_terms(key, &r.cue, &text));
        }
        if verified
            .iter()
            .map(|id| blobs[id].original_byte_len)
            .sum::<usize>()
            > MAX_PINNED_BYTES
        {
            return Err(invalid());
        }
        Ok(())
    }
}

struct Passage<'a> {
    span: SourceSpan,
    text: &'a str,
    lead: Option<usize>,
}

fn select_passages(
    menu: &[Passage<'_>],
    ids: &[u16],
) -> Result<(SmallVec<SourceSpan, 2>, String), KernelError> {
    // Overlapping passages share a lead. Render it once, in source order.
    let mut selected = BTreeSet::new();
    for &id in ids {
        let i = usize::from(id).checked_sub(1).ok_or_else(invalid)?;
        let passage = menu.get(i).ok_or_else(invalid)?;
        selected.extend(passage.lead);
        selected.insert(i);
    }
    let text = selected
        .iter()
        .map(|i| menu[*i].text)
        .collect::<Vec<_>>()
        .join("\n");
    if selected.len() > 4 || text.len() > MAX_QUOTE {
        return Err(invalid());
    }
    Ok((
        selected.into_iter().map(|i| menu[i].span.clone()).collect(),
        text,
    ))
}

// Keep actual offsets, including CRLF and multibyte whitespace. Never return
// a partial sentence when the source or menu exceeds a bound.
fn passages(blob: &StoredBlob) -> Result<Vec<Passage<'_>>, KernelError> {
    if blob.payload_evicted
        || blob.bytes.len() > MAX_SOURCE
        || matches!(
            blob.kind,
            BlobKind::Binary { .. } | BlobKind::Redacted { .. }
        )
    {
        return Err(invalid());
    }
    let text = std::str::from_utf8(&blob.bytes).map_err(|_| invalid())?;
    let mut out = Vec::new();
    let mut offset = 0;
    for (i, line) in text.split_inclusive('\n').enumerate() {
        let mut start = 0;
        let mut lead = None;
        for (pos, c) in line.char_indices() {
            let end = pos + c.len_utf8();
            if end != line.len()
                && !(matches!(c, '.' | '!' | '?') && line[end..].starts_with(char::is_whitespace))
            {
                continue;
            }
            let first = start == 0;
            let raw = &line[start..end];
            start = end;
            let part = raw.trim();
            if part.is_empty() || part.len() > MAX_QUOTE {
                continue;
            }
            let from = offset + end - raw.trim_start().len();
            let n = i as u32 + 1;
            let span = SourceSpan::new(
                blob.id,
                from as u64..(from + part.len()) as u64,
                n..n + 1,
                None,
            )?;
            // A short statement can introduce a list of scoped alternatives.
            // Expose any added context in the menu itself. Never silently clip it.
            out.push(Passage {
                span,
                text: part,
                lead,
            });
            if first && part.len() <= 80 && !part.contains(char::is_numeric) {
                lead = Some(out.len() - 1);
            }
            if out.len() == 128 {
                return Ok(out);
            }
        }
        offset += line.len();
    }
    Ok(out)
}

impl SessionKernel {
    pub(super) fn note_source<'a>(
        &'a self,
        b: &'a BranchState,
    ) -> Result<(&'a VerbatimPiece, &'a StoredBlob), KernelError> {
        let Some(Piece::Verbatim(v)) = b.l0.get(b.l0.len().saturating_sub(1)) else {
            return Err(invalid());
        };
        let handle = b.latest_handle().ok_or_else(invalid)?;
        let blob = self.blobs.get(&v.span.blob_id).ok_or_else(invalid)?;
        if v.span.verification
            || handle.branch != b.id
            || v.handle != Some(handle)
            || v.entities.len() > 32
            || self.redacted_blobs.contains(&blob.id)
            || !blob
                .sensitivity
                .can_egress_to(self.config.compactor_stage_max_sensitivity)
        {
            return Err(invalid());
        }
        Ok((v, blob))
    }

    // Give the agent a bounded vocabulary for corrections and prerequisites.
    // Use a scope match for the shortlist. Incidental words in an old quote
    // can help rank candidates but cannot add a key to the list.
    fn related_keys(&self, b: &BranchState, v: &VerbatimPiece, blob: &StoredBlob) -> Vec<String> {
        if b.notes.entries.is_empty() || !inline_source(v) {
            return Vec::new();
        }
        let Ok(text) = std::str::from_utf8(&blob.bytes) else {
            return Vec::new();
        };
        let words: BTreeSet<_> = terms(text).collect();
        let mut ranked = Vec::new();
        for (key, r) in &b.notes.entries {
            if r.flagged_by.is_some()
                || r.authority != AuthorityTier::User
                || !self.visible(r, v.sensitivity)
            {
                continue;
            }
            let scope = key.rsplit_once('/').map_or(key.as_str(), |(p, _)| p);
            if !terms(scope).any(|t| words.contains(&t)) {
                continue;
            }
            let hits = terms(key).filter(|t| words.contains(t)).count();
            let overlap = b.note_terms[key].intersection(&words).count();
            ranked.push((std::cmp::Reverse((hits, overlap)), key));
        }
        ranked.sort_unstable();
        ranked
            .into_iter()
            .take(INLINE_LIMIT)
            .map(|(_, k)| k.clone())
            .collect()
    }

    /// Offer the newest ordinary turn while still in L0. Menus are one-based.
    pub fn note_offer(&self, branch: BranchId) -> Result<NoteOffer, KernelError> {
        let b = self.branch(branch)?;
        let (v, blob) = self.note_source(b)?;
        let menu = passages(blob)?;
        let passages = menu
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                let text = p.lead.map_or_else(
                    || p.text.to_owned(),
                    |j| format!("{}\n{}", menu[j].text, p.text),
                );
                (text.len() <= MAX_QUOTE).then_some(((i + 1) as u16, text))
            })
            .collect();
        Ok(NoteOffer {
            source: v.handle.ok_or_else(invalid)?,
            revision: b.notes.revision,
            passages,
            related: self.related_keys(b, v, blob),
        })
    }

    /// Accept optional annotations from an ordinary agent response. Recompute
    /// the shortlist under the same lock as the write. The host supplies the
    /// offer identity, the model supplies only the proposed links.
    pub fn curate_inline(
        &mut self,
        branch: BranchId,
        source: HandleId,
        revision: u64,
        links: Vec<InlineNote>,
        estimator: &dyn TokenEstimator,
    ) -> Result<(), KernelError> {
        if links.len() > INLINE_LIMIT {
            return Err(invalid());
        }
        let edits = links
            .into_iter()
            .map(|link| NoteEdit::Set {
                key: link.key,
                passages: link.passages,
                cue: link.cue,
                requires: link.requires,
            })
            .collect();
        self.apply_notes(
            branch,
            NoteUpdate {
                source,
                revision,
                edits,
            },
            estimator,
            true,
        )
    }

    /// Private model annotations for the host. Never use these as work records.
    pub fn note_index(&self, branch: BranchId) -> Result<Vec<NoteRef>, KernelError> {
        let b = self.branch(branch)?;
        Ok(b.notes
            .entries
            .iter()
            .filter(|(_, r)| self.visible(r, self.config.compactor_stage_max_sensitivity))
            .map(|(key, r)| NoteRef {
                key: key.clone(),
                cue: r.cue.clone(),
                source: r.source,
                evidence: r.evidence,
                stale: !b.current(r),
                flagged: r.flagged_by.is_some(),
                amendment: r.amendments.last().map(|a| a.source),
            })
            .collect())
    }

    /// Validate the entire batch before allocating handles or recording the event.
    pub fn curate(
        &mut self,
        branch_id: BranchId,
        update: NoteUpdate,
        estimator: &dyn TokenEstimator,
    ) -> Result<(), KernelError> {
        self.apply_notes(branch_id, update, estimator, false)
    }

    fn apply_notes(
        &mut self,
        branch_id: BranchId,
        update: NoteUpdate,
        estimator: &dyn TokenEstimator,
        inline: bool,
    ) -> Result<(), KernelError> {
        let b = self.branch(branch_id)?;
        let (v, blob) = self.note_source(b)?;
        if update.revision != b.notes.revision
            || Some(update.source) != v.handle
            || (v.trust == AuthorityTier::User && v.role != TurnRole::User)
            || update.edits.is_empty()
            || update.edits.len() > 16
        {
            return Err(invalid());
        }
        let related = if inline {
            if !inline_source(v) {
                return Err(invalid());
            }
            self.related_keys(b, v, blob)
        } else {
            Vec::new()
        };
        let next = update.revision.checked_add(1).ok_or_else(invalid)?;
        if let [
            NoteEdit::Amend {
                key,
                evidence,
                previous,
            },
        ] = update.edits.as_slice()
        {
            let change = self.validate_change(b, key, *evidence, *previous)?;
            let b = self.branches.get_mut(&branch_id).expect("checked");
            b.notes
                .entries
                .get_mut(key)
                .expect("checked")
                .amendments
                .push(change);
            b.notes.revision = next;
            b.history.remove(b.turn_seq);
            self.log_event(|| KernelEvent::Curate { branch_id, update });
            return Ok(());
        }
        let keys: BTreeSet<_> = update.edits.iter().map(NoteEdit::key).collect();
        if keys.len() != update.edits.len() {
            return Err(invalid());
        }
        let menu = passages(blob)?;
        let deps = VersionVector(
            v.entities
                .iter()
                .map(|e| (e.clone(), b.clock.get(e)))
                .collect(),
        );
        let mut sets = Vec::new();
        let mut size = b.notes.entries.len();
        for edit in &update.edits {
            let key = edit.key();
            let old = b.notes.entries.get(key);
            if !work::valid_key(key)
                || old.is_some_and(|r| {
                    r.authority > v.trust
                        || !self.visible(r, self.config.compactor_stage_max_sensitivity)
                })
            {
                return Err(invalid());
            }
            let NoteEdit::Set {
                passages,
                cue,
                requires,
                ..
            } = edit
            else {
                if !matches!(edit, NoteEdit::Retire { .. }) || old.is_none() {
                    return Err(invalid());
                }
                size -= 1;
                continue;
            };
            if old.is_none() {
                size += 1;
            }
            if !valid_cue(cue)
                || passages.is_empty()
                || passages.len() > 4
                || passages.windows(2).any(|w| w[0] >= w[1])
                || requires.len() >= MAX_GROUP
            {
                return Err(invalid());
            }
            let (spans, text) = select_passages(&menu, passages)?;
            if inline {
                if requires.iter().any(|k| !related.contains(k)) {
                    return Err(invalid());
                }
                // A sibling key on the menu can be a dependency. Replacing it
                // requires explicit support in the selected source, never the cue.
                if old.is_some() {
                    let words: BTreeSet<_> = terms(&text).collect();
                    if !related.iter().any(|k| k == key) || !terms(key).all(|t| words.contains(&t))
                    {
                        return Err(invalid());
                    }
                }
            }
            let mut links = BTreeMap::new();
            for name in requires {
                let r = b.notes.entries.get(name).ok_or_else(invalid)?;
                if !b.current(r)
                    || !self.visible(r, blob.sensitivity)
                    || r.requires
                        .keys()
                        .any(|dep| !self.visible(&b.notes.entries[dep], blob.sensitivity))
                {
                    return Err(invalid());
                }
                links.insert(name.clone(), r.evidence);
                links.extend(r.requires.clone());
            }
            if links.len() >= MAX_GROUP || links.keys().any(|k| keys.contains(k.as_str())) {
                return Err(invalid());
            }
            let tokens = estimator
                .estimate(&text)
                .estimated
                .clamp(1, u32::MAX as u64) as u32;
            sets.push((
                key.to_owned(),
                cue.clone(),
                spans,
                tokens,
                links,
                index_terms(key, cue, &text),
            ));
        }
        // Count shared sources once. A bulk replacement may release the
        // entire previous source, so check the post-update set atomically.
        let fits = b
            .notes
            .entries
            .iter()
            .filter(|(k, _)| !keys.contains(k.as_str()))
            .flat_map(|(_, r)| r.blobs())
            .chain((!sets.is_empty()).then_some(blob.id))
            .collect::<BTreeSet<_>>()
            .iter()
            .map(|id| self.blobs[id].original_byte_len)
            .sum::<usize>()
            <= MAX_PINNED_BYTES;
        if size > MAX_RECORDS
            || !fits
            || b.handles
                .last_seq(branch_id)
                .checked_add(sets.len() as u32)
                .is_none()
        {
            return Err(invalid());
        }
        let (authority, kind, sensitivity, blob) =
            (v.trust, v.kind.clone(), v.sensitivity, blob.id);
        let b = self.branches.get_mut(&branch_id).expect("checked");
        // Once curated, a raw turn must not return through the automatic
        // index when the host replaces or retires its narrower selections.
        if !sets.is_empty() {
            b.history.remove(b.turn_seq);
        }
        let mut shared_source = sets.len() > 1;
        if !sets.is_empty() {
            for r in b
                .notes
                .entries
                .values_mut()
                .filter(|r| r.source == update.source)
            {
                r.shared_source = true;
                shared_source = true;
            }
        }
        for key in keys {
            b.notes.entries.remove(key);
            b.note_terms.remove(key);
        }
        for (key, cue, spans, tokens, requires, words) in sets {
            b.note_terms.insert(key.clone(), words);
            let evidence = b.handles.mint(
                branch_id,
                spans,
                kind.clone(),
                tokens,
                sensitivity,
                b.turn_seq,
            )?;
            b.notes.entries.insert(
                key,
                Record {
                    shared_source,
                    flagged_by: None,
                    amendments: Vec::new(),
                    cue,
                    source: update.source,
                    evidence,
                    blob,
                    authority,
                    deps: deps.clone(),
                    requires,
                },
            );
        }
        b.notes.revision = next;
        self.log_event(|| KernelEvent::Curate { branch_id, update });
        Ok(())
    }

    fn visible(&self, r: &Record, limit: SensitivityTier) -> bool {
        r.blobs().all(|id| {
            !self.redacted_blobs.contains(&id)
                && self
                    .blobs
                    .get(&id)
                    .is_some_and(|b| b.sensitivity.can_egress_to(limit))
        })
    }

    pub(super) fn decision_rules(
        &self,
        b: &BranchState,
        selector: &RuleSelector,
        review: Option<HandleId>,
    ) -> Option<Vec<PriorEvidence>> {
        // Filter before matching, and again for every pinned dependency. A
        // non-user note must neither win a match nor supply a prerequisite.
        let eligible = |r: &Record| {
            r.authority == AuthorityTier::User
                && self.visible(r, self.config.compactor_stage_max_sensitivity)
                && self.blobs[&r.blob].kind == BlobKind::TurnText
        };
        let root = match selector {
            RuleSelector::Key(key) => b.notes.entries.get(key).filter(|r| eligible(r))?,
            RuleSelector::Query(query) => {
                // Decision reads require a unique, fully named key. A shared
                // project, an alias in a cue or a loose term hit is insufficient.
                fn words(s: &str) -> impl Iterator<Item = &str> {
                    s.split(|ch: char| !ch.is_alphanumeric())
                        .filter(|w| !w.is_empty())
                }
                let lower = query.to_ascii_lowercase();
                let query: Vec<_> = words(&lower).collect();
                let mut found = b.notes.entries.iter().filter_map(|(key, record)| {
                    if !eligible(record) {
                        return None;
                    }
                    let key = key.to_ascii_lowercase();
                    let path: SmallVec<&str, 4> = words(&key).collect();
                    (!path.is_empty() && query.windows(path.len()).any(|w| w == path.as_slice()))
                        .then_some(record)
                });
                match (found.next(), found.next()) {
                    (Some(root), None) => root,
                    _ => return None,
                }
            }
        };
        // A review pins the selected version even though the text and citations
        // it returns belong to the original turns. Never silently change roots.
        let rules = match review {
            Some(id) if id != root.evidence => return None,
            Some(_) => self.unfold_by(b, vec![root], eligible, |r| r.source),
            None => self.unfold(b, vec![root], eligible),
        };
        (!rules.is_empty() && rules.iter().all(|p| p.text.is_some())).then_some(rules)
    }

    // Resolve a named group or the best scope. A host focus overrides both.
    pub(super) fn select_notes(
        &self,
        b: &BranchState,
        query: &str,
        focus: Option<&str>,
        before: u64,
        limit: SensitivityTier,
    ) -> Vec<PriorEvidence> {
        if b.notes.entries.is_empty() {
            return vec![];
        }
        // Prefer the last sentence of a multi-part request when several
        // topics match. Keep earlier terms for project and scope context.
        let last = query
            .rsplit(['.', '?', '!', '\n'])
            .find(|s| !s.trim().is_empty())
            .unwrap_or_default();
        let focus_terms: BTreeSet<_> = terms(last).take(64).collect();
        let words: BTreeSet<_> = terms(query)
            .take(64)
            .chain(focus_terms.iter().cloned())
            .collect();
        if words.is_empty() && focus.is_none() {
            return vec![];
        }
        let mut best = 0;
        let mut matches = Vec::new();
        let eligible = |r: &Record| {
            self.visible(r, limit)
                && b.handles
                    .get(&r.evidence)
                    .is_some_and(|h| h.created_turn < before)
        };
        if focus.is_none()
            && let Some(roots) = coordinated(last, &b.notes.entries, eligible)
        {
            return self.unfold(b, roots, eligible);
        }
        // A prerequisite may mention a sibling verbatim. A fully named
        // path outranks that incidental mention. If the requested parent
        // and leaf exist only on separate paths, do not invent the pair.
        let mut parent_found = false;
        let mut child_found = false;
        let mut named = Vec::new();
        for (key, r) in &b.notes.entries {
            if !eligible(r) || focus.is_some_and(|f| !work::in_scope(key, f)) {
                continue;
            }
            if focus.is_none()
                && let Some((parent, child)) = key.rsplit_once('/')
            {
                let present = |part: &str| {
                    let mut it = terms(part).peekable();
                    it.peek().is_some() && it.all(|t| focus_terms.contains(&t))
                };
                let parent = present(parent);
                let child = present(child);
                parent_found |= parent;
                child_found |= child;
                if parent && child && named.len() < MAX_GROUP {
                    named.push(r);
                }
            }
            let indexed = &b.note_terms[key];
            let score = if focus == Some(key) {
                usize::MAX
            } else {
                indexed.intersection(&words).count()
                    + 2 * indexed.intersection(&focus_terms).count()
                    + usize::from(focus.is_some())
            };
            if score == 0 || score < best {
                continue;
            }
            if score > best {
                matches.clear();
                best = score;
            }
            if matches.len() < MAX_GROUP {
                matches.push(r);
            }
        }
        if !named.is_empty() {
            matches = named;
        } else if parent_found && child_found {
            return matches.into_iter().map(reference).collect();
        }
        if matches.len() == 1 {
            self.unfold(b, matches, eligible)
        } else {
            matches.into_iter().map(reference).collect()
        }
    }

    fn unfold(
        &self,
        b: &BranchState,
        roots: Vec<&Record>,
        eligible: impl Fn(&Record) -> bool,
    ) -> Vec<PriorEvidence> {
        self.unfold_by(b, roots, eligible, |r| r.evidence)
    }

    fn unfold_by(
        &self,
        b: &BranchState,
        roots: Vec<&Record>,
        eligible: impl Fn(&Record) -> bool,
        handle_for: impl Fn(&Record) -> HandleId,
    ) -> Vec<PriorEvidence> {
        let recheck = || roots.iter().map(|r| reference(r)).collect();
        let mut group: Vec<PriorEvidence> = Vec::new();
        for &root in &roots {
            if !b.current(root) {
                return recheck();
            }
            for r in std::iter::once(root).chain(root.requires.keys().map(|k| &b.notes.entries[k]))
            {
                if !eligible(r) {
                    return recheck();
                }
                let handle = handle_for(r);
                if group.iter().any(|p| p.handle == handle) {
                    continue;
                }
                if group.len() == MAX_GROUP {
                    return recheck();
                }
                let Ok(text) = self.handle_text(b.id, handle) else {
                    return recheck();
                };
                group.push(PriorEvidence {
                    handle,
                    authority: r.authority,
                    text: Some(text.into_owned()),
                });
            }
        }
        group
    }

    pub(super) fn job_evidence(
        &self,
        b: &BranchState,
        atoms: &[TaggedAtom],
        before: u64,
        sensitivity: SensitivityTier,
        estimator: &dyn TokenEstimator,
    ) -> Vec<PriorEvidence> {
        if b.notes.entries.is_empty() && !self.config.index_history {
            return vec![];
        }
        let Some(last) = atoms
            .iter()
            .rposition(|a| a.authority == AuthorityTier::User)
        else {
            return vec![];
        };
        let id = atoms[last].atom.span.blob_id;
        let mut query = atoms[..=last]
            .iter()
            .rev()
            .take_while(|a| a.authority == AuthorityTier::User && a.atom.span.blob_id == id)
            .take(8)
            .map(|a| crate::clip_chars(&a.atom.text, 512))
            .collect::<Vec<_>>();
        query.reverse();
        let query = query.join(" ");
        let mut evidence = self.select_notes(
            b,
            &query,
            None,
            before,
            sensitivity.min(self.config.compactor_stage_max_sensitivity),
        );
        // Historical candidates are independent excerpts. A curated
        // group, even one requiring review, always takes precedence.
        if evidence.is_empty() && self.config.index_history {
            let mut left = u64::from(self.config.budget.page_token_limit);
            return self
                .historical_matches(
                    b,
                    &query,
                    before,
                    sensitivity.min(self.config.compactor_stage_max_sensitivity),
                    8,
                    true,
                )
                .evidence
                .into_iter()
                .filter(|p| {
                    let cost = estimator
                        .estimate(p.text.as_deref().unwrap_or_default())
                        .estimated;
                    if cost > left {
                        return false;
                    }
                    left -= cost;
                    true
                })
                .take(MAX_GROUP)
                .collect();
        }
        let cost = evidence
            .iter()
            .filter_map(|e| e.text.as_deref())
            .fold(0u64, |n, t| {
                n.saturating_add(estimator.estimate(t).estimated)
            });
        if cost > u64::from(self.config.budget.page_token_limit) {
            for item in &mut evidence {
                item.text = None;
            }
        }
        evidence
    }

    /// Recheck just the historical input to this job, including changes of
    /// clearance or dependency versions that arrived while the model ran.
    pub fn prior_is_current(&self, job: &CompactionJob, estimator: &dyn TokenEstimator) -> bool {
        job.prior.is_empty()
            || self.branch(job.branch_id).is_ok_and(|b| {
                self.job_evidence(
                    b,
                    &job.tagged_atoms,
                    job.turn_range.start,
                    job.max_sensitivity,
                    estimator,
                ) == job.prior
            })
    }
}
