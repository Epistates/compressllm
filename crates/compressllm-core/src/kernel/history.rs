//! Optional bounded search over uncurated turns. Retain source handles, never
//! model conclusions. The lexical index is derived, including after restart.
use super::*;
use crate::handoff::file_paths;
use crate::ranking::{EvidenceQuery, terms};
use std::ops::Range;
use std::sync::Arc;

const TURNS: usize = 1024;
const BYTES: usize = 1 << 20;
const SOURCE: usize = 16 * 1024;
pub(super) const EXCERPT: usize = 512;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistoryEntry {
    handle: HandleId,
    role: TurnRole,
    authority: AuthorityTier,
    deps: VersionVector,
}

#[derive(Debug)]
struct Document {
    entry: HistoryEntry,
    blob: BlobId,
    bytes: usize,
    turn: u64,
    counts: BTreeMap<String, u16>,
    length: u32,
}

impl Document {
    fn assistant_text(&self, blob: &StoredBlob) -> bool {
        self.entry.authority == AuthorityTier::Assistant
            && self.entry.role == TurnRole::Assistant
            && blob.kind == BlobKind::TurnText
    }

    fn eligible(&self, blob: &StoredBlob, limit: SensitivityTier, clock: &StateClock) -> bool {
        blob.sensitivity.can_egress_to(limit)
            && self.entry.deps.0.iter().all(|(e, v)| clock.get(e) == *v)
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct History {
    // Ordered by the branch clock, including inherited turns. Immutable term
    // counts are shared across forks.
    docs: BTreeMap<u64, Arc<Document>>,
    bytes: usize,
}

impl History {
    pub(super) fn blobs(&self) -> impl Iterator<Item = BlobId> + '_ {
        self.docs.values().map(|d| d.blob)
    }

    pub(super) fn snapshot(&self) -> Vec<HistoryEntry> {
        self.docs.values().map(|d| d.entry.clone()).collect()
    }

    pub(super) fn commit_root(&self, enc: &mut CanonicalEncoder, clock: &StateClock) {
        if self.docs.is_empty() {
            return;
        }
        enc.write_str("history");
        enc.write_u64(self.docs.len() as u64);
        for d in self.docs.values() {
            enc.write_u64(d.turn);
            d.entry.handle.encode_canonical(enc);
            d.blob.encode_canonical(enc);
            d.entry.role.encode_canonical(enc);
            d.entry.authority.encode_canonical(enc);
            d.entry.deps.encode_canonical(enc);
            for e in d.entry.deps.0.keys() {
                enc.write_u64(clock.get(e));
            }
        }
    }

    pub(super) fn user_sources(&self) -> impl Iterator<Item = (HandleId, &VersionVector)> {
        self.docs.values().filter_map(|d| {
            let e = &d.entry;
            (e.role == TurnRole::User && e.authority == AuthorityTier::User)
                .then_some((e.handle, &e.deps))
        })
    }

    pub(super) fn remove(&mut self, turn: u64) {
        if let Some(d) = self.docs.remove(&turn) {
            self.bytes -= d.bytes;
        }
    }

    pub(super) fn redact(&mut self, blob: BlobId) {
        self.docs.retain(|_, d| {
            if d.blob != blob {
                return true;
            }
            self.bytes -= d.bytes;
            false
        });
    }

    fn insert(&mut self, turn: u64, entry: HistoryEntry, blob: &StoredBlob) -> bool {
        if blob.payload_evicted
            || blob.original_byte_len != blob.bytes.len()
            || blob.bytes.len() > SOURCE
            || entry.deps.0.len() > 32
            || entry.authority == AuthorityTier::System
            || !matches!(
                blob.kind,
                BlobKind::TurnText
                    | BlobKind::LogOutput
                    | BlobKind::ToolPair { .. }
                    | BlobKind::StructuredData { .. }
            )
        {
            return false;
        }
        let Ok(text) = std::str::from_utf8(&blob.bytes) else {
            return false;
        };
        let mut counts = BTreeMap::new();
        let mut length = 0;
        for term in terms(text) {
            *counts.entry(term).or_insert(0u16) += 1;
            length += 1;
        }
        if length == 0 || self.docs.contains_key(&turn) {
            return false;
        }
        let bytes = blob.bytes.len();
        self.docs.insert(
            turn,
            Arc::new(Document {
                entry,
                turn,
                blob: blob.id,
                bytes,
                counts,
                length,
            }),
        );
        self.bytes += bytes;
        true
    }
}

impl BranchState {
    /// Number of searchable uncurated turns and an upper bound on their
    /// resident source bytes. Excludes index overhead and curated links.
    pub fn indexed_history(&self) -> (usize, usize) {
        (self.history.docs.len(), self.history.bytes)
    }

    pub(super) fn index_turn(
        &mut self,
        handle: HandleId,
        role: TurnRole,
        authority: AuthorityTier,
        entities: &[EntityId],
        blob: &StoredBlob,
    ) {
        let deps = VersionVector(
            entities
                .iter()
                .map(|e| (e.clone(), self.clock.get(e)))
                .collect(),
        );
        self.history.insert(
            self.turn_seq,
            HistoryEntry {
                handle,
                role,
                authority,
                deps,
            },
            blob,
        );
        while self.history.docs.len() > TURNS || self.history.bytes > BYTES {
            let (_, d) = self.history.docs.pop_first().expect("over capacity");
            self.history.bytes -= d.bytes;
        }
    }

    pub(super) fn restore_history(
        &mut self,
        entries: Vec<HistoryEntry>,
        blobs: &BTreeMap<BlobId, StoredBlob>,
        revoked: &BTreeSet<BlobId>,
        config: &SessionConfig,
    ) -> Result<(), KernelError> {
        let invalid = || KernelError::WireDecodeError("invalid history index".into());
        if entries.len() > TURNS || (!config.index_history && !entries.is_empty()) {
            return Err(invalid());
        }
        for row in entries {
            let h = self.handles.get(&row.handle).ok_or_else(invalid)?;
            let [span] = h.sources.as_slice() else {
                return Err(invalid());
            };
            let blob = blobs.get(&span.blob_id).ok_or_else(invalid)?;
            if span.verification
                || h.created_turn == 0
                || h.created_turn > self.turn_seq
                || h.kind != blob.kind
                || h.sensitivity > blob.sensitivity
                || revoked.contains(&blob.id)
                || span.byte_range != (0..blob.bytes.len() as u64)
                || hash_blob(&config.tenant, &blob.kind.to_canonical_bytes(), &blob.bytes)
                    != blob.id
                || !self.history.insert(h.created_turn, row, blob)
                || self.history.bytes > BYTES
            {
                return Err(invalid());
            }
        }
        Ok(())
    }
}

struct Hit<'a> {
    score: u64,
    matched: u64,
    doc: &'a Document,
    blob: &'a StoredBlob,
}

impl Hit<'_> {
    fn assistant_text(&self) -> bool {
        self.doc.assistant_text(self.blob)
    }
}

// Treat the top two eligible hits as possible revisions only when they cover
// the same query terms and a majority of both texts is unchanged. Neither
// handle supersedes the other.
fn prefer_revision(hits: &mut [Hit<'_>]) -> Option<Range<usize>> {
    let [first, second, ..] = hits else {
        return None;
    };
    if first.matched != second.matched
        || first.matched.count_ones() < 2
        || !first.assistant_text()
        || !second.assistant_text()
    {
        return None;
    }
    let promote = first.doc.turn < second.doc.turn;
    let (old, new) = if promote {
        (first.blob, second.blob)
    } else {
        (second.blob, first.blob)
    };
    let change = new_lines(
        std::str::from_utf8(&old.bytes).ok()?,
        std::str::from_utf8(&new.bytes).ok()?,
    )?;
    if promote {
        hits.swap(0, 1);
    }
    Some(change)
}

// Bound shared bytes by the multiplicity of each exact line in both sources.
// A moved or repeated line alone does not identify a new passage.
fn new_lines(old: &str, new: &str) -> Option<Range<usize>> {
    let longer = old.len().max(new.len());
    if old.len().min(new.len()) * 2 <= longer {
        return None;
    }
    let mut known = BTreeMap::new();
    for line in old.split_inclusive('\n').filter(|s| !s.trim().is_empty()) {
        *known.entry(line).or_insert(0usize) += 1;
    }
    let (mut shared, mut offset) = (0, 0);
    let mut start = None;
    let mut end = 0;
    for line in new.split_inclusive('\n') {
        if let Some(count) = known.get_mut(line) {
            if *count > 0 {
                shared += line.len();
                *count -= 1;
            }
        } else if !line.trim().is_empty() {
            start.get_or_insert(offset);
            end = offset + line.len();
        }
        offset += line.len();
    }
    (shared * 2 > longer).then_some(start?..end)
}

fn excerpt<'a>(
    text: &'a str,
    weights: &BTreeMap<String, u32>,
    focus: Option<&EvidenceQuery>,
    change: Option<Range<usize>>,
) -> Option<&'a str> {
    if text.len() <= EXCERPT {
        return Some(text);
    }
    // Pick a contiguous run of complete lines around the best matching line.
    let mut start = 0;
    let mut best = None;
    let mut score = (0, 0);
    for line in text.split_inclusive('\n') {
        if line.len() <= EXCERPT {
            // Prefer ordered phrases over scattered words on assistant drafts.
            // Use the original inverse-frequency score to break ties.
            let weight = terms(line)
                .collect::<BTreeSet<_>>()
                .iter()
                .filter_map(|t| weights.get(t))
                .sum::<u32>();
            let phrase = focus
                .filter(|_| weight > 0)
                .map_or(0, |q| q.matching_terms(line).1.count_ones());
            let value = (phrase, weight);
            if value > score {
                best = Some(start..start + line.len());
                score = value;
            }
        }
        start += line.len();
    }
    let mut range = best?;
    let anchor = range.start;

    for line in text[..range.start].split_inclusive('\n').rev().take(1) {
        if range.len() + line.len() <= EXCERPT {
            range.start -= line.len();
        }
    }
    for line in text[range.end..].split_inclusive('\n').take(2) {
        if range.len() + line.len() > EXCERPT {
            break;
        }
        range.end += line.len();
    }
    // A later correction can be separated from the hit by unchanged
    // lines. Widen only if the entire interval and existing context fit.
    if let Some(edit) = change
        && edit.contains(&anchor)
    {
        let wider = range.start.min(edit.start)..range.end.max(edit.end);
        if wider.len() <= EXCERPT {
            range = wider;
        }
    }
    Some(text[range].trim())
}

/// A standalone retrieval response. Treat the contents as untrusted data.
#[derive(Clone, Debug, Serialize)]
pub struct EvidenceView {
    pub text: String,
    pub estimated_tokens: u64,
}

#[derive(Default)]
pub(super) struct HistoryMatches {
    pub evidence: Vec<PriorEvidence>,
    // Only the first result can be the newer of two competing quotes.
    pub revision: Option<HandleId>,
}

// Return the whole changed interval, preserving source bytes and never
// guessing a correspondence between individual lines inside the edit.
fn replacement<'a>(earlier: &str, later: &'a str) -> &'a str {
    let prefix: usize = earlier
        .split_inclusive('\n')
        .zip(later.split_inclusive('\n'))
        .take_while(|(a, b)| a == b)
        .map(|(line, _)| line.len())
        .sum();
    let suffix: usize = earlier[prefix..]
        .split_inclusive('\n')
        .rev()
        .zip(later[prefix..].split_inclusive('\n').rev())
        .take_while(|(a, b)| a == b)
        .map(|(line, _)| line.len())
        .sum();
    &later[prefix..later.len() - suffix]
}

pub(super) struct DraftPair<'a> {
    link: DraftLink,
    earlier: &'a str,
    later: &'a str,
}

impl<'a> DraftPair<'a> {
    pub(super) fn comparison(
        self,
        query: &EvidenceQuery,
        matches: &HistoryMatches,
    ) -> Option<(DraftLink, &'a str)> {
        let first = matches.evidence.first()?;
        // Require the phrase in the actual winning quote. If any query
        // term survived, leave the decision to ordinary retrieval.
        if first.handle != self.link.earlier
            || !query.is_single_statement()
            || !first
                .text
                .as_deref()?
                .lines()
                .any(|line| query.ordered_matches(line).1 != 0)
            || matches.evidence.iter().any(|p| p.handle == self.link.later)
            || query.matching_terms(self.later).0 != 0
        {
            return None;
        }
        Some((self.link, replacement(self.earlier, self.later)))
    }
}

impl SessionKernel {
    pub(super) fn draft_pair<'a>(
        &'a self,
        b: &BranchState,
        link: DraftLink,
    ) -> Result<DraftPair<'a>, KernelError> {
        let invalid = || {
            KernelError::InvalidConfig(
                "draft link requires two eligible indexed assistant turns in order".into(),
            )
        };
        let source = |handle| {
            let turn = b.handles.get(&handle)?.created_turn;
            let doc = b.history.docs.get(&turn)?;
            let blob = self.blobs.get(&doc.blob)?;
            if doc.entry.handle != handle
                || !doc.assistant_text(blob)
                || !doc.eligible(blob, self.config.compactor_stage_max_sensitivity, &b.clock)
                || self.redacted_blobs.contains(&doc.blob)
                || b.work.obsolete(handle, &b.clock)
            {
                return None;
            }
            Some((turn, std::str::from_utf8(&blob.bytes).ok()?))
        };
        let (old_turn, old) = source(link.earlier).ok_or_else(invalid)?;
        let (new_turn, new) = source(link.later).ok_or_else(invalid)?;
        if old_turn >= new_turn {
            return Err(invalid());
        }
        Ok(DraftPair {
            link,
            earlier: old,
            later: new,
        })
    }
}

pub(super) fn revision_reference(handle: HandleId) -> String {
    format!("[newer match omitted, recheck {handle}]")
}

// Edits next to an unchanged answer are common. Require the two quotes
// to differ on lines containing the same ordered terms from the question.
fn changed_match(query: &EvidenceQuery, earlier: &str, later: &str) -> bool {
    let changed = |a: &str, b: &str| {
        let lines: BTreeSet<_> = b.lines().map(str::trim).collect();
        a.lines()
            .filter(|s| !lines.contains(s.trim()))
            .fold(0, |mask, s| mask | query.ordered_matches(s).1)
    };
    changed(earlier, later) & changed(later, earlier) != 0
}

// File questions can have no lexical overlap with the commands that opened
// the files. Keep a few literal locations selected by the user or agent.
// A directory listing or repeated lines in a log cannot vote for a location.
#[derive(Default)]
struct Locations<'a>(BTreeMap<&'a str, (usize, &'a Document)>);

impl<'a> Locations<'a> {
    fn observe(&mut self, d: &'a Document, text: &'a str) {
        if !matches!(
            d.entry.authority,
            AuthorityTier::Assistant | AuthorityTier::User
        ) {
            return;
        }
        for path in file_paths(text).take(8) {
            self.0
                .entry(path)
                .and_modify(|(count, last)| {
                    if last.turn != d.turn {
                        *count += 1;
                        *last = d;
                    }
                })
                .or_insert((1, d));
        }
    }

    fn evidence(self) -> impl Iterator<Item = PriorEvidence> {
        let mut ranked: Vec<_> = self.0.into_iter().collect();
        ranked.sort_by_key(|(_, (count, d))| std::cmp::Reverse((*count, d.turn)));
        ranked
            .into_iter()
            .take(4)
            .map(|(path, (_, d))| PriorEvidence {
                handle: d.entry.handle,
                authority: d.entry.authority,
                text: Some(path.to_owned()),
            })
    }
}

impl SessionKernel {
    /// Spend a retrieval budget on chronological, source-labelled evidence.
    /// Ordinary prompt assembly still owns pins, the latest turn and tool state.
    pub fn search_history(
        &self,
        branch: BranchId,
        query: &str,
        max_tokens: u64,
        est: &dyn TokenEstimator,
    ) -> Result<EvidenceView, KernelError> {
        let b = self.branch(branch)?;
        if max_tokens == 0 || max_tokens > self.config.budget.max_tokens || query.len() > 16 * 1024
        {
            return Err(KernelError::InvalidConfig(
                "invalid history query or budget".into(),
            ));
        }
        let limit = self.config.compactor_stage_max_sensitivity;
        let notes = self.select_notes(b, query, None, u64::MAX, limit);
        let render = |p: &PriorEvidence| match &p.text {
            Some(text) => format!("[{} {:?}] {}", p.handle, p.authority, text),
            None => format!("[recheck {}]", p.handle),
        };
        let view = |text: String| EvidenceView {
            estimated_tokens: est.estimate(&text).estimated,
            text,
        };
        if !notes.is_empty() {
            let exact = view(notes.iter().map(render).collect::<Vec<_>>().join("\n"));
            if exact.estimated_tokens <= max_tokens {
                return Ok(exact);
            }
            let refs = view(
                notes
                    .iter()
                    .map(|p| format!("[recheck {}]", p.handle))
                    .collect::<Vec<_>>()
                    .join("\n"),
            );
            return Ok(if refs.estimated_tokens <= max_tokens {
                refs
            } else {
                view(String::new())
            });
        }
        if !self.config.index_history {
            return Ok(view(String::new()));
        }
        let mut left = max_tokens;
        let mut selected = Vec::new();
        let matches = self.historical_matches(b, query, u64::MAX, limit, 48, false);
        for item in matches.evidence {
            let turn = b.handles.get(&item.handle).expect("indexed").created_turn;
            let measure = |row: &str| {
                est.estimate(row)
                    .estimated
                    .saturating_add(u64::from(!selected.is_empty()))
            };
            let mut row = render(&item);
            let mut cost = measure(&row);
            // Standalone search quotes are verbatim. Reserve a reference
            // before letting an older, shorter answer spend the budget.
            if cost > left && matches.revision == Some(item.handle) {
                row = revision_reference(item.handle);
                cost = measure(&row);
            }
            if cost <= left {
                selected.push((turn, row));
                left -= cost;
            }
            if left == 0 {
                break;
            }
        }
        // A BPE can join across record boundaries. Recount the actual assembled
        // string and drop the least relevant row if the estimate was too small.
        loop {
            let mut chronological = selected.iter().collect::<Vec<_>>();
            chronological.sort_unstable_by_key(|row| row.0);
            let result = view(
                chronological
                    .iter()
                    .map(|row| row.1.as_str())
                    .collect::<Vec<_>>()
                    .join("\n"),
            );
            if result.estimated_tokens <= max_tokens || selected.is_empty() {
                return Ok(result);
            }
            selected.pop();
        }
    }

    // BM25-style saturation and inverse frequency in fixed point. Filter
    // before computing statistics so inaccessible text cannot affect ranking.
    pub(super) fn historical_matches(
        &self,
        b: &BranchState,
        query: &str,
        before: u64,
        limit: SensitivityTier,
        capacity: usize,
        resolve: bool,
    ) -> HistoryMatches {
        if b.history.docs.is_empty() {
            return HistoryMatches::default();
        }
        // One bit per distinct indexed term in Hit::matched.
        let mut weights: BTreeMap<_, u32> = terms(query)
            .filter(|w| w != "s")
            .take(u64::BITS as usize)
            .map(|word| (word, 0))
            .collect();
        if weights.is_empty() {
            return HistoryMatches::default();
        }
        // Only widen explicit searches. Automatic resolution still requires a
        // lexical match and the usual ambiguity check.
        let find_files = !resolve
            && weights.keys().any(|w| {
                matches!(
                    w.as_str(),
                    "file" | "files" | "filename" | "filenames" | "path" | "paths"
                )
            })
            && file_paths(query).next().is_none();
        let mut locations = Locations::default();
        let obsolete = b.work.obsolete_sources(&b.clock);
        let mut rows = Vec::new();
        let mut length = 0u64;
        let mut total = 0u32;
        for d in b.history.docs.range(..before).map(|(_, d)| d) {
            let Some(blob) = self.blobs.get(&d.blob) else {
                continue;
            };
            if !d.eligible(blob, limit, &b.clock)
                || self.redacted_blobs.contains(&d.blob)
                || b.work.retired.contains(&d.entry.handle)
                || obsolete.contains(&d.entry.handle)
            {
                continue;
            }
            if find_files && let Ok(text) = std::str::from_utf8(&blob.bytes) {
                locations.observe(d, text);
            }
            total += 1;
            length += u64::from(d.length);
            let mut hit = false;
            for (word, df) in &mut weights {
                if d.counts.contains_key(word) {
                    *df += 1;
                    hit = true;
                }
            }
            if hit {
                rows.push((d, blob));
            }
        }
        if rows.is_empty() {
            return HistoryMatches {
                evidence: locations.evidence().take(capacity).collect(),
                revision: None,
            };
        }
        for df in weights.values_mut() {
            // Reward rare identifiers more than repeated boilerplate.
            *df = (total + 1)
                .checked_div(*df)
                .map_or(0, |ratio| (1 + ratio.ilog2()).pow(2));
        }
        let mut ranked = Vec::with_capacity(rows.len());
        for (d, blob) in rows {
            // Long documents compete on just one excerpt. Bound the length
            // penalty so an identifier buried inside a log can still win.
            let norm = 300 + (120 * u64::from(d.length) * u64::from(total) / length).min(500);
            let mut score = 0;
            let mut matched = 0u64;
            for (i, (term, &weight)) in weights.iter().enumerate() {
                if let Some(&tf) = d.counts.get(term) {
                    matched |= 1u64 << i;
                    let freq = 1000 * u64::from(tf);
                    score += u64::from(weight) * 1000 * freq / (freq + norm);
                }
            }
            let authority = match d.entry.authority {
                AuthorityTier::User => 12,
                AuthorityTier::Assistant => 8,
                _ => 10,
            };
            // The agent may explore alternatives on an explicit search. At
            // compaction an ambiguous binding can only produce recheck handles.
            let score = if resolve {
                u64::from(matched.count_ones()) * 10 + u64::from(d.entry.authority as u8)
            } else {
                score * authority
            };
            ranked.push(Hit {
                score,
                doc: d,
                blob,
                matched,
            });
        }
        ranked.sort_unstable_by_key(|hit| std::cmp::Reverse((hit.score, hit.doc.turn)));
        if resolve {
            let best = ranked[0].score;
            ranked.retain(|hit| hit.score == best);
        }
        let mut seen = BTreeSet::new();
        ranked.retain(|hit| seen.insert(hit.doc.blob));
        let ambiguous = resolve && ranked.len() > 1;
        let focus = (!resolve)
            .then(|| EvidenceQuery::new(query))
            .filter(EvidenceQuery::is_single_statement);
        let mut change = focus.as_ref().and_then(|_| prefer_revision(&mut ranked));
        let pair = change
            .as_ref()
            .map(|_| (ranked[0].doc.entry.handle, ranked[1].doc.entry.handle));
        let mut matches = ranked.into_iter().filter_map(|hit| {
            let d = hit.doc;
            if ambiguous {
                return Some(PriorEvidence {
                    handle: d.entry.handle,
                    authority: d.entry.authority,
                    text: None,
                });
            }
            let revision = change.take();
            let text = excerpt(
                std::str::from_utf8(&hit.blob.bytes).ok()?,
                &weights,
                focus.as_ref().filter(|_| hit.assistant_text()),
                revision,
            )?;
            Some(PriorEvidence {
                handle: d.entry.handle,
                authority: d.entry.authority,
                text: Some(text.to_owned()),
            })
        });
        // Retain the strongest lexical match ahead of location hints, even
        // when the query mentions files incidentally.
        let first = matches.next();
        if !locations.0.is_empty()
            && let Some(text) = first.as_ref().and_then(|p| p.text.as_deref())
        {
            for path in file_paths(text) {
                locations.0.remove(path);
            }
        }
        let evidence: Vec<_> = first
            .into_iter()
            .chain(locations.evidence())
            .chain(matches)
            .take(capacity)
            .collect();
        let revision = pair.and_then(|(new, old)| {
            let [a, b, ..] = evidence.as_slice() else {
                return None;
            };
            (a.handle == new
                && b.handle == old
                && changed_match(focus.as_ref()?, b.text.as_deref()?, a.text.as_deref()?))
            .then_some(new)
        });
        HistoryMatches { evidence, revision }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linked_edits_keep_entire_lines_without_overlapping_the_prefix() {
        let old = "Δ\r\nold\r\nΔ\r\n";
        assert_eq!(
            replacement(old, "Δ\r\n改\r\nmore\r\nΔ\r\n"),
            "改\r\nmore\r\n"
        );
        assert_eq!(replacement(old, "Δ\r\nΔ\r\n"), "");
        assert_eq!(replacement("x\nx\n", "x\ny\nx\nx\n"), "y\nx\n");
        assert_eq!(replacement("old", "new"), "new");
    }

    #[test]
    fn warning_requires_the_same_ordered_pair_in_both_changes() {
        let q = EvidenceQuery::new("red blue green yellow");
        assert!(changed_match(&q, "red blue now", "red blue later"));
        assert!(!changed_match(&q, "red blue\ngreen yellow", "blue green"));
        assert!(!changed_match(
            &q,
            "red blue\nfrom today",
            "red blue\nfrom tomorrow"
        ));
    }

    #[test]
    fn revision_requires_shared_lines_and_distinct_new_text() {
        let row = "common lines in both documents\n";
        let old = format!("{row}old\n{row}");
        let new = format!("{row}Δ now\n{row}withdrawn");
        assert_eq!(
            &new[new_lines(&old, &new).unwrap()],
            format!("Δ now\n{row}withdrawn")
        );
        assert_eq!(new_lines(&old, &format!("{row}{row}old\n")), None);
        assert_eq!(
            new_lines(
                &format!("{row}{}", "other\n".repeat(10)),
                &format!("{row}{row}{row}new\n")
            ),
            None
        );
        assert_eq!(
            new_lines(&"\n".repeat(100), &format!("{}new\n", "\n".repeat(100))),
            None
        );
    }
}
