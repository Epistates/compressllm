use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::algebra::{
    EntityId, ProvenanceConfidence, SensitivityTier, SpanMap, SpanMapping, VersionVector,
};
use crate::error::KernelError;
use crate::segment::LogicalAtom;
use crate::types::{BlobKind, BranchId, HandleTable, SourceSpan};

/// Logical atom tagged with deterministic `[1..=n]` local citation ID prior to ML compaction.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaggedAtom {
    pub tag_index: u32,
    /// Bound by the host at ingest. Source text cannot promote its own authority.
    pub authority: crate::AuthorityTier,
    pub atom: LogicalAtom,
    pub raw_tokens: u32,
    pub kind: BlobKind,
    pub entities: SmallVec<EntityId, 4>,
    pub deps: VersionVector,
}

pub fn format_tagged_atoms(atoms: &[TaggedAtom]) -> String {
    let mut out = String::new();
    for (idx, item) in atoms.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push('[');
        out.push_str(&item.tag_index.to_string());
        out.push_str("] ");
        out.push_str(item.atom.text.trim_end());
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlignedSummary {
    pub text: String,
    pub span_map: SpanMap,
    pub needs_ecc_review: bool,
    pub has_epoch_fallback: bool,
}

/// Deterministic 3-step substring aligner eliminating fabricated handles and hallucinated narrow spans.
#[derive(Clone, Debug)]
pub struct SpanAligner {
    pub overlap_threshold_bps: u32,
}

impl Default for SpanAligner {
    fn default() -> Self {
        Self {
            overlap_threshold_bps: 2_500, // 25% query token recall threshold
        }
    }
}

impl SpanAligner {
    #[allow(clippy::too_many_arguments)]
    pub fn align(
        &self,
        draft_text: &str,
        atoms: &[TaggedAtom],
        branch_id: BranchId,
        handle_table: &mut HandleTable,
        sensitivity: SensitivityTier,
        created_turn: u64,
        page_token_limit: u32,
    ) -> Result<AlignedSummary, KernelError> {
        if atoms.is_empty() {
            return Err(KernelError::LineageViolation(
                "cannot align summary against zero source atoms".into(),
            ));
        }
        let trimmed = draft_text.trim();
        if trimmed.is_empty() {
            return Err(KernelError::InvalidRebaseLineage(
                "compactor emitted empty summary draft".into(),
            ));
        }

        let mut rendered_lines = Vec::new();
        let mut mappings = Vec::new();
        let mut byte_cursor = 0u32;
        let mut needs_ecc_review = false;
        let mut has_epoch_fallback = false;

        let claims: Vec<&str> = trimmed
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();

        for (i, raw_claim) in claims.iter().enumerate() {
            if i > 0 {
                byte_cursor = byte_cursor.saturating_add(1); // '\n'
            }

            let (clean_claim, cited_indices) = extract_and_strip_tags(raw_claim, atoms.len());

            let (chosen_indices, confidence) = if !cited_indices.is_empty() {
                (cited_indices, ProvenanceConfidence::ExactCitation)
            } else if let Some(matched) = self.best_overlap_match(&clean_claim, atoms) {
                (matched, ProvenanceConfidence::HighOverlapAligner)
            } else {
                // Honest fallback: bind to the enclosing epoch's full atom range instead of fabricating narrow spans.
                needs_ecc_review = true;
                has_epoch_fallback = true;
                (
                    (0..atoms.len()).collect(),
                    ProvenanceConfidence::EpochFallback,
                )
            };

            let mut sources: SmallVec<SourceSpan, 2> = SmallVec::new();
            let mut raw_total_tokens = 0u32;
            let mut dominant_kind = atoms[chosen_indices[0]].kind.clone();
            for &idx in &chosen_indices {
                let ta = &atoms[idx];
                sources.push(ta.atom.span.clone());
                raw_total_tokens = raw_total_tokens.saturating_add(ta.raw_tokens.max(1));
                if matches!(ta.kind, BlobKind::LogOutput) {
                    dominant_kind = BlobKind::LogOutput;
                }
            }

            let handle = handle_table.mint(
                branch_id,
                sources.clone(),
                dominant_kind.clone(),
                raw_total_tokens,
                sensitivity,
                created_turn,
            )?;

            let rendered_handle = handle.format_rendered(
                raw_total_tokens,
                page_token_limit,
                dominant_kind.short_glyph(),
            );

            let claim_body = if clean_claim.is_empty() {
                "Compacted epoch step"
            } else {
                clean_claim.as_str()
            };
            let full_line = format!("{claim_body} {rendered_handle}");
            let start = byte_cursor;
            let len_u32 = u32::try_from(full_line.len()).unwrap_or(u32::MAX);
            let end = start.saturating_add(len_u32);
            byte_cursor = end;

            mappings.push(SpanMapping {
                local_range: start..end,
                handle,
                sources,
                raw_total_tokens,
                confidence,
            });
            rendered_lines.push(full_line);
        }

        let text = rendered_lines.join("\n");
        let span_map = SpanMap::new(mappings)?;
        Ok(AlignedSummary {
            text,
            span_map,
            needs_ecc_review,
            has_epoch_fallback,
        })
    }

    /// Scores `claim` against `candidate` in basis points (`0..=10_000`) using a hybrid of:
    /// (a) multiscale character 3-gram / 5-gram and token 1-gram / 2-gram L1 histogram similarity, and
    /// (b) ordered LCS / banded-shift token bonus.
    pub fn similarity_bps(&self, claim: &str, candidate: &str) -> u32 {
        let claim_norm = normalize_text(claim);
        let cand_norm = normalize_text(candidate);
        if claim_norm.is_empty() || cand_norm.is_empty() {
            return 0;
        }
        let claim_tokens = extract_subtokens(claim);
        let cand_tokens = extract_subtokens(candidate);
        if claim_tokens.is_empty() || cand_tokens.is_empty() {
            return 0;
        }

        let claim_tok1 = histogram_unigrams(&claim_tokens);
        let cand_tok1 = histogram_unigrams(&cand_tokens);
        let tok1_sim = l1_histogram_similarity(&claim_tok1, &cand_tok1);

        let claim_tok2 = histogram_bigrams(&claim_tokens);
        let cand_tok2 = histogram_bigrams(&cand_tokens);
        let has_tok2 = !claim_tok2.is_empty() && !cand_tok2.is_empty();
        let tok2_sim = if has_tok2 {
            l1_histogram_similarity(&claim_tok2, &cand_tok2)
        } else {
            0
        };

        let claim_c3 = char_ngram_histogram(&claim_norm, 3);
        let cand_c3 = char_ngram_histogram(&cand_norm, 3);
        let c3_sim = l1_histogram_similarity(&claim_c3, &cand_c3);

        let claim_c5 = char_ngram_histogram(&claim_norm, 5);
        let cand_c5 = char_ngram_histogram(&cand_norm, 5);
        let has_c5 = !claim_c5.is_empty() && !cand_c5.is_empty();
        let c5_sim = if has_c5 {
            l1_histogram_similarity(&claim_c5, &cand_c5)
        } else {
            0
        };

        // Multiscale L1 histogram combination (weights sum to 10_000).
        let (w_t1, w_t2, w_c3, w_c5) = match (has_tok2, has_c5) {
            (true, true) => (3_500u64, 1_500, 3_000, 2_000),
            (true, false) => (4_000, 2_000, 4_000, 0),
            (false, true) => (4_500, 0, 3_500, 2_000),
            (false, false) => (5_500, 0, 4_500, 0),
        };
        let multiscale_l1_bps = (w_t1 * u64::from(tok1_sim)
            + w_t2 * u64::from(tok2_sim)
            + w_c3 * u64::from(c3_sim)
            + w_c5 * u64::from(c5_sim))
            / 10_000;

        // Ordered LCS + banded-shift token bonus (0..=10_000).
        let lcs_bps = ordered_lcs_bps(&claim_tokens, &cand_tokens);
        let banded_bps = banded_shift_bps(&claim_tokens, &cand_tokens, 3);
        let order_bps = (7u64 * u64::from(lcs_bps) + 3u64 * u64::from(banded_bps)) / 10;

        // Hybrid blend: 75% multiscale L1 histogram + 25% ordered LCS / banded-shift bonus.
        let combined = (75 * multiscale_l1_bps + 25 * order_bps) / 100;
        u32::try_from(combined.min(10_000)).unwrap_or(10_000)
    }

    fn best_overlap_match(&self, claim: &str, atoms: &[TaggedAtom]) -> Option<Vec<usize>> {
        if extract_subtokens(claim).is_empty() {
            return None;
        }
        let mut best_score = 0u32;
        let mut best_idx = None;
        for (idx, atom) in atoms.iter().enumerate() {
            let score_bps = self.similarity_bps(claim, &atom.atom.text);
            if score_bps > best_score {
                best_score = score_bps;
                best_idx = Some(idx);
            }
        }
        if best_score >= self.overlap_threshold_bps {
            best_idx.map(|i| vec![i])
        } else {
            None
        }
    }
}

const MAX_LCS_TOKENS: usize = 64;

fn normalize_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last_space = true;
    for ch in text.chars() {
        for lower in ch.to_lowercase() {
            if lower.is_alphanumeric() || lower == '_' || lower == '.' || lower == ':' {
                out.push(lower);
                last_space = false;
            } else if !last_space {
                out.push(' ');
                last_space = true;
            }
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Extracts lowercase tokens AND splits compound identifiers on `_` and camelCase boundaries
/// so code renames (e.g. `validate_jwt_token` vs `validateJwt`) share rich token signal.
fn extract_subtokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    for chunk in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if chunk.is_empty() {
            continue;
        }
        let mut current = String::new();
        let mut prev_is_lower_or_digit = false;
        for ch in chunk.chars() {
            if ch == '_' {
                push_subtoken(&mut tokens, &mut current);
                prev_is_lower_or_digit = false;
                continue;
            }
            if ch.is_uppercase() && prev_is_lower_or_digit && !current.is_empty() {
                push_subtoken(&mut tokens, &mut current);
            }
            for lower in ch.to_lowercase() {
                current.push(lower);
            }
            prev_is_lower_or_digit = ch.is_lowercase() || ch.is_ascii_digit();
        }
        push_subtoken(&mut tokens, &mut current);
    }
    tokens
}

fn push_subtoken(out: &mut Vec<String>, buf: &mut String) {
    if buf.chars().count() >= 2 && !is_align_stopword(buf) {
        out.push(std::mem::take(buf));
    } else {
        buf.clear();
    }
}

fn is_align_stopword(token: &str) -> bool {
    matches!(
        token,
        "the"
            | "and"
            | "for"
            | "with"
            | "from"
            | "that"
            | "this"
            | "into"
            | "onto"
            | "was"
            | "are"
            | "has"
            | "had"
            | "have"
            | "in"
            | "on"
            | "at"
            | "to"
            | "of"
            | "by"
            | "is"
            | "as"
            | "an"
            | "or"
    )
}

fn histogram_unigrams(tokens: &[String]) -> BTreeMap<&str, u32> {
    let mut map = BTreeMap::new();
    for t in tokens {
        *map.entry(t.as_str()).or_insert(0) += 1;
    }
    map
}

fn histogram_bigrams(tokens: &[String]) -> BTreeMap<(&str, &str), u32> {
    let mut map = BTreeMap::new();
    for w in tokens.windows(2) {
        *map.entry((w[0].as_str(), w[1].as_str())).or_insert(0) += 1;
    }
    map
}

fn char_ngram_histogram(norm: &str, n: usize) -> BTreeMap<String, u32> {
    let chars: Vec<char> = norm.chars().collect();
    if chars.len() < n {
        return BTreeMap::new();
    }
    let mut map = BTreeMap::new();
    for w in chars.windows(n) {
        let gram: String = w.iter().collect();
        *map.entry(gram).or_insert(0) += 1;
    }
    map
}

/// Computes recall-weighted L1 histogram similarity in basis points (`0..=10_000`):
/// `0.75 * containment(claim in cand) + 0.25 * dice_l1(claim, cand)`.
fn l1_histogram_similarity<K: Ord>(claim: &BTreeMap<K, u32>, cand: &BTreeMap<K, u32>) -> u32 {
    if claim.is_empty() || cand.is_empty() {
        return 0;
    }
    let claim_mass: u64 = claim.values().map(|&v| u64::from(v)).sum();
    let cand_mass: u64 = cand.values().map(|&v| u64::from(v)).sum();
    if claim_mass == 0 || cand_mass == 0 {
        return 0;
    }
    let mut intersection = 0u64;
    for (k, &cv) in claim {
        if let Some(&av) = cand.get(k) {
            intersection = intersection.saturating_add(u64::from(cv.min(av)));
        }
    }
    let containment_bps = intersection.saturating_mul(10_000) / claim_mass;
    let dice_bps = intersection.saturating_mul(20_000) / (claim_mass + cand_mass);
    let blended = (75 * containment_bps + 25 * dice_bps) / 100;
    u32::try_from(blended.min(10_000)).unwrap_or(10_000)
}

/// Ordered token Longest Common Subsequence normalized by claim length (`0..=10_000`).
fn ordered_lcs_bps(claim: &[String], cand: &[String]) -> u32 {
    let m = claim.len().min(MAX_LCS_TOKENS);
    let n = cand.len().min(MAX_LCS_TOKENS);
    if m == 0 || n == 0 {
        return 0;
    }
    let mut prev = vec![0u16; n + 1];
    let mut curr = vec![0u16; n + 1];
    for c_tok in &claim[..m] {
        curr[0] = 0;
        for (j, a_tok) in cand[..n].iter().enumerate() {
            curr[j + 1] = if c_tok == a_tok {
                prev[j].saturating_add(1)
            } else {
                prev[j + 1].max(curr[j])
            };
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    let lcs = u64::from(prev[n]);
    u32::try_from((lcs.saturating_mul(10_000) / (m as u64)).min(10_000)).unwrap_or(10_000)
}

/// Banded-shift token match bonus: rewards claim tokens aligned near a consistent offset in `cand`.
fn banded_shift_bps(claim: &[String], cand: &[String], band: usize) -> u32 {
    let m = claim.len().min(MAX_LCS_TOKENS);
    let n = cand.len().min(MAX_LCS_TOKENS);
    if m == 0 || n == 0 {
        return 0;
    }
    // Estimate dominant offset via shift histogram (j - i).
    let mut shift_counts: BTreeMap<isize, u32> = BTreeMap::new();
    for (i, c_tok) in claim[..m].iter().enumerate() {
        for (j, a_tok) in cand[..n].iter().enumerate() {
            if c_tok == a_tok {
                let shift = j as isize - i as isize;
                *shift_counts.entry(shift).or_insert(0) += 1;
            }
        }
    }
    let Some((&best_shift, _)) = shift_counts.iter().max_by_key(|(_, count)| **count) else {
        return 0;
    };
    let mut matched = 0u64;
    let band_i = band as isize;
    for (i, c_tok) in claim[..m].iter().enumerate() {
        let expected = i as isize + best_shift;
        let lo = (expected - band_i).max(0) as usize;
        let hi = (expected + band_i).min((n - 1) as isize).max(-1);
        if hi < lo as isize {
            continue;
        }
        let hi_u = hi as usize;
        if cand[lo..=hi_u].iter().any(|a_tok| a_tok == c_tok) {
            matched += 1;
        }
    }
    u32::try_from((matched.saturating_mul(10_000) / (m as u64)).min(10_000)).unwrap_or(10_000)
}

/// Parses bracketed numeric citations (`[1]`, `[1..3]`, `[1, 2]`), validates against `1..=atom_count`,
/// drops out-of-range/malformed citation tags, and preserves non-citation bracket text cleanly.
fn extract_and_strip_tags(raw: &str, atom_count: usize) -> (String, Vec<usize>) {
    let mut cited = BTreeSet::new();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0usize;
    let bytes = raw.as_bytes();

    while i < bytes.len() {
        if bytes[i] == b'['
            && let Some(rel_close) = raw[i + 1..].find(']')
        {
            let inner = &raw[i + 1..i + 1 + rel_close];
            if let Some(parsed) = parse_citation_spec(inner, atom_count) {
                for idx in parsed {
                    cited.insert(idx);
                }
                i += rel_close + 2;
                continue;
            } else if looks_like_malformed_numeric_tag(inner) {
                // Strip adversarial/dangling citation tag `[999]` or `[5..2]` cleanly.
                i += rel_close + 2;
                continue;
            }
        }
        let ch = raw[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }

    let cleaned = out.split_whitespace().collect::<Vec<_>>().join(" ");
    (cleaned, cited.into_iter().collect())
}

fn looks_like_malformed_numeric_tag(inner: &str) -> bool {
    let t = inner.trim();
    !t.is_empty()
        && t.chars()
            .all(|c| c.is_ascii_digit() || c == '.' || c == ',' || c == '-' || c.is_whitespace())
}

fn parse_citation_spec(inner: &str, atom_count: usize) -> Option<Vec<usize>> {
    let trimmed = inner.trim();
    if trimmed.is_empty() || !looks_like_malformed_numeric_tag(trimmed) {
        return None;
    }

    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        if let Some((a_str, b_str)) = p.split_once("..") {
            let a = a_str.trim().parse::<usize>().ok()?;
            let b = b_str.trim().parse::<usize>().ok()?;
            if a == 0 || b == 0 || a > b || b > atom_count {
                return None;
            }
            for x in a..=b {
                out.push(x - 1);
            }
        } else {
            let a = p.parse::<usize>().ok()?;
            if a == 0 || a > atom_count {
                return None;
            }
            out.push(a - 1);
        }
    }

    if out.is_empty() { None } else { Some(out) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::VersionVector;
    use crate::types::{AtomId, BlobId};

    fn dummy_atom(idx: u32, text: &str) -> TaggedAtom {
        let len = text.len() as u64;
        TaggedAtom {
            tag_index: idx,
            authority: crate::AuthorityTier::ToolOutput,
            atom: LogicalAtom {
                atom_id: AtomId(u64::from(idx)),
                span: SourceSpan::new(
                    BlobId([idx as u8; 32]),
                    0..len,
                    1..2,
                    Some(AtomId(u64::from(idx))),
                )
                .unwrap(),
                text: text.to_owned(),
                label: None,
            },
            raw_tokens: 20,
            kind: BlobKind::TurnText,
            entities: SmallVec::new(),
            deps: VersionVector::new(),
        }
    }

    #[test]
    fn aligner_strips_dangling_tags_and_uses_honest_epoch_fallback() {
        let atoms = vec![
            dummy_atom(1, "x *= 2; sleep_ms(x);"),
            dummy_atom(2, "test_retry_policy passed"),
        ];
        let mut table = HandleTable::new();
        let aligner = SpanAligner::default();

        // Abstract sentence + adversarial out-of-range citation [999]
        let aligned = aligner
            .align(
                "Implemented exponential backoff [999]\nVerified retry loop [1..2]",
                &atoms,
                BranchId::MAIN,
                &mut table,
                SensitivityTier::Internal,
                5,
                1200,
            )
            .unwrap();

        assert!(!aligned.text.contains("[999]"));
        assert!(aligned.text.contains("[#1]"));
        assert!(aligned.text.contains("[#2]"));
        assert_eq!(
            aligned.span_map.entries[0].confidence,
            ProvenanceConfidence::EpochFallback
        );
        assert_eq!(
            aligned.span_map.entries[1].confidence,
            ProvenanceConfidence::ExactCitation
        );
        assert!(aligned.has_epoch_fallback);
        assert!(aligned.needs_ecc_review);
    }
}
