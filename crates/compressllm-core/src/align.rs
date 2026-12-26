use std::collections::BTreeSet;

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

    fn best_overlap_match(&self, claim: &str, atoms: &[TaggedAtom]) -> Option<Vec<usize>> {
        let claim_tokens = extract_keywords(claim);
        if claim_tokens.is_empty() {
            return None;
        }
        let mut best_score = 0u32;
        let mut best_idx = None;
        for (idx, atom) in atoms.iter().enumerate() {
            let atom_tokens = extract_keywords(&atom.atom.text);
            if atom_tokens.is_empty() {
                continue;
            }
            let hits = claim_tokens
                .iter()
                .filter(|t| atom_tokens.contains(*t))
                .count() as u32;
            let score_bps = hits.saturating_mul(10_000) / (claim_tokens.len() as u32);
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

fn extract_keywords(text: &str) -> BTreeSet<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != ':' && c != '.')
        .filter(|w| w.len() >= 3)
        .map(|w| w.to_ascii_lowercase())
        .collect()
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
