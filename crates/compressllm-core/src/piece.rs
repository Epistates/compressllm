use std::ops::Range;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::algebra::{
    AuthorityTier, EntityId, ProvenanceConfidence, SensitivityTier, SpanMap, TrustMask,
    VersionVector,
};
use crate::error::KernelError;
use crate::types::{BlobKind, ConstraintId, HandleId, LsmLevel, PieceId, SourceSpan, TurnRole};
use crate::wire::{
    CanonicalDecode, CanonicalDecoder, CanonicalEncode, CanonicalEncoder, TenantKey, hash_piece,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedParityNote {
    pub literal: String,
    pub span: SourceSpan,
}

impl CanonicalEncode for VerifiedParityNote {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_str(&self.literal);
        self.span.encode_canonical(enc);
    }
}

impl CanonicalDecode for VerifiedParityNote {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        Ok(Self {
            literal: dec.read_str()?,
            span: SourceSpan::decode_canonical(dec)?,
        })
    }
}

/// Zero-copy view into an immutable raw blob (used in `L0`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerbatimPiece {
    pub id: PieceId,
    pub turn_seq: u64,
    pub timestamp_ns: u64,
    pub role: TurnRole,
    pub trust: AuthorityTier,
    pub sensitivity: SensitivityTier,
    pub span: SourceSpan,
    pub kind: BlobKind,
    pub handle: Option<HandleId>,
    pub entities: SmallVec<EntityId, 4>,
    /// Prompt text representation (raw slice, forward-only diff stub, or externalized handle stub).
    pub prompt_text: Arc<str>,
    pub raw_line_count: u32,
}

impl VerbatimPiece {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tenant: &TenantKey,
        turn_seq: u64,
        timestamp_ns: u64,
        role: TurnRole,
        trust: AuthorityTier,
        sensitivity: SensitivityTier,
        span: SourceSpan,
        kind: BlobKind,
        handle: Option<HandleId>,
        entities: SmallVec<EntityId, 4>,
        prompt_text: impl Into<Arc<str>>,
    ) -> Self {
        let prompt_text: Arc<str> = prompt_text.into();
        let raw_line_count = span
            .line_range
            .end
            .saturating_sub(span.line_range.start)
            .max(1);
        let mut enc = CanonicalEncoder::with_version();
        enc.write_u8(0); // Verbatim tag
        enc.write_u64(turn_seq);
        enc.write_u64(timestamp_ns);
        role.encode_canonical(&mut enc);
        trust.encode_canonical(&mut enc);
        sensitivity.encode_canonical(&mut enc);
        span.encode_canonical(&mut enc);
        kind.encode_canonical(&mut enc);
        enc.write_option(&handle);
        enc.write_slice(&entities);
        enc.write_str(&prompt_text);
        let id = hash_piece(tenant, &enc.finish());

        Self {
            id,
            turn_seq,
            timestamp_ns,
            role,
            trust,
            sensitivity,
            span,
            kind,
            handle,
            entities,
            prompt_text,
            raw_line_count,
        }
    }
}

/// Derived/compacted piece with exact substring provenance and bounded generation depth.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactedPiece {
    pub id: PieceId,
    pub level: LsmLevel,
    /// Strictly bounded: `L1` has `generation = 1` (or `0` for Tier 0), `L2` has `<= 2`, `L3` MUST be `0` (extractive).
    pub generation: u8,
    pub turn_range: Range<u64>,
    pub timestamp_range: (u64, u64),
    pub text: Arc<str>,
    pub span_map: SpanMap,
    pub parents: SmallVec<PieceId, 4>,
    pub deps: VersionVector,
    pub entities: SmallVec<EntityId, 4>,
    pub trust_mask: TrustMask,
    pub sensitivity: SensitivityTier,
    pub ecc_parity: Vec<VerifiedParityNote>,
    /// Distinguishes an emergency synchronous Tier 0 roll so late Tier 1 can upgrade cleanly.
    pub is_tier0_emergency: bool,
}

impl CompactedPiece {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tenant: &TenantKey,
        level: LsmLevel,
        generation: u8,
        turn_range: Range<u64>,
        timestamp_range: (u64, u64),
        text: impl Into<Arc<str>>,
        span_map: SpanMap,
        parents: SmallVec<PieceId, 4>,
        deps: VersionVector,
        entities: SmallVec<EntityId, 4>,
        trust_mask: TrustMask,
        sensitivity: SensitivityTier,
        ecc_parity: Vec<VerifiedParityNote>,
        is_tier0_emergency: bool,
    ) -> Result<Self, KernelError> {
        match level {
            LsmLevel::L1 | LsmLevel::L2 => {
                if generation > 2 {
                    return Err(KernelError::GenerationDepthExceeded {
                        level: level.as_str().into(),
                        generation,
                    });
                }
            }
            LsmLevel::L3 => {
                if generation != 0 {
                    return Err(KernelError::GenerationDepthExceeded {
                        level: level.as_str().into(),
                        generation,
                    });
                }
            }
            LsmLevel::L0 | LsmLevel::LPin => {
                return Err(KernelError::InvariantViolation(format!(
                    "CompactedPiece cannot occupy level {}",
                    level.as_str()
                )));
            }
        }
        if parents.is_empty() {
            return Err(KernelError::LineageViolation(
                "CompactedPiece must record non-empty parent PieceIds".into(),
            ));
        }
        if span_map.entries.is_empty() {
            return Err(KernelError::LineageViolation(
                "CompactedPiece must have non-empty SpanMap".into(),
            ));
        }
        if turn_range.start > turn_range.end {
            return Err(KernelError::InvalidSpan(format!(
                "inverted turn_range {}..{}",
                turn_range.start, turn_range.end
            )));
        }

        let text: Arc<str> = text.into();
        let mut enc = CanonicalEncoder::with_version();
        enc.write_u8(1); // Compacted tag
        level.encode_canonical(&mut enc);
        enc.write_u8(generation);
        enc.write_u64(turn_range.start);
        enc.write_u64(turn_range.end);
        enc.write_u64(timestamp_range.0);
        enc.write_u64(timestamp_range.1);
        enc.write_str(&text);
        span_map.encode_canonical(&mut enc);
        enc.write_slice(&parents);
        deps.encode_canonical(&mut enc);
        enc.write_slice(&entities);
        trust_mask.encode_canonical(&mut enc);
        sensitivity.encode_canonical(&mut enc);
        enc.write_slice(&ecc_parity);
        enc.write_bool(is_tier0_emergency);
        let id = hash_piece(tenant, &enc.finish());

        Ok(Self {
            id,
            level,
            generation,
            turn_range,
            timestamp_range,
            text,
            span_map,
            parents,
            deps,
            entities,
            trust_mask,
            sensitivity,
            ecc_parity,
            is_tier0_emergency,
        })
    }

    /// Per-generation multiplicative fidelity factor in basis points (`7_500` = 0.75).
    pub const PER_GEN_FIDELITY_BPS: u32 = 7_500;

    /// Effective reconstruction fidelity in basis points (`0..=10_000`).
    ///
    /// Starts at `10_000` for `generation == 0` extractive/verbatim pieces, multiplies by
    /// [`Self::PER_GEN_FIDELITY_BPS`] per LLM rewrite generation, and applies a penalty
    /// proportional to the fraction of `ProvenanceConfidence::EpochFallback` entries in
    /// `span_map`.
    pub fn effective_fidelity_bps(&self) -> u32 {
        let mut fidelity: u64 = 10_000;
        for _ in 0..self.generation {
            fidelity = fidelity.saturating_mul(u64::from(Self::PER_GEN_FIDELITY_BPS)) / 10_000;
        }
        let total = self.span_map.entries.len();
        if total > 0 {
            let fallback_count = self
                .span_map
                .entries
                .iter()
                .filter(|e| e.confidence == ProvenanceConfidence::EpochFallback)
                .count();
            if fallback_count > 0 {
                // Up to a 50% penalty when 100% of entries fall back to epoch alignment.
                let fallback_bps = (fallback_count as u64).saturating_mul(10_000) / (total as u64);
                let penalty_mult_bps = 10_000u64.saturating_sub(fallback_bps / 2);
                fidelity = fidelity.saturating_mul(penalty_mult_bps) / 10_000;
            }
        }
        u32::try_from(fidelity.min(10_000)).unwrap_or(10_000)
    }

    /// Cumulative tree-reconstruction resistance in integer millis (`sum_{d=1..=gen} λ^{-2d}`),
    /// where `λ = PER_GEN_FIDELITY_BPS / 10_000`. Returns `0` for verbatim / gen-0 extractive.
    pub fn cumulative_resistance_milli(&self) -> u64 {
        if self.generation == 0 {
            return 0;
        }
        fn gcd(mut a: u128, mut b: u128) -> u128 {
            while b != 0 {
                let t = a % b;
                a = b;
                b = t;
            }
            a
        }
        let base_num = 10_000u128 * 10_000u128;
        let base_den =
            u128::from(Self::PER_GEN_FIDELITY_BPS) * u128::from(Self::PER_GEN_FIDELITY_BPS);
        let g = gcd(base_num, base_den);
        let step_num = base_num / g;
        let step_den = base_den / g;

        let mut total_milli: u128 = 0;
        let mut num: u128 = 1;
        let mut den: u128 = 1;
        for _ in 1..=self.generation {
            num = num.saturating_mul(step_num);
            den = den.saturating_mul(step_den);
            let term = num.saturating_mul(1_000) / den.max(1);
            total_milli = total_milli.saturating_add(term);
        }
        u64::try_from(total_milli).unwrap_or(u64::MAX)
    }
}

/// Non-lossy pinned constraint belonging strictly to the High-Integrity Track (`L-Pin`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstraintPiece {
    pub id: PieceId,
    pub constraint_id: ConstraintId,
    pub text: Arc<str>,
    pub authority: AuthorityTier,
    pub trust_mask: TrustMask,
    pub sensitivity: SensitivityTier,
    pub span: SourceSpan,
    pub created_turn: u64,
    pub timestamp_ns: u64,
    pub superseded_by: Option<ConstraintId>,
}

impl ConstraintPiece {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tenant: &TenantKey,
        constraint_id: ConstraintId,
        text: impl Into<Arc<str>>,
        authority: AuthorityTier,
        trust_mask: TrustMask,
        sensitivity: SensitivityTier,
        span: SourceSpan,
        created_turn: u64,
        timestamp_ns: u64,
    ) -> Result<Self, KernelError> {
        if !authority.is_high_integrity() || !trust_mask.is_high_integrity() {
            return Err(KernelError::AuthorityViolation(
                "ConstraintPiece requires strictly System or User authority".into(),
            ));
        }

        let text: Arc<str> = text.into();
        let mut enc = CanonicalEncoder::with_version();
        enc.write_u8(2); // Constraint tag
        constraint_id.encode_canonical(&mut enc);
        enc.write_str(&text);
        authority.encode_canonical(&mut enc);
        trust_mask.encode_canonical(&mut enc);
        sensitivity.encode_canonical(&mut enc);
        span.encode_canonical(&mut enc);
        enc.write_u64(created_turn);
        enc.write_u64(timestamp_ns);
        let id = hash_piece(tenant, &enc.finish());

        Ok(Self {
            id,
            constraint_id,
            text,
            authority,
            trust_mask,
            sensitivity,
            span,
            created_turn,
            timestamp_ns,
            superseded_by: None,
        })
    }
}

/// Leaf item inside the persistent Merkle Piece-Tree (`SumTree`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Piece {
    Verbatim(VerbatimPiece),
    Compacted(CompactedPiece),
    PinnedConstraint(ConstraintPiece),
}

impl Piece {
    pub fn id(&self) -> PieceId {
        match self {
            Self::Verbatim(p) => p.id,
            Self::Compacted(p) => p.id,
            Self::PinnedConstraint(p) => p.id,
        }
    }

    pub fn level(&self) -> LsmLevel {
        match self {
            Self::Verbatim(_) => LsmLevel::L0,
            Self::Compacted(p) => p.level,
            Self::PinnedConstraint(_) => LsmLevel::LPin,
        }
    }

    pub fn byte_len(&self) -> u64 {
        match self {
            Self::Verbatim(p) => p.prompt_text.len() as u64,
            Self::Compacted(p) => p.text.len() as u64,
            Self::PinnedConstraint(p) => p.text.len() as u64,
        }
    }

    pub fn line_count(&self) -> u64 {
        match self {
            Self::Verbatim(p) => u64::from(p.raw_line_count),
            Self::Compacted(p) => p.text.lines().count().max(1) as u64,
            Self::PinnedConstraint(p) => p.text.lines().count().max(1) as u64,
        }
    }

    pub fn time_range(&self) -> (u64, u64) {
        match self {
            Self::Verbatim(p) => (p.timestamp_ns, p.timestamp_ns),
            Self::Compacted(p) => p.timestamp_range,
            Self::PinnedConstraint(p) => (p.timestamp_ns, p.timestamp_ns),
        }
    }

    pub fn trust_mask(&self) -> TrustMask {
        match self {
            Self::Verbatim(p) => TrustMask::from_tier(p.trust),
            Self::Compacted(p) => p.trust_mask,
            Self::PinnedConstraint(p) => p.trust_mask,
        }
    }

    pub fn sensitivity(&self) -> SensitivityTier {
        match self {
            Self::Verbatim(p) => p.sensitivity,
            Self::Compacted(p) => p.sensitivity,
            Self::PinnedConstraint(p) => p.sensitivity,
        }
    }

    pub fn entities(&self) -> &[EntityId] {
        match self {
            Self::Verbatim(p) => &p.entities,
            Self::Compacted(p) => &p.entities,
            Self::PinnedConstraint(_) => &[],
        }
    }

    pub fn render_text(&self) -> String {
        match self {
            Self::Verbatim(p) => p.prompt_text.to_string(),
            Self::Compacted(p) => {
                if p.ecc_parity.is_empty() {
                    p.text.to_string()
                } else {
                    let mut out = p.text.to_string();
                    for note in &p.ecc_parity {
                        out.push_str("\n[parity: ");
                        out.push_str(&note.literal);
                        out.push(']');
                    }
                    out
                }
            }
            Self::PinnedConstraint(p) => p.text.to_string(),
        }
    }

    pub fn all_source_spans(&self) -> Vec<SourceSpan> {
        match self {
            Self::Verbatim(p) => vec![p.span.clone()],
            Self::Compacted(p) => p.span_map.all_sources(),
            Self::PinnedConstraint(p) => vec![p.span.clone()],
        }
    }

    pub fn turn_range(&self) -> Range<u64> {
        match self {
            Self::Verbatim(p) => p.turn_seq..(p.turn_seq + 1),
            Self::Compacted(p) => p.turn_range.clone(),
            Self::PinnedConstraint(p) => p.created_turn..(p.created_turn + 1),
        }
    }

    pub fn generation(&self) -> u8 {
        match self {
            Self::Verbatim(_) | Self::PinnedConstraint(_) => 0,
            Self::Compacted(p) => p.generation,
        }
    }
}
