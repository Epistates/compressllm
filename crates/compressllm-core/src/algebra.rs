use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Range;

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use crate::error::KernelError;
use crate::types::{HandleId, PieceId, SourceSpan};
use crate::wire::{CanonicalDecode, CanonicalDecoder, CanonicalEncode, CanonicalEncoder};

/// Generalized tracked entity identity across code resources, symbols, and structured fact slots.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EntityId {
    Resource(String),
    Symbol { resource: String, symbol: String },
    FactSlot(String),
}

impl EntityId {
    /// Returns a deterministic 2-bit probe mask in a 128-bit bloom filter for `SumTree` pruning.
    pub fn bloom_bit(&self) -> u128 {
        let bytes = self.to_canonical_bytes();
        let digest = blake3::hash(&bytes);
        let b = digest.as_bytes();
        let bit1 = u32::from(b[0] & 0x7f);
        let bit2 = u32::from(b[1] & 0x7f);
        (1u128 << bit1) | (1u128 << bit2)
    }

    pub fn label(&self) -> String {
        match self {
            Self::Resource(uri) => uri.clone(),
            Self::Symbol { resource, symbol } => format!("{resource}::{symbol}"),
            Self::FactSlot(slot) => format!("slot:{slot}"),
        }
    }
}

impl CanonicalEncode for EntityId {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        match self {
            Self::Resource(uri) => {
                enc.write_u8(0);
                enc.write_str(uri);
            }
            Self::Symbol { resource, symbol } => {
                enc.write_u8(1);
                enc.write_str(resource);
                enc.write_str(symbol);
            }
            Self::FactSlot(slot) => {
                enc.write_u8(2);
                enc.write_str(slot);
            }
        }
    }
}

impl CanonicalDecode for EntityId {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        match dec.read_u8()? {
            0 => Ok(Self::Resource(dec.read_str()?)),
            1 => Ok(Self::Symbol {
                resource: dec.read_str()?,
                symbol: dec.read_str()?,
            }),
            2 => Ok(Self::FactSlot(dec.read_str()?)),
            other => Err(KernelError::WireDecodeError(format!(
                "invalid EntityId tag {other}"
            ))),
        }
    }
}

mod entity_map_serde {
    use super::*;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S>(map: &BTreeMap<EntityId, u64>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let entries: Vec<(&EntityId, &u64)> = map.iter().collect();
        entries.serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<BTreeMap<EntityId, u64>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let entries = Vec::<(EntityId, u64)>::deserialize(deserializer)?;
        Ok(entries.into_iter().collect())
    }
}

/// Salsa-style dependency read-set mapping `EntityId -> version`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct VersionVector(#[serde(with = "entity_map_serde")] pub BTreeMap<EntityId, u64>);

impl VersionVector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_max(&mut self, entity: EntityId, version: u64) {
        self.0
            .entry(entity)
            .and_modify(|v| {
                if version > *v {
                    *v = version;
                }
            })
            .or_insert(version);
    }

    pub fn join(&self, other: &Self) -> Self {
        let mut out = self.0.clone();
        for (k, &v) in &other.0 {
            out.entry(k.clone())
                .and_modify(|cur| {
                    if v > *cur {
                        *cur = v;
                    }
                })
                .or_insert(v);
        }
        Self(out)
    }

    pub fn stale_entities_against(&self, clock: &StateClock) -> BTreeSet<EntityId> {
        let mut stale = BTreeSet::new();
        for (entity, &recorded_ver) in &self.0 {
            if clock.get(entity) > recorded_ver {
                stale.insert(entity.clone());
            }
        }
        stale
    }
}

impl CanonicalEncode for VersionVector {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_btree_map(&self.0);
    }
}

impl CanonicalDecode for VersionVector {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        Ok(Self(dec.read_btree_map()?))
    }
}

/// Global/branch monotonic entity clock driving lazy staleness evaluation.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateClock(#[serde(with = "entity_map_serde")] pub BTreeMap<EntityId, u64>);

impl StateClock {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, entity: &EntityId) -> u64 {
        self.0.get(entity).copied().unwrap_or(0)
    }

    pub fn bump(&mut self, entity: EntityId) -> u64 {
        let entry = self.0.entry(entity).or_insert(0);
        *entry = entry.saturating_add(1);
        *entry
    }

    pub fn merge(&mut self, other: &Self) {
        for (entity, &ver) in &other.0 {
            self.0
                .entry(entity.clone())
                .and_modify(|cur| {
                    if ver > *cur {
                        *cur = ver;
                    }
                })
                .or_insert(ver);
        }
    }
}

/// 5-point Lazy Staleness Semilattice:
/// `Fresh < PartiallyStale(delta_deps) < Superseded(ref) < Contradicted(ref) < Revoked`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum StalenessState {
    Fresh,
    PartiallyStale(BTreeSet<EntityId>),
    Superseded(PieceId),
    Contradicted(PieceId),
    Revoked,
}

impl StalenessState {
    fn rank(&self) -> u8 {
        match self {
            Self::Fresh => 0,
            Self::PartiallyStale(_) => 1,
            Self::Superseded(_) => 2,
            Self::Contradicted(_) => 3,
            Self::Revoked => 4,
        }
    }

    /// Commutative, associative, idempotent join on the staleness semilattice.
    pub fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Revoked, _) | (_, Self::Revoked) => Self::Revoked,
            (Self::Contradicted(a), Self::Contradicted(b)) => Self::Contradicted(*a.min(b)),
            (Self::Contradicted(a), _) | (_, Self::Contradicted(a)) => Self::Contradicted(*a),
            (Self::Superseded(a), Self::Superseded(b)) => Self::Superseded(*a.min(b)),
            (Self::Superseded(a), _) | (_, Self::Superseded(a)) => Self::Superseded(*a),
            (Self::PartiallyStale(a), Self::PartiallyStale(b)) => {
                Self::PartiallyStale(a.union(b).cloned().collect())
            }
            (Self::PartiallyStale(a), Self::Fresh) | (Self::Fresh, Self::PartiallyStale(a)) => {
                Self::PartiallyStale(a.clone())
            }
            (Self::Fresh, Self::Fresh) => Self::Fresh,
        }
    }

    pub fn is_fresh(&self) -> bool {
        matches!(self, Self::Fresh)
    }

    pub fn is_revoked(&self) -> bool {
        matches!(self, Self::Revoked)
    }

    pub fn is_stale(&self) -> bool {
        self.rank() > 0
    }
}

/// Authority trust levels ordered by descending privilege:
/// `UntrustedExternal < ToolOutput < Assistant < User < System`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AuthorityTier {
    UntrustedExternal = 0,
    ToolOutput = 1,
    Assistant = 2,
    User = 3,
    System = 4,
}

impl AuthorityTier {
    pub const fn bit(self) -> u8 {
        1u8 << (self as u8)
    }

    pub fn is_high_integrity(self) -> bool {
        matches!(self, Self::System | Self::User)
    }
}

impl CanonicalEncode for AuthorityTier {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u8(*self as u8);
    }
}

impl CanonicalDecode for AuthorityTier {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        match dec.read_u8()? {
            0 => Ok(Self::UntrustedExternal),
            1 => Ok(Self::ToolOutput),
            2 => Ok(Self::Assistant),
            3 => Ok(Self::User),
            4 => Ok(Self::System),
            other => Err(KernelError::WireDecodeError(format!(
                "invalid AuthorityTier tag {other}"
            ))),
        }
    }
}

/// Bitset of contributing `AuthorityTier`s (prevents scalar `min_trust` collapse across epochs).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct TrustMask(pub u8);

impl TrustMask {
    pub const EMPTY: Self = Self(0);
    const HIGH_INTEGRITY_MASK: u8 = AuthorityTier::System.bit() | AuthorityTier::User.bit();
    const UNTRUSTED_MASK: u8 =
        AuthorityTier::UntrustedExternal.bit() | AuthorityTier::ToolOutput.bit();

    pub const fn from_tier(tier: AuthorityTier) -> Self {
        Self(tier.bit())
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn is_high_integrity(self) -> bool {
        self.0 != 0 && (self.0 & !Self::HIGH_INTEGRITY_MASK) == 0
    }

    pub const fn contains_untrusted(self) -> bool {
        (self.0 & Self::UNTRUSTED_MASK) != 0
    }

    pub const fn contains(self, tier: AuthorityTier) -> bool {
        (self.0 & tier.bit()) != 0
    }

    pub fn lowest_tier(self) -> Option<AuthorityTier> {
        [
            AuthorityTier::UntrustedExternal,
            AuthorityTier::ToolOutput,
            AuthorityTier::Assistant,
            AuthorityTier::User,
            AuthorityTier::System,
        ]
        .into_iter()
        .find(|&tier| self.contains(tier))
    }

    pub fn highest_tier(self) -> Option<AuthorityTier> {
        [
            AuthorityTier::System,
            AuthorityTier::User,
            AuthorityTier::Assistant,
            AuthorityTier::ToolOutput,
            AuthorityTier::UntrustedExternal,
        ]
        .into_iter()
        .find(|&tier| self.contains(tier))
    }
}

impl CanonicalEncode for TrustMask {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u8(self.0);
    }
}

impl CanonicalDecode for TrustMask {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        Ok(Self(dec.read_u8()?))
    }
}

/// Orthogonal data-classification lattice governing where bytes may egress:
/// `Public < Internal < Confidential < Restricted`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SensitivityTier {
    Public = 0,
    Internal = 1,
    Confidential = 2,
    Restricted = 3,
}

impl SensitivityTier {
    pub fn join(self, other: Self) -> Self {
        self.max(other)
    }

    pub fn can_egress_to(self, stage_max: Self) -> bool {
        self <= stage_max
    }
}

impl fmt::Display for SensitivityTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Public => "Public",
            Self::Internal => "Internal",
            Self::Confidential => "Confidential",
            Self::Restricted => "Restricted",
        };
        f.write_str(s)
    }
}

impl CanonicalEncode for SensitivityTier {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u8(*self as u8);
    }
}

impl CanonicalDecode for SensitivityTier {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        match dec.read_u8()? {
            0 => Ok(Self::Public),
            1 => Ok(Self::Internal),
            2 => Ok(Self::Confidential),
            3 => Ok(Self::Restricted),
            other => Err(KernelError::WireDecodeError(format!(
                "invalid SensitivityTier tag {other}"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ProvenanceConfidence {
    ExactCitation = 0,
    HighOverlapAligner = 1,
    EpochFallback = 2,
}

impl CanonicalEncode for ProvenanceConfidence {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u8(*self as u8);
    }
}

impl CanonicalDecode for ProvenanceConfidence {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        match dec.read_u8()? {
            0 => Ok(Self::ExactCitation),
            1 => Ok(Self::HighOverlapAligner),
            2 => Ok(Self::EpochFallback),
            other => Err(KernelError::WireDecodeError(format!(
                "invalid ProvenanceConfidence tag {other}"
            ))),
        }
    }
}

/// Maps a local byte range inside compacted text back to raw `SourceSpan`s and a rendered handle.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanMapping {
    pub local_range: Range<u32>,
    pub handle: HandleId,
    pub sources: SmallVec<SourceSpan, 2>,
    pub raw_total_tokens: u32,
    pub confidence: ProvenanceConfidence,
}

impl CanonicalEncode for SpanMapping {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_u32(self.local_range.start);
        enc.write_u32(self.local_range.end);
        self.handle.encode_canonical(enc);
        enc.write_slice(&self.sources);
        enc.write_u32(self.raw_total_tokens);
        self.confidence.encode_canonical(enc);
    }
}

impl CanonicalDecode for SpanMapping {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        let start = dec.read_u32()?;
        let end = dec.read_u32()?;
        if start > end {
            return Err(KernelError::InvalidSpan(format!(
                "inverted local range {start}..{end}"
            )));
        }
        let handle = HandleId::decode_canonical(dec)?;
        let sources_vec: Vec<SourceSpan> = dec.read_vec()?;
        let raw_total_tokens = dec.read_u32()?;
        let confidence = ProvenanceConfidence::decode_canonical(dec)?;
        Ok(Self {
            local_range: start..end,
            handle,
            sources: SmallVec::from_vec(sources_vec),
            raw_total_tokens,
            confidence,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpanMap {
    pub entries: Vec<SpanMapping>,
}

impl SpanMap {
    pub fn new(mut entries: Vec<SpanMapping>) -> Result<Self, KernelError> {
        for e in &entries {
            if e.local_range.start > e.local_range.end {
                return Err(KernelError::InvalidSpan(format!(
                    "inverted SpanMapping range {}..{}",
                    e.local_range.start, e.local_range.end
                )));
            }
            if e.sources.is_empty() {
                return Err(KernelError::LineageViolation(format!(
                    "handle {} has empty SourceSpans",
                    e.handle
                )));
            }
        }
        entries.sort_by_key(|e| (e.local_range.start, e.local_range.end));
        Ok(Self { entries })
    }

    pub fn validate_within(&self, allowed_sources: &[SourceSpan]) -> Result<(), KernelError> {
        for entry in &self.entries {
            if entry.local_range.start > entry.local_range.end {
                return Err(KernelError::InvalidSpan(format!(
                    "inverted local range {}..{}",
                    entry.local_range.start, entry.local_range.end
                )));
            }
            if entry.sources.is_empty() {
                return Err(KernelError::LineageViolation(format!(
                    "mapping for {} has zero sources",
                    entry.handle
                )));
            }
            for src in &entry.sources {
                let contained = allowed_sources.iter().any(|p| src.is_subspan_of(p));
                if !contained {
                    return Err(KernelError::LineageViolation(format!(
                        "source span {:?} in {} is outside input lineage",
                        src, entry.handle
                    )));
                }
            }
        }
        Ok(())
    }

    pub fn all_sources(&self) -> Vec<SourceSpan> {
        let mut out = Vec::new();
        for e in &self.entries {
            out.extend(e.sources.iter().cloned());
        }
        out
    }
}

impl CanonicalEncode for SpanMap {
    fn encode_canonical(&self, enc: &mut CanonicalEncoder) {
        enc.write_slice(&self.entries);
    }
}

impl CanonicalDecode for SpanMap {
    fn decode_canonical(dec: &mut CanonicalDecoder<'_>) -> Result<Self, KernelError> {
        let entries = dec.read_vec()?;
        Self::new(entries)
    }
}

/// Monadic wrapper enforcing Lineage Conservation, Dependency Join, TrustMask Union, and Sensitivity Join.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenanced<T> {
    pub value: T,
    pub spans: SpanMap,
    pub deps: VersionVector,
    pub trust_mask: TrustMask,
    pub sensitivity: SensitivityTier,
}

impl<T> Provenanced<T> {
    pub fn pure(
        value: T,
        spans: SpanMap,
        deps: VersionVector,
        trust_mask: TrustMask,
        sensitivity: SensitivityTier,
    ) -> Self {
        Self {
            value,
            spans,
            deps,
            trust_mask,
            sensitivity,
        }
    }

    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> Provenanced<U> {
        Provenanced {
            value: f(self.value),
            spans: self.spans,
            deps: self.deps,
            trust_mask: self.trust_mask,
            sensitivity: self.sensitivity,
        }
    }

    /// Combines multiple provenanced inputs into a derived artifact, verifying Lineage Conservation
    /// and computing Dependency Join, TrustMask Union, and Sensitivity Join.
    pub fn combine<I>(
        inputs: &[&Provenanced<I>],
        value: T,
        spans: SpanMap,
    ) -> Result<Self, KernelError> {
        if inputs.is_empty() {
            return Err(KernelError::LineageViolation(
                "cannot combine zero provenanced inputs".into(),
            ));
        }

        let mut allowed_sources = Vec::new();
        let mut deps = VersionVector::new();
        let mut trust_mask = TrustMask::EMPTY;
        let mut sensitivity = SensitivityTier::Public;

        for input in inputs {
            allowed_sources.extend(input.spans.all_sources());
            deps = deps.join(&input.deps);
            trust_mask = trust_mask.union(input.trust_mask);
            sensitivity = sensitivity.join(input.sensitivity);
        }

        spans.validate_within(&allowed_sources)?;

        Ok(Self {
            value,
            spans,
            deps,
            trust_mask,
            sensitivity,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::BlobId;

    #[test]
    fn staleness_join_is_associative_commutative_idempotent() {
        let mut s_a = BTreeSet::new();
        s_a.insert(EntityId::Resource("file://a.rs".into()));
        let mut s_b = BTreeSet::new();
        s_b.insert(EntityId::FactSlot("db".into()));

        let states = [
            StalenessState::Fresh,
            StalenessState::PartiallyStale(s_a),
            StalenessState::PartiallyStale(s_b),
            StalenessState::Superseded(PieceId([3u8; 32])),
            StalenessState::Contradicted(PieceId([7u8; 32])),
            StalenessState::Revoked,
        ];

        for a in &states {
            assert_eq!(a.join(a), *a);
            for b in &states {
                assert_eq!(a.join(b), b.join(a));
                for c in &states {
                    assert_eq!(a.join(b).join(c), a.join(&b.join(c)));
                }
            }
        }
    }

    #[test]
    fn provenanced_combine_rejects_out_of_lineage_span() {
        let b1 = BlobId([1u8; 32]);
        let b2 = BlobId([2u8; 32]);
        let input_span = SourceSpan::new(b1, 0..100, 1..5, None).unwrap();
        let in_map = SpanMap::new(vec![SpanMapping {
            local_range: 0..10,
            handle: HandleId::main(1),
            sources: smallvec::SmallVec::from([input_span]),
            raw_total_tokens: 20,
            confidence: ProvenanceConfidence::ExactCitation,
        }])
        .unwrap();

        let p = Provenanced::pure(
            "raw",
            in_map,
            VersionVector::new(),
            TrustMask::from_tier(AuthorityTier::ToolOutput),
            SensitivityTier::Confidential,
        );

        let forged_span = SourceSpan::new(b2, 0..50, 1..2, None).unwrap();
        let out_map = SpanMap::new(vec![SpanMapping {
            local_range: 0..5,
            handle: HandleId::main(2),
            sources: smallvec::SmallVec::from([forged_span]),
            raw_total_tokens: 10,
            confidence: ProvenanceConfidence::ExactCitation,
        }])
        .unwrap();

        let err = Provenanced::combine(&[&p], "summary", out_map).unwrap_err();
        assert!(matches!(err, KernelError::LineageViolation(_)));
    }
}
