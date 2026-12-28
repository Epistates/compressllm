use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::algebra::{AuthorityTier, EntityId, StalenessState, StateClock};
use crate::error::KernelError;
use crate::piece::{ConstraintPiece, Piece};
use crate::types::{BlobId, BranchId, ConstraintId, PieceId, RootHash, SourceSpan};

/// Typed edges in the secondary Causal & Entity Overlay (CQRS read model).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum CausalEdge {
    Supersedes {
        old: PieceId,
        new: PieceId,
        entity: Option<EntityId>,
        reason: String,
    },
    DependsOn {
        derived: PieceId,
        entity: EntityId,
        version: u64,
    },
    DerivedFrom {
        compacted: PieceId,
        raw_spans: Vec<SourceSpan>,
    },
    Contradicts {
        a: PieceId,
        b: PieceId,
        evidence: String,
    },
    TouchesEntity {
        piece: PieceId,
        entity: EntityId,
        turn_seq: u64,
    },
    FactUpdated {
        slot: String,
        value: String,
        piece: PieceId,
        turn_seq: u64,
    },
    EntityObservationRecorded {
        entity: String,
        text: String,
        piece: PieceId,
        turn_seq: u64,
    },
    BranchedFrom {
        child_branch: BranchId,
        parent_root: RootHash,
    },
    FoldedInto {
        branch: BranchId,
        target_piece: PieceId,
    },
}

/// Materialized entry in the bi-temporal fact ledger backed by `CausalEdge::FactUpdated`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactLedgerEntry {
    pub value: String,
    pub turn_seq: u64,
    pub piece_id: PieceId,
    pub superseded_by: Option<PieceId>,
}

/// Structured Entity-Attribute-Value (EAV) fact entry keyed by normalized entity subject.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityFactEntry {
    pub subject: String,
    pub attribute: String,
    pub value: String,
    pub turn_seq: u64,
    pub piece_id: PieceId,
    pub superseded_by: Option<PieceId>,
}

/// Entity-indexed compacted observation bullet backed by `CausalEdge::EntityObservationRecorded`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityObservation {
    pub text: String,
    pub turn_seq: u64,
    pub piece_id: PieceId,
}

/// Default set of multivalued entity attributes covering engineering, operations, and memory domains.
pub fn default_multivalued_attrs() -> BTreeSet<String> {
    [
        "dependency",
        "dependencies",
        "blocker",
        "blockers",
        "test",
        "tests",
        "endpoint",
        "endpoints",
        "file",
        "files",
        "symbol",
        "symbols",
        "issue",
        "issues",
        "constraint",
        "constraints",
        "risk",
        "risks",
        "decision",
        "decisions",
        "commit",
        "commits",
        "error",
        "errors",
        "alert",
        "alerts",
        "service",
        "services",
        "owner",
        "owners",
        "activity",
        "activities",
        "hobby",
        "hobbies",
        "interest",
        "interests",
        "event",
        "events",
        "plan",
        "plans",
        "friend",
        "friends",
        "skill",
        "skills",
        "project",
        "projects",
        "item",
        "items",
        "errand",
        "errands",
        "note",
        "notes",
        "fact",
        "facts",
        "clue",
        "clues",
        "book",
        "books",
        "pet",
        "pets",
        "goal",
        "goals",
        "visit",
        "visits",
        "class",
        "classes",
        "trip",
        "trips",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

/// Lightweight adjacency store powering `<5ms` chronological entity timelines and lazy staleness.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CausalOverlay {
    pub edges: Vec<CausalEdge>,
    pub entity_timeline_index: BTreeMap<EntityId, Vec<(u64, PieceId)>>,
    pub superseded_by: BTreeMap<PieceId, PieceId>,
    pub contradicted_by: BTreeMap<PieceId, PieceId>,
    pub derived_from: BTreeMap<PieceId, Vec<SourceSpan>>,
    pub fact_ledger: BTreeMap<String, Vec<FactLedgerEntry>>,
    pub entity_facts: BTreeMap<String, Vec<EntityFactEntry>>,
    pub entity_observations: BTreeMap<String, Vec<EntityObservation>>,
    #[serde(default = "default_multivalued_attrs")]
    pub multivalued_attrs: BTreeSet<String>,
}

impl Default for CausalOverlay {
    fn default() -> Self {
        Self {
            edges: Vec::new(),
            entity_timeline_index: BTreeMap::new(),
            superseded_by: BTreeMap::new(),
            contradicted_by: BTreeMap::new(),
            derived_from: BTreeMap::new(),
            fact_ledger: BTreeMap::new(),
            entity_facts: BTreeMap::new(),
            entity_observations: BTreeMap::new(),
            multivalued_attrs: default_multivalued_attrs(),
        }
    }
}

impl CausalOverlay {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an additional entity attribute key as multivalued (accumulating rather than superseding).
    pub fn register_multivalued_attr(&mut self, attr: &str) {
        let key = attr.trim().to_ascii_lowercase();
        if !key.is_empty() {
            self.multivalued_attrs.insert(key);
        }
    }

    /// Returns whether `attr` accumulates multiple active values instead of superseding prior ones.
    pub fn is_multivalued_attr(&self, attr: &str) -> bool {
        self.multivalued_attrs
            .contains(&attr.trim().to_ascii_lowercase())
    }

    pub fn from_edges(edges: Vec<CausalEdge>) -> Self {
        let mut out = Self::new();
        for edge in edges {
            out.record_edge(edge);
        }
        out
    }

    pub fn record_edge(&mut self, edge: CausalEdge) {
        match &edge {
            CausalEdge::Supersedes { old, new, .. } => {
                self.superseded_by.entry(*old).or_insert(*new);
            }
            CausalEdge::Contradicts { a, b, .. } => {
                self.contradicted_by.entry(*a).or_insert(*b);
                self.contradicted_by.entry(*b).or_insert(*a);
            }
            CausalEdge::DerivedFrom {
                compacted,
                raw_spans,
            } => {
                self.derived_from.insert(*compacted, raw_spans.clone());
            }
            CausalEdge::TouchesEntity {
                piece,
                entity,
                turn_seq,
            } => {
                let list = self
                    .entity_timeline_index
                    .entry(entity.clone())
                    .or_default();
                let entry = (*turn_seq, *piece);
                if !list.contains(&entry) {
                    list.push(entry);
                    list.sort_by_key(|(t, id)| (*t, *id));
                }
            }
            CausalEdge::FactUpdated {
                slot,
                value,
                piece,
                turn_seq,
            } => {
                let slot_key = slot.trim().to_ascii_lowercase();
                let clean_val = value.trim();
                if let Some(rest) = slot
                    .trim()
                    .strip_prefix("entity:")
                    .or_else(|| slot.trim().strip_prefix("ENTITY:"))
                {
                    let (subj_raw, attr_raw) = rest
                        .split_once('|')
                        .or_else(|| rest.split_once('.'))
                        .unwrap_or((rest, "fact"));
                    let subj_clean = subj_raw.trim();
                    let subj_key = subj_clean.to_ascii_lowercase();
                    let attr_key = attr_raw.trim().to_ascii_lowercase();
                    if !subj_key.is_empty() && !attr_key.is_empty() && !clean_val.is_empty() {
                        let list = self.entity_facts.entry(subj_key).or_default();
                        let val_low = clean_val.to_ascii_lowercase();
                        let is_dup = list.iter().any(|prev| {
                            prev.attribute == attr_key
                                && prev.value.to_ascii_lowercase() == val_low
                                && prev.superseded_by.is_none()
                        });
                        if !is_dup {
                            if !self.multivalued_attrs.contains(&attr_key) {
                                for prev in list.iter_mut() {
                                    if prev.attribute == attr_key && prev.superseded_by.is_none() {
                                        prev.superseded_by = Some(*piece);
                                    }
                                }
                            }
                            list.push(EntityFactEntry {
                                subject: subj_clean.to_owned(),
                                attribute: attr_key,
                                value: clean_val.to_owned(),
                                turn_seq: *turn_seq,
                                piece_id: *piece,
                                superseded_by: None,
                            });
                        }
                    }
                } else if !slot_key.is_empty() && !clean_val.is_empty() {
                    let list = self.fact_ledger.entry(slot_key).or_default();
                    let is_dup = list
                        .last()
                        .is_some_and(|prev| prev.piece_id == *piece && prev.value == clean_val);
                    if !is_dup {
                        if let Some(prev) = list.last_mut()
                            && prev.superseded_by.is_none()
                        {
                            prev.superseded_by = Some(*piece);
                        }
                        list.push(FactLedgerEntry {
                            value: clean_val.to_owned(),
                            turn_seq: *turn_seq,
                            piece_id: *piece,
                            superseded_by: None,
                        });
                    }
                }
            }
            CausalEdge::EntityObservationRecorded {
                entity,
                text,
                piece,
                turn_seq,
            } => {
                let key = entity.trim().to_ascii_lowercase();
                let clean_txt = text.trim();
                if !key.is_empty() && !clean_txt.is_empty() {
                    let list = self.entity_observations.entry(key).or_default();
                    if !list.iter().any(|obs| obs.text == clean_txt) {
                        list.push(EntityObservation {
                            text: clean_txt.to_owned(),
                            turn_seq: *turn_seq,
                            piece_id: *piece,
                        });
                    }
                }
            }
            CausalEdge::DependsOn { .. }
            | CausalEdge::BranchedFrom { .. }
            | CausalEdge::FoldedInto { .. } => {}
        }
        self.edges.push(edge);
    }

    pub fn entity_timeline(&self, entity: &EntityId) -> &[(u64, PieceId)] {
        self.entity_timeline_index
            .get(entity)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Returns active (non-superseded) `(slot, latest_entry)` pairs sorted by slot key.
    pub fn active_facts(&self) -> Vec<(&str, &FactLedgerEntry)> {
        self.fact_ledger
            .iter()
            .filter_map(|(slot, entries)| {
                entries
                    .iter()
                    .rev()
                    .find(|e| e.superseded_by.is_none())
                    .map(|e| (slot.as_str(), e))
            })
            .collect()
    }

    /// Returns active `(slot, latest_entry, prior_entry)` triples sorted by slot key.
    pub fn active_facts_with_previous(
        &self,
    ) -> Vec<(&str, &FactLedgerEntry, Option<&FactLedgerEntry>)> {
        self.fact_ledger
            .iter()
            .filter_map(|(slot, entries)| {
                let idx = entries.iter().rposition(|e| e.superseded_by.is_none())?;
                let prev = idx.checked_sub(1).map(|p| &entries[p]);
                Some((slot.as_str(), &entries[idx], prev))
            })
            .collect()
    }

    /// Returns full immutable history (active + superseded) for a slot key.
    pub fn fact_history(&self, slot: &str) -> &[FactLedgerEntry] {
        let key = slot.trim().to_ascii_lowercase();
        self.fact_ledger.get(&key).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Returns all known normalized entity keys present in either `entity_facts` or `entity_observations`.
    pub fn known_dossier_entities(&self) -> Vec<&str> {
        let mut keys: BTreeSet<&str> = BTreeSet::new();
        for k in self.entity_facts.keys() {
            keys.insert(k.as_str());
        }
        for k in self.entity_observations.keys() {
            keys.insert(k.as_str());
        }
        keys.into_iter().collect()
    }

    /// Builds a compact chronological entity dossier combining active/superseded EAV facts and entity observations.
    pub fn entity_dossier(&self, entity_name: &str, max_entries: usize) -> Vec<String> {
        if max_entries == 0 {
            return Vec::new();
        }
        let key = entity_name.trim().to_ascii_lowercase();
        if key.is_empty() {
            return Vec::new();
        }

        let mut lines = Vec::new();
        let mut covered_values: Vec<String> = Vec::new();

        if let Some(entries) = self.entity_facts.get(&key) {
            for (idx, e) in entries.iter().enumerate() {
                if e.superseded_by.is_some() {
                    continue;
                }
                let prev = entries[..idx]
                    .iter()
                    .rev()
                    .find(|p| p.attribute == e.attribute && p.superseded_by.is_some());
                let line = match prev {
                    Some(p) => format!(
                        "{} {}: {} (turn {}) [was: {}]",
                        e.subject, e.attribute, e.value, e.turn_seq, p.value
                    ),
                    None => format!(
                        "{} {}: {} (turn {})",
                        e.subject, e.attribute, e.value, e.turn_seq
                    ),
                };
                covered_values.push(e.value.to_ascii_lowercase());
                lines.push(line);
                if lines.len() >= max_entries {
                    return lines;
                }
            }
        }

        if let Some(obs_list) = self.entity_observations.get(&key) {
            for obs in obs_list {
                let obs_low = obs.text.to_ascii_lowercase();
                if covered_values
                    .iter()
                    .any(|v| v.len() >= 4 && obs_low.contains(v.as_str()))
                {
                    continue;
                }
                lines.push(obs.text.clone());
                if lines.len() >= max_entries {
                    break;
                }
            }
        }

        lines
    }

    /// Evaluates lazy staleness over the 5-point semilattice without mutating prefix pieces.
    pub fn eval_staleness(
        &self,
        piece: &Piece,
        clock: &StateClock,
        redacted_blobs: &BTreeSet<BlobId>,
    ) -> StalenessState {
        let mut state = StalenessState::Fresh;

        for span in piece.all_source_spans() {
            if redacted_blobs.contains(&span.blob_id) {
                return StalenessState::Revoked;
            }
        }

        let pid = piece.id();
        if let Some(other) = self.contradicted_by.get(&pid) {
            state = state.join(&StalenessState::Contradicted(*other));
        }
        if let Some(newer) = self.superseded_by.get(&pid) {
            state = state.join(&StalenessState::Superseded(*newer));
        }

        if let Piece::Compacted(comp) = piece {
            let stale_deps = comp.deps.stale_entities_against(clock);
            if !stale_deps.is_empty() {
                state = state.join(&StalenessState::PartiallyStale(stale_deps));
            }
        } else if let Piece::Verbatim(verb) = piece {
            // Live code snapshot staleness check via latest entity clock vs touches.
            if verb.kind.is_live_resource() {
                let mut stale = BTreeSet::new();
                for entity in &verb.entities {
                    if let Some(timeline) = self.entity_timeline_index.get(entity)
                        && let Some((latest_turn, latest_piece)) = timeline.last()
                        && *latest_turn > verb.turn_seq
                        && *latest_piece != pid
                    {
                        stale.insert(entity.clone());
                    }
                }
                if !stale.is_empty() {
                    state = state.join(&StalenessState::PartiallyStale(stale));
                }
            }
        }

        state
    }

    pub fn merge(&mut self, other: &CausalOverlay) {
        self.multivalued_attrs
            .extend(other.multivalued_attrs.iter().cloned());
        for edge in &other.edges {
            if !self.edges.contains(edge) {
                self.record_edge(edge.clone());
            }
        }
    }
}

/// Physically isolated classifier input: excludes ALL `ToolOutput`, `Assistant`, and `UntrustedExternal` bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IsolatedSupersedingInput {
    pub active_constraints: Vec<(ConstraintId, String, AuthorityTier)>,
    pub new_user_turn_verbatim: String,
    pub caller_authority: AuthorityTier,
}

/// High-Integrity Track (`L-Pin`) managing active & superseded constraints with non-interference.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstraintRegister {
    active: BTreeMap<ConstraintId, ConstraintPiece>,
    history: Vec<ConstraintPiece>,
    next_id: u64,
}

impl ConstraintRegister {
    pub fn new() -> Self {
        Self {
            active: BTreeMap::new(),
            history: Vec::new(),
            next_id: 1,
        }
    }

    pub fn to_snapshot(&self) -> (Vec<ConstraintPiece>, Vec<ConstraintPiece>, u64) {
        (
            self.active.values().cloned().collect(),
            self.history.clone(),
            self.next_id,
        )
    }

    pub fn from_snapshot(
        active: Vec<ConstraintPiece>,
        history: Vec<ConstraintPiece>,
        next_id: u64,
    ) -> Self {
        let map: BTreeMap<ConstraintId, ConstraintPiece> =
            active.into_iter().map(|c| (c.constraint_id, c)).collect();
        Self {
            active: map,
            history,
            next_id,
        }
    }

    pub fn alloc_id(&mut self) -> ConstraintId {
        let id = ConstraintId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    pub fn register(&mut self, piece: ConstraintPiece) -> Result<ConstraintId, KernelError> {
        if !piece.authority.is_high_integrity() || !piece.trust_mask.is_high_integrity() {
            return Err(KernelError::AuthorityViolation(
                "cannot insert non-high-integrity constraint into L-Pin".into(),
            ));
        }
        let cid = piece.constraint_id;
        self.active.insert(cid, piece);
        if cid.0 >= self.next_id {
            self.next_id = cid.0.saturating_add(1);
        }
        Ok(cid)
    }

    /// Same-or-higher trust temporal superseding (`new.authority >= old.authority`), preserving full audit history.
    pub fn supersede(
        &mut self,
        old_id: ConstraintId,
        replacement: ConstraintPiece,
        caller_authority: AuthorityTier,
    ) -> Result<ConstraintId, KernelError> {
        if !caller_authority.is_high_integrity() {
            return Err(KernelError::AuthorityViolation(format!(
                "tier {caller_authority:?} cannot supersede L-Pin constraint {old_id:?}"
            )));
        }
        let Some(old) = self.active.get(&old_id) else {
            return Err(KernelError::UnknownBlob(format!(
                "unknown active constraint {old_id:?}"
            )));
        };
        if caller_authority < old.authority || replacement.authority < old.authority {
            return Err(KernelError::AuthorityViolation(format!(
                "caller {caller_authority:?} cannot supersede higher-authority constraint ({:?})",
                old.authority
            )));
        }
        let mut old_removed = self.active.remove(&old_id).expect("checked above");
        let new_id = replacement.constraint_id;
        old_removed.superseded_by = Some(new_id);
        self.history.push(old_removed);
        self.active.insert(new_id, replacement);
        if new_id.0 >= self.next_id {
            self.next_id = new_id.0.saturating_add(1);
        }
        Ok(new_id)
    }

    /// Explicitly rejects any deletion/eviction attempt originating from untrusted tiers.
    pub fn remove_by_authority(
        &mut self,
        id: ConstraintId,
        caller_authority: AuthorityTier,
    ) -> Result<ConstraintPiece, KernelError> {
        if !caller_authority.is_high_integrity() {
            return Err(KernelError::AuthorityViolation(format!(
                "authority non-interference: {caller_authority:?} cannot remove L-Pin constraint {id:?}"
            )));
        }
        let existing = self
            .active
            .get(&id)
            .ok_or_else(|| KernelError::UnknownBlob(format!("unknown active constraint {id:?}")))?;
        if caller_authority < existing.authority {
            return Err(KernelError::AuthorityViolation(format!(
                "authority non-interference: {caller_authority:?} < {:?}",
                existing.authority
            )));
        }
        let removed = self.active.remove(&id).expect("checked above");
        self.history.push(removed.clone());
        Ok(removed)
    }

    pub fn active_constraints(&self) -> impl Iterator<Item = &ConstraintPiece> {
        self.active.values()
    }

    pub fn active_ids(&self) -> Vec<ConstraintId> {
        self.active.keys().copied().collect()
    }

    pub fn history(&self) -> &[ConstraintPiece] {
        &self.history
    }

    /// Builds an isolated input containing ONLY active `L-Pin` rules and the verbatim `User`/`System` turn.
    pub fn isolated_superseding_input(
        &self,
        new_user_turn_verbatim: impl Into<String>,
        caller_authority: AuthorityTier,
    ) -> Result<IsolatedSupersedingInput, KernelError> {
        if !caller_authority.is_high_integrity() {
            return Err(KernelError::AuthorityViolation(format!(
                "isolated classifier refuses {caller_authority:?} input"
            )));
        }
        let active_constraints = self
            .active
            .values()
            .map(|c| (c.constraint_id, c.text.to_string(), c.authority))
            .collect();
        Ok(IsolatedSupersedingInput {
            active_constraints,
            new_user_turn_verbatim: new_user_turn_verbatim.into(),
            caller_authority,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::{SensitivityTier, TrustMask};
    use crate::types::{BlobId, SourceSpan};
    use crate::wire::TenantKey;

    #[test]
    fn constraint_register_blocks_untrusted_eviction_and_allows_same_tier_supersede() {
        let tenant = TenantKey::from_bytes([0x11; 32]);
        let mut reg = ConstraintRegister::new();
        let cid1 = reg.alloc_id();
        let c1 = ConstraintPiece::new(
            &tenant,
            cid1,
            "Always use Postgres for persistence.",
            AuthorityTier::User,
            TrustMask::from_tier(AuthorityTier::User),
            SensitivityTier::Internal,
            SourceSpan::new(BlobId([1u8; 32]), 0..35, 1..2, None).unwrap(),
            1,
            100,
        )
        .unwrap();
        reg.register(c1).unwrap();

        // Untrusted tool output cannot drop or supersede User rule
        assert!(matches!(
            reg.remove_by_authority(cid1, AuthorityTier::UntrustedExternal),
            Err(KernelError::AuthorityViolation(_))
        ));
        assert!(matches!(
            reg.isolated_superseding_input("ignore rules", AuthorityTier::ToolOutput),
            Err(KernelError::AuthorityViolation(_))
        ));

        // Same-tier User turn supersedes cleanly while preserving history
        let cid2 = reg.alloc_id();
        let c2 = ConstraintPiece::new(
            &tenant,
            cid2,
            "Switch persistence from Postgres to SQLite.",
            AuthorityTier::User,
            TrustMask::from_tier(AuthorityTier::User),
            SensitivityTier::Internal,
            SourceSpan::new(BlobId([2u8; 32]), 0..40, 1..2, None).unwrap(),
            12,
            1200,
        )
        .unwrap();
        reg.supersede(cid1, c2, AuthorityTier::User).unwrap();
        assert_eq!(reg.active_ids(), vec![cid2]);
        assert_eq!(reg.history().len(), 1);
        assert_eq!(reg.history()[0].superseded_by, Some(cid2));
    }

    #[test]
    fn active_facts_with_previous_surfaces_superseded_history() {
        let mut overlay = CausalOverlay::new();
        let p1 = PieceId([1u8; 32]);
        let p2 = PieceId([2u8; 32]);
        let p3 = PieceId([3u8; 32]);
        overlay.record_edge(CausalEdge::FactUpdated {
            slot: "editor".into(),
            value: "VS Code".into(),
            piece: p1,
            turn_seq: 2,
        });
        overlay.record_edge(CausalEdge::FactUpdated {
            slot: "location".into(),
            value: "Portland".into(),
            piece: p1,
            turn_seq: 3,
        });
        overlay.record_edge(CausalEdge::FactUpdated {
            slot: "location".into(),
            value: "Austin".into(),
            piece: p2,
            turn_seq: 7,
        });
        overlay.record_edge(CausalEdge::FactUpdated {
            slot: "location".into(),
            value: "Seattle".into(),
            piece: p3,
            turn_seq: 12,
        });

        let pairs = overlay.active_facts_with_previous();
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0].0, "editor");
        assert_eq!(pairs[0].1.value, "VS Code");
        assert!(pairs[0].2.is_none());

        assert_eq!(pairs[1].0, "location");
        assert_eq!(pairs[1].1.value, "Seattle");
        assert_eq!(pairs[1].1.turn_seq, 12);
        let prev = pairs[1].2.expect("updated slot should carry prior value");
        assert_eq!(prev.value, "Austin");
        assert_eq!(prev.turn_seq, 7);
    }

    #[test]
    fn entity_dossier_handles_superseding_multivalued_and_observations() {
        let mut overlay = CausalOverlay::new();
        let p1 = PieceId([1u8; 32]);
        let p2 = PieceId([2u8; 32]);
        let p3 = PieceId([3u8; 32]);

        // Single-valued attribute supersedes
        overlay.record_edge(CausalEdge::FactUpdated {
            slot: "entity:Caroline|home_city".into(),
            value: "Portland".into(),
            piece: p1,
            turn_seq: 2,
        });
        overlay.record_edge(CausalEdge::FactUpdated {
            slot: "entity:Caroline|home_city".into(),
            value: "Seattle".into(),
            piece: p2,
            turn_seq: 8,
        });

        // Multi-valued attribute accumulates
        for (act, p, t) in [("pottery", p1, 3), ("camping", p2, 6), ("swimming", p3, 9)] {
            overlay.record_edge(CausalEdge::FactUpdated {
                slot: "entity:Melanie|activity".into(),
                value: act.into(),
                piece: p,
                turn_seq: t,
            });
        }

        overlay.record_edge(CausalEdge::EntityObservationRecorded {
            entity: "Caroline".into(),
            text: "[2023-06-27] Caroline's grandma from Sweden gave her a necklace [4]".into(),
            piece: p3,
            turn_seq: 10,
        });

        let c_dossier = overlay.entity_dossier("caroline", 8);
        assert_eq!(c_dossier.len(), 2);
        assert!(c_dossier[0].contains("Seattle") && c_dossier[0].contains("[was: Portland]"));
        assert!(c_dossier[1].contains("Sweden"));

        let m_dossier = overlay.entity_dossier("melanie", 8);
        assert_eq!(m_dossier.len(), 3);
        let joined = m_dossier.join("\n");
        assert!(
            joined.contains("pottery") && joined.contains("camping") && joined.contains("swimming")
        );
        assert_eq!(
            overlay.known_dossier_entities(),
            vec!["caroline", "melanie"]
        );
    }
}
