//! Read-only evidence for one host-defined decision. Only a named rule can
//! match. Model cues and tool prose never appear in the packet.
use super::*;
use serde::de::{Error, MapAccess, Visitor};
use serde_json::{Value, json};

/// An exact living-summary key, or a query naming one complete user key.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuleSelector {
    Key(String),
    Query(String),
}

/// Only discrete observations are supported. No string coercion or rounding.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObservationField {
    Boolean,
    Integer,
}

/// The host supplies the actual result handle and the expected tool schema.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolObservation {
    /// Captured by the host at dispatch, never derived from the reply.
    pub revision: WorkspaceRevision,
    #[serde(with = "notes::rendered")]
    pub source: HandleId,
    pub tool: String,
    pub fields: BTreeMap<String, ObservationField>,
}

/// Every requested source is required. Omit the observation for rule-only reads.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionRequest {
    pub rule: RuleSelector,
    pub observation: Option<ToolObservation>,
}

/// One exact comparison. Only equality is defined for booleans.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldTest {
    Is(bool),
    Eq(i64),
    Lt(i64),
    Le(i64),
    Gt(i64),
    Ge(i64),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldCondition {
    pub field: String,
    pub test: FieldTest,
}

/// Trusted host configuration, scoped to one session and reviewed rule version.
/// All conditions must hold. Never construct this from a model reply.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionGuard {
    #[serde(with = "notes::rendered")]
    pub evidence: HandleId,
    pub tool: String,
    pub conditions: Vec<FieldCondition>,
}

/// Satisfied covers the supplied conditions only. It says nothing about the
/// proposed action, its target, or permission to execute it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum DecisionVerdict {
    Satisfied,
    /// Zero-based index of the first failed condition.
    Unmet {
        index: usize,
    },
    Recheck,
}

impl FieldTest {
    pub(super) fn accepts(self, kind: Option<&ObservationField>) -> bool {
        match self {
            Self::Is(_) => matches!(kind, Some(ObservationField::Boolean)),
            _ => matches!(kind, Some(ObservationField::Integer)),
        }
    }

    fn check(self, observed: &Value) -> Option<bool> {
        Some(match self {
            Self::Is(b) => observed.as_bool()? == b,
            Self::Eq(n) => observed.as_i64()? == n,
            Self::Lt(n) => observed.as_i64()? < n,
            Self::Le(n) => observed.as_i64()? <= n,
            Self::Gt(n) => observed.as_i64()? > n,
            Self::Ge(n) => observed.as_i64()? >= n,
        })
    }
}

/// A complete packet of historical data, or a request to obtain fresh evidence.
/// Neither variant is an authorization to act.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum DecisionView {
    Ready {
        text: String,
        estimated_tokens: u64,
        /// Pinned root selection, including when the text cites full turns.
        #[serde(with = "notes::rendered")]
        evidence: HandleId,
        /// At least one source turn has text outside the returned passages.
        partial: bool,
    },
    Recheck,
}

pub(super) fn valid_fields(fields: &BTreeMap<String, ObservationField>) -> bool {
    (1..=8).contains(&fields.len())
        && fields
            .keys()
            .all(|k| work::valid_key(k) && !k.contains('/'))
}

impl DecisionRequest {
    fn valid(&self) -> bool {
        let valid_rule = match &self.rule {
            RuleSelector::Key(key) => work::valid_key(key),
            RuleSelector::Query(q) => q.len() <= 16 * 1024 && !q.trim().is_empty(),
        };
        valid_rule
            && self
                .observation
                .as_ref()
                .is_none_or(|o| work::valid_key(&o.tool) && valid_fields(&o.fields))
    }
}

// Parsing into Value first would silently accept duplicate top-level keys.
// Keep the source bounded and reject ambiguous envelopes, even for ignored keys.
struct Fields<'a>(&'a BTreeMap<String, ObservationField>);

impl<'de> Visitor<'de> for Fields<'_> {
    type Value = BTreeMap<String, Value>;

    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a tool result object")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Self::Value, M::Error> {
        let mut seen = BTreeSet::new();
        let mut fields = BTreeMap::new();
        while let Some(key) = map.next_key::<String>()? {
            if !seen.insert(key.clone()) {
                return Err(M::Error::custom("duplicate field"));
            }
            // Validate the entire envelope, including the syntax of unselected values.
            let value = map.next_value::<Value>()?;
            let Some(kind) = self.0.get(&key) else {
                continue;
            };
            let valid = match kind {
                ObservationField::Boolean => value.is_boolean(),
                ObservationField::Integer => value.is_i64(),
            };
            if !valid {
                return Err(M::Error::custom("wrong field type"));
            }
            fields.insert(key, value);
        }
        if fields.len() != self.0.len() {
            return Err(M::Error::custom("missing observation"));
        }
        Ok(fields)
    }
}

impl SessionKernel {
    /// Passage joins replace intervening whitespace. Any other omission,
    /// including one in a prerequisite, requires review before extraction.
    pub(super) fn partial_rules(&self, b: &BranchState, rules: &[PriorEvidence]) -> Option<bool> {
        for rule in rules {
            let source = b.handles.get(&rule.handle)?.sources.first()?;
            let blob = self.blobs.get(&source.blob_id)?;
            let text = std::str::from_utf8(&blob.bytes).ok()?;
            if !text
                .split_whitespace()
                .eq(rule.text.as_deref()?.split_whitespace())
            {
                return Some(true);
            }
        }
        Some(false)
    }

    fn tool_fields(
        &self,
        b: &BranchState,
        spec: &ToolObservation,
    ) -> Option<BTreeMap<String, Value>> {
        // A late result can still be the latest turn.
        if !b.accepts_revision(spec.revision) {
            return None;
        }
        let (piece, blob) = self.note_source(b).ok()?;
        if piece.handle != Some(spec.source)
            || piece.role != TurnRole::Tool
            || piece.trust != AuthorityTier::ToolOutput
            || !matches!(&piece.kind, BlobKind::ToolPair { tool_name } if tool_name == &spec.tool)
            || b.work.obsolete(spec.source, &b.clock)
            || blob.payload_evicted
            || blob.bytes.len() > 16 * 1024
        {
            return None;
        }
        let mut input = serde_json::Deserializer::from_slice(&blob.bytes);
        let fields = serde::Deserializer::deserialize_map(&mut input, Fields(&spec.fields)).ok()?;
        input.end().ok()?;
        Some(fields)
    }

    /// Reopen the pinned rule, prerequisites and original tool result. Call again
    /// after inference with the same inputs. A failed check can veto a proposal,
    /// but a successful check cannot authorize one.
    pub fn verify_decision(
        &self,
        branch: BranchId,
        request: &DecisionRequest,
        guard: &DecisionGuard,
    ) -> Result<DecisionVerdict, KernelError> {
        let b = self.branch(branch)?;
        let Some(spec) = &request.observation else {
            return Err(KernelError::InvalidConfig(
                "missing decision observation".into(),
            ));
        };
        // Validate the whole definition before testing any condition.
        if !request.valid()
            || spec.tool != guard.tool
            || !(1..=16).contains(&guard.conditions.len())
            || !guard
                .conditions
                .iter()
                .all(|c| c.test.accepts(spec.fields.get(&c.field)))
        {
            return Err(KernelError::InvalidConfig(
                "invalid decision guard or request".into(),
            ));
        }
        let Some(rules) = self.decision_rules(b, &request.rule, None) else {
            return Ok(DecisionVerdict::Recheck);
        };
        if rules[0].handle != guard.evidence {
            return Ok(DecisionVerdict::Recheck);
        }
        let Some(fields) = self.tool_fields(b, spec) else {
            return Ok(DecisionVerdict::Recheck);
        };
        for (index, condition) in guard.conditions.iter().enumerate() {
            match condition.test.check(&fields[&condition.field]) {
                Some(true) => {}
                Some(false) => return Ok(DecisionVerdict::Unmet { index }),
                None => return Ok(DecisionVerdict::Recheck),
            }
        }
        Ok(DecisionVerdict::Satisfied)
    }

    /// Return only user-authored source passages with their exact prerequisites
    /// and the host-requested fields of the latest tool observation. This is a
    /// retrieval budget, separate from provider assembly and mandatory pins.
    pub fn decision_evidence(
        &self,
        branch: BranchId,
        request: &DecisionRequest,
        max_tokens: u64,
        est: &dyn TokenEstimator,
    ) -> Result<DecisionView, KernelError> {
        self.decision_packet(branch, request, None, max_tokens, est)
    }

    /// Explicit host review of the original user turns, including text outside
    /// the selections. Reject a changed root or dependency and never clip.
    pub fn review_decision(
        &self,
        branch: BranchId,
        request: &DecisionRequest,
        evidence: HandleId,
        max_tokens: u64,
        est: &dyn TokenEstimator,
    ) -> Result<DecisionView, KernelError> {
        self.decision_packet(branch, request, Some(evidence), max_tokens, est)
    }

    fn decision_packet(
        &self,
        branch: BranchId,
        request: &DecisionRequest,
        review: Option<HandleId>,
        max_tokens: u64,
        est: &dyn TokenEstimator,
    ) -> Result<DecisionView, KernelError> {
        let b = self.branch(branch)?;
        if !request.valid() || max_tokens == 0 || max_tokens > self.config.budget.max_tokens {
            return Err(KernelError::InvalidConfig(
                "invalid decision request or budget".into(),
            ));
        }
        let Some(rules) = self.decision_rules(b, &request.rule, review) else {
            return Ok(DecisionView::Recheck);
        };
        let evidence = review.unwrap_or(rules[0].handle);
        let Some(partial) = self.partial_rules(b, &rules) else {
            return Ok(DecisionView::Recheck);
        };
        let mut packet = json!({"user_rules": rules});
        if let Some(spec) = &request.observation {
            let Some(fields) = self.tool_fields(b, spec) else {
                return Ok(DecisionView::Recheck);
            };
            packet["tool_observation"] =
                json!({"handle": spec.source.to_string(), "tool": spec.tool, "fields": fields});
        }
        let text = packet.to_string();
        let estimated_tokens = est.estimate(&text).estimated;
        if estimated_tokens > max_tokens {
            return Err(KernelError::BudgetExceeded {
                required: estimated_tokens,
                limit: max_tokens,
            });
        }
        Ok(DecisionView::Ready {
            evidence,
            partial,
            text,
            estimated_tokens,
        })
    }
}
