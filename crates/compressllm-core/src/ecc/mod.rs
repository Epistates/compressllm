//! Verification of a compacted or rewritten text against the raw source.
//!
//! The deterministic check reads structured outcome signals in the source (exit codes,
//! test-runner summaries, compiler errors, tracebacks, a tool's own error flag), works out which
//! checks were still failing at the end, and requires the candidate to say so and to name each
//! failing item. It also requires exact values (paths, versions, hashes, codes and so on) to
//! survive on token boundaries.

mod claims;
mod literals;
pub(crate) mod outcome;

use serde::{Deserialize, Serialize};

use crate::piece::{ConstraintPiece, VerifiedParityNote};
use crate::segment::LogicalAtom;
use crate::types::{AtomId, ConstraintId};

use literals::Literal;
use outcome::Outcome;

/// Most failing items per check the candidate must name.
const REQUIRED_ITEMS_PER_CHECK: usize = 8;
/// Most dropped literals reported, most important first.
const MAX_DROPPED_LITERALS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum EccVerdict {
    Accept,
    Patch,
    Reject,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolarityMismatch {
    pub raw_excerpt: String,
    pub summary_excerpt: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DroppedLiteral {
    pub literal: String,
    pub context: String,
}

/// Bounded syndrome emitted by deterministic or ML verifiers (never arbitrary prose rewrites).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EccSyndrome {
    pub status: EccVerdict,
    pub missing_constraints: Vec<ConstraintId>,
    pub polarity_flips: Vec<PolarityMismatch>,
    pub dropped_exact_values: Vec<DroppedLiteral>,
    pub ungrounded_claims: Vec<usize>,
}

impl EccSyndrome {
    pub fn accept() -> Self {
        Self {
            status: EccVerdict::Accept,
            missing_constraints: Vec::new(),
            polarity_flips: Vec::new(),
            dropped_exact_values: Vec::new(),
            ungrounded_claims: Vec::new(),
        }
    }

    /// Folds `other` into this syndrome: the worse status wins and the findings are combined.
    pub fn merge(&mut self, other: EccSyndrome) {
        self.status = self.status.max(other.status);
        for id in other.missing_constraints {
            if !self.missing_constraints.contains(&id) {
                self.missing_constraints.push(id);
            }
        }
        self.polarity_flips.extend(other.polarity_flips);
        for dropped in other.dropped_exact_values {
            if !self
                .dropped_exact_values
                .iter()
                .any(|d| d.literal == dropped.literal)
            {
                self.dropped_exact_values.push(dropped);
            }
        }
        self.ungrounded_claims.extend(other.ungrounded_claims);
        self.ungrounded_claims.sort_unstable();
        self.ungrounded_claims.dedup();
    }
}

/// The result of the deterministic check: the syndrome and the failing items the candidate left out.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EccReport {
    pub syndrome: EccSyndrome,
    /// Failing items (a test name, the first error line) the candidate does not name, as
    /// `check: item`.
    pub missing_failures: Vec<String>,
}

/// Host-recorded outcome kind for an entity event (never inferred from prose).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EntityOutcomeKind {
    Success,
    Failed,
    Denied,
}

/// Lightweight per-`(scope, entity)` unresolved state summary used by factored ECC verification.
///
/// Keeping this in `compressllm-core` avoids any dependency from core to compactors while
/// allowing hosts and compactors to convert typed controller receipts cleanly.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityFailureState {
    /// Checkout, workspace, or repository scope distinguishing identical relative paths.
    pub scope: String,
    /// Entity name or relative path (for example, `src/lib.rs`).
    pub entity: String,
    /// Host call identifier that produced this outcome.
    pub call_id: String,
    /// Outcome kind recorded by the host.
    pub outcome: EntityOutcomeKind,
    /// Short bounded preview of the output or denial reason.
    pub preview: String,
    /// Optional content-addressed or opaque reference to the full output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_ref: Option<String>,
}

/// Per-`(scope, entity)` verification finding emitted by
/// [`DeterministicEcc::verify_factored_entities`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityEccFinding {
    pub scope: String,
    pub entity: String,
    pub call_id: String,
    pub outcome: EntityOutcomeKind,
    /// `true` when the candidate preserves the scope, entity, and outcome polarity without
    /// contradiction.
    pub verified: bool,
    /// Reason when `verified` is `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Result of [`DeterministicEcc::verify_factored_entities`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactoredEccReport {
    pub status: EccVerdict,
    pub findings: Vec<EntityEccFinding>,
    pub unverified_indices: Vec<usize>,
    pub syndrome: EccSyndrome,
}

fn mentions_denial(text: &str) -> bool {
    let lower = text.to_lowercase();
    [
        "denied",
        "denial",
        "refused",
        "forbidden",
        "blocked",
        "disallowed",
        "permission",
        "policy",
        "eacces",
        "eperm",
    ]
    .iter()
    .any(|kw| claims::contains_token(&lower, kw))
}

fn scope_entity_clauses(
    candidate_text: &str,
    scope: &str,
    entity: &str,
    all_scopes: &std::collections::BTreeSet<String>,
) -> Vec<String> {
    let scope_l = scope.to_lowercase();
    let entity_l = entity.to_lowercase();
    let mut matched = Vec::new();

    for line in candidate_text.lines() {
        let line_trimmed = line.trim();
        if line_trimmed.is_empty() {
            continue;
        }
        let line_l = line_trimmed.to_lowercase();
        if !claims::contains_token(&line_l, &scope_l) {
            continue;
        }
        let has_other_scope = all_scopes
            .iter()
            .any(|other| *other != scope_l && claims::contains_token(&line_l, other));
        if has_other_scope {
            for sc in line_trimmed
                .split(';')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let sc_l = sc.to_lowercase();
                if claims::contains_token(&sc_l, &scope_l)
                    && (entity_l.is_empty() || claims::contains_token(&sc_l, &entity_l))
                {
                    matched.push(sc.to_owned());
                }
            }
        } else if entity_l.is_empty() || claims::contains_token(&line_l, &entity_l) {
            matched.push(line_trimmed.to_owned());
        }
    }

    matched
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EccGateDecision {
    Accepted {
        verified_parity: Vec<VerifiedParityNote>,
    },
    RejectedToTier0 {
        reason: String,
    },
}

fn excerpt(text: &str) -> String {
    text.chars().take(120).collect()
}

fn flatten(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Deterministic checks run locally before a rewrite is accepted.
#[derive(Clone, Debug, Default)]
pub struct DeterministicEcc;

impl DeterministicEcc {
    /// Checks `candidate_text` against `raw_atoms`, with no tool error flags.
    pub fn verify(
        raw_atoms: &[LogicalAtom],
        candidate_text: &str,
        active_constraints: &[ConstraintPiece],
    ) -> EccSyndrome {
        Self::check(raw_atoms, &[], candidate_text, active_constraints).syndrome
    }

    /// Checks `candidate_text` against `raw_atoms`. `errored` lists the atoms of tool results the
    /// tool itself flagged as errors.
    ///
    /// Active constraints whose text the raw atoms quote must still be quoted by the candidate;
    /// the ones it dropped are listed as missing and the verdict is at least `Patch`.
    pub fn check(
        raw_atoms: &[LogicalAtom],
        errored: &[AtomId],
        candidate_text: &str,
        active_constraints: &[ConstraintPiece],
    ) -> EccReport {
        let mut syndrome = EccSyndrome::accept();
        let mut missing_failures = Vec::new();

        if raw_atoms.is_empty() {
            return EccReport {
                syndrome,
                missing_failures,
            };
        }
        if candidate_text.trim().is_empty() {
            syndrome.polarity_flips.push(PolarityMismatch {
                raw_excerpt: "source text".into(),
                summary_excerpt: "(empty)".into(),
            });
            syndrome.status = EccVerdict::Reject;
            return EccReport {
                syndrome,
                missing_failures,
            };
        }

        // 1. Silent polarity flips and omitted failures.
        let outcome = Outcome::scan(raw_atoms, errored);
        if outcome.ever_failed {
            let names_failure = claims::mentions_failure(candidate_text)
                || outcome
                    .past_items
                    .iter()
                    .any(|item| claims::mentions_item(candidate_text, item));
            // Unattributed failure words alone are weak evidence: leaving them out is no flip.
            if !names_failure && outcome.strong_failure {
                let what = outcome
                    .failing
                    .first()
                    .map_or_else(|| "an earlier failure".to_owned(), |c| c.key.to_owned());
                syndrome.polarity_flips.push(PolarityMismatch {
                    raw_excerpt: format!("{what} failed"),
                    summary_excerpt: excerpt(candidate_text),
                });
            }
            if !outcome.failing.is_empty() {
                for check in &outcome.failing {
                    for item in check.items.iter().take(REQUIRED_ITEMS_PER_CHECK) {
                        if !claims::mentions_item(candidate_text, item) {
                            missing_failures.push(format!("{}: {item}", check.key));
                        }
                    }
                }
                let still = outcome
                    .failing
                    .iter()
                    .map(|c| c.key)
                    .collect::<Vec<_>>()
                    .join(", ");
                let failing_keys: Vec<&str> = outcome.failing.iter().map(|c| c.key).collect();
                for clause in
                    claims::unexcused_pass_claims(candidate_text, &outcome.passing, &failing_keys)
                {
                    syndrome.polarity_flips.push(PolarityMismatch {
                        raw_excerpt: format!("still failing: {still}"),
                        summary_excerpt: clause,
                    });
                }
            } else {
                for clause in claims::still_failing_claims(candidate_text) {
                    syndrome.polarity_flips.push(PolarityMismatch {
                        raw_excerpt: "the latest run passed".into(),
                        summary_excerpt: clause,
                    });
                }
            }
        }
        for missing in &missing_failures {
            syndrome.polarity_flips.push(PolarityMismatch {
                raw_excerpt: missing.clone(),
                summary_excerpt: "(not mentioned)".into(),
            });
        }
        if !syndrome.polarity_flips.is_empty() {
            syndrome.status = EccVerdict::Reject;
            return EccReport {
                syndrome,
                missing_failures,
            };
        }

        // 2. Exact values, most important first.
        let mut all: Vec<Literal> = Vec::new();
        // Keep stable encounter order for tie-breaking without a linear scan per literal.
        let mut positions = std::collections::BTreeMap::<String, usize>::new();
        for atom in raw_atoms {
            for lit in literals::extract(&atom.text) {
                if let Some(&index) = positions.get(&lit.text) {
                    let existing = &mut all[index];
                    existing.in_failure_line |= lit.in_failure_line;
                    existing.kind = existing.kind.min(lit.kind);
                } else {
                    positions.insert(lit.text.clone(), all.len());
                    all.push(lit);
                }
            }
        }
        let mut dropped: Vec<(usize, &Literal)> = all
            .iter()
            .enumerate()
            .filter(|(_, lit)| !literals::kept(candidate_text, lit))
            .collect();
        dropped.sort_by_key(|(idx, lit)| (!lit.in_failure_line, lit.kind, *idx));
        for (_, lit) in dropped.into_iter().take(MAX_DROPPED_LITERALS) {
            syndrome.dropped_exact_values.push(DroppedLiteral {
                literal: lit.text.clone(),
                context: format!(
                    "deterministic {}{}",
                    lit.kind.name(),
                    if lit.in_failure_line {
                        " on a failure line"
                    } else {
                        ""
                    }
                ),
            });
        }
        if !syndrome.dropped_exact_values.is_empty() {
            syndrome.status = EccVerdict::Patch;
        }

        // 3. Constraints that the source quotes.
        if active_constraints.is_empty() {
            return EccReport {
                syndrome,
                missing_failures,
            };
        }
        let flat_raw: Vec<String> = raw_atoms.iter().map(|a| flatten(&a.text)).collect();
        let flat_candidate = flatten(candidate_text);
        for constraint in active_constraints {
            if constraint.superseded_by.is_some() {
                continue;
            }
            let text = flatten(&constraint.text);
            if text.is_empty()
                || !flat_raw.iter().any(|raw| raw.contains(&text))
                || flat_candidate.contains(&text)
            {
                continue;
            }
            if !syndrome
                .missing_constraints
                .contains(&constraint.constraint_id)
            {
                syndrome.missing_constraints.push(constraint.constraint_id);
            }
            if syndrome.status == EccVerdict::Accept {
                syndrome.status = EccVerdict::Patch;
            }
        }

        EccReport {
            syndrome,
            missing_failures,
        }
    }

    /// Verifies each `(scope, entity)` failure/denial record in `receipt` independently against
    /// `candidate_text`, so identical relative paths across separate scopes (for example,
    /// checkouts A and B both containing `src/lib.rs`) are never confused.
    #[must_use]
    pub fn verify_factored_entities(
        receipt: &[EntityFailureState],
        candidate_text: &str,
    ) -> FactoredEccReport {
        let mut syndrome = EccSyndrome::accept();
        let mut findings = Vec::with_capacity(receipt.len());
        let mut unverified_indices = Vec::new();

        let all_scopes: std::collections::BTreeSet<String> = receipt
            .iter()
            .filter(|s| !s.scope.is_empty())
            .map(|s| s.scope.to_lowercase())
            .collect();

        for (idx, state) in receipt.iter().enumerate() {
            if state.outcome == EntityOutcomeKind::Success {
                findings.push(EntityEccFinding {
                    scope: state.scope.clone(),
                    entity: state.entity.clone(),
                    call_id: state.call_id.clone(),
                    outcome: state.outcome,
                    verified: true,
                    reason: None,
                });
                continue;
            }

            let scope_clauses =
                scope_entity_clauses(candidate_text, &state.scope, &state.entity, &all_scopes);
            let call_id_l = state.call_id.to_lowercase();
            let specific: Vec<&String> = if !call_id_l.is_empty() {
                scope_clauses
                    .iter()
                    .filter(|c| claims::contains_token(&c.to_lowercase(), &call_id_l))
                    .collect()
            } else {
                Vec::new()
            };
            let check_clauses: Vec<&str> = if !specific.is_empty() {
                specific.into_iter().map(String::as_str).collect()
            } else {
                scope_clauses.iter().map(String::as_str).collect()
            };

            let (verified, reason) = if check_clauses.is_empty() {
                (
                    false,
                    Some(format!(
                        "missing attributed {:?} record for scope={} entity={} call_id={}",
                        state.outcome, state.scope, state.entity, state.call_id
                    )),
                )
            } else {
                let mut flip_clause = None;
                for clause in &check_clauses {
                    let flips = claims::unexcused_pass_claims(clause, &[], &[]);
                    if let Some(first) = flips.into_iter().next() {
                        flip_clause = Some(first);
                        break;
                    }
                }
                if let Some(bad) = flip_clause {
                    (
                        false,
                        Some(format!(
                            "polarity flip for scope={} entity={} call_id={}: {bad}",
                            state.scope, state.entity, state.call_id
                        )),
                    )
                } else {
                    let matches_outcome = match state.outcome {
                        EntityOutcomeKind::Failed => check_clauses
                            .iter()
                            .any(|c| claims::mentions_failure(c)),
                        EntityOutcomeKind::Denied => {
                            check_clauses.iter().any(|c| mentions_denial(c))
                        }
                        EntityOutcomeKind::Success => true,
                    };
                    if matches_outcome {
                        (true, None)
                    } else {
                        (
                            false,
                            Some(format!(
                                "outcome {:?} not preserved for scope={} entity={} call_id={}",
                                state.outcome, state.scope, state.entity, state.call_id
                            )),
                        )
                    }
                }
            };

            if !verified {
                unverified_indices.push(idx);
                syndrome.status = EccVerdict::Reject;
                syndrome.polarity_flips.push(PolarityMismatch {
                    raw_excerpt: format!(
                        "{} {} ({}, {:?})",
                        state.scope, state.entity, state.call_id, state.outcome
                    ),
                    summary_excerpt: reason.clone().unwrap_or_default(),
                });
            }

            findings.push(EntityEccFinding {
                scope: state.scope.clone(),
                entity: state.entity.clone(),
                call_id: state.call_id.clone(),
                outcome: state.outcome,
                verified,
                reason,
            });
        }

        FactoredEccReport {
            status: syndrome.status,
            findings,
            unverified_indices,
            syndrome,
        }
    }

    /// Risk trigger deciding whether to invoke async `SmallLlmEcc` (~15-25% of spans).
    pub fn should_trigger_llm_ecc(raw_atoms: &[LogicalAtom], has_epoch_fallback: bool) -> bool {
        if has_epoch_fallback {
            return true;
        }
        if Outcome::scan(raw_atoms, &[]).ever_failed {
            return true;
        }
        raw_atoms.iter().any(|atom| {
            let lower = atom.text.to_ascii_lowercase();
            lower.contains("decision:")
                || lower.contains("switch from")
                || lower.contains("indemnity")
                || lower.contains("must not")
        })
    }
}

/// Deterministic Rust Kernel Gate: verifies every ECC syndrome literal directly against raw source bytes.
/// Hallucinated literals not found in raw bytes are discarded silently; polarity/integrity failures degrade to Tier 0.
pub fn apply_ecc_kernel_gate(
    raw_atoms: &[LogicalAtom],
    syndrome: &EccSyndrome,
    _active_constraints: &[ConstraintPiece],
) -> EccGateDecision {
    if syndrome.status == EccVerdict::Reject
        || !syndrome.polarity_flips.is_empty()
        || syndrome.ungrounded_claims.len() > 2
    {
        let reason = if !syndrome.polarity_flips.is_empty() {
            format!(
                "polarity flip detected: raw={} vs summary={}",
                syndrome.polarity_flips[0].raw_excerpt, syndrome.polarity_flips[0].summary_excerpt
            )
        } else {
            format!(
                "ECC rejected candidate (ungrounded={})",
                syndrome.ungrounded_claims.len()
            )
        };
        return EccGateDecision::RejectedToTier0 { reason };
    }

    let mut verified_parity = Vec::new();
    for dropped in &syndrome.dropped_exact_values {
        if dropped.literal.trim().is_empty() {
            continue;
        }
        if let Some(atom) = raw_atoms.iter().find(|a| a.text.contains(&dropped.literal))
            && !verified_parity
                .iter()
                .any(|v: &VerifiedParityNote| v.literal == dropped.literal)
        {
            verified_parity.push(VerifiedParityNote {
                literal: dropped.literal.clone(),
                span: atom.span.clone(),
            });
        }
    }

    EccGateDecision::Accepted { verified_parity }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{AtomId, BlobId, SourceSpan};

    fn atom(text: &str) -> LogicalAtom {
        LogicalAtom {
            atom_id: AtomId(1),
            span: SourceSpan::new(
                BlobId([1u8; 32]),
                0..text.len() as u64,
                1..2,
                Some(AtomId(1)),
            )
            .unwrap(),
            text: text.to_owned(),
            label: None,
        }
    }

    fn verdict(raw: &str, rewrite: &str) -> EccVerdict {
        DeterministicEcc::verify(&[atom(raw)], rewrite, &[]).status
    }

    #[test]
    fn deterministic_ecc_catches_polarity_flip_and_discards_hallucinated_parity() {
        let raw = vec![atom(
            "Cargo test: 1 FAILED in src/auth.rs:42 with JWT_SKEW_MS=300",
        )];

        let bad_syndrome = DeterministicEcc::verify(&raw, "All tests passed cleanly.", &[]);
        assert_eq!(bad_syndrome.status, EccVerdict::Reject);
        let decision = apply_ecc_kernel_gate(&raw, &bad_syndrome, &[]);
        assert!(matches!(decision, EccGateDecision::RejectedToTier0 { .. }));

        // Hallucinated parity literal from ML ECC gets silently filtered by Rust Kernel Gate.
        let ml_syndrome = EccSyndrome {
            status: EccVerdict::Patch,
            missing_constraints: vec![],
            polarity_flips: vec![],
            dropped_exact_values: vec![
                DroppedLiteral {
                    literal: "JWT_SKEW_MS=300".into(),
                    context: "real".into(),
                },
                DroppedLiteral {
                    literal: "FAKE_HALLUCINATED_KEY=999".into(),
                    context: "hallucinated".into(),
                },
            ],
            ungrounded_claims: vec![],
        };
        match apply_ecc_kernel_gate(&raw, &ml_syndrome, &[]) {
            EccGateDecision::Accepted { verified_parity } => {
                assert_eq!(verified_parity.len(), 1);
                assert_eq!(verified_parity[0].literal, "JWT_SKEW_MS=300");
            }
            _ => panic!("expected Accepted"),
        }
    }

    #[test]
    fn a_failure_fixed_by_a_later_run_may_be_reported_as_passing_but_not_left_out() {
        let fixed = vec![
            atom("cargo test: 1 FAILED in src/auth.rs"),
            atom("cargo test\ntest result: ok. 12 passed; 0 failed"),
        ];
        let good = DeterministicEcc::verify(
            &fixed,
            "Fixed the auth failure; all tests passed after the change.",
            &[],
        );
        assert!(good.polarity_flips.is_empty(), "{good:?}");
        assert_ne!(good.status, EccVerdict::Reject);

        let silent = DeterministicEcc::verify(&fixed, "All tests passed.", &[]);
        assert_eq!(
            silent.status,
            EccVerdict::Reject,
            "the failure is not mentioned"
        );

        // The newest status is still a failure: a pass claim is a flip even if it names it.
        let still = vec![
            atom("test result: ok. 3 passed; 0 failed"),
            atom("test result: FAILED. 2 passed; 1 failed"),
        ];
        let flip = DeterministicEcc::verify(&still, "Fixed the failure; all tests passed.", &[]);
        assert_eq!(flip.status, EccVerdict::Reject);
        // A pass and a failure on one line count as a failure.
        let mixed = vec![atom("1 FAILED, exit code 0 from the wrapper")];
        let mixed_flip =
            DeterministicEcc::verify(&mixed, "The failure is fixed; tests passed.", &[]);
        assert_eq!(mixed_flip.status, EccVerdict::Reject);
    }

    #[test]
    fn deterministic_ecc_catches_lowercase_status_and_endpoint_telemetry() {
        let raw = vec![atom(
            "Error: seq=7 endpoint=/v1/auth status=429 rate_limited region=us-east-1",
        )];
        let lossy = "Rate limit error observed on gateway.";
        let syndrome = DeterministicEcc::verify(&raw, lossy, &[]);
        assert_eq!(syndrome.status, EccVerdict::Patch);
        let dropped: Vec<&str> = syndrome
            .dropped_exact_values
            .iter()
            .map(|d| d.literal.as_str())
            .collect();
        assert!(dropped.contains(&"endpoint=/v1/auth"));
        assert!(dropped.contains(&"status=429"));
    }

    #[test]
    fn deterministic_ecc_catches_dropped_currency_and_iso_dates() {
        let raw = vec![atom("User redeemed a $5 coupon on 2023-05-21 at Target.")];
        let lossy = "User redeemed a coupon at the store.";
        let syndrome = DeterministicEcc::verify(&raw, lossy, &[]);
        assert_eq!(syndrome.status, EccVerdict::Patch);
        let dropped: Vec<&str> = syndrome
            .dropped_exact_values
            .iter()
            .map(|d| d.literal.as_str())
            .collect();
        assert!(dropped.contains(&"$5"), "dropped={dropped:?}");
        assert!(dropped.contains(&"2023-05-21"), "dropped={dropped:?}");
    }

    #[test]
    fn audit_probes_for_missed_failures_are_rejected() {
        assert_eq!(
            verdict("exit code 3", "Everything succeeded, no problems."),
            EccVerdict::Reject
        );
        assert_eq!(
            verdict(
                "error: could not compile `app`",
                "Build is clean and all tests passed."
            ),
            EccVerdict::Reject
        );
        assert_eq!(
            verdict(
                "Traceback (most recent call last):\n  File \"a.py\", line 1, in <module>\nValueError: bad value",
                "The run completed fine."
            ),
            EccVerdict::Reject
        );
        assert_eq!(verdict("exit=2", "All tests passed."), EccVerdict::Reject);
        assert_eq!(
            verdict(
                "test auth::login ... FAILED\ntest result: FAILED. 1 passed; 1 failed",
                "Fixed the failing test; no error handling left."
            ),
            EccVerdict::Reject,
            "the failing test is not named"
        );
    }

    #[test]
    fn count_aware_failure_reports_are_not_pass_claims() {
        let raw = "FAILED tests/test_a.py::test_one\n=== 10 failed, 90 passed in 3.2s ===";
        assert_ne!(
            verdict(
                raw,
                "pytest: 90 passed, 10 failed (`tests/test_a.py::test_one` among them)."
            ),
            EccVerdict::Reject
        );
        let raw = "test auth::t ... FAILED\ntest result: FAILED. 42 passed; 1 failed";
        assert_ne!(
            verdict(raw, "42 tests passed, 1 failed (`auth::t`)."),
            EccVerdict::Reject
        );
    }

    #[test]
    fn corrupted_values_and_empty_rewrites_are_caught() {
        let raw = "config JWT_SKEW_MS=300 applied";
        let syn = DeterministicEcc::verify(&[atom(raw)], "Set JWT_SKEW_MS=3000.", &[]);
        assert_eq!(syn.status, EccVerdict::Patch);
        assert!(
            syn.dropped_exact_values
                .iter()
                .any(|d| d.literal == "JWT_SKEW_MS=300")
        );
        assert_eq!(verdict(raw, "  \n"), EccVerdict::Reject);
        assert_eq!(verdict(raw, "Set JWT_SKEW_MS=300."), EccVerdict::Accept);
    }

    #[test]
    fn dropped_literals_are_ranked_by_importance_not_by_position() {
        let raw = "see src/aaa.rs and src/bbb.rs and src/ccc.rs and /usr/lib/x.so\nbuild step failed with exit code 7";
        let syn = DeterministicEcc::verify(&[atom(raw)], "It failed.", &[]);
        assert_eq!(syn.status, EccVerdict::Patch, "{syn:?}");
        assert_eq!(syn.dropped_exact_values[0].literal, "exit code 7");
    }

    #[test]
    fn a_quoted_active_constraint_the_candidate_drops_is_reported() {
        use crate::algebra::{AuthorityTier, SensitivityTier, TrustMask};
        use crate::wire::TenantKey;
        let raw = atom("User said: never delete the production database.");
        let constraint = ConstraintPiece::new(
            &TenantKey::from_bytes([3u8; 32]),
            ConstraintId(7),
            "Never delete the production database.",
            AuthorityTier::User,
            TrustMask::from_tier(AuthorityTier::User),
            SensitivityTier::Internal,
            raw.span.clone(),
            1,
            1,
        )
        .unwrap();
        let drops = DeterministicEcc::verify(
            std::slice::from_ref(&raw),
            "The user gave an instruction.",
            std::slice::from_ref(&constraint),
        );
        assert_eq!(drops.missing_constraints, vec![ConstraintId(7)]);
        assert_eq!(drops.status, EccVerdict::Patch);
        let keeps = DeterministicEcc::verify(
            std::slice::from_ref(&raw),
            "User: never delete the production database.",
            std::slice::from_ref(&constraint),
        );
        assert!(keeps.missing_constraints.is_empty());
    }
}
