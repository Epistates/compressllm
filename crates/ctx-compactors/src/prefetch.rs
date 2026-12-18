use std::collections::BTreeSet;
use std::sync::Arc;

use async_trait::async_trait;
use ctx_core::{CompactionFailure, HandleId, SensitivityTier};

use crate::traits::{ArchivedCandidate, LlmCaller, PrefetchDecision, PrefetchRouter};

/// Zero-LLM `<1ms` read-time prefetch router (`SensitivityTier::Restricted`).
#[derive(Clone, Debug)]
pub struct DeterministicGraphRouter {
    pub hint_threshold_bps: u32,
    pub auto_mount_threshold_bps: Option<u32>,
    pub max_hints: usize,
    pub mount_budget_tokens: u32,
}

impl Default for DeterministicGraphRouter {
    fn default() -> Self {
        Self {
            hint_threshold_bps: 2_500,
            auto_mount_threshold_bps: None,
            max_hints: 5,
            mount_budget_tokens: 600,
        }
    }
}

impl DeterministicGraphRouter {
    pub fn mode0_auto_mount() -> Self {
        Self {
            hint_threshold_bps: 2_000,
            auto_mount_threshold_bps: Some(4_500),
            max_hints: 5,
            mount_budget_tokens: 600,
        }
    }
}

#[async_trait]
impl PrefetchRouter for DeterministicGraphRouter {
    fn max_allowed_sensitivity(&self) -> SensitivityTier {
        SensitivityTier::Restricted
    }

    async fn route(
        &self,
        query: &str,
        candidates: &[ArchivedCandidate],
    ) -> Result<PrefetchDecision, CompactionFailure> {
        if candidates.is_empty() || query.trim().is_empty() {
            return Ok(PrefetchDecision::None);
        }

        let q_terms: BTreeSet<String> = query
            .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '.')
            .filter(|t| t.len() >= 3)
            .map(|t| t.to_ascii_lowercase())
            .collect();

        let mut scored: Vec<(u32, &ArchivedCandidate)> = candidates
            .iter()
            .map(|cand| {
                let mut score = cand.score_bps;
                if !q_terms.is_empty() {
                    let hay = format!(
                        "{} {}",
                        cand.excerpt.to_ascii_lowercase(),
                        cand.entities
                            .iter()
                            .map(|e| e.label().to_ascii_lowercase())
                            .collect::<Vec<_>>()
                            .join(" ")
                    );
                    let hits = q_terms.iter().filter(|t| hay.contains(t.as_str())).count() as u32;
                    let lex = hits.saturating_mul(10_000) / (q_terms.len() as u32);
                    score = score.max(lex);
                }
                (score, cand)
            })
            .filter(|(s, _)| *s >= self.hint_threshold_bps)
            .collect();

        if scored.is_empty() {
            return Ok(PrefetchDecision::None);
        }

        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.handle.cmp(&b.1.handle)));

        if let Some(mount_thresh) = self.auto_mount_threshold_bps {
            if scored[0].0 >= mount_thresh {
                return Ok(PrefetchDecision::Mount {
                    handle: scored[0].1.handle,
                    page: 1,
                    max_tokens: self.mount_budget_tokens,
                });
            }
        }

        let hints = scored
            .into_iter()
            .take(self.max_hints)
            .map(|(_, c)| {
                let short: String = c.excerpt.chars().take(72).collect();
                format!("[archived: {} {short}]", c.handle)
            })
            .collect();
        Ok(PrefetchDecision::Hints(hints))
    }
}

/// Optional ephemeral LLM prefetch router returning `NONE`, `HINT`, or `MOUNT`.
pub struct LlmPrefetchRouter<C: LlmCaller> {
    pub caller: Arc<C>,
    pub mount_budget_tokens: u32,
}

#[async_trait]
impl<C: LlmCaller + 'static> PrefetchRouter for LlmPrefetchRouter<C> {
    fn max_allowed_sensitivity(&self) -> SensitivityTier {
        self.caller.max_allowed_sensitivity()
    }

    async fn route(
        &self,
        query: &str,
        candidates: &[ArchivedCandidate],
    ) -> Result<PrefetchDecision, CompactionFailure> {
        if candidates.is_empty() || query.trim().is_empty() {
            return Ok(PrefetchDecision::None);
        }
        let cand_text: String = candidates
            .iter()
            .take(5)
            .map(|c| format!("{} ({}t): {}", c.handle, c.raw_tokens, c.excerpt))
            .collect::<Vec<_>>()
            .join("\n");

        let resp = self
            .caller
            .complete(
                "Return ONLY one line: `NONE`, `HINT <#id> [<#id2>]`, or `MOUNT <#id> <page>`.",
                &format!("QUERY:\n{query}\n\nCANDIDATES:\n{cand_text}"),
                64,
            )
            .await?;

        let trimmed = resp.trim();
        if let Some(rest) = trimmed.strip_prefix("MOUNT") {
            let mut parts = rest.split_whitespace();
            if let Some(h_str) = parts.next() {
                if let Some(handle) = HandleId::parse_rendered(h_str) {
                    let page = parts
                        .next()
                        .and_then(|p| p.parse::<u32>().ok())
                        .unwrap_or(1);
                    return Ok(PrefetchDecision::Mount {
                        handle,
                        page,
                        max_tokens: self.mount_budget_tokens,
                    });
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("HINT") {
            let hints = candidates
                .iter()
                .filter(|c| rest.contains(&c.handle.to_string()))
                .map(|c| format!("[archived: {} {}]", c.handle, c.excerpt))
                .collect::<Vec<_>>();
            if !hints.is_empty() {
                return Ok(PrefetchDecision::Hints(hints));
            }
        }
        Ok(PrefetchDecision::None)
    }
}
