use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use compressllm_core::{AuthorityTier, SensitivityTier, SourceSpan, TenantKey};
use compressllm_store::crypto::tenant_namespace;
use serde::{Deserialize, Serialize};

use crate::error::RuntimeError;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Scope {
    Session,
    Project(String),
    User(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromotedFact {
    pub fact_id: u64,
    pub scope: Scope,
    pub text: String,
    pub authority: AuthorityTier,
    pub sensitivity: SensitivityTier,
    pub source_span: SourceSpan,
    pub source_session: String,
    pub reason: String,
    pub promoted_at_ns: u64,
}

/// Strictly session-isolated by default; promotes facts across sessions ONLY on explicit request.
#[derive(Clone, Default)]
pub struct ScopeStore {
    inner: Arc<RwLock<ScopeInner>>,
}

#[derive(Default)]
struct ScopeInner {
    facts: BTreeMap<([u8; 32], Scope), Vec<PromotedFact>>,
    next_fact_id: u64,
}

impl ScopeStore {
    pub fn new() -> Self {
        Self::default()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn promote(
        &self,
        tenant: &TenantKey,
        scope: Scope,
        text: impl Into<String>,
        caller_authority: AuthorityTier,
        source_authority: AuthorityTier,
        sensitivity: SensitivityTier,
        source_span: SourceSpan,
        source_session: impl Into<String>,
        reason: impl Into<String>,
        promoted_at_ns: u64,
        allow_restricted: bool,
    ) -> Result<PromotedFact, RuntimeError> {
        if matches!(scope, Scope::Session) {
            return Err(RuntimeError::PromotionDenied(
                "cannot cross-session promote into Scope::Session".into(),
            ));
        }
        if !caller_authority.is_high_integrity() {
            return Err(RuntimeError::PromotionDenied(format!(
                "authority {:?} cannot promote cross-session memory",
                caller_authority
            )));
        }
        if source_authority < AuthorityTier::Assistant {
            return Err(RuntimeError::PromotionDenied(format!(
                "untrusted source tier {:?} cannot be promoted without verification",
                source_authority
            )));
        }
        if sensitivity == SensitivityTier::Restricted && !allow_restricted {
            return Err(RuntimeError::PromotionDenied(
                "Restricted sensitivity span cannot promote cross-session without explicit override"
                    .into(),
            ));
        }

        let ns = tenant_namespace(tenant);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| RuntimeError::CompactionFailed("scope rwlock poisoned".into()))?;
        guard.next_fact_id += 1;
        let fact = PromotedFact {
            fact_id: guard.next_fact_id,
            scope: scope.clone(),
            text: text.into(),
            authority: source_authority,
            sensitivity,
            source_span,
            source_session: source_session.into(),
            reason: reason.into(),
            promoted_at_ns,
        };
        guard
            .facts
            .entry((ns, scope))
            .or_default()
            .push(fact.clone());
        Ok(fact)
    }

    pub fn list_facts(
        &self,
        tenant: &TenantKey,
        scope: &Scope,
    ) -> Result<Vec<PromotedFact>, RuntimeError> {
        let ns = tenant_namespace(tenant);
        let guard = self
            .inner
            .read()
            .map_err(|_| RuntimeError::CompactionFailed("scope rwlock poisoned".into()))?;
        Ok(guard
            .facts
            .get(&(ns, scope.clone()))
            .cloned()
            .unwrap_or_default())
    }

    pub fn query_scope(
        &self,
        tenant: &TenantKey,
        scope: &Scope,
        query: &str,
    ) -> Result<Vec<PromotedFact>, RuntimeError> {
        let needle = query.to_ascii_lowercase();
        let all = self.list_facts(tenant, scope)?;
        Ok(all
            .into_iter()
            .filter(|f| needle.is_empty() || f.text.to_ascii_lowercase().contains(&needle))
            .collect())
    }

    pub fn export_facts(&self, tenant: &TenantKey) -> Result<Vec<PromotedFact>, RuntimeError> {
        let ns = tenant_namespace(tenant);
        let guard = self
            .inner
            .read()
            .map_err(|_| RuntimeError::CompactionFailed("scope rwlock poisoned".into()))?;
        let mut out = Vec::new();
        for ((row_ns, _), list) in &guard.facts {
            if *row_ns == ns {
                out.extend(list.iter().cloned());
            }
        }
        Ok(out)
    }

    pub fn import_facts(
        &self,
        tenant: &TenantKey,
        facts: Vec<PromotedFact>,
    ) -> Result<(), RuntimeError> {
        let ns = tenant_namespace(tenant);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| RuntimeError::CompactionFailed("scope rwlock poisoned".into()))?;
        for fact in facts {
            if fact.fact_id >= guard.next_fact_id {
                guard.next_fact_id = fact.fact_id;
            }
            let list = guard.facts.entry((ns, fact.scope.clone())).or_default();
            if !list.iter().any(|existing| existing.fact_id == fact.fact_id) {
                list.push(fact);
            }
        }
        Ok(())
    }
}
