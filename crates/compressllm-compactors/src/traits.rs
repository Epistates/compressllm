use async_trait::async_trait;
use compressllm_core::{
    CompactionDraft, CompactionFailure, CompactionJob, ConstraintId, EntityId, HandleId,
    SensitivityTier, ecc::EccSyndrome, overlay::IsolatedSupersedingInput, piece::ConstraintPiece,
    segment::LogicalAtom,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Bring-Your-Own-Caller (BYOC) LLM invocation trait for API gateways, Bedrock/Vertex, or local runners.
#[async_trait]
pub trait LlmCaller: Send + Sync {
    fn model_id(&self) -> &str;
    fn max_allowed_sensitivity(&self) -> SensitivityTier;
    async fn complete(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        max_tokens: u32,
    ) -> Result<String, CompactionFailure>;
}

/// Formats a standard OpenAI Chat Completions JSON request body for BYOC HTTP adapters.
pub fn build_openai_chat_request(
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: u32,
) -> Value {
    json!({
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            { "role": "system", "content": system_prompt },
            { "role": "user", "content": user_prompt }
        ]
    })
}

/// Parses an OpenAI Chat Completions JSON response into text.
pub fn parse_openai_chat_response(body: &Value) -> Result<String, CompactionFailure> {
    body.get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c0| c0.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| {
            CompactionFailure::ProviderError("missing choices[0].message.content".into())
        })
}

/// Formats an Anthropic Messages API JSON request body for BYOC HTTP adapters.
pub fn build_anthropic_messages_request(
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: u32,
) -> Value {
    json!({
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "system": system_prompt,
        "messages": [
            { "role": "user", "content": user_prompt }
        ]
    })
}

/// Parses an Anthropic Messages API JSON response into text.
pub fn parse_anthropic_messages_response(body: &Value) -> Result<String, CompactionFailure> {
    body.get("content")
        .and_then(|c| c.get(0))
        .and_then(|c0| c0.get("text"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| CompactionFailure::ProviderError("missing content[0].text".into()))
}

#[async_trait]
pub trait CompactorStage: Send + Sync {
    fn name(&self) -> &str;
    fn max_allowed_sensitivity(&self) -> SensitivityTier;
    async fn compact(&self, job: &CompactionJob) -> Result<CompactionDraft, CompactionFailure>;
}

#[async_trait]
pub trait VerifierStage: Send + Sync {
    fn name(&self) -> &str;
    fn max_allowed_sensitivity(&self) -> SensitivityTier;
    async fn verify(
        &self,
        raw_atoms: &[LogicalAtom],
        candidate_text: &str,
        active_constraints: &[ConstraintPiece],
    ) -> Result<EccSyndrome, CompactionFailure>;
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArchivedCandidate {
    pub handle: HandleId,
    pub excerpt: String,
    pub entities: Vec<EntityId>,
    pub score_bps: u32,
    pub raw_tokens: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum PrefetchDecision {
    None,
    Hints(Vec<String>),
    Mount {
        handle: HandleId,
        page: u32,
        max_tokens: u32,
    },
}

#[async_trait]
pub trait PrefetchRouter: Send + Sync {
    fn max_allowed_sensitivity(&self) -> SensitivityTier;
    async fn route(
        &self,
        query: &str,
        candidates: &[ArchivedCandidate],
    ) -> Result<PrefetchDecision, CompactionFailure>;
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstraintClassification {
    pub new_rule: Option<String>,
    pub supersedes: Option<ConstraintId>,
}

/// Strictly isolated classifier accepting only `(active_L_pin, new_user_turn_verbatim)`.
#[async_trait]
pub trait ConstraintClassifier: Send + Sync {
    fn max_allowed_sensitivity(&self) -> SensitivityTier;
    async fn classify(
        &self,
        input: &IsolatedSupersedingInput,
    ) -> Result<ConstraintClassification, CompactionFailure>;
}

/// Optional dense embedding provider used for hybrid BM25 + vector RRF recall.
#[async_trait]
pub trait EmbedderStage: Send + Sync {
    fn model_id(&self) -> &str;
    fn max_allowed_sensitivity(&self) -> SensitivityTier;
    async fn embed_documents(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>, CompactionFailure>;
    async fn embed_query(&self, query: &str) -> Result<Vec<f32>, CompactionFailure> {
        let mut out = self.embed_documents(&[query.to_owned()]).await?;
        out.pop().ok_or_else(|| {
            CompactionFailure::ProviderError("embedder returned empty vector".into())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_helpers_build_and_parse_openai_and_anthropic_json() {
        let oa_req = build_openai_chat_request("gpt-4o-mini", "sys", "usr", 256);
        assert_eq!(oa_req["model"], "gpt-4o-mini");
        let oa_resp = json!({ "choices": [{ "message": { "content": "ok [1]" } }] });
        assert_eq!(parse_openai_chat_response(&oa_resp).unwrap(), "ok [1]");

        let ant_req = build_anthropic_messages_request("claude-haiku", "sys", "usr", 256);
        assert_eq!(ant_req["system"], "sys");
        let ant_resp = json!({ "content": [{ "type": "text", "text": "done [1]" }] });
        assert_eq!(
            parse_anthropic_messages_response(&ant_resp).unwrap(),
            "done [1]"
        );
    }
}
