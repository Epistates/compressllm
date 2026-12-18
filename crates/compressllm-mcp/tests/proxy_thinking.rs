//! A model with preserved thinking signs each thinking block with a fingerprint of `system`,
//! `tools` and every earlier message. These tests run the proxy against an upstream that enforces
//! that rule the way the provider does: it makes the signatures itself and rejects a request whose
//! prefix moved after a block was made.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Mutex;

use compressllm_compactors::{ArchivedCandidate, PrefetchDecision, PrefetchRouter};
use compressllm_core::{BranchId, CompactionFailure, SensitivityTier, TenantKey, TokenBudget};
use compressllm_mcp::{
    LocalApiProxy, McpError, PreservedThinking, ProxyConfig, ProxyUpstreamResponse,
    UpstreamForwarder,
};
use compressllm_runtime::{ContextSession, ContextSessionBuilder, PersonaPreset, RuntimeConfig};
use compressllm_store::{DurabilityMode, InMemoryStore, SqliteStore};
use tempfile::TempDir;

const MODEL: &str = "claude-opus-5-5";
const BETA: &str = "thinking-binding-controls-2026-08-01";

/// Everything one request sent: the body and the headers.
struct Sent {
    body: Value,
    headers: Vec<(String, String)>,
}

/// An upstream that signs thinking and checks it, like a model with preserved thinking.
///
/// Every answer starts with a thinking block whose text is empty (the signature holds the
/// reasoning), and every other answer adds a redacted block. A signature is the fingerprint of
/// `system`, `tools` and the messages before the block, plus the signature of the thinking block
/// before it. A request that sends a block whose fingerprint is not the one it got is answered
/// with the provider's 400, or, with `drop_block`, drops the block and says so.
struct Provider {
    calls: Mutex<Vec<Sent>>,
    answers: AtomicU64,
}

/// A hash of a value that ignores key order and `cache_control`.
fn feed(h: &mut blake3::Hasher, v: &Value) {
    match v {
        Value::Object(o) => {
            let mut keys: Vec<_> = o.keys().filter(|k| *k != "cache_control").collect();
            keys.sort();
            h.update(b"{");
            for k in keys {
                h.update(k.as_bytes());
                feed(h, &o[k]);
            }
            h.update(b"}");
        }
        Value::Array(a) => {
            h.update(b"[");
            a.iter().for_each(|x| feed(h, x));
            h.update(b"]");
        }
        other => {
            h.update(other.to_string().as_bytes());
        }
    }
}

fn is_thinking(b: &Value) -> bool {
    matches!(b["type"].as_str(), Some("thinking" | "redacted_thinking"))
}

/// The message as the fingerprint sees it: no thinking blocks.
fn without_thinking(m: &Value) -> Value {
    let mut m = m.clone();
    if let Some(blocks) = m["content"].as_array_mut() {
        blocks.retain(|b| !is_thinking(b));
    }
    m
}

fn mismatch_error(path: &str) -> Value {
    json!({ "type": "error", "error": { "type": "invalid_request_error",
        "message": format!("{path}: Invalid `signature` in `thinking` block. The block is bound to a different conversation. Remove the block, or set `thinking.block_binding.prefix_mismatch_behavior` to \"drop_block\".") } })
}

impl Provider {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            calls: Mutex::new(Vec::new()),
            answers: AtomicU64::new(0),
        })
    }

    async fn requests(&self) -> Vec<Value> {
        self.calls
            .lock()
            .await
            .iter()
            .map(|c| c.body.clone())
            .collect()
    }

    async fn headers_of_last(&self) -> Vec<(String, String)> {
        self.calls.lock().await.last().unwrap().headers.clone()
    }

    fn judge(&self, body: &Value, headers: &[(String, String)]) -> Result<Value, Value> {
        let setting = body.pointer("/thinking/block_binding/prefix_mismatch_behavior");
        let beta = headers
            .iter()
            .any(|(k, v)| k == "anthropic-beta" && v.contains(BETA));
        if setting.is_some() && !beta {
            return Err(
                json!({ "type": "error", "error": { "type": "invalid_request_error",
                "message": format!("That setting requires the `{BETA}` value in the `anthropic-beta` header.") } }),
            );
        }
        let drop_block = setting.and_then(Value::as_str) == Some("drop_block");
        let mut h = blake3::Hasher::new();
        feed(&mut h, &body["system"]);
        feed(&mut h, &body["tools"]);
        let mut prev = "-".to_owned();
        let mut transformations = Vec::new();
        for (i, m) in body["messages"].as_array().unwrap().iter().enumerate() {
            if m["role"] == "assistant" {
                for (k, b) in m["content"].as_array().into_iter().flatten().enumerate() {
                    if !is_thinking(b) {
                        continue;
                    }
                    let sig = b["signature"].as_str().or(b["data"].as_str()).unwrap_or("");
                    let want = format!("{}|{prev}", h.clone().finalize().to_hex());
                    let path = format!("messages.{i}.content.{k}");
                    if sig == want {
                        prev = sig.to_owned();
                    } else if drop_block {
                        transformations.push(json!({ "type": "thinking_dropped", "path": path,
                            "reason": "prefix_binding_mismatch" }));
                    } else {
                        return Err(mismatch_error(&path));
                    }
                }
            }
            feed(&mut h, &without_thinking(m));
        }
        let n = self.answers.fetch_add(1, Ordering::Relaxed) + 1;
        let at = h.finalize().to_hex();
        let sig = format!("{at}|{prev}");
        let mut content = vec![json!({ "type": "thinking", "thinking": "", "signature": sig })];
        if n.is_multiple_of(2) {
            // A redacted block is bound like the other, after the block before it.
            content.push(json!({ "type": "redacted_thinking", "data": format!("{at}|{sig}") }));
        }
        let last_text = body["messages"]
            .as_array()
            .and_then(|m| m.last())
            .map(|m| m.to_string())
            .unwrap_or_default();
        if last_text.contains("USE_TOOL") {
            content.push(
                json!({ "type": "tool_use", "id": format!("toolu_{n}"), "name": "read",
                "input": { "path": format!("file{n}.rs") } }),
            );
        } else {
            content.push(json!({ "type": "text", "text": format!("answer {n}") }));
        }
        Ok(
            json!({ "id": format!("msg_{n}"), "type": "message", "role": "assistant",
            "model": MODEL, "content": content,
            "usage": { "input_tokens": 10, "output_tokens": 2 },
            "input_transformations": transformations }),
        )
    }
}

#[async_trait]
impl UpstreamForwarder for Provider {
    async fn forward(
        &self,
        _path: &str,
        wire_payload: Value,
        headers: &[(String, String)],
    ) -> Result<ProxyUpstreamResponse, McpError> {
        let verdict = self.judge(&wire_payload, headers);
        self.calls.lock().await.push(Sent {
            body: wire_payload,
            headers: headers.to_vec(),
        });
        Ok(match verdict {
            Ok(body) => ProxyUpstreamResponse::new(200, body),
            Err(body) => ProxyUpstreamResponse {
                status: 400,
                headers: vec![("request-id".into(), "req_prefix".into())],
                body,
            },
        })
    }
}

fn tenant() -> TenantKey {
    TenantKey::from_bytes([0x44; 32])
}

/// A router that offers a note on every request, as retrieval does when something relevant is
/// archived. The kernel puts it after the newest message for that request only.
struct NoteRouter(AtomicU64);

#[async_trait]
impl PrefetchRouter for NoteRouter {
    fn max_allowed_sensitivity(&self) -> SensitivityTier {
        SensitivityTier::Restricted
    }

    async fn route(
        &self,
        _query: &str,
        _candidates: &[ArchivedCandidate],
    ) -> Result<PrefetchDecision, CompactionFailure> {
        let n = self.0.fetch_add(1, Ordering::Relaxed);
        Ok(PrefetchDecision::Hints(vec![format!(
            "[hint: TAILNOTE_{n}]"
        )]))
    }
}

fn roomy_session() -> Arc<ContextSession<InMemoryStore>> {
    let (config, policy) =
        RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant(), "proxy-think");
    Arc::new(
        ContextSessionBuilder::new(Arc::new(InMemoryStore::new()), config, policy)
            .with_prefetch_router(Arc::new(NoteRouter(AtomicU64::new(0))))
            .build()
            .unwrap(),
    )
}

fn tiny_builder<S>(store: Arc<S>, max_tokens: u64) -> ContextSessionBuilder<S>
where
    S: compressllm_store::BlobStore
        + compressllm_store::RefStore
        + compressllm_store::FtsIndex
        + 'static,
{
    let (mut config, mut policy) =
        RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant(), "proxy-think");
    config.budget = TokenBudget::new(max_tokens)
        .with_safety_margin(100, 500)
        .with_page_token_limit(240);
    policy.sync_compaction = true;
    policy.auto_embed_on_ingest = false;
    ContextSessionBuilder::new(store, config, policy)
}

fn tiny_session(max_tokens: u64) -> Arc<ContextSession<InMemoryStore>> {
    Arc::new(
        tiny_builder(Arc::new(InMemoryStore::new()), max_tokens)
            .build()
            .unwrap(),
    )
}

type Proxy<S> = LocalApiProxy<S>;

/// A reply to the client: status, the raw header block and the body.
struct Reply {
    status: u16,
    head: String,
    body: Value,
}

impl Reply {
    fn header(&self, name: &str) -> Option<String> {
        self.head.lines().find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.trim()
                .eq_ignore_ascii_case(name)
                .then(|| v.trim().to_owned())
        })
    }

    fn removed(&self) -> usize {
        self.header("x-compressllm-thinking-removed")
            .map_or(0, |v| v.parse().unwrap())
    }
}

async fn post<S>(proxy: &Proxy<S>, headers: &[(&str, &str)], body: &Value) -> Reply
where
    S: compressllm_store::BlobStore
        + compressllm_store::RefStore
        + compressllm_store::FtsIndex
        + compressllm_store::traits::ConversationStore
        + 'static,
{
    post_to(proxy, "/v1/messages", headers, body).await
}

async fn post_to<S>(proxy: &Proxy<S>, path: &str, headers: &[(&str, &str)], body: &Value) -> Reply
where
    S: compressllm_store::BlobStore
        + compressllm_store::RefStore
        + compressllm_store::FtsIndex
        + compressllm_store::traits::ConversationStore
        + 'static,
{
    let payload = serde_json::to_vec(body).unwrap();
    let mut head = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        payload.len()
    );
    for (k, v) in headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    let mut raw = head.into_bytes();
    raw.extend_from_slice(&payload);
    let (mut client, server) = tokio::io::duplex(1 << 22);
    let p = proxy.clone();
    let srv = tokio::spawn(async move { p.handle_http_connection(server).await });
    client.write_all(&raw).await.unwrap();
    client.shutdown().await.unwrap();
    let mut resp = Vec::new();
    client.read_to_end(&mut resp).await.unwrap();
    let _ = srv.await;
    let text = String::from_utf8(resp).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    Reply {
        status,
        head: head.to_owned(),
        body: serde_json::from_str(body).unwrap_or(Value::Null),
    }
}

/// A client that sends its whole history each time and keeps every answer as it got it.
struct Chat {
    history: Vec<Value>,
    headers: Vec<(String, String)>,
    extra: Value,
    system: Value,
    tools: Value,
}

impl Chat {
    fn new(id: &str) -> Self {
        Self {
            history: Vec::new(),
            headers: vec![("x-compressllm-conversation".into(), id.into())],
            extra: json!({ "thinking": { "type": "adaptive" } }),
            system: json!("You are a careful coding agent."),
            tools: json!([{ "name": "read", "description": "Read a file",
                "input_schema": { "type": "object", "properties": { "path": { "type": "string" } } } }]),
        }
    }

    fn body(&self) -> Value {
        let mut body = json!({ "model": MODEL, "max_tokens": 1024, "system": self.system,
            "tools": self.tools, "messages": self.history });
        for (k, v) in self.extra.as_object().unwrap() {
            body[k] = v.clone();
        }
        body
    }

    async fn call<S>(&mut self, proxy: &Proxy<S>) -> Reply
    where
        S: compressllm_store::BlobStore
            + compressllm_store::RefStore
            + compressllm_store::FtsIndex
            + compressllm_store::traits::ConversationStore
            + 'static,
    {
        let headers: Vec<(&str, &str)> = self
            .headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let reply = post(proxy, &headers, &self.body()).await;
        if reply.status == 200 {
            self.history
                .push(json!({ "role": "assistant", "content": reply.body["content"] }));
        }
        reply
    }

    async fn say<S>(&mut self, proxy: &Proxy<S>, text: &str) -> Reply
    where
        S: compressllm_store::BlobStore
            + compressllm_store::RefStore
            + compressllm_store::FtsIndex
            + compressllm_store::traits::ConversationStore
            + 'static,
    {
        self.history
            .push(json!({ "role": "user", "content": text }));
        self.call(proxy).await
    }

    /// Answers the tool call the last answer made.
    async fn tool_result<S>(&mut self, proxy: &Proxy<S>, result: &str, then: Vec<Value>) -> Reply
    where
        S: compressllm_store::BlobStore
            + compressllm_store::RefStore
            + compressllm_store::FtsIndex
            + compressllm_store::traits::ConversationStore
            + 'static,
    {
        let id = self.history.last().unwrap()["content"]
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["type"] == "tool_use")
            .expect("the last answer called a tool")["id"]
            .clone();
        self.history.push(json!({ "role": "user", "content": [
            { "type": "tool_result", "tool_use_id": id, "content": result } ] }));
        self.history.extend(then);
        self.call(proxy).await
    }
}

fn plain<S>(session: Arc<ContextSession<S>>, fwd: Arc<Provider>) -> Proxy<S>
where
    S: compressllm_store::BlobStore
        + compressllm_store::RefStore
        + compressllm_store::FtsIndex
        + 'static,
    S: compressllm_store::traits::ConversationStore,
{
    LocalApiProxy::new(session, fwd)
}

fn long_text(tag: &str, n: usize) -> String {
    format!("{tag}: ") + &"lorem ipsum dolor sit amet ".repeat(n)
}

/// A request body's `system`, `tools` and messages without `cache_control`.
fn shape(body: &Value) -> (Value, Value, Vec<Value>) {
    fn strip(v: &Value) -> Value {
        match v {
            Value::Object(o) => Value::Object(
                o.iter()
                    .filter(|(k, _)| *k != "cache_control")
                    .map(|(k, v)| (k.clone(), strip(v)))
                    .collect(),
            ),
            Value::Array(a) => Value::Array(a.iter().map(strip).collect()),
            other => other.clone(),
        }
    }
    (
        strip(&body["system"]),
        strip(&body["tools"]),
        body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(strip)
            .collect(),
    )
}

/// Asserts that `next` is `prev` with more messages after it: the same `system` and `tools`, and
/// every earlier message exactly as it was, thinking included.
fn assert_extends(prev: &Value, next: &Value, what: &str) {
    let (ps, pt, pm) = shape(prev);
    let (ns, nt, nm) = shape(next);
    assert_eq!(ps, ns, "{what}: system moved");
    assert_eq!(pt, nt, "{what}: tools moved");
    assert!(nm.len() > pm.len(), "{what}: no new messages");
    for (i, (a, b)) in pm.iter().zip(&nm).enumerate() {
        assert_eq!(a, b, "{what}: message {i} changed");
    }
}

fn thinking_in_assistants(body: &Value) -> usize {
    body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == "assistant")
        .flat_map(|m| m["content"].as_array().unwrap().iter())
        .filter(|b| is_thinking(b))
        .count()
}

fn assistant_turns(body: &Value) -> usize {
    body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == "assistant")
        .count()
}

#[tokio::test]
async fn a_growing_conversation_without_a_fold_extends_each_request_exactly() {
    let fwd = Provider::new();
    let session = roomy_session();
    let proxy = plain(session.clone(), fwd.clone());
    let mut chat = Chat::new("grow");

    // Turns that make the kernel add things of its own: a standing rule (the classifier pins it
    // into the system prompt) and a note for the next request only.
    let r = chat.say(&proxy, "hello there").await;
    assert_eq!(r.status, 200, "{:?}", r.body);
    let r = chat
        .say(
            &proxy,
            "Please always use tabs, never spaces. You must run the tests.",
        )
        .await;
    assert_eq!(r.status, 200, "{:?}", r.body);
    let r = chat.say(&proxy, &long_text("a bigger question", 40)).await;
    assert_eq!(r.status, 200, "{:?}", r.body);
    // A tool loop, with an operator's system message after the result.
    let r = chat.say(&proxy, "USE_TOOL please read the file").await;
    assert_eq!(r.status, 200, "{:?}", r.body);
    let r = chat
        .tool_result(
            &proxy,
            &long_text("file body", 30),
            vec![json!({ "role": "system", "content": "Plan mode is off. You can edit files." })],
        )
        .await;
    assert_eq!(r.status, 200, "{:?}", r.body);
    for q in ["and then?", "what about the tests?", "summarize"] {
        let r = chat.say(&proxy, q).await;
        assert_eq!(r.status, 200, "{:?}", r.body);
    }

    let sent = fwd.requests().await;
    assert_eq!(sent.len(), 8);
    for i in 1..sent.len() {
        assert_extends(&sent[i - 1], &sent[i], &format!("request {i}"));
    }
    // Each earlier answer went back with its thinking: the empty-text block, and the redacted one
    // on every other answer.
    let last = sent.last().unwrap();
    assert_eq!(assistant_turns(last), 7);
    assert!(thinking_in_assistants(last) >= 10, "{last}");
    let wire = serde_json::to_string(&sent).unwrap();
    assert!(
        !wire.contains("TAILNOTE_"),
        "a one-request note moved the prefix"
    );
    // The operator's message is still a system message, after the tool result, and not in `system`.
    let msgs = last["messages"].as_array().unwrap();
    let at = msgs.iter().position(|m| m["role"] == "system").unwrap();
    assert!(msgs[at - 1]["content"][0]["type"] == "tool_result");
    assert!(msgs[at]["content"].to_string().contains("Plan mode is off"));
    assert!(!last["system"].to_string().contains("Plan mode"));
    // The rule the user stated waits in the messages, where it is. The system prompt that the
    // first request sent is the one the last request sent.
    assert!(last["system"].to_string().contains("careful coding agent"));
}

#[tokio::test]
async fn a_retrieval_note_is_left_out_for_these_models_and_kept_for_others() {
    for (guard, model) in [(true, MODEL), (false, "claude-sonnet-4-6")] {
        let fwd = Provider::new();
        let proxy = plain(roomy_session(), fwd.clone());
        let mut chat = Chat::new("tail");
        chat.extra["model"] = json!(model);
        chat.say(&proxy, "first").await;
        chat.say(&proxy, "second").await;
        let wire = serde_json::to_string(&fwd.requests().await).unwrap();
        assert_eq!(!wire.contains("TAILNOTE_"), guard, "{model}");
    }
}

#[tokio::test]
async fn a_rule_the_user_states_waits_for_a_fold_instead_of_moving_the_system_prompt() {
    let fwd = Provider::new();
    let proxy = plain(roomy_session(), fwd.clone());
    let mut chat = Chat::new("rule");
    chat.system = json!("Base instructions.");
    chat.say(&proxy, "hi").await;
    let r = chat
        .say(
            &proxy,
            "From now on always answer in French. Never use tabs.",
        )
        .await;
    assert_eq!(r.status, 200);
    chat.say(&proxy, "ok?").await;
    let sent = fwd.requests().await;
    for i in 1..sent.len() {
        assert_extends(&sent[i - 1], &sent[i], &format!("request {i}"));
    }
    assert!(!sent[2]["system"].to_string().contains("French"));
    assert!(
        sent[2]["messages"]
            .to_string()
            .contains("always answer in French")
    );
}

#[tokio::test]
async fn a_fold_removes_the_thinking_it_invalidated_and_says_so() {
    let fwd = Provider::new();
    let proxy = plain(tiny_session(1_600), fwd.clone());
    let mut chat = Chat::new("fold");
    let mut folds = Vec::new();
    let mut removed = 0;
    for i in 0..30 {
        let r = chat
            .say(&proxy, &long_text(&format!("question {i}"), 12))
            .await;
        assert_eq!(
            r.status,
            200,
            "request {i} was refused: {:?}\n{:?}",
            r.body,
            fwd.requests().await.last().map(|b| b["messages"].clone())
        );
        let sent = fwd.requests().await;
        if i > 0 {
            let (ps, pt, pm) = shape(&sent[i - 1]);
            let (ns, nt, nm) = shape(&sent[i]);
            let extends = ps == ns && pt == nt && pm.iter().zip(&nm).all(|(a, b)| a == b);
            if extends {
                // Between folds nothing new goes: the count is the one the last fold left.
                assert_eq!(r.removed(), removed, "request {i}");
            } else {
                assert!(
                    r.removed() > removed,
                    "request {i} changed the prefix silently"
                );
                folds.push(i);
                // Every answer so far was made for the prefix as it was, the newest one too.
                let with_thinking = sent[i]["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .filter(|m| {
                        m["role"] == "assistant" && m["content"].to_string().contains("signature")
                    })
                    .count();
                assert_eq!(with_thinking, 0, "request {i}");
            }
        }
        removed = r.removed();
    }
    assert!(!folds.is_empty(), "the window is small enough to fold");
    // Folds come in large steps: the thinking made since the last one is kept in between.
    for w in folds.windows(2) {
        assert!(w[1] - w[0] >= 3, "folds at {folds:?}");
    }
    let last = fwd.requests().await.pop().unwrap();
    assert!(thinking_in_assistants(&last) >= 1, "new thinking is kept");
}

#[tokio::test]
async fn a_conversation_the_proxy_joins_late_loses_thinking_it_cannot_vouch_for() {
    // The client talked to the provider directly for two turns, secret and all. Its signatures
    // are for that text. The proxy scrubs the secret, so the prefix it would send is another one.
    let fwd = Provider::new();
    let mut direct = Chat::new("late");
    let secret = "my key is AKIAIOSFODNN7EXAMPLE, keep it safe"; // gitleaks:allow (fake fixture)
    for text in [secret, "and another thing", "USE_TOOL read it"] {
        direct
            .history
            .push(json!({ "role": "user", "content": text }));
        let resp = fwd
            .forward("/v1/messages", direct.body(), &[])
            .await
            .unwrap();
        assert_eq!(resp.status, 200);
        direct
            .history
            .push(json!({ "role": "assistant", "content": resp.body["content"] }));
    }
    let proxy = plain(roomy_session(), fwd.clone());
    let mut chat = Chat::new("late");
    chat.history = direct.history.clone();
    let r = chat.tool_result(&proxy, "fn main() {}", Vec::new()).await;
    assert_eq!(r.status, 200, "{:?}", r.body);
    // Three answers, four blocks (every other answer has a redacted one too).
    assert_eq!(r.removed(), 4, "{}", r.head);
    let sent = fwd.requests().await;
    let last = sent.last().unwrap();
    assert_eq!(thinking_in_assistants(last), 0);
    assert!(
        !serde_json::to_string(last)
            .unwrap()
            .contains("AKIAIOSFODNN7EXAMPLE")
    ); // gitleaks:allow (fake fixture)
    // The next request keeps what was made since, and the four stay out.
    let r = chat.say(&proxy, "and now?").await;
    assert_eq!(r.status, 200, "{:?}", r.body);
    assert_eq!(r.removed(), 4, "the removed blocks stay out");
    let last = fwd.requests().await.pop().unwrap();
    assert_eq!(
        thinking_in_assistants(&last),
        2,
        "the answer made since stays"
    );
}

#[tokio::test]
async fn a_conversation_the_provider_never_signed_for_this_proxy_is_not_trusted_either() {
    // The same history, and the proxy is switched off: the provider refuses it, as it should.
    let fwd = Provider::new();
    let mut direct = Chat::new("late-off");
    direct
        .history
        .push(json!({ "role": "user", "content": "my key is AKIAIOSFODNN7EXAMPLE" })); // gitleaks:allow (fake fixture)
    let resp = fwd
        .forward("/v1/messages", direct.body(), &[])
        .await
        .unwrap();
    direct
        .history
        .push(json!({ "role": "assistant", "content": resp.body["content"] }));
    let proxy = LocalApiProxy::new(roomy_session(), fwd.clone()).with_config(ProxyConfig {
        preserved_thinking: PreservedThinking::Off,
        ..ProxyConfig::default()
    });
    let mut chat = Chat::new("late-off");
    chat.history = direct.history.clone();
    let r = chat.say(&proxy, "next").await;
    assert_eq!(r.status, 400, "scrubbing moved the prefix of the thinking");
    assert!(
        r.body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("bound to a different conversation")
    );
    assert_eq!(r.header("request-id").as_deref(), Some("req_prefix"));
}

#[tokio::test]
async fn the_record_survives_a_restart() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("proxy.sqlite");
    let fwd = Provider::new();
    let mut chat = Chat::new("restart");
    {
        let store = Arc::new(SqliteStore::open(&db, DurabilityMode::Normal).unwrap());
        let session = Arc::new(
            tiny_builder(store, 40_000)
                .open_or_create(BranchId::MAIN)
                .await
                .unwrap(),
        );
        let proxy = LocalApiProxy::new(session.clone(), fwd.clone());
        for q in ["one", "two", "three"] {
            assert_eq!(chat.say(&proxy, q).await.status, 200);
        }
        session.persist_checkpoint().await.unwrap();
    }
    let store = Arc::new(SqliteStore::open(&db, DurabilityMode::Normal).unwrap());
    let session = Arc::new(
        tiny_builder(store, 40_000)
            .open_or_create(BranchId::MAIN)
            .await
            .unwrap(),
    );
    let proxy = LocalApiProxy::new(session, fwd.clone());
    let r = chat.say(&proxy, "four").await;
    assert_eq!(r.status, 200, "{:?}", r.body);
    assert_eq!(r.removed(), 0, "a restart is not a change");
    let sent = fwd.requests().await;
    assert_extends(&sent[2], &sent[3], "after the restart");
    assert!(thinking_in_assistants(&sent[3]) >= 3);
}

#[tokio::test]
async fn the_clients_binding_setting_and_beta_header_reach_the_provider_and_its_answer_comes_back()
{
    let fwd = Provider::new();
    let proxy = plain(roomy_session(), fwd.clone());
    let mut chat = Chat::new("binding");
    chat.extra = json!({ "thinking": { "type": "adaptive",
        "block_binding": { "prefix_mismatch_behavior": "drop_block" } } });
    let beta = format!("{BETA},mid-conversation-system-clear-at-2026-08-21");
    chat.headers.push(("anthropic-beta".into(), beta.clone()));
    chat.headers
        .push(("anthropic-version".into(), "2026-10-21".into()));
    let r = chat.say(&proxy, "first").await;
    assert_eq!(r.status, 200, "{:?}", r.body);
    assert_eq!(r.body["input_transformations"], json!([]));
    // The block with empty text and its signature reach the caller as the provider made them.
    assert_eq!(r.body["content"][0]["type"], "thinking");
    assert_eq!(r.body["content"][0]["thinking"], "");
    assert!(r.body["content"][0]["signature"].as_str().unwrap().len() > 10);
    let sent = fwd.requests().await;
    assert_eq!(
        sent[0]["thinking"],
        json!({ "type": "adaptive", "block_binding": { "prefix_mismatch_behavior": "drop_block" } })
    );
    let headers = fwd.headers_of_last().await;
    assert!(headers.contains(&("anthropic-beta".to_owned(), beta)));
    assert!(headers.contains(&("anthropic-version".to_owned(), "2026-10-21".to_owned())));

    // With the proxy's own handling off, a block the provider refuses is dropped by the provider,
    // and the list of what it dropped reaches the client as it is.
    let proxy = LocalApiProxy::new(roomy_session(), fwd.clone()).with_config(ProxyConfig {
        preserved_thinking: PreservedThinking::Off,
        ..ProxyConfig::default()
    });
    let mut forged = Chat::new("binding-2");
    forged.extra = chat.extra.clone();
    forged.headers = chat.headers.clone();
    forged.headers[0].1 = "binding-2".into();
    forged.history = vec![
        json!({ "role": "user", "content": "q" }),
        json!({ "role": "assistant", "content": [
            { "type": "thinking", "thinking": "", "signature": "forged" },
            { "type": "text", "text": "a" } ] }),
    ];
    let r = forged.say(&proxy, "next").await;
    assert_eq!(r.status, 200, "{:?}", r.body);
    assert_eq!(
        r.body["input_transformations"],
        json!([{ "type": "thinking_dropped", "path": "messages.1.content.0",
            "reason": "prefix_binding_mismatch" }])
    );
}

#[tokio::test]
async fn the_providers_prefix_error_reaches_the_client_unchanged() {
    let fwd = Provider::new();
    let proxy = LocalApiProxy::new(roomy_session(), fwd.clone()).with_config(ProxyConfig {
        preserved_thinking: PreservedThinking::Off,
        ..ProxyConfig::default()
    });
    let mut chat = Chat::new("error");
    chat.history = vec![
        json!({ "role": "user", "content": "q" }),
        json!({ "role": "assistant", "content": [
            { "type": "thinking", "thinking": "", "signature": "forged" },
            { "type": "text", "text": "a" } ] }),
    ];
    let r = chat.say(&proxy, "next").await;
    assert_eq!(r.status, 400);
    assert_eq!(r.body, mismatch_error("messages.1.content.0"));
    assert_eq!(r.header("request-id").as_deref(), Some("req_prefix"));
    assert_eq!(r.removed(), 0);
}

#[tokio::test]
async fn a_beta_header_is_never_dropped_while_the_setting_goes_up() {
    // The provider refuses the setting without its beta, so a proxy that lost the header would
    // turn a good request into a 400.
    let fwd = Provider::new();
    let proxy = plain(roomy_session(), fwd.clone());
    let mut chat = Chat::new("beta");
    chat.extra = json!({ "thinking": { "type": "adaptive",
        "block_binding": { "prefix_mismatch_behavior": "error" } } });
    let r = chat.say(&proxy, "x").await;
    assert_eq!(
        r.status, 400,
        "no beta header was sent, so the provider says so"
    );
    chat.headers.push(("Anthropic-Beta".into(), BETA.into()));
    chat.history.clear();
    let r = chat.say(&proxy, "x").await;
    assert_eq!(r.status, 200, "{:?}", r.body);
}

#[tokio::test]
async fn the_proxys_own_handling_follows_the_model_and_the_setting() {
    // A model without preserved thinking: nothing is removed or held, whatever happens.
    let fwd = Provider::new();
    let proxy = plain(tiny_session(1_600), fwd.clone());
    let mut chat = Chat::new("old-model");
    chat.extra["model"] = json!("claude-sonnet-4-6");
    for i in 0..12 {
        let r = chat
            .say(&proxy, &long_text(&format!("question {i}"), 12))
            .await;
        assert_eq!(r.removed(), 0);
    }
    // `on` applies it to a model id the proxy does not know.
    let fwd = Provider::new();
    let proxy = LocalApiProxy::new(tiny_session(1_600), fwd.clone()).with_config(ProxyConfig {
        preserved_thinking: PreservedThinking::On,
        ..ProxyConfig::default()
    });
    let mut chat = Chat::new("gateway-model");
    chat.extra["model"] = json!("my-gateway/claude");
    let mut removed = 0;
    for i in 0..12 {
        let r = chat
            .say(&proxy, &long_text(&format!("question {i}"), 12))
            .await;
        assert_eq!(r.status, 200, "{:?}", r.body);
        removed += r.removed();
    }
    assert!(removed > 0);
    // Thinking turned off by the client: nothing to guard.
    let fwd = Provider::new();
    let proxy = plain(tiny_session(1_600), fwd.clone());
    let mut chat = Chat::new("off");
    chat.extra = json!({ "thinking": { "type": "disabled" } });
    for i in 0..12 {
        let r = chat
            .say(&proxy, &long_text(&format!("question {i}"), 12))
            .await;
        assert_eq!(r.removed(), 0);
    }
}

#[tokio::test]
async fn a_streamed_answer_carries_the_removal_header_too() {
    // A history the proxy cannot vouch for, sent as a streaming request.
    let fwd = Provider::new();
    let mut chat = Chat::new("stream");
    chat.history
        .push(json!({ "role": "user", "content": "hello" }));
    let resp = fwd.forward("/v1/messages", chat.body(), &[]).await.unwrap();
    chat.history
        .push(json!({ "role": "assistant", "content": resp.body["content"] }));
    chat.history
        .push(json!({ "role": "user", "content": "go on" }));
    chat.extra["stream"] = json!(true);
    let proxy = plain(roomy_session(), fwd.clone());
    let headers: Vec<(&str, &str)> = chat
        .headers
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let r = post(&proxy, &headers, &chat.body()).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.removed(), 1, "{}", r.head);
}

// OpenAI Responses: the provider drops reasoning items whose prefix changed without saying so.

const GPT: &str = "gpt-6.2";

/// A Responses upstream that records what it got and answers each request with a reasoning item
/// and a message.
struct ResponsesProvider {
    calls: Mutex<Vec<Value>>,
}

#[async_trait]
impl UpstreamForwarder for ResponsesProvider {
    async fn forward(
        &self,
        _path: &str,
        wire_payload: Value,
        _headers: &[(String, String)],
    ) -> Result<ProxyUpstreamResponse, McpError> {
        let mut calls = self.calls.lock().await;
        calls.push(wire_payload);
        let n = calls.len();
        Ok(ProxyUpstreamResponse::new(
            200,
            json!({ "id": format!("resp_{n}"), "object": "response", "status": "completed",
                "output": [
                    { "type": "reasoning", "id": format!("rs_{n}"), "summary": [],
                      "encrypted_content": format!("ENC_{n}_+/gAAAA==") },
                    { "type": "message", "id": format!("msg_{n}"), "status": "completed",
                      "role": "assistant",
                      "content": [{ "type": "output_text", "text": format!("answer {n}"),
                                    "annotations": [] }] } ],
                "usage": { "input_tokens": 10, "output_tokens": 2 } }),
        ))
    }
}

struct RChat {
    id: String,
    model: String,
    history: Vec<Value>,
}

impl RChat {
    fn new(id: &str) -> Self {
        Self {
            id: id.into(),
            model: GPT.into(),
            history: Vec::new(),
        }
    }

    async fn say<S>(&mut self, proxy: &Proxy<S>, text: &str) -> Reply
    where
        S: compressllm_store::BlobStore
            + compressllm_store::RefStore
            + compressllm_store::FtsIndex
            + compressllm_store::traits::ConversationStore
            + 'static,
    {
        self.history
            .push(json!({ "role": "user", "content": text }));
        let body = json!({ "model": self.model, "instructions": "You are a careful agent.",
            "store": false, "include": ["reasoning.encrypted_content"],
            "reasoning": { "effort": "medium" }, "input": self.history });
        let reply = post_to(
            proxy,
            "/v1/responses",
            &[("x-compressllm-conversation", &self.id)],
            &body,
        )
        .await;
        if reply.status == 200 {
            self.history
                .extend(reply.body["output"].as_array().unwrap().iter().cloned());
        }
        reply
    }
}

fn reasoning_items(body: &Value) -> Vec<Value> {
    body["input"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["type"] == "reasoning")
        .cloned()
        .collect()
}

fn responses_proxy(
    session: Arc<ContextSession<InMemoryStore>>,
) -> (Proxy<InMemoryStore>, Arc<ResponsesProvider>) {
    let fwd = Arc::new(ResponsesProvider {
        calls: Mutex::new(Vec::new()),
    });
    (LocalApiProxy::new(session, fwd.clone()), fwd)
}

#[tokio::test]
async fn responses_reasoning_that_nothing_invalidated_goes_up_byte_for_byte() {
    let (proxy, fwd) = responses_proxy(roomy_session());
    let mut chat = RChat::new("r-grow");
    // The first request has no reasoning to judge. Its answer is made after its prefix.
    for i in 0..4 {
        let r = chat.say(&proxy, &format!("question {i}")).await;
        assert_eq!(r.status, 200, "{:?}", r.body);
        assert_eq!(r.removed(), 0, "request {i}");
    }
    let sent = fwd.calls.lock().await.clone();
    let last = sent.last().unwrap();
    let want: Vec<Value> = chat
        .history
        .iter()
        .filter(|i| i["type"] == "reasoning")
        .take(3)
        .cloned()
        .collect();
    assert_eq!(want.len(), 3);
    assert_eq!(reasoning_items(last), want, "every item, byte for byte");
}

#[tokio::test]
async fn a_fold_removes_the_reasoning_it_invalidated_and_says_so() {
    let (proxy, fwd) = responses_proxy(tiny_session(1_600));
    let mut chat = RChat::new("r-fold");
    let mut folded = 0;
    for i in 0..30 {
        let r = chat
            .say(&proxy, &long_text(&format!("question {i}"), 12))
            .await;
        assert_eq!(r.status, 200, "{:?}", r.body);
        let sent = fwd.calls.lock().await.clone();
        let items = reasoning_items(&sent[i]);
        // Whatever goes up is an item the client holds, unchanged, and none is invented.
        for it in &items {
            assert!(chat.history.contains(it), "request {i}: {it}");
        }
        if i == 0 {
            continue;
        }
        let plain = |b: &Value| -> Vec<Value> {
            b["input"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|x| x["type"] != "reasoning")
                .cloned()
                .collect()
        };
        let (before, now) = (plain(&sent[i - 1]), plain(&sent[i]));
        if now.starts_with(&before) {
            // Nothing moved: the reasoning that went before stays, and the new answer joins it.
            assert_eq!(
                items.len(),
                reasoning_items(&sent[i - 1]).len() + 1,
                "request {i}"
            );
        } else {
            // A fold rewrote the prefix, so every earlier answer was made for another one.
            folded += 1;
            assert!(items.is_empty(), "request {i}");
            assert!(
                r.removed() > 0 || i < 3,
                "request {i} dropped it silently: {}",
                r.head
            );
        }
    }
    assert!(folded > 0, "the window is small enough to fold");
    let sent = fwd.calls.lock().await.clone();
    assert!(
        !reasoning_items(sent.last().unwrap()).is_empty(),
        "reasoning made after the last fold is kept"
    );
}

#[tokio::test]
async fn reasoning_of_a_conversation_the_proxy_never_saw_goes_and_other_models_keep_theirs() {
    let (proxy, fwd) = responses_proxy(roomy_session());
    let mut chat = RChat::new("r-late");
    chat.history = vec![
        json!({ "role": "user", "content": "q" }),
        json!({ "type": "reasoning", "id": "rs_x", "summary": [], "encrypted_content": "FORGED" }),
        json!({ "type": "message", "id": "msg_x", "status": "completed", "role": "assistant",
            "content": [{ "type": "output_text", "text": "a", "annotations": [] }] }),
    ];
    let r = chat.say(&proxy, "next").await;
    assert_eq!(r.status, 200, "{:?}", r.body);
    assert_eq!(r.removed(), 1, "{}", r.head);
    assert!(reasoning_items(&fwd.calls.lock().await[0]).is_empty());

    // A model that does not bind reasoning is left alone, and so is a request with reasoning off.
    for (model, effort) in [("gpt-5", "medium"), (GPT, "none")] {
        let (proxy, fwd) = responses_proxy(roomy_session());
        let mut chat = RChat::new(&format!("r-{model}-{effort}"));
        chat.model = model.into();
        chat.history = vec![
            json!({ "role": "user", "content": "q" }),
            json!({ "type": "reasoning", "id": "rs_x", "summary": [], "encrypted_content": "E" }),
            json!({ "type": "message", "id": "msg_x", "status": "completed", "role": "assistant",
                "content": [{ "type": "output_text", "text": "a", "annotations": [] }] }),
        ];
        let mut input = chat.history.clone();
        input.push(json!({ "role": "user", "content": "next" }));
        let body = json!({ "model": model, "instructions": "s",
            "reasoning": { "effort": effort }, "input": input });
        let r = post_to(
            &proxy,
            "/v1/responses",
            &[("x-compressllm-conversation", "r-other")],
            &body,
        )
        .await;
        assert_eq!(r.status, 200);
        assert_eq!(r.removed(), 0, "{model} {effort}");
        assert_eq!(reasoning_items(&fwd.calls.lock().await[0]).len(), 1);
    }
}

#[tokio::test]
async fn a_tool_result_shortened_after_it_was_sent_takes_the_thinking_after_it() {
    // The docs: clearing or shortening something already sent makes the thinking after it
    // invalid. A client that clears an old result, or a kernel that stubs it later, changes the
    // prefix, and the proxy removes the thinking behind the change and says so.
    {
        let fwd = Provider::new();
        let proxy = plain(roomy_session(), fwd.clone());
        let mut chat = Chat::new("clear");
        assert_eq!(chat.say(&proxy, "USE_TOOL go").await.status, 200);
        let r = chat
            .tool_result(&proxy, "a long result of the tool", vec![])
            .await;
        assert_eq!(r.status, 200, "{:?}", r.body);
        assert_eq!(r.removed(), 0);
        let r = chat.say(&proxy, "and now?").await;
        assert_eq!(r.status, 200, "{:?}", r.body);
        assert_eq!(r.removed(), 0);
        // The client clears the old result.
        chat.history[2]["content"][0]["content"] = json!("[cleared]");
        let r = chat.say(&proxy, "once more").await;
        assert_eq!(r.status, 200, "{:?}", r.body);
        assert!(r.removed() >= 1, "{}", r.head);
        let last = fwd.requests().await.pop().unwrap();
        // Only the answer before the changed result keeps its thinking.
        assert_eq!(thinking_in_assistants(&last), 1);
        assert!(
            last["messages"][1]["content"]
                .to_string()
                .contains("signature")
        );
        assert_eq!(r.removed(), 3, "two answers, one with a redacted block too");
    }
}
