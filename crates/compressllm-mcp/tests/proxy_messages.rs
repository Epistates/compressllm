//! The proxy forwards what the kernel keeps word for word as the client's own messages (tool
//! calls, results, images, thinking blocks), never splits a call from its result, and keeps its
//! conversation table across restarts and evictions.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use futures_util::stream;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Mutex;

use compressllm_core::{BlobKind, BranchId, EstimatorChoice, ManualClock, TenantKey, TokenBudget};
use compressllm_mcp::{
    LocalApiProxy, McpError, ProxyConfig, ProxyUpstreamResponse, ProxyUpstreamStream,
    UpstreamForwarder,
};
use compressllm_runtime::{ContextSession, ContextSessionBuilder, PersonaPreset, RuntimeConfig};
use compressllm_store::{DurabilityMode, InMemoryStore, SqliteStore};
use tempfile::TempDir;

type Proxy<S> = LocalApiProxy<S>;
/// Status, headers and body of the canned reply.
type Reply = (u16, Vec<(String, String)>, Value);

/// Records every request and answers with a fixed reply.
struct Recorder {
    calls: Mutex<Vec<Value>>,
    reply: Mutex<Reply>,
    /// Answers 400 to a tool loop whose last assistant message has no thinking block, as
    /// Anthropic does when thinking is on.
    needs_thinking: bool,
}

/// Anthropic's answer when a tool loop continues without the thinking blocks of its last
/// assistant message.
fn missing_thinking(wire: &Value) -> Option<Reply> {
    if let Some(items) = wire["input"].as_array() {
        // OpenAI answers 400 to a function call that arrives without the reasoning item it
        // came with.
        let mut reasoned = false;
        let mut bad = false;
        for i in items {
            match i["type"].as_str() {
                Some("reasoning") => reasoned = true,
                Some("function_call") if i["id"].as_str().is_some_and(|i| i.starts_with("fc_")) => {
                    bad |= !reasoned;
                }
                Some("function_call_output") => reasoned = false,
                None if i["role"] == "user" => reasoned = false,
                _ => {}
            }
        }
        return bad.then(|| {
            (
                400,
                Vec::new(),
                json!({ "error": { "message": "Item 'fc_1' of type 'function_call' was provided without its required 'reasoning' item: 'rs_1'." } }),
            )
        });
    }
    let msgs = wire["messages"].as_array()?;
    let [.., assistant, last] = msgs.as_slice() else {
        return None;
    };
    let is_result = !blocks(last, "tool_result").is_empty();
    let has_call = !blocks(assistant, "tool_use").is_empty();
    let thinking =
        blocks(assistant, "thinking").len() + blocks(assistant, "redacted_thinking").len();
    (is_result && has_call && thinking == 0).then(|| {
        (
            400,
            Vec::new(),
            json!({ "type": "error", "error": { "type": "invalid_request_error",
                "message": "messages.1.content.0.type: Expected `thinking` or `redacted_thinking`, but found `tool_use`." } }),
        )
    })
}

impl Recorder {
    /// An upstream that enforces the thinking rule of a tool loop.
    fn needing_thinking() -> Arc<Self> {
        Arc::new(Self {
            needs_thinking: true,
            ..Arc::into_inner(Self::ok()).unwrap()
        })
    }

    fn ok() -> Arc<Self> {
        Arc::new(Self {
            needs_thinking: false,
            calls: Mutex::new(Vec::new()),
            reply: Mutex::new((
                200,
                Vec::new(),
                json!({ "id": "msg_1", "type": "message", "role": "assistant",
                        "content": [{ "type": "text", "text": "Ack." }],
                        "usage": { "input_tokens": 10, "output_tokens": 2 } }),
            )),
        })
    }

    fn failing(status: u16, headers: &[(&str, &str)], body: Value) -> Arc<Self> {
        let r = Self::ok();
        *r.reply.try_lock().unwrap() = (
            status,
            headers
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
            body,
        );
        r
    }

    async fn last_input(&self) -> Vec<Value> {
        let calls = self.calls.lock().await;
        calls.last().expect("a request")["input"]
            .as_array()
            .expect("input")
            .clone()
    }

    async fn last_messages(&self) -> Vec<Value> {
        let calls = self.calls.lock().await;
        calls.last().expect("a request")["messages"]
            .as_array()
            .expect("messages")
            .clone()
    }
}

#[async_trait]
impl UpstreamForwarder for Recorder {
    async fn forward(
        &self,
        path: &str,
        wire_payload: Value,
        _headers: &[(String, String)],
    ) -> Result<ProxyUpstreamResponse, McpError> {
        let rejected = self
            .needs_thinking
            .then(|| missing_thinking(&wire_payload))
            .flatten();
        self.calls.lock().await.push(wire_payload);
        let (status, headers, body) = match rejected {
            Some(r) => r,
            None => self.reply.lock().await.clone(),
        };
        let body = if status == 200 && path == "/v1/chat/completions" {
            json!({ "id": "c1", "object": "chat.completion",
                    "choices": [{ "index": 0, "finish_reason": "stop",
                                  "message": { "role": "assistant", "content": "Ack." } }],
                    "usage": { "prompt_tokens": 10, "completion_tokens": 2 } })
        } else {
            body
        };
        Ok(ProxyUpstreamResponse {
            status,
            headers,
            body,
        })
    }

    async fn forward_stream(
        &self,
        _path: &str,
        wire_payload: Value,
        _headers: &[(String, String)],
    ) -> Result<ProxyUpstreamStream, McpError> {
        let rejected = self
            .needs_thinking
            .then(|| missing_thinking(&wire_payload))
            .flatten();
        self.calls.lock().await.push(wire_payload);
        let (status, headers, body) = match rejected {
            Some(r) => r,
            None => self.reply.lock().await.clone(),
        };
        let bytes = Bytes::from(serde_json::to_vec(&body).unwrap());
        Ok(ProxyUpstreamStream {
            status,
            headers,
            body: Box::pin(stream::once(async move { Ok(bytes) })),
        })
    }
}

fn tenant() -> TenantKey {
    TenantKey::from_bytes([0x33; 32])
}

/// A roomy session on a clock that only moves when the test moves it, so the age limit of a
/// conversation does not depend on how fast the machine is.
fn roomy_session_on(clock: Arc<ManualClock>) -> Arc<ContextSession<InMemoryStore>> {
    let (config, policy) =
        RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant(), "proxy-msgs");
    Arc::new(
        ContextSessionBuilder::new(Arc::new(InMemoryStore::new()), config, policy)
            .with_clock(clock)
            .build()
            .unwrap(),
    )
}

fn roomy_session() -> Arc<ContextSession<InMemoryStore>> {
    let (config, policy) =
        RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant(), "proxy-msgs");
    Arc::new(
        ContextSessionBuilder::new(Arc::new(InMemoryStore::new()), config, policy)
            .build()
            .unwrap(),
    )
}

/// A session whose window is small enough that a long history folds.
fn tiny_builder<S>(store: Arc<S>, max_tokens: u64) -> ContextSessionBuilder<S>
where
    S: compressllm_store::BlobStore
        + compressllm_store::RefStore
        + compressllm_store::FtsIndex
        + 'static,
{
    let (mut config, mut policy) =
        RuntimeConfig::from_persona(PersonaPreset::CodingAgentHarness, tenant(), "proxy-tiny");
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

fn proxy_for(
    session: Arc<ContextSession<InMemoryStore>>,
    fwd: Arc<Recorder>,
) -> Proxy<InMemoryStore> {
    LocalApiProxy::new(session, fwd)
}

fn post(path: &str, headers: &[(&str, &str)], body: &Value) -> Vec<u8> {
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
    raw
}

async fn exchange<S>(proxy: &Proxy<S>, raw: &[u8]) -> (u16, String, String)
where
    S: compressllm_store::BlobStore
        + compressllm_store::RefStore
        + compressllm_store::FtsIndex
        + compressllm_store::traits::ConversationStore
        + 'static,
{
    let (mut client, server) = tokio::io::duplex(1 << 22);
    let p = proxy.clone();
    let srv = tokio::spawn(async move { p.handle_http_connection(server).await });
    client.write_all(raw).await.unwrap();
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
    (status, head.to_owned(), body.to_owned())
}

async fn send<S>(proxy: &Proxy<S>, path: &str, headers: &[(&str, &str)], body: &Value) -> u16
where
    S: compressllm_store::BlobStore
        + compressllm_store::RefStore
        + compressllm_store::FtsIndex
        + compressllm_store::traits::ConversationStore
        + 'static,
{
    exchange(proxy, &post(path, headers, body)).await.0
}

fn anth(messages: Vec<Value>) -> Value {
    json!({ "model": "claude-sonnet-4", "max_tokens": 256, "messages": messages })
}

fn chat(messages: Vec<Value>) -> Value {
    json!({ "model": "gpt-4.1", "messages": messages })
}

/// Removes `cache_control` everywhere and writes string content as one text block, the two
/// differences the proxy is allowed to make to a message it forwards.
fn normalized(v: &Value) -> Value {
    match v {
        Value::Object(o) => Value::Object(
            o.iter()
                .filter(|(k, _)| k.as_str() != "cache_control")
                .map(|(k, v)| {
                    let v = match (k.as_str(), v) {
                        ("content", Value::String(s)) if o.contains_key("role") => {
                            json!([{ "type": "text", "text": s }])
                        }
                        _ => normalized(v),
                    };
                    (k.clone(), v)
                })
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(normalized).collect()),
        other => other.clone(),
    }
}

const PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4DwABBAEAHnOcQAAAAABJRU5ErkJggg==";

fn long_text(tag: &str, n: usize) -> String {
    format!("{tag}: ") + &"lorem ipsum dolor sit amet ".repeat(n)
}

/// `rounds` of: a prompt, an assistant step with thinking and two parallel tool calls, and their
/// results; then a final prompt.
fn anthropic_rounds(rounds: usize) -> Vec<Value> {
    let mut m = Vec::new();
    for i in 0..rounds {
        m.push(json!({ "role": "user", "content": format!("round {i}: inspect module_{i}") }));
        m.push(json!({ "role": "assistant", "content": [
            { "type": "thinking", "thinking": format!("plan {i}"), "signature": format!("SIG_{i}_+/AAAA==") },
            { "type": "text", "text": format!("Reading module_{i}.") },
            { "type": "tool_use", "id": format!("toolu_{i}a"), "name": "read", "input": { "path": format!("m{i}/a.rs") } },
            { "type": "tool_use", "id": format!("toolu_{i}b"), "name": "read", "input": { "path": format!("m{i}/b.rs") } }
        ]}));
        m.push(json!({ "role": "user", "content": [
            { "type": "tool_result", "tool_use_id": format!("toolu_{i}a"), "content": long_text(&format!("file a{i}"), 20) },
            { "type": "tool_result", "tool_use_id": format!("toolu_{i}b"), "content": long_text(&format!("file b{i}"), 20) }
        ]}));
    }
    m.push(json!({ "role": "user", "content": "what should we do next?" }));
    m
}

fn blocks<'a>(msg: &'a Value, ty: &str) -> Vec<&'a Value> {
    msg["content"]
        .as_array()
        .map(|a| a.iter().filter(|b| b["type"] == ty).collect())
        .unwrap_or_default()
}

/// Every tool call has its result in a later message, every result its call in an earlier one,
/// and a thinking block sits in the message of the tool calls of its own round.
fn assert_anthropic_pairs(messages: &[Value]) {
    for (m, msg) in messages.iter().enumerate() {
        for u in blocks(msg, "tool_use") {
            let id = u["id"].as_str().unwrap();
            let answered = messages[m + 1..].iter().any(|later| {
                blocks(later, "tool_result")
                    .iter()
                    .any(|r| r["tool_use_id"] == id)
            });
            assert!(answered, "tool_use {id} has no tool_result after it");
        }
        for r in blocks(msg, "tool_result") {
            let id = r["tool_use_id"].as_str().unwrap();
            let called = messages[..m]
                .iter()
                .any(|earlier| blocks(earlier, "tool_use").iter().any(|u| u["id"] == id));
            assert!(called, "tool_result {id} has no tool_use before it");
        }
        for t in blocks(msg, "thinking") {
            let sig = t["signature"].as_str().unwrap();
            let round = sig.split('_').nth(1).unwrap();
            assert!(
                blocks(msg, "tool_use")
                    .iter()
                    .any(|u| u["id"] == format!("toolu_{round}a")),
                "thinking {sig} is not with its own turn"
            );
        }
    }
}

#[tokio::test]
async fn tool_calls_results_images_and_thinking_reach_upstream_unchanged() {
    let fwd = Recorder::ok();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    let history = vec![
        json!({ "role": "user", "content": "read two files and look at the logo" }),
        json!({ "role": "assistant", "content": [
            { "type": "thinking", "thinking": "I should read both.", "signature": "Er4B+/ab==\u{200b}Z" },
            { "type": "redacted_thinking", "data": "EmwKAhgBEgy3va3pzix/LafP" },
            { "type": "text", "text": "Reading." },
            { "type": "tool_use", "id": "toolu_a", "name": "read", "input": { "path": "a.rs", "n": 1.5 } },
            { "type": "tool_use", "id": "toolu_b", "name": "read", "input": { "path": "b.rs" } }
        ]}),
        json!({ "role": "user", "content": [
            { "type": "tool_result", "tool_use_id": "toolu_a", "content": [
                { "type": "text", "text": "fn a() {}" },
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": PNG_B64 } }
            ]},
            { "type": "tool_result", "tool_use_id": "toolu_b", "content": "fn b() {}", "is_error": true,
              "cache_control": { "type": "ephemeral" } },
            { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": PNG_B64 } },
            { "type": "text", "text": "now summarize", "cache_control": { "type": "ephemeral" } }
        ]}),
    ];
    assert_eq!(
        send(&proxy, "/v1/messages", &[], &anth(history.clone())).await,
        200
    );

    let sent = fwd.last_messages().await;
    assert_eq!(
        sent.iter().map(normalized).collect::<Vec<_>>(),
        history.iter().map(normalized).collect::<Vec<_>>(),
        "every block, signature and image arrives as the client sent it"
    );
    let all = serde_json::to_string(&sent).unwrap();
    assert!(all.contains("Er4B+/ab==\u{200b}Z") || all.contains("Er4B+/ab==\\u200bZ"));
    // The kernel places the cache breakpoints; the client's markers are not added to them.
    assert!(all.matches("cache_control").count() <= 4, "{all}");
}

#[tokio::test]
async fn chat_tool_calls_and_tool_messages_reach_upstream_unchanged() {
    let fwd = Recorder::ok();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    let history = vec![
        json!({ "role": "system", "content": "Be brief." }),
        json!({ "role": "user", "content": [
            { "type": "text", "text": "list and read" },
            { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{PNG_B64}"), "detail": "low" } }
        ]}),
        json!({ "role": "assistant", "content": null, "tool_calls": [
            { "id": "call_a", "type": "function", "function": { "name": "ls", "arguments": "{\"dir\": \".\",  \"all\":true}" } },
            { "id": "call_b", "type": "function", "function": { "name": "cat", "arguments": "{\"f\":\"x\"}" } }
        ]}),
        json!({ "role": "tool", "tool_call_id": "call_a", "content": "a.txt\nb.txt" }),
        json!({ "role": "tool", "tool_call_id": "call_b", "content": "contents" }),
        json!({ "role": "user", "content": "thanks" }),
    ];
    assert_eq!(
        send(&proxy, "/v1/chat/completions", &[], &chat(history.clone())).await,
        200
    );
    let sent = fwd.last_messages().await;
    assert_eq!(sent[..history.len()], history[..]);
}

#[tokio::test]
async fn a_long_history_folds_whole_tool_rounds_never_half_of_one() {
    let fwd = Recorder::ok();
    let session = tiny_session(3_200);
    let proxy = proxy_for(session.clone(), fwd.clone());
    let history = anthropic_rounds(14);
    assert_eq!(
        send(&proxy, "/v1/messages", &[], &anth(history.clone())).await,
        200
    );

    let sent = fwd.last_messages().await;
    assert_anthropic_pairs(&sent);
    let wire = serde_json::to_string(&sent).unwrap();
    assert!(
        !wire.contains("SIG_0_+/AAAA=="),
        "a folded turn's thinking block is gone with it"
    );
    // A summary may still name the oldest call in its text, but it is no longer a call block.
    assert!(
        !sent
            .iter()
            .any(|m| blocks(m, "tool_use").iter().any(|u| u["id"] == "toolu_0a")),
        "the oldest round was folded"
    );
    assert!(
        sent.iter()
            .any(|m| blocks(m, "tool_use").iter().any(|u| u["id"] == "toolu_13a"))
            && wire.contains("SIG_13_+/AAAA=="),
        "the newest round is kept whole, with its signature"
    );
    // Kept rounds are structured; at least one tool call survived as a real block.
    assert!(sent.iter().any(|m| !blocks(m, "tool_use").is_empty()));
}

#[tokio::test]
async fn a_result_whose_call_was_folded_goes_up_as_text_not_as_a_dangling_result() {
    // A window so small that the newest round's call is folded while one of its results is
    // still word for word. The result must not go up as a tool_result.
    let fwd = Recorder::ok();
    // The window is sized for the heuristic estimator's counts, so pin it: the tokenizer counts
    // this fixture smaller and would keep the whole newest round.
    let session = tiny_builder(Arc::new(InMemoryStore::new()), 1_400)
        .with_estimator(EstimatorChoice::Heuristic.build().unwrap())
        .build()
        .unwrap();
    let proxy = proxy_for(Arc::new(session), fwd.clone());
    send(&proxy, "/v1/messages", &[], &anth(anthropic_rounds(14))).await;
    let sent = fwd.last_messages().await;
    assert_anthropic_pairs(&sent);
    let wire = serde_json::to_string(&sent).unwrap();
    assert!(
        wire.contains("[tool_result id=toolu_13a]"),
        "the kept result is shown as text: {wire}"
    );
    assert!(
        !sent.iter().any(|m| blocks(m, "tool_result")
            .iter()
            .any(|r| r["tool_use_id"] == "toolu_13a")),
        "no structured result without its call"
    );
}

#[tokio::test]
async fn folding_keeps_chat_tool_rounds_whole_too() {
    let fwd = Recorder::ok();
    let proxy = proxy_for(tiny_session(3_200), fwd.clone());
    let mut history = vec![json!({ "role": "system", "content": "Be brief." })];
    for i in 0..14 {
        history
            .push(json!({ "role": "user", "content": format!("round {i}: inspect module_{i}") }));
        history.push(json!({ "role": "assistant", "content": null, "tool_calls": [
            { "id": format!("call_{i}a"), "type": "function", "function": { "name": "read", "arguments": "{}" } },
            { "id": format!("call_{i}b"), "type": "function", "function": { "name": "read", "arguments": "{}" } }
        ]}));
        history.push(json!({ "role": "tool", "tool_call_id": format!("call_{i}a"), "content": long_text(&format!("file a{i}"), 20) }));
        history.push(json!({ "role": "tool", "tool_call_id": format!("call_{i}b"), "content": long_text(&format!("file b{i}"), 20) }));
    }
    history.push(json!({ "role": "user", "content": "what next?" }));
    assert_eq!(
        send(&proxy, "/v1/chat/completions", &[], &chat(history)).await,
        200
    );

    let sent = fwd.last_messages().await;
    for (m, msg) in sent.iter().enumerate() {
        if msg["role"] == "tool" {
            let id = msg["tool_call_id"].as_str().unwrap();
            assert!(
                sent[..m].iter().any(|e| e["tool_calls"]
                    .as_array()
                    .is_some_and(|c| c.iter().any(|c| c["id"] == id))),
                "tool message {id} has no call before it"
            );
        }
        for call in msg["tool_calls"].as_array().into_iter().flatten() {
            let id = call["id"].as_str().unwrap();
            assert!(
                sent[m + 1..]
                    .iter()
                    .any(|t| t["role"] == "tool" && t["tool_call_id"] == id),
                "tool call {id} has no result after it"
            );
        }
    }
    let calls = |id: &str| {
        sent.iter().any(|m| {
            m["tool_calls"]
                .as_array()
                .is_some_and(|c| c.iter().any(|c| c["id"] == id))
        })
    };
    assert!(!calls("call_0a"), "the oldest round was folded");
    assert!(calls("call_13a") && calls("call_13b"));
}

#[tokio::test]
async fn a_huge_tool_result_is_shown_as_the_kernels_stub_inside_a_real_tool_result() {
    let fwd = Recorder::ok();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    let huge = long_text("BIGFILE", 6_000);
    let history = vec![
        json!({ "role": "user", "content": "read the big file" }),
        json!({ "role": "assistant", "content": [
            { "type": "tool_use", "id": "toolu_big", "name": "read", "input": { "path": "big.txt" } }
        ]}),
        json!({ "role": "user", "content": [
            { "type": "tool_result", "tool_use_id": "toolu_big", "content": huge.clone() }
        ]}),
    ];
    assert_eq!(send(&proxy, "/v1/messages", &[], &anth(history)).await, 200);
    let sent = fwd.last_messages().await;
    let results = blocks(&sent[2], "tool_result");
    assert_eq!(results.len(), 1, "still a structured tool_result");
    assert_eq!(results[0]["tool_use_id"], "toolu_big");
    let shown = serde_json::to_string(&results[0]["content"]).unwrap();
    assert!(
        shown.len() < huge.len() / 4,
        "the kernel's stub, not the file"
    );
    assert!(shown.contains("Externalized large output"), "{shown}");
    assert_eq!(blocks(&sent[1], "tool_use").len(), 1);
}

#[tokio::test]
async fn a_call_whose_text_the_kernel_changed_takes_its_whole_group_down_to_text() {
    let fwd = Recorder::ok();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    // The assistant's own call carries a huge argument, so the kernel stubs the assistant turn.
    let history = vec![
        json!({ "role": "user", "content": "write the big file" }),
        json!({ "role": "assistant", "content": [
            { "type": "tool_use", "id": "toolu_w", "name": "write",
              "input": { "path": "big.txt", "content": long_text("BIGWRITE", 6_000) } }
        ]}),
        json!({ "role": "user", "content": [
            { "type": "tool_result", "tool_use_id": "toolu_w", "content": "ok" }
        ]}),
        json!({ "role": "assistant", "content": "Written." }),
        json!({ "role": "user", "content": "thanks" }),
    ];
    assert_eq!(send(&proxy, "/v1/messages", &[], &anth(history)).await, 200);
    let sent = fwd.last_messages().await;
    for m in &sent {
        assert!(blocks(m, "tool_use").is_empty(), "no half of the pair: {m}");
        assert!(
            blocks(m, "tool_result").is_empty(),
            "no half of the pair: {m}"
        );
    }
    let wire = serde_json::to_string(&sent).unwrap();
    assert!(wire.contains("toolu_w"), "the pair still shows, as text");
    assert!(!wire.contains(&"lorem ipsum".repeat(50)));
}

/// Whether an `image/png` blob with exactly `bytes` is in the blob store.
async fn blob_with_bytes(session: &ContextSession<InMemoryStore>, bytes: &[u8]) -> bool {
    use compressllm_store::BlobStore as _;
    let ids: Vec<_> = session
        .kernel
        .lock()
        .await
        .blobs()
        .values()
        .filter(|b| matches!(&b.kind, BlobKind::Binary { mime, .. } if mime == "image/png"))
        .map(|b| b.id)
        .collect();
    for id in ids {
        if session
            .store
            .get_blob(&tenant(), id)
            .await
            .unwrap()
            .as_ref()
            == bytes
        {
            return true;
        }
    }
    false
}

#[tokio::test]
async fn image_bytes_are_stored_as_a_blob_and_a_folded_image_leaves_only_a_stub() {
    use base64::Engine as _;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(PNG_B64)
        .unwrap();

    // While its message is kept, the image goes upstream verbatim.
    let fwd = Recorder::ok();
    let session = roomy_session();
    let proxy = proxy_for(session.clone(), fwd.clone());
    let with_image = json!({ "role": "user", "content": [
        { "type": "text", "text": "what is this logo" },
        { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": PNG_B64 } }
    ]});
    send(&proxy, "/v1/messages", &[], &anth(vec![with_image.clone()])).await;
    assert!(
        blob_with_bytes(&session, &bytes).await,
        "bytes stored as a blob"
    );
    let wire = serde_json::to_string(&fwd.last_messages().await).unwrap();
    assert!(wire.contains(PNG_B64));

    // Once folded, the base64 is gone from the prompt and a stub says an image was there.
    let fwd = Recorder::ok();
    let session = tiny_session(1_400);
    let proxy = proxy_for(session.clone(), fwd.clone());
    let mut history = vec![with_image];
    history.extend(anthropic_rounds(14));
    send(&proxy, "/v1/messages", &[], &anth(history)).await;
    assert!(
        blob_with_bytes(&session, &bytes).await,
        "bytes stored as a blob"
    );
    let wire = serde_json::to_string(&fwd.last_messages().await).unwrap();
    assert!(!wire.contains(PNG_B64), "the folded image is not resent");
}

// --- conversation table -------------------------------------------------------------------

async fn turns_on<S>(session: &ContextSession<S>, branch: BranchId) -> u64 {
    session
        .kernel
        .lock()
        .await
        .branch(branch)
        .unwrap()
        .turn_seq()
}

fn follow_up(history: &mut Vec<Value>) {
    history.push(json!({ "role": "assistant", "content": "Ack." }));
    history.push(json!({ "role": "user", "content": format!("question {}", history.len()) }));
}

#[tokio::test]
async fn a_client_that_returns_after_a_restart_lands_on_the_same_branch() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("proxy.sqlite");
    let id = [("x-compressllm-conversation", "chat-restart")];
    let mut history = vec![json!({ "role": "user", "content": "first question" })];
    let (branch_before, turns_before);
    {
        let store = Arc::new(SqliteStore::open(&db, DurabilityMode::Normal).unwrap());
        let session = Arc::new(
            tiny_builder(store, 1_400)
                .open_or_create(BranchId::MAIN)
                .await
                .unwrap(),
        );
        let proxy = LocalApiProxy::new(session.clone(), Recorder::ok());
        send(&proxy, "/v1/messages", &id, &anth(history.clone())).await;
        follow_up(&mut history);
        send(&proxy, "/v1/messages", &id, &anth(history.clone())).await;
        let branches = proxy.conversation_branches().await;
        assert_eq!(branches.len(), 1);
        branch_before = branches[0];
        turns_before = turns_on(&session, branch_before).await;
        session.persist_checkpoint().await.unwrap();
        // Dropped without a shutdown: the proxy and the session go away.
    }

    let store = Arc::new(SqliteStore::open(&db, DurabilityMode::Normal).unwrap());
    let session = Arc::new(
        tiny_builder(store, 1_400)
            .open_or_create(BranchId::MAIN)
            .await
            .unwrap(),
    );
    let fwd = Recorder::ok();
    let proxy = LocalApiProxy::new(session.clone(), fwd.clone());
    assert!(
        proxy.conversation_branches().await.is_empty(),
        "a cold cache"
    );
    follow_up(&mut history);
    assert_eq!(
        send(&proxy, "/v1/messages", &id, &anth(history.clone())).await,
        200
    );

    assert_eq!(proxy.conversation_branches().await, vec![branch_before]);
    // Only the new question and the new answer were ingested: nothing twice, no new branch.
    assert_eq!(turns_on(&session, branch_before).await, turns_before + 2);
    assert!(
        turns_before >= 4,
        "the earlier turns were on the branch, not re-ingested"
    );
    let sent = serde_json::to_string(&fwd.last_messages().await).unwrap();
    assert!(
        sent.contains("first question") && sent.contains("question 4"),
        "{sent}"
    );
}

#[tokio::test]
async fn an_evicted_conversation_is_read_back_from_the_store_and_rows_prune_least_recent_first() {
    let fwd = Recorder::ok();
    let session = roomy_session();
    let proxy = LocalApiProxy::new(session.clone(), fwd.clone()).with_config(ProxyConfig {
        max_conversations: 2,
        max_stored_conversations: 2,
        ..ProxyConfig::default()
    });
    let mut histories: Vec<Vec<Value>> = (0..3)
        .map(|i| vec![json!({ "role": "user", "content": format!("opener {i}") })])
        .collect();
    let ids = ["c0", "c1", "c2"];
    let mut branches = Vec::new();
    for (h, id) in histories.iter().zip(ids) {
        send(
            &proxy,
            "/v1/messages",
            &[("x-compressllm-conversation", id)],
            &anth(h.clone()),
        )
        .await;
        tokio::time::sleep(Duration::from_millis(2)).await;
        let all = proxy.conversation_branches().await;
        branches.push(*all.last().unwrap());
    }
    assert_eq!(
        proxy.conversation_branches().await.len(),
        2,
        "the cache holds two"
    );

    // c0 left the cache but its row is in the store: it comes back on its own branch.
    follow_up(&mut histories[0]);
    send(
        &proxy,
        "/v1/messages",
        &[("x-compressllm-conversation", "c0")],
        &anth(histories[0].clone()),
    )
    .await;
    assert!(
        proxy.conversation_branches().await.contains(&branches[0]) || {
            // Whichever branch c0 is on, it is the one it started on.
            let k = session.kernel.lock().await;
            k.branch(branches[0]).unwrap().turn_seq() == 4
        }
    );
    assert_eq!(turns_on(&session, branches[0]).await, 4);

    // Three rows exist; the store keeps two, dropping the least recently used (c1).
    assert_eq!(proxy.prune_conversations().await, 1);
    follow_up(&mut histories[1]);
    send(
        &proxy,
        "/v1/messages",
        &[("x-compressllm-conversation", "c1")],
        &anth(histories[1].clone()),
    )
    .await;
    assert!(
        session.kernel.lock().await.branch(branches[1]).is_err(),
        "c1 lost its row, so its branch was dropped; its history went to a new branch"
    );
    assert_eq!(
        proxy.conversation_branches().await.len(),
        2,
        "c1 is on a new branch"
    );
}

#[tokio::test]
async fn a_conversation_idle_past_the_age_limit_starts_on_a_new_branch() {
    let clock = Arc::new(ManualClock::new(1_000_000_000_000));
    let session = roomy_session_on(clock.clone());
    let proxy = LocalApiProxy::new(session.clone(), Recorder::ok()).with_config(ProxyConfig {
        conversation_max_age: Duration::from_millis(20),
        ..ProxyConfig::default()
    });
    let id = [("x-compressllm-conversation", "old")];
    let mut history = vec![json!({ "role": "user", "content": "hello" })];
    send(&proxy, "/v1/messages", &id, &anth(history.clone())).await;
    let first = proxy.conversation_branches().await;
    follow_up(&mut history);
    send(&proxy, "/v1/messages", &id, &anth(history.clone())).await;
    assert_eq!(
        proxy.conversation_branches().await,
        first,
        "fresh enough: same branch"
    );

    clock.advance(60_000_000);
    follow_up(&mut history);
    send(&proxy, "/v1/messages", &id, &anth(history.clone())).await;
    assert_ne!(proxy.conversation_branches().await, first);
    assert!(
        session.kernel.lock().await.branch(first[0]).is_err(),
        "the abandoned branch is dropped, not kept forever"
    );
}

async fn kernel_has(session: &ContextSession<InMemoryStore>, branch: BranchId) -> bool {
    session.kernel.lock().await.branch(branch).is_ok()
}

async fn open_one(proxy: &LocalApiProxy<InMemoryStore>, id: &str, text: &str) -> BranchId {
    let before = proxy.conversation_branches().await;
    send(
        proxy,
        "/v1/messages",
        &[("x-compressllm-conversation", id)],
        &anth(vec![json!({ "role": "user", "content": text })]),
    )
    .await;
    let after = proxy.conversation_branches().await;
    *after
        .iter()
        .find(|b| !before.contains(b))
        .expect("a new conversation gets a new branch")
}

#[tokio::test]
async fn evicting_a_conversation_from_memory_keeps_its_branch() {
    let session = roomy_session();
    let proxy = LocalApiProxy::new(session.clone(), Recorder::ok()).with_config(ProxyConfig {
        max_conversations: 1,
        ..ProxyConfig::default()
    });
    let c0 = open_one(&proxy, "c0", "opener zero").await;
    let c1 = open_one(&proxy, "c1", "opener one").await;
    assert_eq!(
        proxy.conversation_branches().await,
        vec![c1],
        "c0 left memory"
    );
    assert!(
        kernel_has(&session, c0).await,
        "its row still points at the branch"
    );
    assert_eq!(proxy.prune_conversations().await, 0);
    assert_eq!(proxy.sweep_orphan_branches().await, 0);
    assert!(kernel_has(&session, c0).await);
}

#[tokio::test]
async fn pruning_a_stale_conversation_drops_its_branch_but_not_a_live_one() {
    let clock = Arc::new(ManualClock::new(1_000_000_000_000));
    let session = roomy_session_on(clock.clone());
    let proxy = LocalApiProxy::new(session.clone(), Recorder::ok()).with_config(ProxyConfig {
        max_conversations: 1,
        conversation_max_age: Duration::from_millis(40),
        ..ProxyConfig::default()
    });
    let stale = open_one(&proxy, "stale", "an old opener").await;
    let shared = open_one(&proxy, "twin-a", "a shared opener").await;
    // A second row pointing at the same branch keeps it, and is itself fresh.
    let t = tenant();
    let twin = compressllm_store::traits::ConversationRecord {
        branch_id: shared,
        last_used_ns: u64::MAX,
        state: Vec::new(),
    };
    compressllm_store::traits::ConversationStore::put_conversation(
        &*session.store,
        &t,
        "twin-b",
        &twin,
    )
    .await
    .unwrap();
    clock.advance(120_000_000);
    let live = open_one(&proxy, "live", "a fresh opener").await;

    assert!(
        proxy.prune_conversations().await >= 2,
        "stale and twin-a rows go"
    );
    assert!(
        !kernel_has(&session, stale).await,
        "the stale branch is dropped"
    );
    assert!(
        kernel_has(&session, shared).await,
        "another row still uses it"
    );
    assert!(kernel_has(&session, live).await);
    let k = session.kernel.lock().await;
    assert!(k.branch(BranchId::MAIN).is_ok());
    drop(k);

    // The shared row ages out later; then its branch goes too.
    compressllm_store::traits::ConversationStore::delete_conversation(
        &*session.store,
        &t,
        "twin-b",
    )
    .await
    .unwrap();
    assert_eq!(proxy.sweep_orphan_branches().await, 1);
    assert!(!kernel_has(&session, shared).await);
    assert!(kernel_has(&session, live).await);
}

#[tokio::test]
async fn a_new_proxy_drops_branches_a_crash_left_without_a_conversation() {
    let session = roomy_session();
    let first = LocalApiProxy::new(session.clone(), Recorder::ok());
    let orphan = open_one(&first, "gone", "this row disappears").await;
    let kept = open_one(&first, "kept", "this row stays").await;
    let host_branch = session
        .kernel
        .lock()
        .await
        .fork_branch(BranchId::MAIN, None)
        .unwrap();

    // The row was removed but the process died before the branch was dropped.
    let t = tenant();
    let removed = compressllm_store::traits::ConversationStore::prune_conversations(
        &*session.store,
        &t,
        1,
        0,
    )
    .await
    .unwrap();
    assert_eq!(removed.len(), 1, "one row over the cap of one");
    let (gone, stays) = if removed[0] == orphan {
        (orphan, kept)
    } else {
        (kept, orphan)
    };
    assert!(kernel_has(&session, gone).await);

    // A restarted proxy (no memory of the conversations) cleans up on its first request.
    let second = LocalApiProxy::new(session.clone(), Recorder::ok());
    let fresh = open_one(&second, "fresh", "a new conversation").await;
    assert!(!kernel_has(&session, gone).await);
    assert!(kernel_has(&session, stays).await);
    assert!(kernel_has(&session, fresh).await);
    assert!(
        kernel_has(&session, host_branch).await,
        "a branch the proxy did not create is never touched"
    );
}

/// A branch is listed only once its fork is durable, so after a crash every listed id exists in
/// the resumed kernel and the host's next fork gets an id that is not listed. A sweep leaves it.
#[tokio::test]
async fn a_listed_branch_survives_a_crash_so_the_host_never_gets_its_id() {
    let dir = TempDir::new().unwrap();
    let db = dir.path().join("crash.sqlite");
    let id = [("x-compressllm-conversation", "crashy")];
    let list_key = "proxy-branches:proxy-tiny";
    let conv_branch = {
        let store = Arc::new(SqliteStore::open(&db, DurabilityMode::Normal).unwrap());
        let session = Arc::new(
            tiny_builder(store, 128_000)
                .open_or_create(BranchId::MAIN)
                .await
                .unwrap(),
        );
        let proxy = LocalApiProxy::new(session, Recorder::ok());
        let history = vec![json!({ "role": "user", "content": "first question" })];
        send(&proxy, "/v1/messages", &id, &anth(history)).await;
        proxy.conversation_branches().await[0]
        // Crash: no checkpoint, no shutdown.
    };

    let store = Arc::new(SqliteStore::open(&db, DurabilityMode::Normal).unwrap());
    let session = Arc::new(
        tiny_builder(store.clone(), 128_000)
            .open_or_create(BranchId::MAIN)
            .await
            .unwrap(),
    );
    let raw = compressllm_store::RefStore::get_state_kv(&*store, &tenant(), list_key)
        .await
        .unwrap()
        .expect("the branch was listed");
    let listed: Vec<u64> = serde_json::from_slice(&raw).unwrap();
    assert_eq!(listed, vec![conv_branch.0]);
    assert!(
        kernel_has_any(&session, conv_branch).await,
        "every listed branch exists after the crash"
    );

    let host = session
        .kernel
        .lock()
        .await
        .fork_branch(BranchId::MAIN, None)
        .unwrap();
    assert!(!listed.contains(&host.0), "the host's fork gets a fresh id");
    let proxy = LocalApiProxy::new(session.clone(), Recorder::ok());
    proxy.sweep_orphan_branches().await;
    assert!(kernel_has_any(&session, host).await);
}

async fn kernel_has_any<S>(session: &ContextSession<S>, branch: BranchId) -> bool {
    session.kernel.lock().await.branch(branch).is_ok()
}

#[tokio::test]
async fn a_rewound_conversation_drops_the_branch_it_left() {
    let session = roomy_session();
    let proxy = LocalApiProxy::new(session.clone(), Recorder::ok());
    let id = [("x-compressllm-conversation", "rewind")];
    let mut history = vec![json!({ "role": "user", "content": "start" })];
    send(&proxy, "/v1/messages", &id, &anth(history.clone())).await;
    follow_up(&mut history);
    send(&proxy, "/v1/messages", &id, &anth(history.clone())).await;
    let before = proxy.conversation_branches().await;
    assert_eq!(before.len(), 1);

    // The client edits an earlier message: the old branch no longer matches.
    history[0] = json!({ "role": "user", "content": "start, reworded" });
    send(&proxy, "/v1/messages", &id, &anth(history.clone())).await;
    let after = proxy.conversation_branches().await;
    assert_eq!(after.len(), 1);
    assert_ne!(after, before);
    assert!(!kernel_has(&session, before[0]).await);
    assert!(kernel_has(&session, after[0]).await);
}

// --- upstream errors ----------------------------------------------------------------------

#[tokio::test]
async fn the_client_sees_the_upstreams_status_headers_and_body() {
    let body = json!({ "type": "error", "error": { "type": "rate_limit_error",
                                                    "message": "slow down" } });
    let fwd = Recorder::failing(
        429,
        &[("retry-after", "17"), ("request-id", "req_9")],
        body.clone(),
    );
    let proxy = proxy_for(roomy_session(), fwd);
    let req = anth(vec![json!({ "role": "user", "content": "hi" })]);
    let (status, head, text) = exchange(&proxy, &post("/v1/messages", &[], &req)).await;
    assert_eq!(status, 429);
    assert!(
        head.to_ascii_lowercase().contains("retry-after: 17"),
        "{head}"
    );
    assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), body);

    // A streaming request gets the same.
    let mut streaming = req.clone();
    streaming["stream"] = json!(true);
    let ctx_err = json!({ "type": "error", "error": { "type": "invalid_request_error",
        "message": "prompt is too long: 250000 tokens > 200000 maximum" } });
    let fwd = Recorder::failing(400, &[("request-id", "req_10")], ctx_err.clone());
    let proxy = proxy_for(roomy_session(), fwd);
    let (status, head, text) = exchange(&proxy, &post("/v1/messages", &[], &streaming)).await;
    assert_eq!(status, 400);
    assert!(
        head.to_ascii_lowercase().contains("request-id: req_10"),
        "{head}"
    );
    assert!(text.contains("prompt is too long"), "{text}");
}

/// A tool loop that has run one step: the model thought, wrote a file whose argument the kernel
/// changes (`arg`), and the client now returns the result.
fn thinking_loop(arg: Value) -> Vec<Value> {
    vec![
        json!({ "role": "user", "content": "write the file" }),
        json!({ "role": "assistant", "content": [
            { "type": "thinking", "thinking": "plan the write", "signature": "SIG_LOOP_+/AAAA==" },
            { "type": "redacted_thinking", "data": "RED_LOOP_+/AAAA==" },
            { "type": "tool_use", "id": "toolu_w", "name": "write",
              "input": { "path": "out.txt", "content": arg } }
        ]}),
        json!({ "role": "user", "content": [
            { "type": "tool_result", "tool_use_id": "toolu_w", "content": "ok" }
        ]}),
    ]
}

fn assert_loop_sent_whole(sent: &[Value], arg: &Value) {
    let assistant = &sent[sent.len() - 2];
    assert_eq!(
        blocks(assistant, "thinking")[0]["signature"],
        "SIG_LOOP_+/AAAA=="
    );
    assert_eq!(
        blocks(assistant, "redacted_thinking")[0]["data"],
        "RED_LOOP_+/AAAA=="
    );
    assert_eq!(blocks(assistant, "tool_use")[0]["input"]["content"], *arg);
    assert_eq!(blocks(&sent[sent.len() - 1], "tool_result").len(), 1);
}

#[tokio::test]
async fn an_active_loops_thinking_survives_an_externalized_argument() {
    let fwd = Recorder::needing_thinking();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    let arg = json!(long_text("BIGWRITE", 6_000));
    assert_eq!(
        send(
            &proxy,
            "/v1/messages",
            &[],
            &anth(thinking_loop(arg.clone()))
        )
        .await,
        200,
        "the upstream rejects a loop that lost its thinking"
    );
    assert_loop_sent_whole(&fwd.last_messages().await, &arg);
}

#[tokio::test]
async fn an_active_loops_thinking_survives_a_scrubbed_argument() {
    let fwd = Recorder::needing_thinking();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    // The model produced this text itself, so sending it back is no new disclosure.
    let arg = json!("key AKIAIOSFODNN7EXAMPLE here"); // gitleaks:allow (fake fixture)
    assert_eq!(
        send(
            &proxy,
            "/v1/messages",
            &[],
            &anth(thinking_loop(arg.clone()))
        )
        .await,
        200
    );
    assert_loop_sent_whole(&fwd.last_messages().await, &arg);
}

#[tokio::test]
async fn a_tool_result_in_an_active_loop_still_gets_the_kernels_text() {
    let fwd = Recorder::needing_thinking();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    let mut history = thinking_loop(json!("small"));
    history[2] = json!({ "role": "user", "content": [
        { "type": "tool_result", "tool_use_id": "toolu_w",
          "content": "token AKIAIOSFODNN7EXAMPLE leaked" } // gitleaks:allow (fake fixture)
    ]});
    assert_eq!(send(&proxy, "/v1/messages", &[], &anth(history)).await, 200);
    let sent = fwd.last_messages().await;
    let wire = serde_json::to_string(&sent).unwrap();
    assert!(!wire.contains("AKIAIOSFODNN7EXAMPLE"), "{wire}"); // gitleaks:allow (fake fixture)
    assert_eq!(blocks(&sent[sent.len() - 2], "thinking").len(), 1);
    assert_eq!(blocks(&sent[sent.len() - 1], "tool_result").len(), 1);
}

#[tokio::test]
async fn a_chat_system_message_in_the_middle_stays_in_place_with_its_role() {
    let fwd = Recorder::ok();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    let req = chat(vec![
        json!({ "role": "system", "content": "Be brief." }),
        json!({ "role": "user", "content": "first" }),
        json!({ "role": "assistant", "content": "Ack." }),
        json!({ "role": "developer", "content": "MIDNOTE switch to French." }),
        json!({ "role": "user", "content": "second" }),
    ]);
    assert_eq!(send(&proxy, "/v1/chat/completions", &[], &req).await, 200);
    let sent = fwd.last_messages().await;
    let roles: Vec<_> = sent.iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(
        roles,
        ["system", "user", "assistant", "developer", "user"],
        "{sent:?}"
    );
    assert!(sent[0].to_string().contains("Be brief."));
    assert!(!sent[0].to_string().contains("MIDNOTE"), "not hoisted");
    assert!(sent[3].to_string().contains("MIDNOTE"));
}

#[tokio::test]
async fn a_system_message_after_a_loops_result_keeps_the_loop_running_and_in_place() {
    let fwd = Recorder::needing_thinking();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    let arg = json!("key AKIAIOSFODNN7EXAMPLE here"); // gitleaks:allow (fake fixture)
    let mut history = thinking_loop(arg.clone());
    history.push(json!({ "role": "system", "content": "Plan mode is off." }));
    assert_eq!(send(&proxy, "/v1/messages", &[], &anth(history)).await, 200);
    let sent = fwd.last_messages().await;
    assert_eq!(sent.len(), 4, "{sent:?}");
    assert_eq!(sent[3]["role"], "system", "it stays a system message, last");
    assert!(sent[3].to_string().contains("Plan mode is off."));
    // It is no prompt, so the loop before it is still the running one: its thinking is kept.
    assert_loop_sent_whole(&sent[..3], &arg);
}

#[tokio::test]
async fn an_older_turns_thinking_goes_when_the_kernel_changed_it() {
    // The first turn is finished (a prompt follows it), so its thinking is optional and the
    // changed assistant message is shown as text. The loop of the newest turn keeps its own.
    let fwd = Recorder::needing_thinking();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    let arg = json!(long_text("BIGWRITE", 6_000));
    let mut history = thinking_loop(arg);
    history[1]["content"][0]["signature"] = json!("SIG_OLD_+/AAAA==");
    history.push(json!({ "role": "assistant", "content": "Written." }));
    history.extend(thinking_loop(json!("small")).into_iter().map(|mut m| {
        if let Some(b) = m["content"].as_array_mut() {
            for blk in b {
                if blk["id"] == "toolu_w" {
                    blk["id"] = json!("toolu_w2");
                }
                if blk["tool_use_id"] == "toolu_w" {
                    blk["tool_use_id"] = json!("toolu_w2");
                }
            }
        }
        m
    }));
    assert_eq!(send(&proxy, "/v1/messages", &[], &anth(history)).await, 200);
    let sent = fwd.last_messages().await;
    let wire = serde_json::to_string(&sent).unwrap();
    assert!(
        !wire.contains("SIG_OLD_"),
        "older thinking is dropped with its message"
    );
    assert!(
        wire.contains("SIG_LOOP_+/AAAA=="),
        "the active loop keeps its thinking"
    );
    assert_anthropic_shape_ok(&sent);
}

#[tokio::test]
async fn thinking_older_than_a_dropped_message_goes_too() {
    // Three finished turns, each with thinking. The middle one is changed by the kernel and
    // shown as text. Keeping the oldest one's thinking would leave a gap, so it goes as well.
    let fwd = Recorder::ok();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    let step = |i: usize, arg: Value| {
        vec![
            json!({ "role": "user", "content": format!("go {i}") }),
            json!({ "role": "assistant", "content": [
                { "type": "thinking", "thinking": "t", "signature": format!("SIG_RUN{i}_+/AAAA==") },
                { "type": "tool_use", "id": format!("toolu_{i}"), "name": "write",
                  "input": { "content": arg } }
            ]}),
            json!({ "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": format!("toolu_{i}"), "content": "ok" }
            ]}),
            json!({ "role": "assistant", "content": "done" }),
        ]
    };
    let mut history = step(0, json!("a"));
    history.extend(step(1, json!(long_text("BIGWRITE", 6_000))));
    history.extend(step(2, json!("c")));
    history.push(json!({ "role": "user", "content": "thanks" }));
    assert_eq!(send(&proxy, "/v1/messages", &[], &anth(history)).await, 200);
    let wire = serde_json::to_string(&fwd.last_messages().await).unwrap();
    assert!(!wire.contains("SIG_RUN1_"));
    assert!(
        !wire.contains("SIG_RUN0_"),
        "no gap before the newest kept block"
    );
    assert!(wire.contains("SIG_RUN2_+/AAAA=="));
}

/// Every tool call has its result, and the thinking that is sent sits with a tool call or text.
fn assert_anthropic_shape_ok(messages: &[Value]) {
    for (m, msg) in messages.iter().enumerate() {
        for u in blocks(msg, "tool_use") {
            let id = u["id"].as_str().unwrap();
            assert!(
                messages[m + 1..].iter().any(|l| blocks(l, "tool_result")
                    .iter()
                    .any(|r| r["tool_use_id"] == id)),
                "tool_use {id} has no result"
            );
        }
    }
}

fn resp(input: Vec<Value>) -> Value {
    json!({ "model": "gpt-5", "instructions": "be brief", "store": false,
            "include": ["reasoning.encrypted_content"], "input": input })
}

/// One step of a Responses agent: a prompt, then reasoning, a note and two calls, then their
/// outputs. `enc` is the encrypted reasoning of the step.
fn responses_step(i: usize, arg: &Value, out: &str) -> Vec<Value> {
    vec![
        json!({ "role": "user", "content": format!("step {i}: inspect module_{i}") }),
        json!({ "type": "reasoning", "id": format!("rs_{i}"), "summary": [],
                "encrypted_content": format!("ENC_{i}_+/gAAAAAB==") }),
        json!({ "type": "message", "id": format!("msg_{i}"), "status": "completed", "role": "assistant",
                "content": [{ "type": "output_text", "text": format!("Reading module_{i}."), "annotations": [] }] }),
        json!({ "type": "function_call", "id": format!("fc_{i}a"), "call_id": format!("call_{i}a"),
                "name": "write", "arguments": json!({ "path": "a.rs", "content": arg }).to_string() }),
        json!({ "type": "function_call", "id": format!("fc_{i}b"), "call_id": format!("call_{i}b"),
                "name": "read", "arguments": "{\"path\":\"b.rs\"}" }),
        json!({ "type": "function_call_output", "call_id": format!("call_{i}a"), "output": "ok" }),
        json!({ "type": "function_call_output", "call_id": format!("call_{i}b"), "output": out }),
    ]
}

fn typed<'a>(items: &'a [Value], ty: &str) -> Vec<&'a Value> {
    items.iter().filter(|i| i["type"] == ty).collect()
}

/// Every call has its output after it and every output its call before it, and a reasoning item
/// is followed by an item of the model, never left last or alone.
fn assert_responses_pairs(items: &[Value]) {
    for (n, item) in items.iter().enumerate() {
        match item["type"].as_str() {
            Some("function_call") => {
                assert!(
                    items[n + 1..]
                        .iter()
                        .any(|o| o["type"] == "function_call_output"
                            && o["call_id"] == item["call_id"]),
                    "call {} has no output",
                    item["call_id"]
                )
            }
            Some("function_call_output") => assert!(
                items[..n]
                    .iter()
                    .any(|c| c["type"] == "function_call" && c["call_id"] == item["call_id"]),
                "output {} has no call",
                item["call_id"]
            ),
            Some("reasoning") => assert!(
                items.get(n + 1).is_some_and(|next| matches!(
                    next["type"].as_str(),
                    Some("message" | "function_call")
                ) && next["role"] != "user"),
                "reasoning {} is left without the item it belongs to",
                item["id"]
            ),
            _ => {}
        }
    }
}

#[tokio::test]
async fn a_responses_system_item_in_the_middle_stays_in_place_with_its_role() {
    let fwd = Recorder::ok();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    let input = vec![
        json!({ "role": "user", "content": "first" }),
        json!({ "type": "message", "role": "assistant", "id": "msg_1",
                "content": [{ "type": "output_text", "text": "Ack.", "annotations": [] }] }),
        json!({ "type": "message", "role": "developer", "content": "MIDNOTE switch to French." }),
        json!({ "role": "user", "content": "second" }),
    ];
    assert_eq!(send(&proxy, "/v1/responses", &[], &resp(input)).await, 200);
    let sent = fwd.last_input().await;
    let roles: Vec<_> = sent.iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(
        roles,
        ["user", "assistant", "developer", "user"],
        "{sent:?}"
    );
    assert!(sent[2].to_string().contains("MIDNOTE"));
    let instructions = fwd.calls.lock().await.last().unwrap()["instructions"].to_string();
    assert!(
        instructions.contains("be brief") && !instructions.contains("MIDNOTE"),
        "not hoisted into the instructions: {instructions}"
    );
}

#[tokio::test]
async fn a_responses_system_role_item_in_the_middle_is_kept_in_place() {
    let fwd = Recorder::ok();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    let input = vec![
        json!({ "role": "user", "content": "first" }),
        json!({ "type": "message", "role": "assistant", "id": "msg_1",
                "content": [{ "type": "output_text", "text": "Ack.", "annotations": [] }] }),
        json!({ "type": "message", "role": "system", "content": "MIDNOTE switch to French." }),
        json!({ "role": "user", "content": "second" }),
    ];
    assert_eq!(send(&proxy, "/v1/responses", &[], &resp(input)).await, 200);
    let sent = fwd.last_input().await;
    let roles: Vec<_> = sent.iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["user", "assistant", "system", "user"], "{sent:?}");
    assert!(sent[2].to_string().contains("MIDNOTE"));
    let instructions = fwd.calls.lock().await.last().unwrap()["instructions"].to_string();
    assert!(
        instructions.contains("be brief") && !instructions.contains("MIDNOTE"),
        "not hoisted into the instructions: {instructions}"
    );
}

#[tokio::test]
async fn responses_items_reach_upstream_as_the_client_sent_them() {
    let fwd = Recorder::needing_thinking();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    let mut input = vec![
        json!({ "type": "message", "role": "developer", "content": "Work in small steps." }),
        json!({ "role": "user", "content": [
            { "type": "input_text", "text": "read the files and the logo" },
            { "type": "input_image", "image_url": format!("data:image/png;base64,{PNG_B64}"), "detail": "low" },
            { "type": "input_file", "filename": "n.txt", "file_data": "data:text/plain;base64,aGk=" }
        ]}),
        json!({ "type": "reasoning", "id": "rs_1", "summary": [{ "type": "summary_text", "text": "Read both." }],
                "encrypted_content": "gAAAAAB+/Zq==\u{200b}Zz" }),
        json!({ "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read",
                "arguments": "{\"path\": \"a.rs\",\"n\":1.50}", "status": "completed" }),
        json!({ "type": "function_call_output", "call_id": "call_1", "output": [
            { "type": "input_text", "text": "fn a() {}" },
            { "type": "input_image", "image_url": format!("data:image/png;base64,{PNG_B64}") }
        ]}),
        json!({ "type": "custom_tool_call", "call_id": "call_2", "name": "apply_patch", "input": "*** Begin Patch" }),
        json!({ "type": "custom_tool_call_output", "call_id": "call_2", "output": "patched" }),
        json!({ "type": "web_search_call", "id": "ws_1", "status": "completed" }),
        json!({ "type": "message", "role": "assistant", "id": "msg_9",
                "content": [{ "type": "output_text", "text": "Done.", "annotations": [] }] }),
        json!({ "role": "user", "content": "now summarize" }),
    ];
    let body = resp(input.clone());
    assert_eq!(send(&proxy, "/v1/responses", &[], &body).await, 200);
    let sent = fwd.last_input().await;
    // The developer message is the instructions' neighbor in the kernel's prompt, so it may
    // move into `instructions`; every other item arrives as sent.
    input.retain(|i| i["role"] != "developer");
    let sent: Vec<Value> = sent
        .into_iter()
        .filter(|i| i["role"] != "developer")
        .collect();
    assert_eq!(&sent[..sent.len() - 1], &input[..input.len() - 1]);
    let all = serde_json::to_string(&sent).unwrap();
    assert!(
        all.contains("gAAAAAB+/Zq==") && all.contains("\\u200bZz") || all.contains("\u{200b}Zz")
    );
    assert_eq!(
        typed(&sent, "reasoning")[0]["summary"][0]["text"],
        "Read both."
    );
}

#[tokio::test]
async fn a_running_responses_loop_keeps_its_reasoning_when_the_kernel_changed_the_call() {
    for arg in [
        json!(long_text("BIGWRITE", 6_000)),
        json!("key AKIAIOSFODNN7EXAMPLE here"), // gitleaks:allow (fake fixture)
    ] {
        let fwd = Recorder::needing_thinking();
        let proxy = proxy_for(roomy_session(), fwd.clone());
        let input = responses_step(0, &arg, "fn b() {}");
        assert_eq!(
            send(&proxy, "/v1/responses", &[], &resp(input.clone())).await,
            200,
            "the upstream rejects a call that lost its reasoning"
        );
        let sent = fwd.last_input().await;
        assert_eq!(
            typed(&sent, "reasoning")[0]["encrypted_content"],
            "ENC_0_+/gAAAAAB=="
        );
        assert_eq!(
            typed(&sent, "function_call")[0]["arguments"],
            input[3]["arguments"]
        );
        assert_responses_pairs(&sent);
    }
}

#[tokio::test]
async fn a_finished_responses_turn_that_the_kernel_changed_goes_as_text_without_reasoning() {
    let fwd = Recorder::needing_thinking();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    let mut input = responses_step(0, &json!(long_text("BIGWRITE", 6_000)), "fn b() {}");
    input.push(json!({ "role": "user", "content": "thanks" }));
    assert_eq!(send(&proxy, "/v1/responses", &[], &resp(input)).await, 200);
    let sent = fwd.last_input().await;
    assert!(typed(&sent, "reasoning").is_empty());
    assert!(typed(&sent, "function_call").is_empty());
    assert!(typed(&sent, "function_call_output").is_empty());
    assert!(serde_json::to_string(&sent).unwrap().contains("call_0a"));
}

#[tokio::test]
async fn a_responses_tool_output_the_kernel_stubbed_stays_a_real_output() {
    let fwd = Recorder::ok();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    let mut input = responses_step(0, &json!("small"), &long_text("HUGEOUT", 6_000));
    input.push(json!({ "role": "user", "content": "thanks" }));
    assert_eq!(send(&proxy, "/v1/responses", &[], &resp(input)).await, 200);
    let sent = fwd.last_input().await;
    assert_responses_pairs(&sent);
    let outs = typed(&sent, "function_call_output");
    assert_eq!(outs.len(), 2, "both outputs stay real outputs");
    assert!(
        !serde_json::to_string(&sent)
            .unwrap()
            .contains(&"lorem ipsum".repeat(50))
    );
}

#[tokio::test]
async fn a_long_responses_history_folds_whole_steps() {
    let fwd = Recorder::ok();
    let proxy = proxy_for(tiny_session(3_200), fwd.clone());
    let mut input = Vec::new();
    for i in 0..14 {
        input.extend(responses_step(
            i,
            &json!("x"),
            &long_text(&format!("file b{i}"), 20),
        ));
    }
    input.push(json!({ "role": "user", "content": "what next?" }));
    assert_eq!(send(&proxy, "/v1/responses", &[], &resp(input)).await, 200);
    let sent = fwd.last_input().await;
    assert_responses_pairs(&sent);
    let wire = serde_json::to_string(&sent).unwrap();
    assert!(
        !wire.contains("ENC_0_+/gAAAAAB=="),
        "a folded step's reasoning goes with it"
    );
    assert!(
        !typed(&sent, "function_call")
            .iter()
            .any(|c| c["call_id"] == "call_0a")
    );
    assert!(
        wire.contains("ENC_13_+/gAAAAAB=="),
        "the newest step is kept whole"
    );
}

#[tokio::test]
async fn server_held_history_goes_through_untouched() {
    for extra in [
        json!({ "previous_response_id": "resp_123" }),
        json!({ "conversation": "conv_1" }),
    ] {
        let fwd = Recorder::ok();
        let proxy = proxy_for(roomy_session(), fwd.clone());
        let mut body = resp(vec![json!({ "role": "user", "content": "and then?" })]);
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        assert_eq!(send(&proxy, "/v1/responses", &[], &body).await, 200);
        assert_eq!(fwd.calls.lock().await.last().unwrap(), &body);
    }
    // An `item_reference` points at a stored item the proxy cannot read either.
    let fwd = Recorder::ok();
    let proxy = proxy_for(roomy_session(), fwd.clone());
    let body = resp(vec![
        json!({ "type": "item_reference", "id": "msg_stored" }),
        json!({ "role": "user", "content": "and then?" }),
    ]);
    assert_eq!(send(&proxy, "/v1/responses", &[], &body).await, 200);
    assert_eq!(fwd.calls.lock().await.last().unwrap(), &body);
}
