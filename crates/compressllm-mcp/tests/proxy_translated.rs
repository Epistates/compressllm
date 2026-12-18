//! A ConnectLLM client that cannot carry the request byte for byte (`with_translated_transport` makes it
//! translate) in front of a mock Anthropic upstream. A request that depends on preserved thinking
//! must keep it: the binding setting goes up, signed thinking with empty text comes back and goes
//! up again, the provider's `input_transformations` reach the caller, and what the translation
//! cannot hold is refused instead of dropped.
#![cfg(feature = "connectllm")]

use std::sync::Arc;

use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Mutex;

use compressllm_core::TenantKey;
use compressllm_mcp::{ConnectLlmProxyForwarder, LocalApiProxy};
use compressllm_runtime::{ContextSessionBuilder, PersonaPreset, RuntimeConfig};
use compressllm_store::InMemoryStore;
use connectllm::engine::Client;
use connectllm::prelude::Provider;

const MODEL: &str = "claude-opus-5-5";
const BINDING_BETA: &str = "thinking-binding-controls-2026-08-01";

/// What the upstream saw: lower-cased head lines and the JSON body.
struct Seen {
    head: Vec<String>,
    body: Value,
}

/// Serves `status` and `reply` to every request and records each one.
async fn mock_upstream(status: u16, reply: Value) -> (String, Arc<Mutex<Vec<Seen>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen: Arc<Mutex<Vec<Seen>>> = Arc::default();
    let log = Arc::clone(&seen);
    let reply = reply.to_string();
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            let log = Arc::clone(&log);
            let reply = reply.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 64 * 1024];
                let mut raw = Vec::new();
                let (head, body) = loop {
                    let Ok(n) = sock.read(&mut buf).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    raw.extend_from_slice(&buf[..n]);
                    if let Some(at) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&raw[..at]).to_ascii_lowercase();
                        let want = head
                            .lines()
                            .find_map(|l| l.strip_prefix("content-length:"))
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        if raw.len() >= at + 4 + want {
                            break (head, raw[at + 4..at + 4 + want].to_vec());
                        }
                    }
                };
                let is_post = head.starts_with("post ");
                if is_post {
                    log.lock().await.push(Seen {
                        head: head.lines().map(str::to_owned).collect(),
                        body: serde_json::from_slice(&body).unwrap_or(Value::Null),
                    });
                }
                // The client reads the model catalog first; an empty one is enough.
                let reply = if is_post {
                    reply
                } else {
                    json!({ "data": [], "has_more": false }).to_string()
                };
                let status = if is_post { status } else { 200 };
                let out = format!(
                    "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{reply}",
                    reply.len()
                );
                let _ = sock.write_all(out.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });
    (format!("http://{addr}"), seen)
}

fn proxy_in_front_of(base_url: String) -> LocalApiProxy<InMemoryStore> {
    proxy_for(
        Client::builder().with_provider(
            "anthropic",
            Provider::ANTHROPIC.at(base_url),
            "sk-test-not-a-secret", // gitleaks:allow (fake fixture)
        ),
        |f| f,
    )
}

/// A proxy whose upstream endpoints are the ones `builder` holds: "anthropic" speaks Messages,
/// "openai" Responses and "groq" Chat Completions.
fn proxy_for(
    builder: Result<connectllm::engine::ClientBuilder, connectllm::core::LlmError>,
    wire: impl FnOnce(ConnectLlmProxyForwarder) -> ConnectLlmProxyForwarder,
) -> LocalApiProxy<InMemoryStore> {
    let client = builder.unwrap().build();
    let (config, policy) = RuntimeConfig::from_persona(
        PersonaPreset::CodingAgentHarness,
        TenantKey::from_bytes([0x23; 32]),
        "translated",
    );
    let session = Arc::new(
        ContextSessionBuilder::new(Arc::new(InMemoryStore::new()), config, policy)
            .build()
            .unwrap(),
    );
    LocalApiProxy::new(
        session,
        Arc::new(wire(
            ConnectLlmProxyForwarder::from_client(client).with_translated_transport(),
        )),
    )
}

async fn exchange(
    proxy: &LocalApiProxy<InMemoryStore>,
    headers: &[(&str, &str)],
    payload: &Value,
) -> (u16, Vec<String>, String) {
    exchange_at(proxy, "/v1/messages", headers, payload).await
}

async fn exchange_at(
    proxy: &LocalApiProxy<InMemoryStore>,
    path: &str,
    headers: &[(&str, &str)],
    payload: &Value,
) -> (u16, Vec<String>, String) {
    let body = serde_json::to_vec(payload).unwrap();
    let mut head = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nx-compressllm-conversation: t\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (k, v) in headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    let mut raw = head.into_bytes();
    raw.extend_from_slice(&body);
    let (mut client, server) = tokio::io::duplex(1 << 20);
    let srv = async { proxy.handle_http_connection(server).await };
    let cli = async {
        client.write_all(&raw).await.unwrap();
        client.shutdown().await.unwrap();
        let mut resp = Vec::new();
        client.read_to_end(&mut resp).await.unwrap();
        resp
    };
    let (res, resp) = tokio::join!(srv, cli);
    res.unwrap();
    let text = String::from_utf8(resp).unwrap();
    let (head, body) = text.split_once("\r\n\r\n").unwrap();
    let status = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (
        status,
        head.lines().skip(1).map(str::to_ascii_lowercase).collect(),
        body.to_owned(),
    )
}

fn answer() -> Value {
    json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": MODEL,
        "content": [
            { "type": "thinking", "thinking": "", "signature": "SIG_ONE" },
            { "type": "redacted_thinking", "data": "REDACTED_TWO" },
            { "type": "text", "text": "hello" },
            { "type": "tool_use", "id": "toolu_1", "name": "read", "input": { "path": "a.rs" } }
        ],
        "stop_reason": "tool_use", "stop_sequence": null,
        "usage": { "input_tokens": 12, "output_tokens": 3 },
        "input_transformations": [
            { "type": "thinking_dropped", "path": "messages.1.content.0",
              "reason": "prefix_binding_mismatch" } ]
    })
}

fn request(extra: Value) -> Value {
    let mut body = json!({
        "model": MODEL, "max_tokens": 256,
        "system": "You are careful.",
        "tools": [{ "name": "read", "description": "Read a file",
            "input_schema": { "type": "object", "properties": { "path": { "type": "string" } } } }],
        "thinking": { "type": "adaptive",
            "block_binding": { "prefix_mismatch_behavior": "drop_block" } },
        "messages": [{ "role": "user", "content": "go" }],
    });
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    body
}

#[tokio::test]
async fn the_binding_setting_and_beta_go_up_and_signed_thinking_and_the_transformations_come_back()
{
    let (base, seen) = mock_upstream(200, answer()).await;
    let proxy = proxy_in_front_of(base);
    let (status, _h, body) = exchange(
        &proxy,
        &[("anthropic-beta", BINDING_BETA)],
        &request(json!({})),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    // The block with empty text and the redacted one come back exactly, in order.
    assert_eq!(
        reply["content"][0],
        json!({ "type": "thinking", "thinking": "", "signature": "SIG_ONE" })
    );
    assert_eq!(
        reply["content"][1],
        json!({ "type": "redacted_thinking", "data": "REDACTED_TWO" })
    );
    assert_eq!(reply["content"][3]["name"], "read");
    assert_eq!(reply["stop_reason"], "tool_use");
    assert_eq!(
        reply["input_transformations"],
        answer()["input_transformations"]
    );

    let seen = seen.lock().await;
    assert_eq!(
        seen[0].body["thinking"]["block_binding"],
        json!({ "prefix_mismatch_behavior": "drop_block" })
    );
    assert!(
        seen[0]
            .head
            .iter()
            .any(|l| l.starts_with("anthropic-beta:") && l.contains(BINDING_BETA)),
        "{:?}",
        seen[0].head
    );
}

#[tokio::test]
async fn signed_thinking_of_an_earlier_answer_goes_up_unchanged_on_the_next_request() {
    let (base, seen) = mock_upstream(200, answer()).await;
    let proxy = proxy_in_front_of(base);
    let first = request(json!({}));
    let (_s, _h, body) = exchange(&proxy, &[], &first).await;
    let reply: Value = serde_json::from_str(&body).unwrap();
    let mut second = first.clone();
    second["messages"] = json!([
        { "role": "user", "content": "go" },
        { "role": "assistant", "content": reply["content"] },
        { "role": "user", "content": [
            { "type": "tool_result", "tool_use_id": "toolu_1", "content": "fn a() {}" } ] },
    ]);
    let (status, _h, body) = exchange(&proxy, &[], &second).await;
    assert_eq!(status, 200, "{body}");
    let seen = seen.lock().await;
    let sent = &seen[1].body["messages"][1]["content"];
    assert_eq!(
        sent[0],
        json!({ "type": "thinking", "thinking": "", "signature": "SIG_ONE" })
    );
    assert_eq!(
        sent[1],
        json!({ "type": "redacted_thinking", "data": "REDACTED_TWO" })
    );
    assert_eq!(sent[3]["type"], "tool_use");
    assert_eq!(
        seen[1].body["messages"][2]["content"][0]["type"],
        "tool_result"
    );
}

#[tokio::test]
async fn what_the_translation_cannot_hold_is_refused_and_nothing_is_sent() {
    let (base, seen) = mock_upstream(200, answer()).await;
    let proxy = proxy_in_front_of(base);
    // A block and a document source ConnectLLM has no model for, a beta flag for an upstream
    // that takes none, a request field it has no place for.
    let block = request(json!({ "messages": [{ "role": "user", "content": [
        { "type": "text", "text": "go" },
        { "type": "search_result", "source": "s", "title": "t", "content": [] } ] }] }));
    let (status, _h, body) = exchange(&proxy, &[], &block).await;
    assert_eq!(status, 400);
    assert!(
        body.contains("compressllm") && body.contains("`search_result` content block"),
        "{body}"
    );
    let source = request(json!({ "messages": [{ "role": "user", "content": [
        { "type": "text", "text": "go" },
        { "type": "document", "source": { "type": "content", "content": "x" } } ] }] }));
    let (status, _h, body) = exchange(&proxy, &[], &source).await;
    assert_eq!(status, 400);
    assert!(body.contains("`document` source of type"), "{body}");

    // A beta flag goes to an upstream that is not Anthropic or Bedrock: refused, not dropped.
    let (obase, oseen) = mock_upstream(200, answer()).await;
    let other = proxy_for(
        Client::builder().with_provider("openai", Provider::OPENAI.at(obase), "k"), // gitleaks:allow (fake fixture)
        |f| f.with_anthropic_endpoint("openai"),
    );
    let (status, _h, body) = exchange(
        &other,
        &[("anthropic-beta", "files-api-2025-04-14")],
        &request(json!({})),
    )
    .await;
    assert_eq!(status, 400);
    assert!(body.contains("files-api-2025-04-14"), "{body}");
    assert!(oseen.lock().await.is_empty());

    let (status, _h, body) = exchange(
        &proxy,
        &[],
        &request(json!({ "context_management": { "edits": [] } })),
    )
    .await;
    assert_eq!(status, 400);
    assert!(body.contains("context_management"), "{body}");
    assert!(seen.lock().await.is_empty(), "nothing went upstream");
}

#[tokio::test]
async fn the_providers_error_is_not_hidden_on_the_translated_path() {
    let err = json!({ "type": "error", "error": { "type": "invalid_request_error",
        "message": "messages.1.content.0: Invalid `signature` in `thinking` block." } });
    let (base, _seen) = mock_upstream(400, err.clone()).await;
    let proxy = proxy_in_front_of(base);
    let (status, _h, body) = exchange(&proxy, &[], &request(json!({}))).await;
    assert_eq!(status, 400);
    assert!(
        body.contains("Invalid `signature` in `thinking` block."),
        "{body}"
    );
}

#[tokio::test]
async fn a_streamed_answer_replays_signed_thinking_and_the_transformations() {
    let (base, _seen) = mock_upstream(200, answer()).await;
    let proxy = proxy_in_front_of(base);
    let (status, _h, body) = exchange(&proxy, &[], &request(json!({ "stream": true }))).await;
    assert_eq!(status, 200, "{body}");
    assert!(
        body.contains("signature_delta") && body.contains(r#""signature":"SIG_ONE""#),
        "{body}"
    );
    assert!(
        body.contains("redacted_thinking") && body.contains(r#""data":"REDACTED_TWO""#),
        "{body}"
    );
    assert!(body.contains("thinking_dropped"), "{body}");
    assert!(body.contains(r#""stop_reason":"tool_use""#), "{body}");
}

const PNG: &str = "iVBORw0KGgo=";

#[tokio::test]
async fn a_plain_anthropic_request_keeps_images_documents_tools_and_results() {
    let (base, seen) = mock_upstream(200, answer()).await;
    let proxy = proxy_in_front_of(base);
    // No thinking at all: the faithful translation is for every request, not only these.
    let mut req = request(json!({ "messages": [
        { "role": "user", "content": [
            { "type": "text", "text": "look" },
            { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": PNG } },
            { "type": "document", "source": { "type": "url", "url": "https://example.test/a.pdf" } } ] },
        { "role": "assistant", "content": [
            { "type": "tool_use", "id": "toolu_9", "name": "read", "input": { "path": "b.rs" } } ] },
        { "role": "user", "content": [
            { "type": "tool_result", "tool_use_id": "toolu_9", "content": [
                { "type": "text", "text": "fn b() {}" },
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": PNG } } ] } ] },
    ] }));
    req.as_object_mut().unwrap().remove("thinking");
    let (status, _h, body) = exchange(&proxy, &[], &req).await;
    assert_eq!(status, 200, "{body}");
    let seen = seen.lock().await;
    let sent = &seen[0].body;
    assert!(
        sent["tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["name"] == "read"),
        "the client's tool goes up"
    );
    let user = &sent["messages"][0]["content"];
    assert_eq!(user[1]["type"], "image");
    assert_eq!(user[1]["source"]["type"], "base64");
    assert_eq!(user[1]["source"]["data"], PNG);
    assert_eq!(user[2]["type"], "document");
    assert_eq!(user[2]["source"]["url"], "https://example.test/a.pdf");
    assert_eq!(sent["messages"][1]["content"][0]["type"], "tool_use");
    let result = &sent["messages"][2]["content"][0];
    assert_eq!(result["type"], "tool_result");
    assert_eq!(result["content"][1]["type"], "image", "{result}");
}

fn chat_completion() -> Value {
    json!({
        "id": "chatcmpl_1", "object": "chat.completion", "model": "m",
        "choices": [{ "index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": null,
            "tool_calls": [{ "id": "call_2", "type": "function",
                "function": { "name": "read", "arguments": "{\"path\":\"c.rs\"}" } }] } }],
        "usage": { "prompt_tokens": 9, "completion_tokens": 4, "total_tokens": 13 }
    })
}

#[tokio::test]
async fn a_chat_request_keeps_tool_calls_results_and_images_and_the_answer_keeps_its_calls() {
    let (base, seen) = mock_upstream(200, chat_completion()).await;
    let proxy = proxy_for(
        Client::builder().with_provider("groq", Provider::GROQ.at(base), "k"), // gitleaks:allow (fake fixture)
        |f| f,
    );
    let req = json!({ "model": "m", "max_tokens": 50, "messages": [
        { "role": "user", "content": [
            { "type": "text", "text": "look" },
            { "type": "image_url", "image_url": { "url": "data:image/png;base64,".to_owned() + PNG } } ] },
        { "role": "assistant", "content": null, "tool_calls": [
            { "id": "call_1", "type": "function",
              "function": { "name": "read", "arguments": "{\"path\":\"b.rs\"}" } } ] },
        { "role": "tool", "tool_call_id": "call_1", "content": "fn b() {}" } ] });
    let (status, _h, body) = exchange_at(&proxy, "/v1/chat/completions", &[], &req).await;
    assert_eq!(status, 200, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        reply["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
        "{\"path\":\"c.rs\"}"
    );
    let seen = seen.lock().await;
    // The proxy's own tools go up in the shape OpenAI takes.
    let tools = seen[0].body["tools"].as_array().unwrap();
    assert!(
        tools
            .iter()
            .all(|t| t["type"] == "function" && t["function"]["name"].is_string()),
        "{tools:?}"
    );
    let m = &seen[0].body["messages"];
    let text = m.to_string();
    assert!(text.contains("image_url") && text.contains(PNG), "{text}");
    assert!(
        text.contains("call_1") && text.contains("fn b() {}"),
        "{text}"
    );
    assert!(
        m.as_array().unwrap().iter().any(|x| x["role"] == "tool"),
        "{text}"
    );
}

#[tokio::test]
async fn a_chat_request_with_what_the_model_has_no_place_for_is_refused() {
    let (base, seen) = mock_upstream(200, chat_completion()).await;
    let proxy = proxy_for(
        Client::builder().with_provider("groq", Provider::GROQ.at(base), "k"), // gitleaks:allow (fake fixture)
        |f| f,
    );
    // Logprobs are carried now (see the logprobs tests); audio output has no place.
    let req = json!({ "model": "m", "modalities": ["text", "audio"],
        "messages": [{ "role": "user", "content": "x" }] });
    let (status, _h, body) = exchange_at(&proxy, "/v1/chat/completions", &[], &req).await;
    assert_eq!(status, 400);
    assert!(
        body.contains("compressllm") && body.contains("modalities"),
        "{body}"
    );
    assert!(seen.lock().await.is_empty());
}

fn responses_answer() -> Value {
    json!({
        "id": "resp_1", "object": "response", "status": "completed", "model": "gpt-6.2",
        "output": [
            { "type": "reasoning", "id": "rs_2", "summary": [{ "type": "summary_text", "text": "thinking" }],
              "encrypted_content": "ENC2" },
            { "type": "function_call", "id": "fc_2", "call_id": "call_2", "name": "read",
              "arguments": "{\"path\":\"c.rs\"}", "status": "completed" } ],
        "usage": { "input_tokens": 9, "output_tokens": 4, "total_tokens": 13 }
    })
}

fn responses_request() -> Value {
    json!({ "model": "gpt-5.4", "reasoning": { "effort": "low" },
        "include": ["reasoning.encrypted_content"],
        "tools": [{ "type": "function", "name": "read", "parameters": { "type": "object" } }],
        "input": [
            { "role": "user", "content": [
                { "type": "input_text", "text": "look" },
                { "type": "input_image", "image_url": "data:image/png;base64,".to_owned() + PNG } ] },
            { "type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "ENC1" },
            { "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read",
              "arguments": "{\"path\":\"b.rs\"}" },
            { "type": "function_call_output", "call_id": "call_1", "output": "fn b() {}" } ] })
}

#[tokio::test]
async fn a_responses_request_replays_reasoning_items_to_a_responses_endpoint_and_returns_them() {
    let (base, seen) = mock_upstream(200, responses_answer()).await;
    let proxy = proxy_for(
        Client::builder().with_provider("openai", Provider::OPENAI.at(base), "k"), // gitleaks:allow (fake fixture)
        |f| f,
    );
    let (status, _h, body) = exchange_at(&proxy, "/v1/responses", &[], &responses_request()).await;
    assert_eq!(status, 200, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(reply["output"][0]["type"], "reasoning");
    assert_eq!(reply["output"][0]["id"], "rs_2");
    assert_eq!(reply["output"][0]["encrypted_content"], "ENC2");
    assert_eq!(reply["output"][1]["type"], "function_call");
    assert_eq!(reply["output"][1]["call_id"], "call_2");
    let seen = seen.lock().await;
    let input = seen[0].body["input"].as_array().unwrap();
    let kinds: Vec<_> = input
        .iter()
        .map(|i| i["type"].as_str().unwrap_or("message"))
        .collect();
    assert_eq!(
        kinds,
        [
            "message",
            "reasoning",
            "function_call",
            "function_call_output"
        ]
    );
    assert_eq!(input[1]["id"], "rs_1");
    assert_eq!(input[1]["encrypted_content"], "ENC1");
    assert_eq!(input[2]["id"], "fc_1");
    assert!(input[0].to_string().contains(PNG));
}

#[tokio::test]
async fn a_responses_request_with_reasoning_items_is_refused_for_an_upstream_that_cannot_take_them()
{
    let (base, seen) = mock_upstream(200, answer()).await;
    let proxy = proxy_for(
        Client::builder().with_provider("anthropic", Provider::ANTHROPIC.at(base), "k"), // gitleaks:allow (fake fixture)
        |f| f.with_responses_endpoint("anthropic"),
    );
    let mut req = responses_request();
    req.as_object_mut().unwrap().remove("include");
    let (status, _h, body) = exchange_at(&proxy, "/v1/responses", &[], &req).await;
    assert_eq!(status, 400);
    assert!(
        body.contains("compressllm") && body.contains("`reasoning` item"),
        "{body}"
    );
    assert!(seen.lock().await.is_empty());
}

#[tokio::test]
async fn the_clients_beta_flags_go_up_to_an_anthropic_upstream_with_the_ones_the_request_needs() {
    let (base, seen) = mock_upstream(200, answer()).await;
    let proxy = proxy_in_front_of(base);
    let (status, _h, body) = exchange(
        &proxy,
        &[("anthropic-beta", "files-api-2025-04-14")],
        &request(json!({})),
    )
    .await;
    assert_eq!(status, 200, "{body}");
    let seen = seen.lock().await;
    let beta = seen[0]
        .head
        .iter()
        .find(|l| l.starts_with("anthropic-beta:"))
        .unwrap();
    assert!(
        beta.contains("files-api-2025-04-14") && beta.contains(BINDING_BETA),
        "{beta}"
    );
}

#[tokio::test]
async fn documents_with_titles_and_tool_changes_reach_an_anthropic_upstream_as_sent() {
    let (base, seen) = mock_upstream(200, answer()).await;
    let proxy = proxy_in_front_of(base);
    let mut req = request(json!({ "messages": [
        { "role": "user", "content": [
            { "type": "text", "text": "read" },
            { "type": "document", "title": "Spec", "citations": { "enabled": true },
              "source": { "type": "url", "url": "https://example.test/a.pdf" } } ] } ] }));
    req["tools"][0]["defer_loading"] = json!(true);
    req.as_object_mut().unwrap().remove("thinking");
    let (status, _h, body) = exchange(&proxy, &[], &req).await;
    assert_eq!(status, 200, "{body}");
    let seen = seen.lock().await;
    let doc = &seen[0].body["messages"][0]["content"][1];
    assert_eq!(doc["title"], "Spec");
    assert_eq!(doc["citations"]["enabled"], true);
    let tools = seen[0].body["tools"].as_array().unwrap();
    assert!(
        tools
            .iter()
            .any(|t| t["name"] == "read" && t["defer_loading"] == true),
        "{tools:?}"
    );
}

#[tokio::test]
async fn assistant_message_items_go_back_to_a_responses_endpoint_as_separate_items() {
    let (base, seen) = mock_upstream(200, responses_answer()).await;
    let proxy = proxy_for(
        Client::builder().with_provider("openai", Provider::OPENAI.at(base), "k"), // gitleaks:allow (fake fixture)
        |f| f,
    );
    let req = json!({ "model": "gpt-5.4", "input": [
        { "role": "user", "content": "go" },
        { "type": "message", "role": "assistant", "id": "msg_1",
          "content": [{ "type": "output_text", "text": "first" }] },
        { "type": "message", "role": "assistant", "id": "msg_2",
          "content": [{ "type": "output_text", "text": "second" }] },
        { "role": "user", "content": "more" } ] });
    let (status, _h, body) = exchange_at(&proxy, "/v1/responses", &[], &req).await;
    assert_eq!(status, 200, "{body}");
    let seen = seen.lock().await;
    let assistant: Vec<_> = seen[0].body["input"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|i| i["role"] == "assistant")
        .map(|i| i["content"].clone())
        .collect();
    assert_eq!(
        assistant,
        [
            json!([{ "type": "output_text", "text": "first" }]),
            json!([{ "type": "output_text", "text": "second" }])
        ]
    );
}

fn chat_completion_with_logprobs() -> Value {
    json!({
        "id": "chatcmpl_2", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{ "index": 0, "finish_reason": "stop",
            "message": { "role": "assistant", "content": "hi" },
            "logprobs": { "content": [{ "token": "hi", "logprob": -0.5, "bytes": [104, 105],
                "top_logprobs": [{ "token": "yo", "logprob": -1.5, "bytes": [121, 111] }] }] } }],
        "usage": { "prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10 }
    })
}

#[tokio::test]
async fn a_chat_request_for_logprobs_asks_the_upstream_and_gets_them_back_whole_and_streamed() {
    let (base, seen) = mock_upstream(200, chat_completion_with_logprobs()).await;
    let proxy = proxy_for(
        Client::builder().with_provider("openai", Provider::openai_compatible(base), "k"), // gitleaks:allow (fake fixture)
        |f| f,
    );
    let req = json!({ "model": "m", "logprobs": true, "top_logprobs": 2,
        "messages": [{ "role": "user", "content": "x" }] });
    let (status, _h, body) = exchange_at(&proxy, "/v1/chat/completions", &[], &req).await;
    assert_eq!(status, 200, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    let lp = &reply["choices"][0]["logprobs"]["content"][0];
    assert_eq!(lp["token"], "hi");
    assert_eq!(lp["top_logprobs"][0]["token"], "yo");
    {
        let seen = seen.lock().await;
        assert_eq!(seen[0].body["logprobs"], true);
        assert_eq!(seen[0].body["top_logprobs"], 2);
    }

    let mut streamed = req.clone();
    streamed["stream"] = json!(true);
    let (status, _h, body) = exchange_at(&proxy, "/v1/chat/completions", &[], &streamed).await;
    assert_eq!(status, 200, "{body}");
    assert!(
        body.contains(r#""logprobs":{"content":[{"#) && body.contains(r#""token":"yo""#),
        "{body}"
    );
}

#[tokio::test]
async fn logprobs_for_a_model_that_has_none_are_refused_with_a_compressllm_error() {
    let (base, seen) = mock_upstream(200, answer()).await;
    let proxy = proxy_for(
        Client::builder().with_provider("anthropic", Provider::ANTHROPIC.at(base), "k"), // gitleaks:allow (fake fixture)
        |f| f.with_openai_endpoint("anthropic"),
    );
    let req = json!({ "model": MODEL, "max_tokens": 50, "logprobs": true,
        "messages": [{ "role": "user", "content": "x" }] });
    let (status, _h, body) = exchange_at(&proxy, "/v1/chat/completions", &[], &req).await;
    assert_eq!(status, 400, "{body}");
    assert!(
        body.contains("compressllm:") && body.contains("logprobs"),
        "{body}"
    );
    assert!(seen.lock().await.is_empty());
}

/// An Anthropic answer whose text cites a web result and a document passage.
fn cited_answer() -> Value {
    json!({
        "id": "msg_c", "type": "message", "role": "assistant", "model": MODEL,
        "content": [
            { "type": "text", "text": "See " },
            { "type": "text", "text": "the docs", "citations": [
                { "type": "web_search_result_location", "url": "https://docs.test/a",
                  "title": "Docs", "encrypted_index": "EI", "cited_text": "the docs" },
                { "type": "char_location", "cited_text": "the docs", "document_index": 0,
                  "document_title": "Spec", "start_char_index": 0, "end_char_index": 8 } ] } ],
        "stop_reason": "end_turn", "stop_sequence": null,
        "usage": { "input_tokens": 12, "output_tokens": 3 }
    })
}

#[tokio::test]
async fn citations_reach_chat_and_responses_clients_and_what_they_cannot_show_is_reported() {
    let (base, _seen) = mock_upstream(200, cited_answer()).await;
    let proxy = proxy_for(
        Client::builder().with_provider("anthropic", Provider::ANTHROPIC.at(base), "k"), // gitleaks:allow (fake fixture)
        |f| {
            f.with_openai_endpoint("anthropic")
                .with_responses_endpoint("anthropic")
        },
    );
    let chat = json!({ "model": MODEL, "max_tokens": 50,
        "messages": [{ "role": "user", "content": "x" }] });
    let (status, head, body) = exchange_at(&proxy, "/v1/chat/completions", &[], &chat).await;
    assert_eq!(status, 200, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        reply["choices"][0]["message"]["annotations"],
        json!([{ "type": "url_citation", "url_citation": { "start_index": 4, "end_index": 12,
            "url": "https://docs.test/a", "title": "Docs" } }])
    );
    assert!(
        head.iter()
            .any(|l| l == "x-compressllm-unrendered: citations=1"),
        "{head:?}"
    );

    let responses = json!({ "model": MODEL, "max_output_tokens": 50, "input": "x" });
    let (status, head, body) = exchange_at(&proxy, "/v1/responses", &[], &responses).await;
    assert_eq!(status, 200, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        reply["output"][0]["content"][1]["annotations"],
        json!([{ "type": "url_citation", "start_index": 0, "end_index": 8,
            "url": "https://docs.test/a", "title": "Docs" }])
    );
    assert!(
        head.iter()
            .any(|l| l == "x-compressllm-unrendered: citations=1"),
        "{head:?}"
    );

    let mut streamed = responses.clone();
    streamed["stream"] = json!(true);
    let (status, head, body) = exchange_at(&proxy, "/v1/responses", &[], &streamed).await;
    assert_eq!(status, 200, "{body}");
    assert!(
        body.contains("response.output_text.annotation.added")
            && body.contains(r#""url":"https://docs.test/a""#),
        "{body}"
    );
    assert!(
        head.iter()
            .any(|l| l.starts_with("x-compressllm-unrendered:")),
        "{head:?}"
    );
}

#[tokio::test]
async fn a_responses_request_for_logprobs_asks_the_upstream_and_gets_them_on_the_text() {
    let answer = json!({
        "id": "resp_3", "object": "response", "status": "completed", "model": "gpt-6.2",
        "output": [{ "type": "message", "id": "msg_9", "role": "assistant", "status": "completed",
            "content": [{ "type": "output_text", "text": "hi", "annotations": [],
                "logprobs": [{ "token": "hi", "logprob": -0.5, "bytes": [104, 105],
                    "top_logprobs": [] }] }] }],
        "usage": { "input_tokens": 9, "output_tokens": 1, "total_tokens": 10 }
    });
    let (base, seen) = mock_upstream(200, answer).await;
    let proxy = proxy_for(
        Client::builder().with_provider("openai", Provider::OPENAI.at(base), "k"), // gitleaks:allow (fake fixture)
        |f| f,
    );
    let req = json!({ "model": "gpt-5.4", "input": "x", "top_logprobs": 3,
        "include": ["message.output_text.logprobs"] });
    let (status, _h, body) = exchange_at(&proxy, "/v1/responses", &[], &req).await;
    assert_eq!(status, 200, "{body}");
    let reply: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        reply["output"][0]["content"][0]["logprobs"][0]["token"],
        "hi"
    );
    let seen = seen.lock().await;
    assert_eq!(seen[0].body["top_logprobs"], 3);
    assert!(
        seen[0].body["include"]
            .as_array()
            .unwrap()
            .contains(&json!("message.output_text.logprobs")),
        "{}",
        seen[0].body
    );
}
