//! The proxy follows conversations, forwards what it does not rewrite, streams as bytes arrive,
//! calibrates from the full prompt size, and limits what clients can do to it.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use futures_util::stream;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::{Mutex, Notify, mpsc};

use compressllm_core::TenantKey;
use compressllm_mcp::{
    LocalApiProxy, McpError, ProxyConfig, ProxyUpstreamResponse, ProxyUpstreamStream,
    UpstreamForwarder,
};
use compressllm_runtime::{ContextSession, ContextSessionBuilder, PersonaPreset, RuntimeConfig};
use compressllm_store::InMemoryStore;

type Session = Arc<ContextSession<InMemoryStore>>;
type Proxy = LocalApiProxy<InMemoryStore>;

#[derive(Clone, Debug)]
struct Call {
    payload: Value,
    headers: Vec<(String, String)>,
}

/// Answers every request with a fixed reply and records what it was sent.
struct Scripted {
    calls: Mutex<Vec<Call>>,
    usage: Value,
    fail_with: Option<String>,
}

impl Scripted {
    fn new() -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            usage: json!({ "input_tokens": 12, "cache_read_input_tokens": 9000,
                           "cache_creation_input_tokens": 300, "output_tokens": 5 }),
            fail_with: None,
        }
    }
}

#[async_trait]
impl UpstreamForwarder for Scripted {
    async fn forward(
        &self,
        path: &str,
        wire_payload: Value,
        headers: &[(String, String)],
    ) -> Result<ProxyUpstreamResponse, McpError> {
        self.calls.lock().await.push(Call {
            payload: wire_payload,
            headers: headers.to_vec(),
        });
        if let Some(msg) = &self.fail_with {
            return Err(McpError::Upstream(msg.clone()));
        }
        let body = match path {
            "/v1/messages" => json!({
                "id": "msg_1", "type": "message", "role": "assistant",
                "content": [{ "type": "text", "text": "Ack." }],
                "usage": self.usage
            }),
            "/v1/responses" => json!({
                "id": "resp_1", "object": "response",
                "output": [{ "type": "message", "role": "assistant",
                             "content": [{ "type": "output_text", "text": "Ack." }] }],
                "usage": { "input_tokens": 40, "output_tokens": 2 }
            }),
            _ => json!({
                "id": "chat_1", "object": "chat.completion",
                "choices": [{ "index": 0, "message": { "role": "assistant", "content": "Ack." },
                              "finish_reason": "stop" }],
                "usage": { "prompt_tokens": 40, "completion_tokens": 2 }
            }),
        };
        Ok(ProxyUpstreamResponse {
            status: 200,
            headers: vec![("request-id".to_owned(), "req_abc".to_owned())],
            body,
        })
    }
}

fn session() -> Session {
    let (config, policy) = RuntimeConfig::from_persona(
        PersonaPreset::CodingAgentHarness,
        TenantKey::from_bytes([0x11; 32]),
        "proxy-conversations",
    );
    Arc::new(
        ContextSessionBuilder::new(Arc::new(InMemoryStore::new()), config, policy)
            .build()
            .unwrap(),
    )
}

fn proxy_with(forwarder: Arc<dyn UpstreamForwarder>, config: ProxyConfig) -> (Proxy, Session) {
    let s = session();
    (
        LocalApiProxy::new(Arc::clone(&s), forwarder).with_config(config),
        s,
    )
}

fn post(path: &str, extra_headers: &[(&str, &str)], body: &Value) -> Vec<u8> {
    let payload = serde_json::to_vec(body).unwrap();
    let mut head = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        payload.len()
    );
    for (k, v) in extra_headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    let mut raw = head.into_bytes();
    raw.extend_from_slice(&payload);
    raw
}

/// Sends one request over an in-memory connection and returns (status, head, body).
async fn exchange(proxy: &Proxy, raw: &[u8]) -> (u16, String, String) {
    let (mut client, server) = tokio::io::duplex(1 << 20);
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

async fn send(proxy: &Proxy, path: &str, headers: &[(&str, &str)], body: &Value) -> (u16, Value) {
    let (status, _, text) = exchange(proxy, &post(path, headers, body)).await;
    (status, serde_json::from_str(&text).unwrap_or(Value::Null))
}

async fn turns(session: &Session, proxy: &Proxy) -> Vec<u64> {
    let k = session.kernel.lock().await;
    proxy
        .conversation_branches()
        .await
        .iter()
        .map(|b| k.branch(*b).unwrap().turn_seq())
        .collect()
}

fn anth(messages: Value) -> Value {
    json!({ "model": "claude-sonnet-4", "max_tokens": 256, "messages": messages })
}

#[tokio::test]
async fn a_follow_up_request_ingests_only_the_unseen_messages() {
    let fwd = Arc::new(Scripted::new());
    let (proxy, s) = proxy_with(fwd.clone(), ProxyConfig::default());

    let (st, _) = send(
        &proxy,
        "/v1/messages",
        &[],
        &anth(json!([
            { "role": "user", "content": "first question" }
        ])),
    )
    .await;
    assert_eq!(st, 200);
    assert_eq!(
        turns(&s, &proxy).await,
        vec![2],
        "user turn plus the answer"
    );

    // The client now sends the whole history, including the answer it received.
    let (st, _) = send(
        &proxy,
        "/v1/messages",
        &[],
        &anth(json!([
            { "role": "user", "content": [{ "type": "text", "text": "first question",
                                             "cache_control": { "type": "ephemeral" } }] },
            { "role": "assistant", "content": [{ "type": "text", "text": "Ack." }] },
            { "role": "user", "content": "second question" }
        ])),
    )
    .await;
    assert_eq!(st, 200);
    assert_eq!(
        turns(&s, &proxy).await,
        vec![4],
        "only the second question and the new answer are added"
    );
}

#[tokio::test]
async fn the_first_request_of_a_resumed_conversation_ingests_the_whole_history() {
    let fwd = Arc::new(Scripted::new());
    let (proxy, s) = proxy_with(fwd.clone(), ProxyConfig::default());
    let mut body = anth(json!([
        { "role": "user", "content": "q1" },
        { "role": "assistant", "content": "a1" },
        { "role": "user", "content": "q2" },
        { "role": "assistant", "content": [{ "type": "tool_use", "id": "t1", "name": "read", "input": {} }] },
        { "role": "user", "content": [{ "type": "tool_result", "tool_use_id": "t1", "content": "file text" }] }
    ]));
    body["system"] = json!("You are the project assistant.");
    let (st, _) = send(&proxy, "/v1/messages", &[], &body).await;
    assert_eq!(st, 200);
    // system + five messages + the new answer
    assert_eq!(turns(&s, &proxy).await, vec![7]);

    let calls = fwd.calls.lock().await;
    let sent = calls[0].payload.to_string();
    assert!(sent.contains("You are the project assistant."), "{sent}");
    assert!(sent.contains("file text"), "{sent}");
}

#[tokio::test]
async fn edits_and_rewinds_start_a_fresh_branch_and_unrelated_chats_stay_apart() {
    let fwd = Arc::new(Scripted::new());
    let (proxy, s) = proxy_with(fwd.clone(), ProxyConfig::default());
    let id = [("x-compressllm-conversation", "chat-1")];

    let history = json!([
        { "role": "user", "content": "q1" },
        { "role": "assistant", "content": "Ack." },
        { "role": "user", "content": "q2" }
    ]);
    send(&proxy, "/v1/messages", &id, &anth(history.clone())).await;
    let first_branch = proxy.conversation_branches().await;
    assert_eq!(first_branch.len(), 1);

    // A rewind (the client dropped its last message) cannot be applied to the branch.
    send(
        &proxy,
        "/v1/messages",
        &id,
        &anth(json!([{ "role": "user", "content": "q1" }])),
    )
    .await;
    let rewound = proxy.conversation_branches().await;
    assert_eq!(rewound.len(), 1);
    assert_ne!(rewound, first_branch);

    // An edited first message does the same.
    send(
        &proxy,
        "/v1/messages",
        &id,
        &anth(json!([{ "role": "user", "content": "q1 edited" }])),
    )
    .await;
    assert_ne!(proxy.conversation_branches().await, rewound);

    // A different conversation id runs alongside.
    send(
        &proxy,
        "/v1/messages",
        &[("x-compressllm-conversation", "chat-2")],
        &anth(json!([{ "role": "user", "content": "other chat" }])),
    )
    .await;
    let both = proxy.conversation_branches().await;
    assert_eq!(both.len(), 2);
    let k = s.kernel.lock().await;
    for b in both {
        assert_eq!(
            k.branch(b).unwrap().turn_seq(),
            2,
            "each chat holds only its own turns"
        );
    }
}

#[tokio::test]
async fn unrelated_chats_without_ids_do_not_mix() {
    let fwd = Arc::new(Scripted::new());
    let (proxy, _s) = proxy_with(fwd.clone(), ProxyConfig::default());
    for opener in ["alpha topic", "beta topic", "alpha topic", "beta topic"] {
        send(
            &proxy,
            "/v1/chat/completions",
            &[],
            &json!({ "model": "gpt-4.1", "messages": [{ "role": "user", "content": opener }] }),
        )
        .await;
    }
    // Two openers; repeating an opener identifies the same conversation (a retry), not a third.
    assert_eq!(proxy.conversation_branches().await.len(), 2);
}

#[tokio::test]
async fn request_fields_the_proxy_does_not_rewrite_are_forwarded() {
    let fwd = Arc::new(Scripted::new());
    let (proxy, _s) = proxy_with(fwd.clone(), ProxyConfig::default());

    let mut body = anth(json!([{ "role": "user", "content": "hi" }]));
    for (k, v) in [
        ("top_p", json!(0.9)),
        ("top_k", json!(40)),
        ("stop_sequences", json!(["END"])),
        (
            "thinking",
            json!({ "type": "enabled", "budget_tokens": 2048 }),
        ),
        ("metadata", json!({ "user_id": "u-1" })),
        ("temperature", json!(0.2)),
        ("tool_choice", json!({ "type": "auto" })),
    ] {
        body[k] = v;
    }
    send(
        &proxy,
        "/v1/messages",
        &[
            ("anthropic-beta", "prompt-caching-2024-07-31"),
            ("anthropic-version", "2023-06-01"),
            ("authorization", "Bearer client-key"),
        ],
        &body,
    )
    .await;

    send(&proxy, "/v1/chat/completions", &[], &json!({
        "model": "gpt-4.1", "messages": [{ "role": "user", "content": "hi" }],
        "response_format": { "type": "json_object" }, "stream_options": { "include_usage": true },
        "seed": 7, "top_p": 0.5, "stop": ["x"], "user": "u-9"
    })).await;

    send(
        &proxy,
        "/v1/responses",
        &[],
        &json!({
            "model": "gpt-5", "input": "hi", "reasoning": { "effort": "high" },
            "store": false, "max_output_tokens": 99, "text": { "verbosity": "low" }
        }),
    )
    .await;

    let calls = fwd.calls.lock().await;
    let a = &calls[0].payload;
    assert_eq!(a["top_p"], 0.9);
    assert_eq!(a["top_k"], 40);
    assert_eq!(a["stop_sequences"], json!(["END"]));
    assert_eq!(a["thinking"]["budget_tokens"], 2048);
    assert_eq!(a["metadata"]["user_id"], "u-1");
    assert_eq!(a["temperature"], 0.2);
    assert_eq!(a["max_tokens"], 256);
    assert_eq!(a["model"], "claude-sonnet-4");
    let header = |name: &str| {
        calls[0]
            .headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    };
    assert_eq!(header("anthropic-beta"), Some("prompt-caching-2024-07-31"));
    assert_eq!(header("anthropic-version"), Some("2023-06-01"));
    assert_eq!(
        header("authorization"),
        None,
        "client credentials are never repeated upstream"
    );

    let c = &calls[1].payload;
    assert_eq!(c["response_format"]["type"], "json_object");
    assert_eq!(c["stream_options"]["include_usage"], true);
    assert_eq!(c["seed"], 7);
    assert_eq!(c["top_p"], 0.5);
    assert_eq!(c["stop"], json!(["x"]));
    assert_eq!(c["user"], "u-9");

    let r = &calls[2].payload;
    assert_eq!(r["reasoning"]["effort"], "high");
    assert_eq!(r["store"], false);
    assert_eq!(r["max_output_tokens"], 99);
    assert_eq!(r["text"]["verbosity"], "low");
}

#[tokio::test]
async fn a_request_the_proxy_cannot_follow_is_forwarded_untouched() {
    let fwd = Arc::new(Scripted::new());
    let (proxy, _s) = proxy_with(fwd.clone(), ProxyConfig::default());
    let body = json!({ "model": "gpt-5", "input": "next step", "previous_response_id": "resp_77",
                       "store": true });
    let (st, resp) = send(&proxy, "/v1/responses", &[], &body).await;
    assert_eq!(st, 200);
    assert!(
        resp.get("compressllm").is_none(),
        "an untouched exchange gets no extras"
    );
    assert_eq!(fwd.calls.lock().await[0].payload, body);
    assert!(proxy.conversation_branches().await.is_empty());
}

#[tokio::test]
async fn calibration_counts_cached_prompt_tokens() {
    let fwd = Arc::new(Scripted::new());
    let (proxy, s) = proxy_with(fwd.clone(), ProxyConfig::default());
    let (st, _) = send(
        &proxy,
        "/v1/messages",
        &[],
        &anth(json!([
            { "role": "user", "content": "hello" }
        ])),
    )
    .await;
    assert_eq!(st, 200);
    let k = s.kernel.lock().await;
    assert_eq!(k.calibrator().observations, 1);
    // 12 + 9000 + 300 prompt tokens against a tiny estimate: the recorded ratio hits the 4x
    // ceiling. Reading only `input_tokens` (12) would need an estimate of 3 tokens or fewer to
    // get there. (One reading does not move the multiplier yet: it waits for
    // MIN_CALIBRATION_SAMPLES.)
    let ratios = k.calibrator().recent_ratios_bps();
    assert!(
        ratios == [compressllm_core::MAX_MULTIPLIER_BPS],
        "ratios = {ratios:?}"
    );
}

/// Sends SSE chunks as the test releases them.
struct Gated {
    release: Arc<Notify>,
}

#[async_trait]
impl UpstreamForwarder for Gated {
    async fn forward(
        &self,
        _path: &str,
        _wire_payload: Value,
        _headers: &[(String, String)],
    ) -> Result<ProxyUpstreamResponse, McpError> {
        unreachable!("streaming only")
    }

    async fn forward_stream(
        &self,
        _path: &str,
        _wire_payload: Value,
        _headers: &[(String, String)],
    ) -> Result<ProxyUpstreamStream, McpError> {
        let (tx, rx) = mpsc::channel::<Result<Bytes, McpError>>(4);
        let release = Arc::clone(&self.release);
        tokio::spawn(async move {
            let first = concat!(
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":",
                "{\"input_tokens\":12,\"cache_read_input_tokens\":9000,\"cache_creation_input_tokens\":300}}}\n\n",
                "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,",
                "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,",
                "\"delta\":{\"type\":\"text_delta\",\"text\":\"FIRSTCHUNK\"}}\n\n",
            );
            tx.send(Ok(Bytes::from(first))).await.unwrap();
            release.notified().await;
            let second = concat!(
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,",
                "\"delta\":{\"type\":\"text_delta\",\"text\":\" and SECONDCHUNK\"}}\n\n",
                "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},",
                "\"usage\":{\"output_tokens\":7}}\n\n",
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
            );
            tx.send(Ok(Bytes::from(second))).await.unwrap();
        });
        Ok(ProxyUpstreamStream {
            status: 200,
            headers: Vec::new(),
            body: Box::pin(stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|item| (item, rx))
            })),
        })
    }
}

async fn read_until_contains(
    client: &mut tokio::io::DuplexStream,
    seen: &mut Vec<u8>,
    needle: &str,
) -> bool {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let mut buf = [0u8; 4096];
    while !String::from_utf8_lossy(seen).contains(needle) {
        match tokio::time::timeout_at(deadline, client.read(&mut buf)).await {
            Ok(Ok(0)) | Err(_) | Ok(Err(_)) => return false,
            Ok(Ok(n)) => seen.extend_from_slice(&buf[..n]),
        }
    }
    true
}

#[tokio::test]
async fn streaming_reaches_the_client_as_it_arrives_and_is_recorded_at_the_end() {
    let release = Arc::new(Notify::new());
    let fwd = Arc::new(Gated {
        release: Arc::clone(&release),
    });
    let (proxy, s) = proxy_with(fwd, ProxyConfig::default());

    let mut body = anth(json!([{ "role": "user", "content": "stream please" }]));
    body["stream"] = json!(true);
    let (mut client, server) = tokio::io::duplex(1 << 20);
    let p = proxy.clone();
    let srv = tokio::spawn(async move { p.handle_http_connection(server).await });
    client
        .write_all(&post("/v1/messages", &[], &body))
        .await
        .unwrap();

    let mut seen = Vec::new();
    // The first chunk arrives while the upstream is still holding back the rest.
    assert!(
        read_until_contains(&mut client, &mut seen, "FIRSTCHUNK").await,
        "first chunk was not delivered before the stream finished"
    );
    let head = String::from_utf8_lossy(&seen).to_string();
    assert!(head.contains("text/event-stream"), "{head}");
    assert!(!head.contains("SECONDCHUNK"));
    assert_eq!(
        turns(&s, &proxy).await,
        vec![1],
        "the answer is not recorded yet"
    );

    release.notify_one();
    assert!(read_until_contains(&mut client, &mut seen, "message_stop").await);
    client.shutdown().await.unwrap();
    let _ = srv.await;

    // The stream closed only after the proxy recorded the answer and calibrated.
    assert_eq!(turns(&s, &proxy).await, vec![2]);
    let k = s.kernel.lock().await;
    assert_eq!(k.calibrator().observations, 1);
    let ratios = k.calibrator().recent_ratios_bps();
    assert!(
        ratios == [compressllm_core::MAX_MULTIPLIER_BPS],
        "ratios = {ratios:?}"
    );
}

#[tokio::test]
async fn chunked_request_bodies_are_accepted() {
    let (proxy, _s) = proxy_with(Arc::new(Scripted::new()), ProxyConfig::default());
    let payload =
        serde_json::to_vec(&anth(json!([{ "role": "user", "content": "chunked" }]))).unwrap();
    let (a, b) = payload.split_at(payload.len() / 2);
    let mut raw = b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
    for part in [a, b] {
        raw.extend_from_slice(format!("{:x}\r\n", part.len()).as_bytes());
        raw.extend_from_slice(part);
        raw.extend_from_slice(b"\r\n");
    }
    raw.extend_from_slice(b"0\r\n\r\n");
    let (status, _, body) = exchange(&proxy, &raw).await;
    assert_eq!(status, 200, "{body}");
}

#[tokio::test]
async fn http_requests_are_validated_and_limited() {
    let config = ProxyConfig {
        max_body_bytes: 2048,
        ..ProxyConfig::default()
    };
    let (proxy, _s) = proxy_with(Arc::new(Scripted::new()), config);

    // Too large.
    let big = anth(json!([{ "role": "user", "content": "x".repeat(10_000) }]));
    let (status, _, _) = exchange(&proxy, &post("/v1/messages", &[], &big)).await;
    assert_eq!(status, 413);

    // Not JSON.
    let raw = b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: 4\r\n\r\nnope".to_vec();
    let (status, _, body) = exchange(&proxy, &raw).await;
    assert_eq!(status, 400);
    assert!(body.contains("not valid JSON"));

    // Conflicting Content-Length headers are rejected, not guessed at.
    let raw = b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\nContent-Length: 40\r\n\r\n{}".to_vec();
    let (status, _, _) = exchange(&proxy, &raw).await;
    assert_eq!(status, 400);

    // Wrong method and unknown path.
    let (status, _, _) = exchange(&proxy, b"GET /v1/messages HTTP/1.1\r\nHost: x\r\n\r\n").await;
    assert_eq!(status, 405);
    let (status, _, _) = exchange(&proxy, b"GET /nope HTTP/1.1\r\nHost: x\r\n\r\n").await;
    assert_eq!(status, 404);
}

#[tokio::test]
async fn a_slow_client_is_cut_off() {
    let config = ProxyConfig {
        header_read_timeout: Duration::from_millis(150),
        ..ProxyConfig::default()
    };
    let (proxy, _s) = proxy_with(Arc::new(Scripted::new()), config);
    let (mut client, server) = tokio::io::duplex(4096);
    client
        .write_all(b"POST /v1/messages HTTP/1.1\r\nHost: x\r\n")
        .await
        .unwrap();
    // Never finishes the header block.
    let served =
        tokio::time::timeout(Duration::from_secs(3), proxy.handle_http_connection(server)).await;
    assert!(served.is_ok(), "the connection must end by itself");
    drop(client);
}

#[tokio::test]
async fn a_token_is_required_when_configured() {
    let config = ProxyConfig {
        auth_token: Some("s3cret-token".to_owned()),
        ..ProxyConfig::default()
    };
    let (proxy, _s) = proxy_with(Arc::new(Scripted::new()), config);
    let body = anth(json!([{ "role": "user", "content": "hi" }]));

    let (st, resp) = send(&proxy, "/v1/messages", &[], &body).await;
    assert_eq!(st, 401);
    assert_eq!(resp["type"], "error");
    let (st, _) = send(&proxy, "/v1/messages", &[("x-api-key", "wrong")], &body).await;
    assert_eq!(st, 401);
    for hdr in [
        ("x-api-key", "s3cret-token"),
        ("authorization", "Bearer s3cret-token"),
        ("x-compressllm-token", "s3cret-token"),
    ] {
        let (st, _) = send(&proxy, "/v1/messages", &[hdr], &body).await;
        assert_eq!(st, 200, "{hdr:?}");
    }
    let (st, _, _) = exchange(&proxy, b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n").await;
    assert_eq!(st, 401, "health carries metrics and needs the token too");
}

#[tokio::test]
async fn non_loopback_listening_needs_a_token() {
    let (open, _s) = proxy_with(Arc::new(Scripted::new()), ProxyConfig::default());
    let public: std::net::SocketAddr = "0.0.0.0:8080".parse().unwrap();
    let local: std::net::SocketAddr = "127.0.0.1:8080".parse().unwrap();
    let v6_local: std::net::SocketAddr = "[::1]:8080".parse().unwrap();
    assert!(open.ensure_bind_allowed(&public).is_err());
    assert!(open.ensure_bind_allowed(&local).is_ok());
    assert!(open.ensure_bind_allowed(&v6_local).is_ok());

    let (guarded, _s) = proxy_with(
        Arc::new(Scripted::new()),
        ProxyConfig {
            auth_token: Some("t".to_owned()),
            ..ProxyConfig::default()
        },
    );
    assert!(guarded.ensure_bind_allowed(&public).is_ok());
}

#[tokio::test]
async fn upstream_failures_are_reported_without_internal_detail() {
    let mut scripted = Scripted::new();
    scripted.fail_with = Some("connect to 10.1.2.3:443 refused (internal-host-xyz)".to_owned());
    let (proxy, _s) = proxy_with(Arc::new(scripted), ProxyConfig::default());
    let (st, _, body) = exchange(
        &proxy,
        &post(
            "/v1/messages",
            &[],
            &anth(json!([{ "role": "user", "content": "hi" }])),
        ),
    )
    .await;
    assert_eq!(st, 502);
    assert!(!body.contains("internal-host-xyz"), "{body}");
    assert!(!body.contains("10.1.2.3"), "{body}");
    let parsed: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(parsed["type"], "error");
}

#[tokio::test]
async fn the_connection_cap_holds_extra_clients_back() {
    let config = ProxyConfig {
        max_connections: 1,
        ..ProxyConfig::default()
    };
    let (proxy, _s) = proxy_with(Arc::new(Scripted::new()), config);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let serving = proxy.clone();
    let task = tokio::spawn(async move { serving.serve_listener(listener).await });

    let holder = tokio::net::TcpStream::connect(addr).await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;

    let mut second = tokio::net::TcpStream::connect(addr).await.unwrap();
    second
        .write_all(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut buf = vec![0u8; 1024];
    let early = tokio::time::timeout(Duration::from_millis(300), second.read(&mut buf)).await;
    assert!(
        early.is_err(),
        "the second client must wait while the first holds the slot"
    );

    drop(holder);
    let n = tokio::time::timeout(Duration::from_secs(3), second.read(&mut buf))
        .await
        .expect("served once the slot frees")
        .unwrap();
    assert!(String::from_utf8_lossy(&buf[..n]).starts_with("HTTP/1.1 200"));
    task.abort();
}
