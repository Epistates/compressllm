//! A real ConnectLLM client in front of a local mock upstream: the client of the proxy sees the
//! upstream's status, retry headers and body, for plain and streaming requests alike.
#![cfg(feature = "connectllm")]

use std::sync::Arc;

use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use compressllm_core::TenantKey;
use compressllm_mcp::{ConnectLlmProxyForwarder, LocalApiProxy};
use compressllm_runtime::{ContextSessionBuilder, PersonaPreset, RuntimeConfig};
use compressllm_store::InMemoryStore;
use connectllm::engine::Client;
use connectllm::prelude::Provider;

/// Serves `status`, `extra_headers` and `body` to every request, then closes.
async fn mock_upstream(
    status: u16,
    extra_headers: &'static str,
    content_type: &'static str,
    body: &'static str,
) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            tokio::spawn(async move {
                let mut buf = vec![0u8; 64 * 1024];
                let mut seen = Vec::new();
                // Read the head and the declared body so the client can finish writing.
                loop {
                    let Ok(n) = sock.read(&mut buf).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    seen.extend_from_slice(&buf[..n]);
                    if let Some(at) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&seen[..at]).to_ascii_lowercase();
                        let want = head
                            .lines()
                            .find_map(|l| l.strip_prefix("content-length:"))
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        if seen.len() >= at + 4 + want {
                            break;
                        }
                    }
                }
                let reply = format!(
                    "HTTP/1.1 {status} X\r\ncontent-type: {content_type}\r\n{extra_headers}content-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(reply.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });
    format!("http://{addr}")
}

async fn proxy_in_front_of(base_url: String) -> LocalApiProxy<InMemoryStore> {
    let client = Client::builder()
        .with_provider(
            "anthropic",
            Provider::ANTHROPIC.at(base_url),
            "sk-test-not-a-secret", // gitleaks:allow (fake fixture)
        )
        .unwrap()
        .build();
    let (config, policy) = RuntimeConfig::from_persona(
        PersonaPreset::CodingAgentHarness,
        TenantKey::from_bytes([0x22; 32]),
        "upstream-errors",
    );
    let session = Arc::new(
        ContextSessionBuilder::new(Arc::new(InMemoryStore::new()), config, policy)
            .build()
            .unwrap(),
    );
    LocalApiProxy::new(
        session,
        Arc::new(ConnectLlmProxyForwarder::from_client(client)),
    )
}

/// Sends one request over an in-memory connection and returns status, lower-cased header
/// lines and the raw body text.
async fn exchange(
    proxy: &LocalApiProxy<InMemoryStore>,
    payload: &Value,
) -> (u16, Vec<String>, String) {
    let body = serde_json::to_vec(payload).unwrap();
    let mut raw = format!(
        "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    )
    .into_bytes();
    raw.extend_from_slice(&body);
    let (mut client, server) = tokio::io::duplex(64 * 1024);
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
    let headers = head.lines().skip(1).map(str::to_ascii_lowercase).collect();
    (status, headers, body.to_owned())
}

fn request(stream: bool) -> Value {
    json!({
        "model": "claude-sonnet-4-6",
        "max_tokens": 64,
        "stream": stream,
        "messages": [{ "role": "user", "content": "hello" }]
    })
}

const RATE_LIMIT: &str = r#"{"type":"error","error":{"type":"rate_limit_error","message":"Number of requests has exceeded your rate limit"}}"#;
const TOO_LONG: &str = r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 250000 tokens > 200000 maximum"}}"#;

#[tokio::test]
async fn a_streaming_429_reaches_the_client_with_its_retry_after_and_body() {
    let base = mock_upstream(
        429,
        "retry-after: 17\r\nrequest-id: req_abc\r\nanthropic-ratelimit-requests-remaining: 0\r\n",
        "application/json",
        RATE_LIMIT,
    )
    .await;
    let proxy = proxy_in_front_of(base).await;
    let (status, headers, body) = exchange(&proxy, &request(true)).await;
    assert_eq!(status, 429);
    assert!(
        headers.iter().any(|h| h == "retry-after: 17"),
        "{headers:?}"
    );
    assert!(
        headers.iter().any(|h| h == "request-id: req_abc"),
        "{headers:?}"
    );
    assert!(
        headers
            .iter()
            .any(|h| h == "anthropic-ratelimit-requests-remaining: 0"),
        "{headers:?}"
    );
    assert_eq!(
        headers
            .iter()
            .filter(|h| h.starts_with("content-type:"))
            .count(),
        1,
        "{headers:?}"
    );
    assert!(
        body.contains("Number of requests has exceeded your rate limit"),
        "{body}"
    );
}

#[tokio::test]
async fn a_streaming_context_length_400_keeps_the_providers_message() {
    let base = mock_upstream(400, "", "application/json", TOO_LONG).await;
    let proxy = proxy_in_front_of(base).await;
    let (status, _headers, body) = exchange(&proxy, &request(true)).await;
    assert_eq!(status, 400);
    assert!(
        body.contains("prompt is too long: 250000 tokens > 200000 maximum"),
        "{body}"
    );
}

#[tokio::test]
async fn a_plain_429_matches_the_streaming_one() {
    let base = mock_upstream(429, "retry-after: 5\r\n", "application/json", RATE_LIMIT).await;
    let proxy = proxy_in_front_of(base).await;
    let (status, headers, body) = exchange(&proxy, &request(false)).await;
    assert_eq!(status, 429);
    assert!(headers.iter().any(|h| h == "retry-after: 5"), "{headers:?}");
    assert!(body.contains("rate limit"), "{body}");
}

#[tokio::test]
async fn a_gateways_html_error_keeps_its_status_and_is_not_labelled_as_the_providers_json() {
    let base = mock_upstream(
        503,
        "",
        "text/html",
        "<html>Service Temporarily Unavailable</html>",
    )
    .await;
    let proxy = proxy_in_front_of(base).await;
    let (status, headers, body) = exchange(&proxy, &request(true)).await;
    assert_eq!(status, 503);
    assert!(
        headers.iter().any(|h| h == "content-type: text/html"),
        "{headers:?}"
    );
    assert!(body.contains("Service Temporarily Unavailable"), "{body}");

    let (status, _h, body) = exchange(&proxy, &request(false)).await;
    assert_eq!(status, 503);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        v["error"]["message"],
        "<html>Service Temporarily Unavailable</html>"
    );
}
