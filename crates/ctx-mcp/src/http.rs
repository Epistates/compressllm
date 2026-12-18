//! The proxy's HTTP/1.1 server, built on hyper.
//!
//! hyper does the protocol work (chunked bodies, duplicate `Content-Length` rejection,
//! `Expect: 100-continue`, header validation and size limits). This layer adds a header-read
//! timeout, a body size cap and timeout, a connection cap, token authentication, and a refusal to
//! listen beyond loopback without a token.

use std::convert::Infallible;
use std::io;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use futures_util::StreamExt;
use http_body_util::combinators::UnsyncBoxBody;
use http_body_util::{BodyExt, Full, LengthLimitError, Limited, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::header::{HeaderName, HeaderValue};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{HeaderMap, Method, Request, Response};
use hyper_util::rt::{TokioIo, TokioTimer};
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tracing::{debug, warn};

use ctx_store::traits::ConversationStore;
use ctx_store::{BlobStore, FtsIndex, RefStore};

use crate::conversation::Dialect;
use crate::protocol::McpError;
use crate::proxy::{LocalApiProxy, ProxyReply};

type ProxyBody = UnsyncBoxBody<Bytes, io::Error>;

/// Largest request header block hyper will buffer.
const MAX_HEADER_BUFFER_BYTES: usize = 64 * 1024;

fn full_body(bytes: Bytes) -> ProxyBody {
    Full::new(bytes)
        .map_err(|never| match never {})
        .boxed_unsync()
}

fn error_type(status: u16) -> &'static str {
    match status {
        400 => "invalid_request_error",
        401 => "authentication_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        _ => "api_error",
    }
}

/// An error body in the shape the client's SDK expects, with a message safe to show.
fn error_response(dialect: Option<Dialect>, status: u16, message: &str) -> Response<ProxyBody> {
    let body = match dialect {
        Some(Dialect::AnthropicMessages) => json!({
            "type": "error",
            "error": { "type": error_type(status), "message": message }
        }),
        _ => json!({
            "error": { "message": message, "type": error_type(status), "code": Value::Null }
        }),
    };
    json_response(status, &[], &body)
}

fn json_response(status: u16, headers: &[(String, String)], body: &Value) -> Response<ProxyBody> {
    let payload = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let mut resp = Response::new(full_body(Bytes::from(payload)));
    *resp.status_mut() =
        hyper::StatusCode::from_u16(status).unwrap_or(hyper::StatusCode::BAD_GATEWAY);
    resp.headers_mut().insert(
        hyper::header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    apply_headers(resp.headers_mut(), headers);
    resp
}

fn apply_headers(target: &mut HeaderMap, headers: &[(String, String)]) {
    for (k, v) in headers {
        if let (Ok(name), Ok(value)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(v),
        ) {
            if name == hyper::header::CONTENT_TYPE {
                // The reply has one content type; the upstream's replaces the default.
                target.insert(name, value);
            } else {
                target.append(name, value);
            }
        }
    }
}

fn reply_to_response(reply: ProxyReply) -> Response<ProxyBody> {
    match reply {
        ProxyReply::Json {
            status,
            headers,
            body,
        } => json_response(status, &headers, &body),
        ProxyReply::Stream {
            status,
            headers,
            body,
        } => {
            let ok = (200..300).contains(&status);
            let frames = body.map(|chunk| chunk.map(Frame::data));
            let mut resp = Response::new(BodyExt::boxed_unsync(StreamBody::new(frames)));
            *resp.status_mut() =
                hyper::StatusCode::from_u16(status).unwrap_or(hyper::StatusCode::BAD_GATEWAY);
            let content_type = if ok {
                "text/event-stream"
            } else {
                "application/json"
            };
            resp.headers_mut().insert(
                hyper::header::CONTENT_TYPE,
                HeaderValue::from_static(content_type),
            );
            if ok {
                resp.headers_mut().insert(
                    hyper::header::CACHE_CONTROL,
                    HeaderValue::from_static("no-cache"),
                );
            }
            apply_headers(resp.headers_mut(), &headers);
            resp
        }
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Whether the request presents `expected` as `x-compressllm-token`, `x-api-key` or a bearer
/// token. The API-key forms let a client that insists on sending its API key use the token.
fn token_matches(headers: &HeaderMap, expected: &str) -> bool {
    let mut candidates: Vec<&str> = Vec::new();
    for name in ["x-compressllm-token", "x-api-key"] {
        if let Some(v) = headers.get(name).and_then(|v| v.to_str().ok()) {
            candidates.push(v.trim());
        }
    }
    if let Some(v) = headers
        .get(hyper::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        if let Some(rest) = v.trim().strip_prefix("Bearer ") {
            candidates.push(rest.trim());
        }
    }
    candidates
        .iter()
        .any(|c| constant_time_eq(c.as_bytes(), expected.as_bytes()))
}

fn header_pairs(headers: &HeaderMap) -> Vec<(String, String)> {
    headers
        .iter()
        .filter_map(|(k, v)| {
            v.to_str()
                .ok()
                .map(|v| (k.as_str().to_owned(), v.to_owned()))
        })
        .collect()
}

impl<S: BlobStore + RefStore + FtsIndex + ConversationStore + 'static> LocalApiProxy<S> {
    /// Fails if `addr` is not a loopback address and no auth token is configured.
    pub fn ensure_bind_allowed(&self, addr: &SocketAddr) -> Result<(), McpError> {
        if addr.ip().is_loopback() || self.config.auth_token.is_some() {
            Ok(())
        } else {
            Err(McpError::Http(format!(
                "refusing to listen on non-loopback address {addr} without an auth token"
            )))
        }
    }

    /// Serves one HTTP/1.1 connection over any `AsyncRead + AsyncWrite` stream (`TcpStream` in
    /// production, `tokio::io::duplex` in tests). Keep-alive requests are served until the client
    /// closes the connection.
    pub async fn handle_http_connection<IO>(&self, stream: IO) -> Result<(), McpError>
    where
        IO: AsyncRead + AsyncWrite + Unpin + Send + 'static,
    {
        let this = self.clone();
        let service = service_fn(move |req: Request<Incoming>| {
            let this = this.clone();
            async move { Ok::<_, Infallible>(this.route(req).await) }
        });
        http1::Builder::new()
            .timer(TokioTimer::new())
            .header_read_timeout(self.config.header_read_timeout)
            .max_buf_size(MAX_HEADER_BUFFER_BYTES)
            .half_close(true)
            .serve_connection(TokioIo::new(stream), service)
            .await
            .map_err(|e| McpError::Http(e.to_string()))
    }

    /// Accepts connections on `listener` until an unrecoverable error. At most
    /// `config.max_connections` are served at once; further clients wait in the accept queue.
    ///
    /// Refuses a non-loopback listener unless an auth token is configured.
    pub async fn serve_listener(&self, listener: TcpListener) -> Result<(), McpError> {
        self.ensure_bind_allowed(&listener.local_addr()?)?;
        let permits = Arc::new(Semaphore::new(self.config.max_connections.max(1)));
        loop {
            let permit = Arc::clone(&permits)
                .acquire_owned()
                .await
                .map_err(|_| McpError::Http("connection limiter closed".into()))?;
            let (socket, peer) = match listener.accept().await {
                Ok(c) => c,
                Err(e) => {
                    warn!(error = %e, "accept failed");
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    continue;
                }
            };
            let this = self.clone();
            tokio::spawn(async move {
                let _permit = permit;
                if let Err(e) = this.handle_http_connection(socket).await {
                    debug!(%peer, error = %e, "connection ended with an error");
                }
            });
        }
    }

    async fn route(&self, req: Request<Incoming>) -> Response<ProxyBody> {
        let (parts, body) = req.into_parts();
        let path = parts.uri.path().to_owned();
        let dialect = Dialect::from_path(&path);

        if let Some(expected) = &self.config.auth_token {
            if !token_matches(&parts.headers, expected) {
                return error_response(dialect, 401, "missing or invalid proxy token");
            }
        }

        match (&parts.method, path.as_str()) {
            (&Method::GET, "/health") => {
                let metrics = self.session.metrics_snapshot().await;
                json_response(200, &[], &json!({ "status": "ok", "metrics": metrics }))
            }
            (&Method::POST, _) if dialect.is_some() => {
                let dialect = dialect.expect("checked");
                self.handle_post(dialect, &parts.headers, body).await
            }
            (_, "/health") | (_, "/v1/messages" | "/v1/chat/completions" | "/v1/responses") => {
                error_response(dialect, 405, "method not allowed")
            }
            _ => error_response(dialect, 404, "not found"),
        }
    }

    async fn handle_post(
        &self,
        dialect: Dialect,
        headers: &HeaderMap,
        body: Incoming,
    ) -> Response<ProxyBody> {
        let limited = Limited::new(body, self.config.max_body_bytes);
        let collected = match tokio::time::timeout(self.config.body_read_timeout, limited.collect())
            .await
        {
            Err(_) => {
                return error_response(Some(dialect), 408, "timed out reading the request body");
            }
            Ok(Err(e)) => {
                return if e.downcast_ref::<LengthLimitError>().is_some() {
                    error_response(Some(dialect), 413, "request body is too large")
                } else {
                    error_response(Some(dialect), 400, "could not read the request body")
                };
            }
            Ok(Ok(c)) => c.to_bytes(),
        };
        let value: Value = match serde_json::from_slice(&collected) {
            Ok(v) => v,
            Err(_) => {
                return error_response(Some(dialect), 400, "request body is not valid JSON");
            }
        };
        match self.handle(dialect, &header_pairs(headers), value).await {
            Ok(reply) => reply_to_response(reply),
            Err(e) => {
                warn!(error = %e, path = dialect.path(), "proxy request failed");
                error_response(
                    Some(dialect),
                    502,
                    "the proxy could not complete the request",
                )
            }
        }
    }
}
