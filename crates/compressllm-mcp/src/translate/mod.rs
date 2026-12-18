//! The translated (non-raw) upstream path: a client request goes into ConnectLLM's
//! provider-neutral chat model and the answer comes back in the client's dialect.
//!
//! What the model cannot hold would be dropped without a word, and a request that lost a signed
//! thinking block, an image or a tool result is a request the caller never made. So each dialect
//! carries everything the model can hold and refuses the rest with an error that names it. The
//! caller sees a `compressllm:` 400 and nothing goes upstream. A request for something the
//! model lacks (log probabilities from Claude, say) is refused the same way.
//!
//! The answer comes back with everything the client's dialect can show: citations as OpenAI
//! annotations, token log probabilities, refusals, and usage with cache reads, cache writes and
//! reasoning tokens. What the dialect cannot show (a document passage cited to a Chat client)
//! is left out of the body and counted in the `x-compressllm-unrendered` header, since the
//! answer has been paid for. Two things from an earlier answer are accepted and not sent back
//! up, because they describe the output rather than form part of the conversation: Responses
//! `logprobs` on an `output_text` part, and the ids of assistant `message` items.

use serde_json::{Value, json};

use connectllm::core::{
    ChatRequest, ChatResponse, Citation, ContentBlock, FinishReason, MediaSource, TokenLogProb,
    Usage,
};

use crate::conversation::Dialect;

mod anthropic;
mod chat;
mod responses;

/// What the target protocol of the endpoint can replay.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Target {
    /// Whether the endpoint speaks OpenAI Responses, so reasoning items, compaction items and
    /// server-side items can be replayed to it.
    pub replays_responses_items: bool,
    /// Whether the endpoint is Anthropic Messages or Bedrock, which take `anthropic-beta` flags
    /// per request.
    pub takes_betas: bool,
    /// How the endpoint's protocol splits the model's turns into messages.
    pub turns: TurnShape,
}

/// How a protocol splits what the model said into messages. A client's history is regrouped to
/// match, so an earlier answer goes back the way that protocol would have sent it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TurnShape {
    /// OpenAI Responses: every output item is an input item of its own, so each assistant
    /// `message` item stays a message of its own.
    Items,
    /// OpenAI Chat Completions: one assistant message holds text and then the tool calls that
    /// follow it. Text after a call, or a second message, starts a new message.
    ChatTurns,
    /// Anthropic, Bedrock, Gemini and anything unknown: roles alternate, so everything the
    /// model said in a row is one message, with its blocks in order.
    Alternating,
}

impl TurnShape {
    /// The shape of `protocol`, or [`Alternating`](Self::Alternating) when it is unknown.
    pub(crate) fn of(protocol: Option<connectllm::core::WireProtocol>) -> Self {
        use connectllm::core::WireProtocol as P;
        match protocol {
            Some(P::OpenResponses) => Self::Items,
            Some(
                P::OpenAiChat
                | P::OllamaNative
                | P::LmStudioNative
                | P::LlamaCppNative
                | P::VllmNative,
            ) => Self::ChatTurns,
            _ => Self::Alternating,
        }
    }
}

/// The request in ConnectLLM's model, or what could not be carried.
pub(crate) fn request(
    dialect: Dialect,
    wire: &Value,
    client_headers: &[(String, String)],
    target: Target,
) -> Result<ChatRequest, String> {
    match dialect {
        Dialect::AnthropicMessages => anthropic::to_chat_request(wire, client_headers, target),
        Dialect::OpenAiChat => chat::to_chat_request(wire),
        Dialect::OpenAiResponses => responses::to_chat_request(wire, target),
    }
}

/// An answer in the client's dialect, with what the dialect had no place for.
#[derive(Debug)]
pub(crate) struct Rendered {
    /// The response body.
    pub body: Value,
    /// What the answer held that the dialect cannot show, as `citations=2` and `logprobs=5`.
    /// Empty when everything was shown. The proxy reports it in the
    /// `x-compressllm-unrendered` header, because the call has been made and a refusal would
    /// throw the whole answer away.
    pub unrendered: Vec<String>,
}

/// Counts of what a renderer could not show.
#[derive(Debug, Default)]
pub(super) struct Unrendered {
    pub citations: usize,
    pub logprobs: usize,
}

impl Unrendered {
    fn into_notes(self) -> Vec<String> {
        [("citations", self.citations), ("logprobs", self.logprobs)]
            .into_iter()
            .filter(|(_, n)| *n > 0)
            .map(|(what, n)| format!("{what}={n}"))
            .collect()
    }
}

/// The answer in the shape of the client's dialect.
pub(crate) fn response(dialect: Dialect, resp: &ChatResponse) -> Rendered {
    let mut skipped = Unrendered::default();
    let body = match dialect {
        Dialect::AnthropicMessages => anthropic::to_anthropic_message(resp),
        Dialect::OpenAiChat => chat::to_chat_completion(resp, &mut skipped),
        Dialect::OpenAiResponses => responses::to_response(resp, &mut skipped),
    };
    Rendered {
        body,
        unrendered: skipped.into_notes(),
    }
}

/// Seconds since the Unix epoch, for the creation time OpenAI responses carry.
pub(super) fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// A citation in the terms OpenAI can show.
#[derive(Debug, PartialEq)]
pub(super) enum OpenAiCitation {
    /// A web source, a `url_citation` in Chat and in Responses. `span` counts characters from
    /// the start of the cited text block.
    Url {
        url: String,
        title: String,
        span: (usize, usize),
    },
    /// A Responses annotation of another kind (`file_citation`, `container_file_citation`,
    /// `file_path`), exactly as Responses sent it. Chat has no place for it.
    ResponsesOnly(Value),
}

/// How OpenAI can show `c`, a citation on a text block of `block_chars` characters, or `None`
/// when it cannot.
///
/// An OpenAI citation keeps its own span. Another provider's citation covers its whole text
/// block, and only one with a web address can be shown: an Anthropic web result (`url`), an
/// Anthropic search result whose `source` is a web address, or a Bedrock web location. A
/// document passage has no OpenAI form.
pub(super) fn openai_citation(c: &Citation, block_chars: usize) -> Option<OpenAiCitation> {
    let index = |v: &Value, key: &str| {
        v.get(key)
            .and_then(Value::as_u64)
            .and_then(|i| usize::try_from(i).ok())
    };
    let span_of = |v: &Value| {
        index(v, "start_index")
            .zip(index(v, "end_index"))
            .filter(|(s, e)| s <= e && *e <= block_chars)
            .unwrap_or((0, block_chars))
    };
    let extra = Value::Object(c.extra.clone());
    match (c.protocol.as_str(), c.kind.as_str()) {
        ("open_responses", "url_citation") => Some(OpenAiCitation::Url {
            url: c.url.clone()?,
            title: c.title.clone().unwrap_or_default(),
            span: span_of(&extra),
        }),
        ("open_responses", _) => Some(OpenAiCitation::ResponsesOnly(c.to_wire())),
        ("openai_chat", "url_citation") => {
            let inner = extra.get("url_citation")?;
            Some(OpenAiCitation::Url {
                url: inner.get("url").and_then(Value::as_str)?.to_owned(),
                title: inner
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                span: span_of(inner),
            })
        }
        _ => {
            let web = |s: &&str| s.starts_with("https://") || s.starts_with("http://");
            let url = c.url.clone().or_else(|| {
                extra
                    .pointer("/location/web/url")
                    .or_else(|| extra.get("source"))
                    .and_then(Value::as_str)
                    .filter(web)
                    .map(str::to_owned)
            })?;
            Some(OpenAiCitation::Url {
                url,
                title: c.title.clone().unwrap_or_default(),
                span: (0, block_chars),
            })
        }
    }
}

/// The OpenAI form of one token's log probability. A missing `bytes` is the token's UTF-8 when
/// `derive_bytes` is set (Responses requires the field) and `null` otherwise, as Chat sends it.
pub(super) fn logprob_wire(t: &TokenLogProb, derive_bytes: bool) -> Value {
    let bytes = |b: &Option<Vec<u8>>, token: &str| match b {
        Some(b) => json!(b),
        None if derive_bytes => json!(token.as_bytes()),
        None => Value::Null,
    };
    json!({
        "token": t.token,
        "logprob": t.logprob,
        "bytes": bytes(&t.bytes, &t.token),
        "top_logprobs": t.top_logprobs.iter().map(|top| json!({
            "token": top.token,
            "logprob": top.logprob,
            "bytes": bytes(&top.bytes, &top.token),
        })).collect::<Vec<_>>(),
    })
}

/// Splits the answer's token log probabilities over its text blocks, whose lengths in bytes are
/// `lens`. A token goes to the block its first byte falls in, and tokens past the end go to the
/// last block, so none is lost. With no text block nothing is assigned.
pub(super) fn split_logprobs<'a>(
    lens: &[usize],
    logprobs: &'a [TokenLogProb],
) -> Vec<&'a [TokenLogProb]> {
    let Some(last) = lens.len().checked_sub(1) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(lens.len());
    let (mut at, mut pos, mut end) = (0usize, 0usize, 0usize);
    for (i, len) in lens.iter().enumerate() {
        end += len;
        let start = at;
        if i == last {
            at = logprobs.len();
        } else {
            while at < logprobs.len() && pos < end {
                pos += logprobs[at].token.len();
                at += 1;
            }
        }
        out.push(&logprobs[start..at]);
    }
    out
}

/// Which blocks of an answer the model declined with hold the refusal: the trailing text blocks
/// that spell out the refusal the OpenAI adapters record in `stop_details`. All `false` for an
/// answer that was not refused that way.
pub(super) fn refusal_blocks(resp: &ChatResponse) -> Vec<bool> {
    let mut mask = vec![false; resp.message.content.len()];
    if resp.finish_reason != FinishReason::Refusal {
        return mask;
    }
    let Some(refusal) = resp
        .meta
        .stop_details
        .as_ref()
        .filter(|d| d.get("type").and_then(Value::as_str) == Some("refusal"))
        .and_then(|d| d.get("refusal"))
        .and_then(Value::as_str)
        .filter(|r| !r.is_empty())
    else {
        return mask;
    };
    let mut suffix = String::new();
    let mut taken = Vec::new();
    for (i, b) in resp.message.content.iter().enumerate().rev() {
        let ContentBlock::Text { text, .. } = b else {
            continue;
        };
        suffix.insert_str(0, text);
        if !refusal.ends_with(suffix.as_str()) {
            break;
        }
        taken.push(i);
        if suffix == refusal {
            for i in taken {
                mask[i] = true;
            }
            break;
        }
    }
    mask
}

/// The OpenAI cache write counts of `u`: the total, and the split by TTL when the provider gave
/// OpenAI's 30-minute and 12-hour parts. Added to a Chat `prompt_tokens_details` or a Responses
/// `input_tokens_details`.
pub(super) fn cache_write_details(u: &Usage, details: &mut Value) {
    let Some(total) = u.cache_write_tokens else {
        return;
    };
    details["cache_write_tokens"] = json!(total);
    if u.cache_write_30m_tokens.is_some() || u.cache_write_12h_tokens.is_some() {
        details["cache_write_tokens_details"] = json!({
            "ttl_30m_tokens": u.cache_write_30m_tokens.unwrap_or(0),
            "ttl_12h_tokens": u.cache_write_12h_tokens.unwrap_or(0),
        });
    }
}

/// The media of a `data:` URL or a plain URL.
pub(super) fn url_source(url: &str) -> Result<MediaSource, String> {
    use base64::Engine as _;
    let Some(rest) = url.strip_prefix("data:") else {
        return Ok(MediaSource::Url {
            url: url.to_owned(),
            mime_type: None,
        });
    };
    let (meta, data) = rest.split_once(',').ok_or("a malformed data URL")?;
    let mime = meta
        .strip_suffix(";base64")
        .ok_or("a data URL that is not base64")?;
    Ok(MediaSource::Bytes {
        mime_type: mime.to_owned(),
        data: base64::engine::general_purpose::STANDARD
            .decode(data.as_bytes())
            .map_err(|_| "a data URL that is not base64")?
            .into(),
    })
}

/// The first key of `v` that is not in `known`, for a refusal that names it.
pub(super) fn unknown_key<'a>(v: &'a Value, known: &[&str]) -> Option<&'a str> {
    v.as_object()?
        .keys()
        .map(String::as_str)
        .find(|k| !known.contains(k))
}

/// A tool call's arguments as the string the OpenAI protocols carry.
pub(super) fn arguments_string(input: &Value) -> String {
    match input {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// A tool call's arguments from that string: JSON when it parses, the string itself when not.
pub(super) fn parse_arguments(args: &str) -> Value {
    serde_json::from_str(args).unwrap_or_else(|_| Value::String(args.to_owned()))
}
