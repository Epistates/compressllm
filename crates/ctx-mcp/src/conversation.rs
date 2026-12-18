//! Reading client requests into turns, and matching them against what a proxy conversation has
//! already ingested.
//!
//! A chat client sends the whole message history on every request. The proxy ingests only the
//! messages it has not seen, so it fingerprints each client message by its meaning (role, text,
//! tool names), not by its raw JSON: clients move `cache_control` markers and re-order keys
//! between requests, and that must not look like an edit.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::Value;

use ctx_core::message::{ImageSource, Message, Part, Role, Transcript};
use ctx_core::{AuthorityTier, BlobKind, TurnRole};

use crate::thinking::PrefixRecord;

/// The wire format of a proxied request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    /// Anthropic `POST /v1/messages`.
    AnthropicMessages,
    /// OpenAI `POST /v1/chat/completions`.
    OpenAiChat,
    /// OpenAI `POST /v1/responses`.
    OpenAiResponses,
}

impl Dialect {
    pub fn from_path(path: &str) -> Option<Self> {
        match path {
            "/v1/messages" => Some(Self::AnthropicMessages),
            "/v1/chat/completions" => Some(Self::OpenAiChat),
            "/v1/responses" => Some(Self::OpenAiResponses),
            _ => None,
        }
    }

    pub fn path(self) -> &'static str {
        match self {
            Self::AnthropicMessages => "/v1/messages",
            Self::OpenAiChat => "/v1/chat/completions",
            Self::OpenAiResponses => "/v1/responses",
        }
    }

    /// Request fields the proxy replaces with its own assembled prompt. Every other field is
    /// forwarded as the client sent it.
    pub(crate) fn rewritten_fields(self) -> &'static [&'static str] {
        match self {
            Self::AnthropicMessages => &["messages", "system", "tools", "prompt_cache_key"],
            Self::OpenAiChat => &["messages", "tools", "prompt_cache_key"],
            Self::OpenAiResponses => &["input", "instructions", "tools", "prompt_cache_key"],
        }
    }
}

/// Where a turn's text came from in the client's message, so a host that keeps the original
/// message can swap the text the kernel shows for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Slot {
    /// Nothing to swap.
    Other,
    /// The text of the user parts of the message.
    UserText,
    /// The result in part `n` of the message.
    ToolResult(usize),
}

/// An inline image, kept as the client's base64 text until it is stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ImageRef {
    pub media_type: String,
    pub data_b64: String,
}

/// One message to ingest, derived from a client message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct IncomingTurn {
    pub role: TurnRole,
    pub authority: AuthorityTier,
    pub kind: BlobKind,
    /// What the kernel reads. For an image, a note that says an image was there.
    pub text: String,
    pub is_user_query: bool,
    pub slot: Slot,
    /// Set on the turn that stores an image's bytes as a blob instead of text.
    pub image: Option<ImageRef>,
}

impl IncomingTurn {
    fn base(role: TurnRole, authority: AuthorityTier, kind: BlobKind, text: String) -> Self {
        Self {
            role,
            authority,
            kind,
            text,
            is_user_query: false,
            slot: Slot::Other,
            image: None,
        }
    }

    fn user(text: String) -> Self {
        Self {
            is_user_query: true,
            slot: Slot::UserText,
            ..Self::base(
                TurnRole::User,
                AuthorityTier::User,
                BlobKind::TurnText,
                text,
            )
        }
    }

    /// A system or developer message in the middle of a conversation. The kernel keeps it where
    /// it is, as an ordinary turn: the system authority would pin it into the system prompt, which
    /// moves it and changes everything the model reasoned about after it.
    fn operator_note(text: String) -> Self {
        Self {
            slot: Slot::UserText,
            ..Self::base(
                TurnRole::System,
                AuthorityTier::User,
                BlobKind::TurnText,
                text,
            )
        }
    }

    fn assistant(text: String) -> Self {
        Self::base(
            TurnRole::Assistant,
            AuthorityTier::Assistant,
            BlobKind::TurnText,
            text,
        )
    }

    fn tool(tool_name: String, text: String) -> Self {
        Self::base(
            TurnRole::Tool,
            AuthorityTier::ToolOutput,
            BlobKind::ToolPair { tool_name },
            text,
        )
    }

    fn tool_result(self, part: usize) -> Self {
        Self {
            slot: Slot::ToolResult(part),
            ..self
        }
    }

    /// The turn that stores an image as a blob. `text` is the note shown if the bytes cannot be
    /// read.
    fn image(role: TurnRole, authority: AuthorityTier, image: ImageRef, text: String) -> Self {
        Self {
            image: Some(image),
            ..Self::base(role, authority, BlobKind::TurnText, text)
        }
    }

    /// The blob kind and bytes to store for an image turn, or `None` for a text turn or when the
    /// base64 cannot be decoded (the note is stored instead).
    pub(crate) fn image_payload(&self) -> Option<(BlobKind, Vec<u8>)> {
        let img = self.image.as_ref()?;
        let bytes = BASE64.decode(img.data_b64.as_bytes()).ok()?;
        let preview_hex = hex::encode(&bytes[..bytes.len().min(16)]);
        Some((
            BlobKind::Binary {
                mime: img.media_type.clone(),
                byte_len: bytes.len() as u64,
                preview_hex,
            },
            bytes,
        ))
    }
}

/// One client message: the turns it carries and a fingerprint of their meaning.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ClientMessage {
    pub fingerprint: [u8; 32],
    pub is_assistant: bool,
    pub turns: Vec<IncomingTurn>,
    /// The message in the provider-neutral model, when the request could be read into it.
    pub neutral: Option<Message>,
}

impl ClientMessage {
    fn new(is_assistant: bool, turns: Vec<IncomingTurn>) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(&[u8::from(is_assistant)]);
        for t in &turns {
            h.update(&[match t.role {
                TurnRole::System => 0,
                TurnRole::User => 1,
                TurnRole::Assistant => 2,
                TurnRole::Tool => 3,
            }]);
            if let BlobKind::ToolPair { tool_name } = &t.kind {
                h.update(&(tool_name.len() as u64).to_le_bytes());
                h.update(tool_name.as_bytes());
            }
            h.update(&(t.text.len() as u64).to_le_bytes());
            h.update(t.text.as_bytes());
            if let Some(img) = &t.image {
                h.update(&[1]);
                h.update(blake3::hash(img.data_b64.as_bytes()).as_bytes());
            }
        }
        Self {
            fingerprint: *h.finalize().as_bytes(),
            is_assistant,
            turns,
            neutral: None,
        }
    }

    fn with_neutral(mut self, neutral: Option<Message>) -> Self {
        self.neutral = neutral;
        self
    }

    fn user(text: String) -> Self {
        Self::new(false, vec![IncomingTurn::user(text)])
    }

    /// The message a client would echo back for an assistant answer with this text.
    pub(crate) fn assistant(text: String) -> Self {
        Self::new(true, vec![IncomingTurn::assistant(text)])
    }
}

/// A client request read into the parts the proxy tracks.
#[derive(Debug)]
pub(crate) struct ParsedRequest {
    pub system: Option<String>,
    pub messages: Vec<ClientMessage>,
}

/// Reads a request. `None` means the proxy cannot follow this request (an unknown shape, or a
/// Responses call that continues server-side state), so it must be forwarded untouched.
pub(crate) fn parse_request(dialect: Dialect, body: &Value) -> Option<ParsedRequest> {
    let obj = body.as_object()?;
    let (system, messages) = match dialect {
        Dialect::AnthropicMessages => parse_anthropic(
            obj.get("system"),
            obj.get("messages")?,
            Transcript::from_anthropic(body).ok().map(|t| t.messages),
        )?,
        Dialect::OpenAiChat => parse_chat(
            obj.get("messages")?,
            Transcript::from_openai_chat(body).ok().map(|t| t.messages),
        )?,
        Dialect::OpenAiResponses => {
            // History the server holds (`previous_response_id`, a `conversation`, an
            // `item_reference` to a stored item) is invisible to the proxy. It cannot count it,
            // fold it or tell which of its parts the client edited, so the request goes through
            // untouched rather than with a prompt that silently leaves that history out.
            let stateful = ["previous_response_id", "conversation"]
                .iter()
                .any(|k| obj.get(*k).is_some_and(|v| !v.is_null()))
                || obj
                    .get("input")
                    .and_then(Value::as_array)
                    .is_some_and(|items| {
                        items.iter().any(|i| {
                            i.get("type").and_then(Value::as_str) == Some("item_reference")
                        })
                    });
            if stateful {
                return None;
            }
            let (mut system, messages) = parse_responses(
                obj.get("input")?,
                Transcript::from_openai_responses(body)
                    .ok()
                    .map(|t| t.messages),
            )?;
            if let Some(inst) = obj.get("instructions").and_then(Value::as_str) {
                if !inst.is_empty() {
                    system = Some(match system {
                        Some(s) => format!("{inst}\n\n{s}"),
                        None => inst.to_owned(),
                    });
                }
            }
            (system, messages)
        }
    };
    Some(ParsedRequest { system, messages })
}

/// Text of the last user query among `messages`, used to steer retrieval.
pub(crate) fn last_user_query(messages: &[ClientMessage]) -> Option<String> {
    messages
        .iter()
        .rev()
        .flat_map(|m| m.turns.iter().rev())
        .find(|t| t.is_user_query && !t.text.trim().is_empty())
        .map(|t| t.text.clone())
}

fn non_empty(s: String) -> Option<String> {
    if s.is_empty() { None } else { Some(s) }
}

/// Text of a content value: a string, or an array of blocks that carry `text`. Image, audio and
/// file blocks become a short note, because the assembled prompt is text.
fn content_text(content: Option<&Value>) -> Option<String> {
    let val = content?;
    if let Some(s) = val.as_str() {
        return Some(s.to_owned());
    }
    let arr = val.as_array()?;
    let parts: Vec<String> = arr
        .iter()
        .filter_map(|item| {
            if let Some(t) = item.get("text").and_then(Value::as_str) {
                return Some(t.to_owned());
            }
            match item.get("type").and_then(Value::as_str) {
                // What the model said when it declined is part of the conversation.
                Some("refusal") => item
                    .get("refusal")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                Some("image" | "image_url" | "input_image") => Some(image_note(item)),
                Some("document" | "input_file" | "file") => {
                    Some("[document attachment omitted]".to_owned())
                }
                Some("input_audio" | "audio") => Some("[audio attachment omitted]".to_owned()),
                _ => None,
            }
        })
        .collect();
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

/// A note that says an image was in the message, with its type and size when the bytes are inline.
/// The note is what the kernel reads; inline bytes are stored as a blob beside it.
fn image_note(item: &Value) -> String {
    let inline = item
        .get("source")
        .filter(|s| s.get("type").and_then(Value::as_str) == Some("base64"))
        .and_then(|s| Some((s.get("media_type")?.as_str()?, s.get("data")?.as_str()?)))
        .or_else(|| {
            let url = item.get("image_url")?.get("url")?.as_str()?;
            let (mt, data) = url.strip_prefix("data:")?.split_once(";base64,")?;
            Some((mt, data))
        });
    if let Some((media_type, data)) = inline {
        return format!("[image: {media_type}, {} bytes]", base64_len(data));
    }
    let url = item
        .get("source")
        .and_then(|s| s.get("url"))
        .or_else(|| item.get("image_url").and_then(|u| u.get("url")))
        .or_else(|| item.get("image_url"))
        .and_then(Value::as_str);
    match url {
        Some(u) => format!("[image: {}]", u.chars().take(200).collect::<String>()),
        None => "[image attachment omitted]".to_owned(),
    }
}

/// Decoded size of a base64 string.
fn base64_len(data: &str) -> usize {
    let pad = data.bytes().rev().take_while(|&b| b == b'=').count();
    (data.len() / 4 * 3).saturating_sub(pad)
}

/// The inline images of a neutral message, with the role their blob is stored under. Images in
/// tool results belong to the tool.
fn message_images(m: &Message) -> Vec<(ImageRef, bool)> {
    fn inline(p: &Part, in_tool: bool, out: &mut Vec<(ImageRef, bool)>) {
        match p {
            Part::Image {
                source: ImageSource::Base64 { media_type, data },
                ..
            } => out.push((
                ImageRef {
                    media_type: media_type.clone(),
                    data_b64: data.clone(),
                },
                in_tool,
            )),
            Part::ToolResult { content, .. } => {
                for c in content {
                    inline(c, true, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    for p in &m.parts {
        inline(p, false, &mut out);
    }
    out
}

/// The turns that store the inline images of `m`, one blob each.
fn image_turns(m: &Message) -> Vec<IncomingTurn> {
    message_images(m)
        .into_iter()
        .map(|(img, in_tool)| {
            let (role, authority) = if in_tool {
                (TurnRole::Tool, AuthorityTier::ToolOutput)
            } else {
                (TurnRole::User, AuthorityTier::User)
            };
            let note = format!(
                "[image: {}, {} bytes]",
                img.media_type,
                base64_len(&img.data_b64)
            );
            IncomingTurn::image(role, authority, img, note)
        })
        .collect()
}

fn join_system(parts: Vec<String>) -> Option<String> {
    non_empty(parts.join("\n\n"))
}

fn parse_anthropic(
    system: Option<&Value>,
    messages: &Value,
    neutral: Option<Vec<Message>>,
) -> Option<(Option<String>, Vec<ClientMessage>)> {
    let system_text = system
        .and_then(|s| content_text(Some(s)))
        .and_then(non_empty);
    let mut out = Vec::new();
    for (idx, msg) in messages.as_array()?.iter().enumerate() {
        let neutral_msg = neutral.as_ref().and_then(|n| n.get(idx)).cloned();
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        let content = msg.get("content");
        if role.eq_ignore_ascii_case("system") {
            // A block the text reading skips (a tool change, say) still has to reach the kernel
            // as a turn, or the message would vanish when it is shown as text.
            let text = content_text(content).and_then(non_empty).or_else(|| {
                content
                    .filter(|c| !c.is_null())
                    .map(Value::to_string)
                    .and_then(non_empty)
            });
            out.push(
                ClientMessage::new(
                    false,
                    text.map(IncomingTurn::operator_note).into_iter().collect(),
                )
                .with_neutral(neutral_msg),
            );
            continue;
        }
        if role.eq_ignore_ascii_case("assistant") {
            let text = match content {
                Some(Value::String(s)) => non_empty(s.clone()),
                Some(Value::Array(blocks)) => anthropic_assistant_text(blocks),
                _ => None,
            };
            out.push(
                ClientMessage::new(
                    true,
                    text.map(IncomingTurn::assistant).into_iter().collect(),
                )
                .with_neutral(neutral_msg),
            );
            continue;
        }
        let mut turns = Vec::new();
        match content {
            Some(Value::String(s)) => {
                if !s.is_empty() {
                    turns.push(IncomingTurn::user(s.clone()));
                }
            }
            Some(Value::Array(blocks)) => {
                let mut user_texts = Vec::new();
                for (part, block) in blocks.iter().enumerate() {
                    let ty = block.get("type").and_then(Value::as_str).unwrap_or("");
                    if ty == "tool_result" {
                        let call_id = block
                            .get("tool_use_id")
                            .and_then(Value::as_str)
                            .unwrap_or("call");
                        let body = content_text(block.get("content")).unwrap_or_default();
                        let failed = block.get("is_error").and_then(Value::as_bool) == Some(true);
                        let flag = if failed { " error" } else { "" };
                        turns.push(
                            IncomingTurn::tool(
                                format!("tool_result:{call_id}"),
                                format!("[tool_result id={call_id}{flag}]\n{body}"),
                            )
                            .tool_result(part),
                        );
                    } else if let Some(t) = content_text(Some(&Value::Array(vec![block.clone()]))) {
                        if !t.is_empty() {
                            user_texts.push(t);
                        }
                    }
                }
                if !user_texts.is_empty() {
                    turns.push(IncomingTurn::user(user_texts.join("\n")));
                }
            }
            _ => {}
        }
        if let Some(m) = &neutral_msg {
            turns.extend(image_turns(m));
        }
        out.push(ClientMessage::new(false, turns).with_neutral(neutral_msg));
    }
    Some((system_text, out))
}

fn parse_chat(
    messages: &Value,
    neutral: Option<Vec<Message>>,
) -> Option<(Option<String>, Vec<ClientMessage>)> {
    let mut system_parts = Vec::new();
    let mut leading = true;
    let mut out = Vec::new();
    for (idx, msg) in messages.as_array()?.iter().enumerate() {
        let neutral_msg = neutral.as_ref().and_then(|n| n.get(idx)).cloned();
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
        let is_system =
            role.eq_ignore_ascii_case("system") || role.eq_ignore_ascii_case("developer");
        if is_system {
            let text = content_text(msg.get("content")).unwrap_or_default();
            if leading {
                if !text.is_empty() {
                    system_parts.push(text);
                }
            } else {
                out.push(
                    ClientMessage::new(
                        false,
                        non_empty(text)
                            .map(IncomingTurn::operator_note)
                            .into_iter()
                            .collect(),
                    )
                    .with_neutral(neutral_msg),
                );
            }
            continue;
        }
        leading = false;
        if role.eq_ignore_ascii_case("assistant") {
            out.push(
                ClientMessage::new(
                    true,
                    chat_assistant_text(msg)
                        .map(IncomingTurn::assistant)
                        .into_iter()
                        .collect(),
                )
                .with_neutral(neutral_msg),
            );
        } else if role.eq_ignore_ascii_case("tool") || role.eq_ignore_ascii_case("function") {
            let tool_name = msg
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("tool")
                .to_owned();
            let call_id = msg
                .get("tool_call_id")
                .and_then(Value::as_str)
                .unwrap_or("");
            let content = content_text(msg.get("content")).unwrap_or_default();
            let text = if call_id.is_empty() {
                format!("[tool {tool_name}]\n{content}")
            } else {
                format!("[tool {tool_name} id={call_id}]\n{content}")
            };
            out.push(
                ClientMessage::new(
                    false,
                    vec![IncomingTurn::tool(tool_name, text).tool_result(0)],
                )
                .with_neutral(neutral_msg),
            );
        } else {
            let mut turns: Vec<IncomingTurn> = content_text(msg.get("content"))
                .and_then(non_empty)
                .map(IncomingTurn::user)
                .into_iter()
                .collect();
            if let Some(m) = &neutral_msg {
                turns.extend(image_turns(m));
            }
            out.push(ClientMessage::new(false, turns).with_neutral(neutral_msg));
        }
    }
    Some((join_system(system_parts), out))
}

/// Reads `input` of a Responses request. The messages line up with the neutral messages of
/// [`Transcript::from_openai_responses`]: every user, system or developer message item is one,
/// every tool output item is one, and a run of the model's own items (reasoning, assistant
/// messages, calls) is one. The text turns that follow from an item are the same either way.
fn parse_responses(
    input: &Value,
    neutral: Option<Vec<Message>>,
) -> Option<(Option<String>, Vec<ClientMessage>)> {
    if let Some(s) = input.as_str() {
        let msgs = if s.is_empty() {
            Vec::new()
        } else {
            vec![
                ClientMessage::user(s.to_owned())
                    .with_neutral(neutral.and_then(|n| n.into_iter().next())),
            ]
        };
        return Some((None, msgs));
    }
    let mut system_parts = Vec::new();
    let mut lead_items = 0;
    let mut leading = true;
    let mut out = Vec::new();
    let mut group: Vec<Value> = Vec::new();
    let flush = |group: &mut Vec<Value>, out: &mut Vec<ClientMessage>| {
        if !group.is_empty() {
            let turns = responses_assistant_text(group)
                .map(IncomingTurn::assistant)
                .into_iter()
                .collect();
            out.push(ClientMessage::new(true, turns));
            group.clear();
        }
    };
    for item in input.as_array()? {
        let ty = item
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("message");
        let role = item.get("role").and_then(Value::as_str).unwrap_or("");
        if ty.ends_with("_output") || ty == "mcp_approval_response" {
            flush(&mut group, &mut out);
            leading = false;
            let call_id = item
                .get("call_id")
                .and_then(Value::as_str)
                .unwrap_or("call");
            let output = item
                .get("output")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .or_else(|| content_text(item.get("output")))
                .unwrap_or_default();
            out.push(ClientMessage::new(
                false,
                vec![{
                    let turn = IncomingTurn::tool(
                        format!("function_call_output:{call_id}"),
                        format!("[tool_result id={call_id}]\n{output}"),
                    );
                    // Only a function or custom tool result has a result part to swap.
                    if matches!(ty, "function_call_output" | "custom_tool_call_output") {
                        turn.tool_result(0)
                    } else {
                        turn
                    }
                }],
            ));
        } else if ty == "message" && (role == "system" || role == "developer") {
            let text = content_text(item.get("content")).unwrap_or_default();
            if leading {
                // Leading system items become the system prompt and are not messages.
                lead_items += 1;
                if !text.is_empty() {
                    system_parts.push(text);
                }
            } else {
                flush(&mut group, &mut out);
                out.push(ClientMessage::new(
                    false,
                    non_empty(text)
                        .map(IncomingTurn::operator_note)
                        .into_iter()
                        .collect(),
                ));
            }
        } else if ty == "message" && role == "user" {
            flush(&mut group, &mut out);
            leading = false;
            let text = content_text(item.get("content"))
                .or_else(|| {
                    item.get("text")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned)
                })
                .and_then(non_empty);
            out.push(ClientMessage::new(
                false,
                text.map(IncomingTurn::user).into_iter().collect(),
            ));
        } else {
            leading = false;
            group.push(item.clone());
        }
    }
    flush(&mut group, &mut out);
    // Attach each message's neutral form, but only when both readings split the list the same
    // way. If they differ, no message is sent as sent.
    if let Some(neutral) = neutral.map(|n| n.into_iter().skip(lead_items).collect::<Vec<_>>()) {
        let aligned = neutral.len() == out.len()
            && neutral
                .iter()
                .zip(&out)
                .all(|(n, m)| (n.role == Role::Assistant) == m.is_assistant);
        if aligned {
            out = out
                .into_iter()
                .zip(neutral)
                .map(|(m, n)| {
                    if m.is_assistant {
                        return m.with_neutral(Some(n));
                    }
                    let mut turns = m.turns;
                    turns.extend(image_turns(&n));
                    ClientMessage::new(false, turns).with_neutral(Some(n))
                })
                .collect();
        }
    }
    Some((join_system(system_parts), out))
}

/// Text of an Anthropic assistant message or response: its text blocks and its tool calls.
pub(crate) fn anthropic_assistant_text(blocks: &[Value]) -> Option<String> {
    let mut parts = Vec::new();
    for item in blocks {
        let ty = item.get("type").and_then(Value::as_str).unwrap_or("");
        if ty == "tool_use" || ty == "server_tool_use" {
            let id = item.get("id").and_then(Value::as_str).unwrap_or("call");
            let name = item.get("name").and_then(Value::as_str).unwrap_or("tool");
            let input_json = item
                .get("input")
                .map(|v| serde_json::to_string(v).unwrap_or_default())
                .unwrap_or_default();
            parts.push(format!("[tool_use {name}({id}): {input_json}]"));
        } else if ty == "text" || ty.is_empty() {
            if let Some(text) = item.get("text").and_then(Value::as_str) {
                if !text.is_empty() {
                    parts.push(text.to_owned());
                }
            }
        }
    }
    non_empty(parts.join("\n"))
}

/// Text of an OpenAI chat assistant message or response message: content, refusal and tool
/// calls.
pub(crate) fn chat_assistant_text(msg: &Value) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(content) = content_text(msg.get("content")) {
        if !content.is_empty() {
            parts.push(content);
        }
    }
    if let Some(r) = msg
        .get("refusal")
        .and_then(Value::as_str)
        .filter(|r| !r.is_empty())
    {
        parts.push(r.to_owned());
    }
    if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            let id = call.get("id").and_then(Value::as_str).unwrap_or("call");
            let func = call.get("function");
            let name = func
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("tool");
            let args = func
                .and_then(|f| f.get("arguments"))
                .and_then(Value::as_str)
                .unwrap_or("{}");
            parts.push(format!("[tool_call {name}({id}): {args}]"));
        }
    }
    non_empty(parts.join("\n"))
}

/// Text of OpenAI Responses output items (or the same items echoed in a later `input`).
pub(crate) fn responses_assistant_text(items: &[Value]) -> Option<String> {
    let mut parts = Vec::new();
    for item in items {
        let ty = item.get("type").and_then(Value::as_str);
        if matches!(ty, Some("function_call" | "custom_tool_call")) {
            let id = item
                .get("call_id")
                .and_then(Value::as_str)
                .unwrap_or("call");
            let name = item.get("name").and_then(Value::as_str).unwrap_or("tool");
            // A custom tool call carries its text in `input`.
            let args = item
                .get("arguments")
                .or_else(|| item.get("input"))
                .and_then(Value::as_str)
                .unwrap_or("{}");
            parts.push(format!("[tool_call {name}({id}): {args}]"));
        } else if let Some(content) = item.get("content") {
            if let Some(t) = content_text(Some(content)) {
                if !t.is_empty() {
                    parts.push(t);
                }
            }
        }
    }
    non_empty(parts.join("\n"))
}

/// Assistant text of a complete (non-streamed) upstream response body.
pub(crate) fn response_assistant_text(dialect: Dialect, body: &Value) -> Option<String> {
    match dialect {
        Dialect::AnthropicMessages => anthropic_assistant_text(body.get("content")?.as_array()?),
        Dialect::OpenAiChat => {
            chat_assistant_text(body.get("choices")?.as_array()?.first()?.get("message")?)
        }
        Dialect::OpenAiResponses => {
            let from_items = body
                .get("output")
                .and_then(Value::as_array)
                .and_then(|items| responses_assistant_text(items));
            from_items.or_else(|| {
                body.get("output_text")
                    .and_then(Value::as_str)
                    .and_then(|t| non_empty(t.to_owned()))
            })
        }
    }
}

/// Total prompt tokens an upstream response reports, including cached ones, or `None` if the
/// usage object lacks them.
///
/// Anthropic reports `input_tokens` without the cached parts, which arrive separately as
/// `cache_read_input_tokens` and `cache_creation_input_tokens`; all three together are the
/// prompt. OpenAI's `prompt_tokens` (chat) and `input_tokens` (responses) already include
/// cached tokens.
pub(crate) fn prompt_tokens_from_usage(dialect: Dialect, usage: &Value) -> Option<u64> {
    let get = |k: &str| usage.get(k).and_then(Value::as_u64);
    match dialect {
        Dialect::AnthropicMessages => {
            let base = get("input_tokens")?;
            Some(
                base.saturating_add(get("cache_read_input_tokens").unwrap_or(0))
                    .saturating_add(get("cache_creation_input_tokens").unwrap_or(0)),
            )
        }
        Dialect::OpenAiChat => get("prompt_tokens").or_else(|| get("input_tokens")),
        Dialect::OpenAiResponses => get("input_tokens").or_else(|| get("prompt_tokens")),
    }
}

/// Header names clients use to identify a conversation, in order of preference.
const CONVERSATION_HEADERS: [&str; 4] = [
    "x-compressllm-conversation",
    "x-claude-code-session-id",
    "x-session-id",
    "x-conversation-id",
];

/// The key under which a request's conversation is tracked.
///
/// A client-supplied id (header, or the session part of Anthropic's `metadata.user_id`) is used
/// when present; otherwise the key is a hash of the system prompt and the first message, which
/// stay fixed while a conversation grows. The system prompt is part of both forms, so two agents
/// that share a session id but run different system prompts do not trample each other.
pub(crate) fn conversation_key(
    headers: &[(String, String)],
    body: &Value,
    parsed: &ParsedRequest,
) -> String {
    let mut sys = blake3::Hasher::new();
    sys.update(parsed.system.as_deref().unwrap_or("").as_bytes());
    let sys_hex = &hex::encode(&sys.finalize().as_bytes()[..8]);

    let explicit = CONVERSATION_HEADERS
        .iter()
        .find_map(|name| {
            headers
                .iter()
                .find(|(k, v)| k.eq_ignore_ascii_case(name) && !v.trim().is_empty())
                .map(|(_, v)| v.trim().to_owned())
        })
        .or_else(|| {
            let uid = body.get("metadata")?.get("user_id")?.as_str()?;
            let (_, session) = uid.split_once("_session_")?;
            non_empty(session.to_owned())
        });
    if let Some(id) = explicit {
        return format!("id:{id}|sys:{sys_hex}");
    }

    let mut h = blake3::Hasher::new();
    h.update(parsed.system.as_deref().unwrap_or("").as_bytes());
    if let Some(first) = parsed.messages.first() {
        h.update(&first.fingerprint);
    }
    format!("p:{}", hex::encode(h.finalize().as_bytes()))
}

/// What the proxy knows about one client message it already ingested.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SeenMessage {
    pub fingerprint: [u8; 32],
    /// The proxy produced this assistant message itself and has not yet seen the client echo it.
    pub provisional: bool,
    /// The kernel turn of each of the message's turns, in order. `None` for a turn the kernel
    /// did not take (empty text).
    pub turns: Vec<Option<u64>>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct StoredSeen {
    fingerprint: String,
    provisional: bool,
    turns: Vec<Option<u64>>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct StoredConversation {
    seen: Vec<StoredSeen>,
    /// What was last sent upstream, for the thinking check (see `thinking`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prefix: Option<PrefixRecord>,
}

/// The seen list and the last sent prefix in the form the conversation table stores.
pub(crate) fn encode_seen(seen: &[SeenMessage], prefix: Option<&PrefixRecord>) -> Vec<u8> {
    let stored = StoredConversation {
        seen: seen
            .iter()
            .map(|s| StoredSeen {
                fingerprint: hex::encode(s.fingerprint),
                provisional: s.provisional,
                turns: s.turns.clone(),
            })
            .collect(),
        prefix: prefix.cloned(),
    };
    serde_json::to_vec(&stored).unwrap_or_default()
}

/// Reads a stored conversation. `None` means the bytes are not one, and the conversation starts
/// over.
pub(crate) fn decode_seen(bytes: &[u8]) -> Option<(Vec<SeenMessage>, Option<PrefixRecord>)> {
    let stored: StoredConversation = serde_json::from_slice(bytes).ok()?;
    let seen = stored
        .seen
        .into_iter()
        .map(|s| {
            let mut fingerprint = [0u8; 32];
            hex::decode_to_slice(&s.fingerprint, &mut fingerprint).ok()?;
            Some(SeenMessage {
                fingerprint,
                provisional: s.provisional,
                turns: s.turns,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some((seen, stored.prefix))
}

/// Whether every seen message still appears, in order, at the start of `incoming`.
///
/// A provisional entry matches any assistant message, because the client may echo the model's
/// answer in a different shape (dropped thinking blocks, merged text) than the proxy recorded.
pub(crate) fn seen_is_prefix(seen: &[SeenMessage], incoming: &[ClientMessage]) -> bool {
    seen.len() <= incoming.len()
        && seen.iter().zip(incoming).all(|(s, m)| {
            if s.provisional {
                m.is_assistant
            } else {
                s.fingerprint == m.fingerprint
            }
        })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn parse(dialect: Dialect, body: Value) -> ParsedRequest {
        parse_request(dialect, &body).expect("parsable request")
    }

    #[test]
    fn anthropic_request_keeps_system_history_tool_results_and_notes_images() {
        let p = parse(
            Dialect::AnthropicMessages,
            json!({
                "model": "m",
                "system": [{"type": "text", "text": "You are terse.", "cache_control": {"type": "ephemeral"}}],
                "messages": [
                    {"role": "user", "content": "first question"},
                    {"role": "assistant", "content": [
                        {"type": "thinking", "thinking": "hmm"},
                        {"type": "text", "text": "Let me look."},
                        {"type": "tool_use", "id": "t1", "name": "read", "input": {"p": "a"}}
                    ]},
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "file body"}]},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                        {"type": "text", "text": "what is this"}
                    ]}
                ]
            }),
        );
        assert_eq!(p.system.as_deref(), Some("You are terse."));
        assert_eq!(p.messages.len(), 3);
        assert!(p.messages[1].is_assistant);
        assert_eq!(
            p.messages[1].turns[0].text,
            "Let me look.\n[tool_use read(t1): {\"p\":\"a\"}]"
        );
        let last = &p.messages[2].turns;
        assert_eq!(last[0].role, TurnRole::Tool);
        assert_eq!(last[0].authority, AuthorityTier::ToolOutput);
        assert_eq!(last[0].text, "[tool_result id=t1]\nfile body");
        assert_eq!(last[1].role, TurnRole::User);
        assert_eq!(last[1].text, "[image: image/png, 3 bytes]\nwhat is this");
        // The image's bytes are stored as their own blob, not as text.
        assert_eq!(last.len(), 3);
        let (kind, bytes) = last[2].image_payload().expect("an image blob");
        assert_eq!(bytes, [0u8; 3]);
        assert!(matches!(&kind, BlobKind::Binary { mime, byte_len: 3, .. } if mime == "image/png"));
        assert_eq!(last[2].text, "[image: image/png, 3 bytes]");
        assert!(p.messages[2].neutral.is_some());
    }

    #[test]
    fn chat_images_and_tool_errors_are_noted_and_stored_beside_the_text() {
        let p = parse(
            Dialect::OpenAiChat,
            json!({"messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "what is this"},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ"}},
                    {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}
                ]}
            ]}),
        );
        let turns = &p.messages[0].turns;
        assert_eq!(
            turns[0].text,
            "what is this\n[image: image/jpeg, 6 bytes]\n[image: https://example.com/x.png]"
        );
        assert_eq!(turns.len(), 2, "only the inline image becomes a blob");
        assert!(turns[1].image_payload().is_some());

        let a = parse(
            Dialect::AnthropicMessages,
            json!({"messages": [{"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t", "is_error": true, "content": "boom"}
            ]}]}),
        );
        assert_eq!(
            a.messages[0].turns[0].text,
            "[tool_result id=t error]\nboom"
        );
    }

    #[test]
    fn fingerprints_ignore_cache_control_and_key_order() {
        let a = parse(
            Dialect::AnthropicMessages,
            json!({"messages": [{"role": "user", "content": [
                {"type": "text", "text": "hello", "cache_control": {"type": "ephemeral"}}
            ]}]}),
        );
        let b = parse(
            Dialect::AnthropicMessages,
            json!({"messages": [{"content": [{"text": "hello", "type": "text"}], "role": "user"}]}),
        );
        assert_eq!(a.messages[0].fingerprint, b.messages[0].fingerprint);
        let c = parse(
            Dialect::AnthropicMessages,
            json!({"messages": [{"role": "user", "content": "hello!"}]}),
        );
        assert_ne!(a.messages[0].fingerprint, c.messages[0].fingerprint);
    }

    #[test]
    fn openai_chat_request_splits_leading_system_and_keeps_every_message() {
        let p = parse(
            Dialect::OpenAiChat,
            json!({"messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "developer", "content": "Use metric units."},
                {"role": "user", "content": [{"type": "text", "text": "run it"}]},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "shell", "arguments": "{\"cmd\":\"ls\"}"}}
                ]},
                {"role": "tool", "name": "shell", "tool_call_id": "c1", "content": "a.txt"},
                {"role": "user", "content": "thanks"}
            ]}),
        );
        assert_eq!(p.system.as_deref(), Some("Be brief.\n\nUse metric units."));
        assert_eq!(p.messages.len(), 4);
        assert_eq!(
            p.messages[1].turns[0].text,
            "[tool_call shell(c1): {\"cmd\":\"ls\"}]"
        );
        assert_eq!(p.messages[2].turns[0].text, "[tool shell id=c1]\na.txt");
    }

    #[test]
    fn responses_request_groups_assistant_items_and_reads_instructions() {
        let p = parse(
            Dialect::OpenAiResponses,
            json!({
                "instructions": "Be kind.",
                "input": [
                    {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
                    {"type": "reasoning", "summary": []},
                    {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hello"}]},
                    {"type": "function_call", "call_id": "f1", "name": "ls", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": "f1", "output": "x"},
                    {"role": "user", "content": "next"}
                ]
            }),
        );
        assert_eq!(p.system.as_deref(), Some("Be kind."));
        assert_eq!(p.messages.len(), 4);
        assert!(p.messages[1].is_assistant);
        assert_eq!(p.messages[1].turns[0].text, "hello\n[tool_call ls(f1): {}]");
        assert_eq!(p.messages[2].turns[0].role, TurnRole::Tool);
    }

    #[test]
    fn requests_the_proxy_cannot_follow_are_not_parsed() {
        assert!(parse_request(Dialect::AnthropicMessages, &json!({"model": "m"})).is_none());
        assert!(parse_request(Dialect::OpenAiChat, &json!({"messages": "nope"})).is_none());
        assert!(
            parse_request(
                Dialect::OpenAiResponses,
                &json!({"input": "x", "previous_response_id": "resp_1"})
            )
            .is_none()
        );
    }

    #[test]
    fn response_text_matches_the_echoed_request_text() {
        let content = json!([
            {"type": "text", "text": "Checking."},
            {"type": "tool_use", "id": "t9", "name": "read", "input": {"path": "x"}}
        ]);
        let from_response =
            response_assistant_text(Dialect::AnthropicMessages, &json!({ "content": content }));
        let echoed = parse(
            Dialect::AnthropicMessages,
            json!({"messages": [{"role": "assistant", "content": content}]}),
        );
        assert_eq!(
            from_response.as_deref(),
            Some(echoed.messages[0].turns[0].text.as_str())
        );
    }

    #[test]
    fn prompt_tokens_include_anthropic_cache_parts() {
        let usage = json!({"input_tokens": 12, "cache_read_input_tokens": 9000, "cache_creation_input_tokens": 300, "output_tokens": 5});
        assert_eq!(
            prompt_tokens_from_usage(Dialect::AnthropicMessages, &usage),
            Some(9312)
        );
        let chat = json!({"prompt_tokens": 500, "prompt_tokens_details": {"cached_tokens": 400}});
        assert_eq!(
            prompt_tokens_from_usage(Dialect::OpenAiChat, &chat),
            Some(500)
        );
        let resp = json!({"input_tokens": 700, "input_tokens_details": {"cached_tokens": 600}});
        assert_eq!(
            prompt_tokens_from_usage(Dialect::OpenAiResponses, &resp),
            Some(700)
        );
        assert_eq!(
            prompt_tokens_from_usage(Dialect::AnthropicMessages, &json!({"output_tokens": 1})),
            None
        );
    }

    #[test]
    fn conversation_keys_use_client_ids_then_prefix_hashes() {
        let body = json!({"messages": [{"role": "user", "content": "a"}]});
        let p = parse(Dialect::AnthropicMessages, body.clone());
        let hdr = vec![("X-Session-Id".to_owned(), "abc".to_owned())];
        assert!(conversation_key(&hdr, &body, &p).starts_with("id:abc|"));
        assert!(conversation_key(&[], &body, &p).starts_with("p:"));

        let with_meta = json!({"messages": [{"role": "user", "content": "a"}],
            "metadata": {"user_id": "user_9f_account_x_session_77-uuid"}});
        let p2 = parse(Dialect::AnthropicMessages, with_meta.clone());
        assert!(conversation_key(&[], &with_meta, &p2).starts_with("id:77-uuid|"));

        // A longer history of the same conversation keeps its key; another opener does not.
        let longer = json!({"messages": [
            {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"}]});
        let pl = parse(Dialect::AnthropicMessages, longer.clone());
        assert_eq!(
            conversation_key(&[], &longer, &pl),
            conversation_key(&[], &body, &p)
        );
        let other = json!({"messages": [{"role": "user", "content": "different"}]});
        let po = parse(Dialect::AnthropicMessages, other.clone());
        assert_ne!(
            conversation_key(&[], &other, &po),
            conversation_key(&[], &body, &p)
        );
    }

    #[test]
    fn seen_prefix_detects_appends_edits_and_rewinds() {
        let msgs = |texts: &[(&str, bool)]| -> Vec<ClientMessage> {
            texts
                .iter()
                .map(|(t, a)| {
                    let turn = if *a {
                        IncomingTurn::assistant((*t).to_owned())
                    } else {
                        IncomingTurn::user((*t).to_owned())
                    };
                    ClientMessage::new(*a, vec![turn])
                })
                .collect()
        };
        let base = msgs(&[("q1", false), ("a1", true)]);
        let seen: Vec<SeenMessage> = base
            .iter()
            .map(|m| SeenMessage {
                fingerprint: m.fingerprint,
                provisional: false,
                turns: Vec::new(),
            })
            .collect();
        assert!(seen_is_prefix(
            &seen,
            &msgs(&[("q1", false), ("a1", true), ("q2", false)])
        ));
        assert!(seen_is_prefix(&seen, &base), "an identical retry is fine");
        assert!(!seen_is_prefix(&seen, &msgs(&[("q1", false)])), "rewind");
        assert!(!seen_is_prefix(
            &seen,
            &msgs(&[("q1 edited", false), ("a1", true)])
        ));

        let provisional = vec![
            seen[0].clone(),
            SeenMessage {
                fingerprint: [0; 32],
                provisional: true,
                turns: Vec::new(),
            },
        ];
        assert!(seen_is_prefix(
            &provisional,
            &msgs(&[("q1", false), ("echoed differently", true), ("q2", false)])
        ));
        assert!(!seen_is_prefix(
            &provisional,
            &msgs(&[("q1", false), ("user turn", false)])
        ));
    }
}
