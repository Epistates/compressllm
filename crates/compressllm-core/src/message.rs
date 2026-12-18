//! A provider-neutral chat message model.
//!
//! A message is a role and an ordered list of parts: text, tool calls, tool results, images,
//! reasoning blocks, and an opaque part for anything the model does not know. Reading a request
//! into this model and writing it back gives the same JSON, so a proxy can forward everything it
//! does not compress without loss. Fields the model does not name are kept in `extra` maps,
//! so a new provider field survives a round trip.
//!
//! The model is not ConnectLLM's IR. That type normalizes across providers and drops what it
//! cannot express (unknown keys, a bare string against a one-block array, the exact argument text of
//! an OpenAI tool call), and it would make this kernel crate depend on an HTTP client stack. This
//! one keeps the shape each dialect used, so it round-trips, and it keeps the tool-call pairing
//! visible: [`tool_groups`] and [`fold_units`] feed the fold planner in [`crate::fold`] so a cut never
//! separates a tool call from its result.
//!
//! Dialects covered: Anthropic Messages, OpenAI Chat Completions and OpenAI Responses.

use std::ops::Range;

use serde_json::{Map, Value, json};

mod responses;

pub use responses::message_to_responses;

/// Keys a block carries that this model does not name, kept so a round trip loses nothing.
pub type Extra = Map<String, Value>;

/// A request could not be read into the message model.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("unreadable message: {0}")]
pub struct MessageError(pub String);

fn bad<T>(what: impl Into<String>) -> Result<T, MessageError> {
    Err(MessageError(what.into()))
}

/// Who wrote a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Role {
    System,
    Developer,
    User,
    Assistant,
    /// An OpenAI `tool` message. Anthropic carries tool results in a user message instead.
    Tool,
}

/// How a content field looked on the wire, so it is written back the same way.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ContentShape {
    /// A JSON array of blocks.
    #[default]
    Array,
    /// A bare JSON string.
    String,
    /// An explicit `null`.
    Null,
    /// The field was missing.
    Absent,
}

/// Where an image comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum ImageSource {
    /// Inline bytes, as the base64 text the client sent (kept exactly).
    Base64 { media_type: String, data: String },
    /// A URL the provider fetches.
    Url { url: String },
    /// Any other source shape (a file id, for example), kept as sent.
    Other(Value),
}

/// One ordered part of a message.
#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    Text {
        text: String,
        cache_control: Option<Value>,
        extra: Extra,
    },
    Image {
        source: ImageSource,
        /// OpenAI `detail` (`low`, `high`, `auto`).
        detail: Option<String>,
        cache_control: Option<Value>,
        extra: Extra,
    },
    /// A call the model made to a tool.
    ToolUse {
        id: String,
        name: String,
        input: Value,
        /// The argument text exactly as sent (OpenAI sends a JSON string whose spacing differs
        /// from a re-serialized value).
        raw_input: Option<String>,
        cache_control: Option<Value>,
        extra: Extra,
    },
    /// The answer to a [`Part::ToolUse`].
    ToolResult {
        tool_use_id: String,
        content: Vec<Part>,
        shape: ContentShape,
        is_error: Option<bool>,
        cache_control: Option<Value>,
        extra: Extra,
    },
    /// The model's reasoning. `signature` must travel byte-exact with the turn that owns it. A
    /// redacted block has `redacted_data` and no text.
    Thinking {
        text: String,
        signature: Option<String>,
        redacted_data: Option<String>,
        extra: Extra,
    },
    /// A block this model does not know, kept as sent.
    Opaque(Value),
}

impl Part {
    /// A text part with no cache marker.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text {
            text: text.into(),
            cache_control: None,
            extra: Extra::new(),
        }
    }

    /// Whether this is a reasoning block (redacted or not). A block of a reasoning type that the
    /// model could not read into a [`Part::Thinking`] (one without a `thinking` field, say) counts
    /// too, since a provider binds it to the turn just the same.
    pub fn is_thinking(&self) -> bool {
        match self {
            Self::Thinking { .. } => true,
            Self::Opaque(v) => matches!(
                v.get("type").and_then(Value::as_str),
                Some("thinking" | "redacted_thinking")
            ),
            _ => false,
        }
    }

    /// Whether this is a redacted reasoning block.
    pub fn is_redacted_thinking(&self) -> bool {
        matches!(
            self,
            Self::Thinking {
                redacted_data: Some(_),
                ..
            }
        )
    }

    fn cache_control_mut(&mut self) -> Option<&mut Option<Value>> {
        match self {
            Self::Text { cache_control, .. }
            | Self::Image { cache_control, .. }
            | Self::ToolUse { cache_control, .. }
            | Self::ToolResult { cache_control, .. } => Some(cache_control),
            Self::Thinking { .. } | Self::Opaque(_) => None,
        }
    }
}

/// One message: a role and its parts.
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    pub parts: Vec<Part>,
    /// How `content` looked on the wire.
    pub shape: ContentShape,
    /// Message keys the model does not name (`name`, `refusal`, `audio`, ...).
    pub extra: Extra,
}

impl Message {
    /// A message with one text part, sent as a bare string.
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            parts: vec![Part::text(text)],
            shape: ContentShape::String,
            extra: Extra::new(),
        }
    }

    /// The ids of the tool calls in this message.
    ///
    /// An opaque part counts when it carries a `call_id` and is a call item (a Responses
    /// `computer_call`, for example), so a provider-specific call is never split from its output.
    pub fn tool_use_ids(&self) -> impl Iterator<Item = &str> {
        self.parts.iter().filter_map(|p| match p {
            Part::ToolUse { id, .. } => Some(id.as_str()),
            Part::Opaque(v) => opaque_call_id(v, false),
            _ => None,
        })
    }

    /// The ids the tool results in this message answer.
    ///
    /// An opaque part counts when it carries a `call_id` and is an output item.
    pub fn tool_result_ids(&self) -> impl Iterator<Item = &str> {
        self.parts.iter().filter_map(|p| match p {
            Part::ToolResult { tool_use_id, .. } => Some(tool_use_id.as_str()),
            Part::Opaque(v) => opaque_call_id(v, true),
            _ => None,
        })
    }

    /// Whether this message holds any tool call or tool result.
    pub fn has_tool_parts(&self) -> bool {
        self.parts
            .iter()
            .any(|p| matches!(p, Part::ToolUse { .. } | Part::ToolResult { .. }))
    }

    /// Whether this message holds a reasoning block.
    pub fn has_thinking(&self) -> bool {
        self.parts.iter().any(Part::is_thinking)
    }

    /// A message that starts a turn: someone asks for something, and it answers no tool call.
    pub fn is_prompt(&self) -> bool {
        matches!(self.role, Role::User | Role::System | Role::Developer)
            && !self
                .parts
                .iter()
                .any(|p| matches!(p, Part::ToolResult { .. }))
    }

    /// Removes every `cache_control` marker. A host that assembles its own cache breakpoints
    /// uses this so the client's markers do not add to the provider's limit.
    pub fn strip_cache_control(&mut self) {
        fn strip(part: &mut Part) {
            if let Some(cc) = part.cache_control_mut() {
                *cc = None;
            }
            if let Part::ToolResult { content, .. } = part {
                content.iter_mut().for_each(strip);
            }
        }
        self.parts.iter_mut().for_each(strip);
    }
}

/// The `call_id` of an opaque item that is a call (`output` false) or an output (`output` true).
fn opaque_call_id(item: &Value, output: bool) -> Option<&str> {
    let ty = item.get("type")?.as_str()?;
    let is_output = ty.ends_with("_output") || ty == "mcp_approval_response";
    let is_call = ty.ends_with("_call");
    ((output && is_output) || (!output && is_call))
        .then(|| item.get("call_id")?.as_str())
        .flatten()
}

/// A request's system prompt and messages.
///
/// Anthropic keeps the system prompt in a separate field, so it is held apart. OpenAI keeps
/// system and developer messages in the list, and `system` stays empty.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Transcript {
    pub system: Vec<Part>,
    pub system_shape: ContentShape,
    pub messages: Vec<Message>,
    /// A Responses request whose `input` was one bare string.
    pub bare_input: bool,
}

impl Transcript {
    /// Reads `system` and `messages` of an Anthropic Messages request body.
    pub fn from_anthropic(body: &Value) -> Result<Self, MessageError> {
        let obj = body
            .as_object()
            .ok_or_else(|| MessageError("request is not an object".into()))?;
        let (system, system_shape) = match obj.get("system") {
            None => (Vec::new(), ContentShape::Absent),
            Some(Value::Null) => (Vec::new(), ContentShape::Null),
            Some(Value::String(s)) => (vec![Part::text(s.clone())], ContentShape::String),
            Some(Value::Array(a)) => (a.iter().map(anthropic_part).collect(), ContentShape::Array),
            Some(_) => return bad("system is neither a string nor an array"),
        };
        let messages = obj
            .get("messages")
            .and_then(Value::as_array)
            .ok_or_else(|| MessageError("messages is not an array".into()))?
            .iter()
            .map(message_from_anthropic)
            .collect::<Result<_, _>>()?;
        Ok(Self {
            system,
            system_shape,
            messages,
            bare_input: false,
        })
    }

    /// Reads `messages` of an OpenAI Chat Completions request body.
    pub fn from_openai_chat(body: &Value) -> Result<Self, MessageError> {
        let messages = body
            .get("messages")
            .and_then(Value::as_array)
            .ok_or_else(|| MessageError("messages is not an array".into()))?
            .iter()
            .map(message_from_openai)
            .collect::<Result<_, _>>()?;
        Ok(Self {
            system: Vec::new(),
            system_shape: ContentShape::Absent,
            messages,
            bare_input: false,
        })
    }

    /// The `system` field and `messages` of an Anthropic Messages request.
    pub fn to_anthropic(&self) -> (Option<Value>, Vec<Value>) {
        let system = if self.system.is_empty() && self.system_shape == ContentShape::Absent {
            None
        } else {
            Some(render_content(
                &self.system,
                self.system_shape,
                anthropic_part_json,
            ))
        };
        (
            system,
            self.messages.iter().map(message_to_anthropic).collect(),
        )
    }

    /// The `messages` of an OpenAI Chat Completions request.
    pub fn to_openai_chat(&self) -> Vec<Value> {
        self.messages.iter().map(message_to_openai).collect()
    }
}

/// Writes one message as an Anthropic Messages message.
pub fn message_to_anthropic(m: &Message) -> Value {
    let mut obj = Map::new();
    obj.insert("role".into(), json!(anthropic_role(m.role)));
    match render_content(&m.parts, m.shape, anthropic_part_json) {
        Value::Null if m.shape == ContentShape::Absent => {}
        v => {
            obj.insert("content".into(), v);
        }
    }
    for (k, v) in &m.extra {
        obj.entry(k.clone()).or_insert_with(|| v.clone());
    }
    Value::Object(obj)
}

/// Reads one Anthropic Messages message.
pub fn message_from_anthropic(v: &Value) -> Result<Message, MessageError> {
    let obj = v
        .as_object()
        .ok_or_else(|| MessageError("message is not an object".into()))?;
    let role = match obj.get("role").and_then(Value::as_str) {
        Some("user") => Role::User,
        Some("assistant") => Role::Assistant,
        // A system message in the middle of the conversation. It stays where it is.
        Some("system") => Role::System,
        other => return bad(format!("unknown role {other:?}")),
    };
    let (parts, shape) = match obj.get("content") {
        None => (Vec::new(), ContentShape::Absent),
        Some(Value::Null) => (Vec::new(), ContentShape::Null),
        Some(Value::String(s)) => (vec![Part::text(s.clone())], ContentShape::String),
        Some(Value::Array(a)) => (a.iter().map(anthropic_part).collect(), ContentShape::Array),
        Some(_) => return bad("content is neither a string nor an array"),
    };
    let extra = obj
        .iter()
        .filter(|(k, _)| !matches!(k.as_str(), "role" | "content"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    Ok(Message {
        role,
        parts,
        shape,
        extra,
    })
}

/// Writes one message as an OpenAI Chat Completions message.
pub fn message_to_openai(m: &Message) -> Value {
    let mut obj = Map::new();
    obj.insert(
        "role".into(),
        json!(match m.role {
            Role::System => "system",
            Role::Developer => "developer",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }),
    );
    if m.role == Role::Tool {
        // A tool message is one result: the call id and the content.
        if let Some(Part::ToolResult {
            tool_use_id,
            content,
            shape,
            ..
        }) = m.parts.first()
        {
            obj.insert("tool_call_id".into(), json!(tool_use_id));
            match render_content(content, *shape, openai_part_json) {
                Value::Null if *shape == ContentShape::Absent => {}
                v => {
                    obj.insert("content".into(), v);
                }
            }
        }
    } else {
        let content: Vec<Part> = m
            .parts
            .iter()
            .filter(|p| !matches!(p, Part::ToolUse { .. }))
            .cloned()
            .collect();
        match render_content(&content, m.shape, openai_part_json) {
            Value::Null if m.shape == ContentShape::Absent => {}
            v => {
                obj.insert("content".into(), v);
            }
        }
        let calls: Vec<Value> = m
            .parts
            .iter()
            .filter_map(|p| match p {
                Part::ToolUse {
                    id,
                    name,
                    input,
                    raw_input,
                    extra,
                    ..
                } => {
                    let arguments = raw_input
                        .clone()
                        .unwrap_or_else(|| serde_json::to_string(input).unwrap_or_default());
                    let mut call = Map::new();
                    call.insert("id".into(), json!(id));
                    call.insert("type".into(), json!("function"));
                    call.insert(
                        "function".into(),
                        json!({ "name": name, "arguments": arguments }),
                    );
                    for (k, v) in extra {
                        call.entry(k.clone()).or_insert_with(|| v.clone());
                    }
                    Some(Value::Object(call))
                }
                _ => None,
            })
            .collect();
        if !calls.is_empty() {
            obj.insert("tool_calls".into(), Value::Array(calls));
        }
    }
    for (k, v) in &m.extra {
        obj.entry(k.clone()).or_insert_with(|| v.clone());
    }
    Value::Object(obj)
}

/// Reads one OpenAI Chat Completions message.
pub fn message_from_openai(v: &Value) -> Result<Message, MessageError> {
    let obj = v
        .as_object()
        .ok_or_else(|| MessageError("message is not an object".into()))?;
    let role = match obj.get("role").and_then(Value::as_str) {
        Some("system") => Role::System,
        Some("developer") => Role::Developer,
        Some("user") => Role::User,
        Some("assistant") => Role::Assistant,
        Some("tool") => Role::Tool,
        other => return bad(format!("unknown role {other:?}")),
    };
    let (mut parts, shape) = openai_content(obj.get("content"))?;
    let mut consumed = vec!["role", "content"];
    if role == Role::Tool {
        let Some(id) = obj.get("tool_call_id").and_then(Value::as_str) else {
            return bad("tool message without tool_call_id");
        };
        consumed.push("tool_call_id");
        parts = vec![Part::ToolResult {
            tool_use_id: id.to_owned(),
            content: parts,
            shape,
            is_error: None,
            cache_control: None,
            extra: Extra::new(),
        }];
    } else if let Some(calls) = obj.get("tool_calls") {
        consumed.push("tool_calls");
        let Some(calls) = calls.as_array() else {
            return bad("tool_calls is not an array");
        };
        for call in calls {
            parts.push(openai_tool_call(call)?);
        }
    }
    let extra = obj
        .iter()
        .filter(|(k, _)| !consumed.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    Ok(Message {
        role,
        parts,
        shape: if role == Role::Tool {
            ContentShape::Array
        } else {
            shape
        },
        extra,
    })
}

fn openai_content(v: Option<&Value>) -> Result<(Vec<Part>, ContentShape), MessageError> {
    Ok(match v {
        None => (Vec::new(), ContentShape::Absent),
        Some(Value::Null) => (Vec::new(), ContentShape::Null),
        Some(Value::String(s)) => (vec![Part::text(s.clone())], ContentShape::String),
        Some(Value::Array(a)) => (a.iter().map(openai_part).collect(), ContentShape::Array),
        Some(_) => return bad("content is neither a string, an array nor null"),
    })
}

fn openai_tool_call(call: &Value) -> Result<Part, MessageError> {
    let Some(obj) = call.as_object() else {
        return bad("tool call is not an object");
    };
    let (Some(id), Some(function)) = (
        obj.get("id").and_then(Value::as_str),
        obj.get("function").and_then(Value::as_object),
    ) else {
        return bad("tool call without id or function");
    };
    if obj.get("type").and_then(Value::as_str) != Some("function")
        || function.keys().any(|k| k != "name" && k != "arguments")
    {
        return bad("tool call of a kind this model does not carry");
    }
    let (Some(name), Some(arguments)) = (
        function.get("name").and_then(Value::as_str),
        function.get("arguments").and_then(Value::as_str),
    ) else {
        return bad("tool call without name or arguments");
    };
    let input = serde_json::from_str(arguments).unwrap_or_else(|_| json!(arguments));
    Ok(Part::ToolUse {
        id: id.to_owned(),
        name: name.to_owned(),
        input,
        raw_input: Some(arguments.to_owned()),
        cache_control: None,
        extra: obj
            .iter()
            .filter(|(k, _)| !matches!(k.as_str(), "id" | "type" | "function"))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect(),
    })
}

fn anthropic_role(r: Role) -> &'static str {
    match r {
        Role::Assistant => "assistant",
        Role::System => "system",
        _ => "user",
    }
}

/// Writes parts as a content value in the shape they were read in. A bare string needs exactly
/// one plain text part, so an edited message that no longer fits falls back to an array.
fn render_content(parts: &[Part], shape: ContentShape, part_json: fn(&Part) -> Value) -> Value {
    match shape {
        ContentShape::Null => Value::Null,
        ContentShape::Absent if parts.is_empty() => Value::Null,
        ContentShape::String => match parts {
            [
                Part::Text {
                    text,
                    cache_control: None,
                    extra,
                },
            ] if extra.is_empty() => Value::String(text.clone()),
            _ => Value::Array(parts.iter().map(part_json).collect()),
        },
        _ => Value::Array(parts.iter().map(part_json).collect()),
    }
}

fn str_of<'a>(obj: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    obj.get(key).and_then(Value::as_str)
}

fn extra_without(obj: &Map<String, Value>, known: &[&str]) -> Extra {
    obj.iter()
        .filter(|(k, _)| !known.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn anthropic_part(v: &Value) -> Part {
    let Some(obj) = v.as_object() else {
        return Part::Opaque(v.clone());
    };
    let opaque = || Part::Opaque(v.clone());
    match str_of(obj, "type") {
        Some("text") => {
            let Some(text) = str_of(obj, "text") else {
                return opaque();
            };
            Part::Text {
                text: text.to_owned(),
                cache_control: obj.get("cache_control").cloned(),
                extra: extra_without(obj, &["type", "text", "cache_control"]),
            }
        }
        Some("image") => {
            let Some(source) = obj.get("source").and_then(Value::as_object) else {
                return opaque();
            };
            let src = match (str_of(source, "type"), source.len()) {
                (Some("base64"), 3) => match (str_of(source, "media_type"), str_of(source, "data"))
                {
                    (Some(mt), Some(data)) => ImageSource::Base64 {
                        media_type: mt.to_owned(),
                        data: data.to_owned(),
                    },
                    _ => ImageSource::Other(Value::Object(source.clone())),
                },
                (Some("url"), 2) => match str_of(source, "url") {
                    Some(url) => ImageSource::Url {
                        url: url.to_owned(),
                    },
                    None => ImageSource::Other(Value::Object(source.clone())),
                },
                _ => ImageSource::Other(Value::Object(source.clone())),
            };
            Part::Image {
                source: src,
                detail: None,
                cache_control: obj.get("cache_control").cloned(),
                extra: extra_without(obj, &["type", "source", "cache_control"]),
            }
        }
        Some("tool_use") => {
            let (Some(id), Some(name), Some(input)) =
                (str_of(obj, "id"), str_of(obj, "name"), obj.get("input"))
            else {
                return opaque();
            };
            Part::ToolUse {
                id: id.to_owned(),
                name: name.to_owned(),
                input: input.clone(),
                raw_input: None,
                cache_control: obj.get("cache_control").cloned(),
                extra: extra_without(obj, &["type", "id", "name", "input", "cache_control"]),
            }
        }
        Some("tool_result") => {
            let Some(id) = str_of(obj, "tool_use_id") else {
                return opaque();
            };
            let is_error = match obj.get("is_error") {
                None => None,
                Some(Value::Bool(b)) => Some(*b),
                Some(_) => return opaque(),
            };
            let (content, shape) = match obj.get("content") {
                None => (Vec::new(), ContentShape::Absent),
                Some(Value::Null) => (Vec::new(), ContentShape::Null),
                Some(Value::String(s)) => (vec![Part::text(s.clone())], ContentShape::String),
                Some(Value::Array(a)) => {
                    (a.iter().map(anthropic_part).collect(), ContentShape::Array)
                }
                Some(_) => return opaque(),
            };
            Part::ToolResult {
                tool_use_id: id.to_owned(),
                content,
                shape,
                is_error,
                cache_control: obj.get("cache_control").cloned(),
                extra: extra_without(
                    obj,
                    &[
                        "type",
                        "tool_use_id",
                        "content",
                        "is_error",
                        "cache_control",
                    ],
                ),
            }
        }
        Some("thinking") => {
            let Some(text) = str_of(obj, "thinking") else {
                return opaque();
            };
            if obj.get("signature").is_some_and(|s| !s.is_string()) {
                return opaque();
            }
            Part::Thinking {
                text: text.to_owned(),
                signature: str_of(obj, "signature").map(ToOwned::to_owned),
                redacted_data: None,
                extra: extra_without(obj, &["type", "thinking", "signature"]),
            }
        }
        Some("redacted_thinking") => {
            let Some(data) = str_of(obj, "data") else {
                return opaque();
            };
            Part::Thinking {
                text: String::new(),
                signature: None,
                redacted_data: Some(data.to_owned()),
                extra: extra_without(obj, &["type", "data"]),
            }
        }
        _ => opaque(),
    }
}

fn with_extra(mut obj: Map<String, Value>, cache_control: &Option<Value>, extra: &Extra) -> Value {
    if let Some(cc) = cache_control {
        obj.insert("cache_control".into(), cc.clone());
    }
    for (k, v) in extra {
        obj.entry(k.clone()).or_insert_with(|| v.clone());
    }
    Value::Object(obj)
}

fn anthropic_part_json(p: &Part) -> Value {
    match p {
        Part::Text {
            text,
            cache_control,
            extra,
        } => with_extra(
            map(&[("type", json!("text")), ("text", json!(text))]),
            cache_control,
            extra,
        ),
        Part::Image {
            source,
            cache_control,
            extra,
            ..
        } => {
            let source = match source {
                ImageSource::Base64 { media_type, data } => {
                    json!({"type": "base64", "media_type": media_type, "data": data})
                }
                ImageSource::Url { url } => json!({"type": "url", "url": url}),
                ImageSource::Other(v) => v.clone(),
            };
            with_extra(
                map(&[("type", json!("image")), ("source", source)]),
                cache_control,
                extra,
            )
        }
        Part::ToolUse {
            id,
            name,
            input,
            cache_control,
            extra,
            ..
        } => with_extra(
            map(&[
                ("type", json!("tool_use")),
                ("id", json!(id)),
                ("name", json!(name)),
                ("input", input.clone()),
            ]),
            cache_control,
            extra,
        ),
        Part::ToolResult {
            tool_use_id,
            content,
            shape,
            is_error,
            cache_control,
            extra,
        } => {
            let mut obj = map(&[
                ("type", json!("tool_result")),
                ("tool_use_id", json!(tool_use_id)),
            ]);
            match render_content(content, *shape, anthropic_part_json) {
                Value::Null if *shape == ContentShape::Absent => {}
                v => {
                    obj.insert("content".into(), v);
                }
            }
            if let Some(e) = is_error {
                obj.insert("is_error".into(), json!(e));
            }
            with_extra(obj, cache_control, extra)
        }
        Part::Thinking {
            text,
            signature,
            redacted_data,
            extra,
        } => {
            let obj = match redacted_data {
                Some(data) => map(&[("type", json!("redacted_thinking")), ("data", json!(data))]),
                None => {
                    let mut o = map(&[("type", json!("thinking")), ("thinking", json!(text))]);
                    if let Some(sig) = signature {
                        o.insert("signature".into(), json!(sig));
                    }
                    o
                }
            };
            with_extra(obj, &None, extra)
        }
        Part::Opaque(v) => v.clone(),
    }
}

fn map(pairs: &[(&str, Value)]) -> Map<String, Value> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect()
}

/// The media type and base64 payload of a canonical `data:` URL.
fn parse_data_url(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("data:")?;
    let (media_type, data) = rest.split_once(";base64,")?;
    (!media_type.is_empty() && !media_type.contains([';', ',']) && !data.contains(','))
        .then_some((media_type, data))
}

fn openai_part(v: &Value) -> Part {
    let Some(obj) = v.as_object() else {
        return Part::Opaque(v.clone());
    };
    let opaque = || Part::Opaque(v.clone());
    match str_of(obj, "type") {
        Some("text") => {
            let Some(text) = str_of(obj, "text") else {
                return opaque();
            };
            Part::Text {
                text: text.to_owned(),
                cache_control: obj.get("cache_control").cloned(),
                extra: extra_without(obj, &["type", "text", "cache_control"]),
            }
        }
        Some("image_url") => {
            let Some(image) = obj.get("image_url").and_then(Value::as_object) else {
                return opaque();
            };
            let Some(url) = str_of(image, "url") else {
                return opaque();
            };
            if image.keys().any(|k| k != "url" && k != "detail")
                || image.get("detail").is_some_and(|d| !d.is_string())
            {
                return opaque();
            }
            let source = match parse_data_url(url) {
                Some((mt, data)) => ImageSource::Base64 {
                    media_type: mt.to_owned(),
                    data: data.to_owned(),
                },
                None => ImageSource::Url {
                    url: url.to_owned(),
                },
            };
            Part::Image {
                source,
                detail: str_of(image, "detail").map(ToOwned::to_owned),
                cache_control: obj.get("cache_control").cloned(),
                extra: extra_without(obj, &["type", "image_url", "cache_control"]),
            }
        }
        _ => opaque(),
    }
}

fn openai_part_json(p: &Part) -> Value {
    match p {
        Part::Text {
            text,
            cache_control,
            extra,
        } => with_extra(
            map(&[("type", json!("text")), ("text", json!(text))]),
            cache_control,
            extra,
        ),
        Part::Image {
            source,
            detail,
            cache_control,
            extra,
        } => {
            let url = match source {
                ImageSource::Base64 { media_type, data } => {
                    format!("data:{media_type};base64,{data}")
                }
                ImageSource::Url { url } => url.clone(),
                // An Anthropic-only source cannot be an OpenAI image part: keep it as sent.
                ImageSource::Other(v) => return v.clone(),
            };
            let mut image = map(&[("url", json!(url))]);
            if let Some(d) = detail {
                image.insert("detail".into(), json!(d));
            }
            with_extra(
                map(&[
                    ("type", json!("image_url")),
                    ("image_url", Value::Object(image)),
                ]),
                cache_control,
                extra,
            )
        }
        Part::Opaque(v) => v.clone(),
        // Tool calls live outside `content`; reasoning and results have no OpenAI content form.
        other => anthropic_part_json(other),
    }
}

/// Which messages belong together because a tool result answers a tool call.
///
/// Every message lands in exactly one group; the groups are in order of their first message. A
/// group with more than one message must be kept or folded as a whole, because a provider rejects
/// a tool result without its call and a call without its result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolGroups {
    group_of: Vec<usize>,
    groups: Vec<Vec<usize>>,
}

impl ToolGroups {
    /// The group index of message `i`.
    pub fn group_of(&self, i: usize) -> usize {
        self.group_of[i]
    }

    /// The groups, each a sorted list of message indexes.
    pub fn groups(&self) -> &[Vec<usize>] {
        &self.groups
    }

    /// The messages in the same group as message `i`, including `i`.
    pub fn members_of(&self, i: usize) -> &[usize] {
        &self.groups[self.group_of[i]]
    }
}

/// Groups messages by tool-call id: a message with a tool call joins every message that answers
/// one of its calls.
pub fn tool_groups(messages: &[Message]) -> ToolGroups {
    let mut parent: Vec<usize> = (0..messages.len()).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut call_owner = std::collections::HashMap::new();
    for (i, m) in messages.iter().enumerate() {
        for id in m.tool_use_ids() {
            call_owner.entry(id).or_insert(i);
        }
    }
    for (i, m) in messages.iter().enumerate() {
        for id in m.tool_result_ids() {
            if let Some(&owner) = call_owner.get(id) {
                let (a, b) = (find(&mut parent, i), find(&mut parent, owner));
                if a != b {
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
    }
    let mut group_of = Vec::with_capacity(messages.len());
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut index_of_root = std::collections::HashMap::new();
    for i in 0..messages.len() {
        let root = find(&mut parent, i);
        let g = *index_of_root.entry(root).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[g].push(i);
        group_of.push(g);
    }
    ToolGroups { group_of, groups }
}

/// Splits a history into the units [`crate::fold::plan_cut`] chooses between, oldest first.
///
/// A finished turn (a prompt and everything up to the next prompt) is one unit. The newest turn
/// is still running, so it is split into its prompt and then each model step with its tool
/// results. A boundary that would separate a tool call from its result is dropped, so no unit
/// boundary ever splits a [`ToolGroups`] group.
pub fn fold_units(messages: &[Message]) -> Vec<Range<usize>> {
    let n = messages.len();
    if n == 0 {
        return Vec::new();
    }
    let last_prompt = (0..n).rev().find(|&i| messages[i].is_prompt()).unwrap_or(0);
    let mut boundary = vec![false; n + 1];
    for (i, m) in messages.iter().enumerate().skip(1) {
        boundary[i] = m.is_prompt() || (i > last_prompt && m.role == Role::Assistant);
    }
    let groups = tool_groups(messages);
    for members in groups.groups() {
        if let (Some(&first), Some(&last)) = (members.first(), members.last()) {
            for b in boundary.iter_mut().take(last + 1).skip(first + 1) {
                *b = false;
            }
        }
    }
    let mut units = Vec::new();
    let mut start = 0;
    for (i, &is_boundary) in boundary.iter().enumerate().take(n).skip(1) {
        if is_boundary {
            units.push(start..i);
            start = i;
        }
    }
    units.push(start..n);
    units
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fold::plan_cut;

    fn anthropic_roundtrip(body: &Value) {
        let t = Transcript::from_anthropic(body).expect("readable");
        let (system, messages) = t.to_anthropic();
        assert_eq!(&Value::Array(messages), &body["messages"]);
        assert_eq!(system.as_ref(), body.get("system"));
    }

    fn openai_roundtrip(body: &Value) {
        let t = Transcript::from_openai_chat(body).expect("readable");
        assert_eq!(&Value::Array(t.to_openai_chat()), &body["messages"]);
    }

    #[test]
    fn anthropic_conversation_with_every_block_kind_round_trips() {
        anthropic_roundtrip(&json!({
            "system": [
                {"type": "text", "text": "You are terse.", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
                {"type": "text", "text": "Second block."}
            ],
            "messages": [
                {"role": "user", "content": "plain string"},
                {"role": "user", "content": [
                    {"type": "text", "text": "look", "cache_control": {"type": "ephemeral"}, "citations": [{"k": 1}]},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
                    {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
                    {"type": "image", "source": {"type": "file", "file_id": "file_1"}},
                    {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "x"}, "title": "t"}
                ]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "step one", "signature": "EqQBCkYIBxgCKkA+/=="},
                    {"type": "redacted_thinking", "data": "EmwKAhgBEgy3va3pzix/LafPsn4aDFIT"},
                    {"type": "text", "text": "I will read two files."},
                    {"type": "tool_use", "id": "toolu_01", "name": "read", "input": {"path": "a.rs", "n": 1.5, "deep": {"x": [1, 2]}}},
                    {"type": "tool_use", "id": "toolu_02", "name": "read", "input": {}, "cache_control": {"type": "ephemeral"}},
                    {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "q"}},
                    {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_01", "content": [
                        {"type": "text", "text": "fn main() {}"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "/9j/4AAQ"}}
                    ]},
                    {"type": "tool_result", "tool_use_id": "toolu_02", "content": "plain result", "is_error": true, "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": "thanks"}
                ]},
                {"role": "assistant", "content": null},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_09"}]}
            ]
        }));
    }

    #[test]
    fn anthropic_string_system_and_unknown_message_keys_round_trip() {
        anthropic_roundtrip(&json!({
            "system": "just a string",
            "messages": [{"role": "user", "content": "hi", "x_custom": {"a": 1}}]
        }));
        anthropic_roundtrip(&json!({ "messages": [{"role": "user", "content": []}] }));
    }

    #[test]
    fn openai_conversation_with_parallel_tool_calls_round_trips() {
        openai_roundtrip(&json!({"messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "developer", "content": [{"type": "text", "text": "Use metric units."}]},
            {"role": "user", "content": [
                {"type": "text", "text": "what is in these"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo=", "detail": "high"}},
                {"type": "image_url", "image_url": {"url": "https://example.com/b.png"}},
                {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}
            ]},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_a", "type": "function", "function": {"name": "shell", "arguments": "{\"cmd\": \"ls\",  \"n\":1}"}},
                {"id": "call_b", "type": "function", "function": {"name": "shell", "arguments": "not json at all"}}
            ]},
            {"role": "tool", "tool_call_id": "call_a", "content": "a.txt\nb.txt"},
            {"role": "tool", "tool_call_id": "call_b", "content": [{"type": "text", "text": "oops"}], "name": "shell"},
            {"role": "assistant", "content": "Done.", "refusal": null, "audio": {"id": "au_1"}},
            {"role": "user", "name": "alice", "content": "thanks"}
        ]}));
    }

    #[test]
    fn unreadable_shapes_are_errors_not_silent_loss() {
        assert!(
            Transcript::from_anthropic(&json!({"messages": [{"role": "robot", "content": "x"}]}))
                .is_err()
        );
        assert!(Transcript::from_anthropic(&json!({"messages": "no"})).is_err());
        assert!(
            Transcript::from_openai_chat(&json!({"messages": [{"role": "tool", "content": "x"}]}))
                .is_err()
        );
        assert!(
            Transcript::from_openai_chat(
                &json!({"messages": [{"role": "assistant", "tool_calls": [
            {"id": "c", "type": "custom", "custom": {"name": "n", "input": "i"}}]}]})
            )
            .is_err()
        );
    }

    #[test]
    fn thinking_signatures_and_redacted_data_are_kept_byte_exact() {
        let sig = "Er4B+/=\u{200b}/Z0\n";
        let body = json!({"messages": [{"role": "assistant", "content": [
            {"type": "thinking", "thinking": "t", "signature": sig},
            {"type": "redacted_thinking", "data": "ZGF0YQ=="}
        ]}]});
        let t = Transcript::from_anthropic(&body).unwrap();
        match &t.messages[0].parts[0] {
            Part::Thinking {
                signature: Some(s), ..
            } => assert_eq!(s, sig),
            other => panic!("{other:?}"),
        }
        assert!(t.messages[0].parts[1].is_redacted_thinking());
        assert_eq!(t.to_anthropic().1[0], body["messages"][0]);
    }

    #[test]
    fn empty_text_and_field_less_reasoning_blocks_round_trip_and_count_as_thinking() {
        let body = json!({"messages": [{"role": "assistant", "content": [
            {"type": "thinking", "thinking": "", "signature": "SIG"},
            {"type": "thinking", "signature": "no text field"},
            {"type": "redacted_thinking", "data": "ZGF0YQ=="},
            {"type": "text", "text": "hi"}
        ]}]});
        let t = Transcript::from_anthropic(&body).unwrap();
        let parts = &t.messages[0].parts;
        assert!(parts[..3].iter().all(Part::is_thinking));
        assert!(!parts[3].is_thinking());
        assert_eq!(t.to_anthropic().1[0], body["messages"][0]);
    }

    #[test]
    fn a_system_message_in_the_middle_keeps_its_role_and_place() {
        let body = json!({"messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "n", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]},
            {"role": "system", "clear_at": "next_user_message", "content": [
                {"type": "text", "text": "Plan mode is off."}
            ]}
        ]});
        let t = Transcript::from_anthropic(&body).unwrap();
        assert_eq!(t.messages[3].role, Role::System);
        assert_eq!(
            t.to_anthropic().1,
            body["messages"].as_array().unwrap().clone()
        );
    }

    #[test]
    fn data_urls_become_inline_images_and_odd_ones_stay_urls() {
        let t = Transcript::from_openai_chat(&json!({"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
            {"type": "image_url", "image_url": {"url": "data:image/png;charset=x;base64,QUJD"}}
        ]}]}))
        .unwrap();
        assert!(matches!(
            &t.messages[0].parts[0],
            Part::Image { source: ImageSource::Base64 { media_type, data }, .. }
                if media_type == "image/png" && data == "QUJD"
        ));
        assert!(matches!(
            &t.messages[0].parts[1],
            Part::Image {
                source: ImageSource::Url { .. },
                ..
            }
        ));
    }

    #[test]
    fn stripping_cache_control_reaches_nested_parts_only_there() {
        let body = json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "a", "cache_control": {"type": "ephemeral"}},
            {"type": "tool_result", "tool_use_id": "t", "cache_control": {"type": "ephemeral"},
             "content": [{"type": "text", "text": "b", "cache_control": {"type": "ephemeral"}}]}
        ]}]});
        let mut m = Transcript::from_anthropic(&body)
            .unwrap()
            .messages
            .remove(0);
        m.strip_cache_control();
        let out = message_to_anthropic(&m).to_string();
        assert!(!out.contains("cache_control"), "{out}");
        assert!(out.contains("\"text\":\"b\""), "{out}");
    }

    fn msgs(body: Value) -> Vec<Message> {
        Transcript::from_anthropic(&body).unwrap().messages
    }

    fn use_msg(ids: &[&str]) -> Value {
        json!({"role": "assistant", "content": ids.iter()
            .map(|i| json!({"type": "tool_use", "id": i, "name": "t", "input": {}}))
            .collect::<Vec<_>>()})
    }

    fn result_msg(ids: &[&str]) -> Value {
        json!({"role": "user", "content": ids.iter()
            .map(|i| json!({"type": "tool_result", "tool_use_id": i, "content": "r"}))
            .collect::<Vec<_>>()})
    }

    #[test]
    fn parallel_calls_and_split_results_form_one_group() {
        let m = msgs(json!({"messages": [
            {"role": "user", "content": "go"},
            use_msg(&["a", "b"]),
            result_msg(&["a"]),
            result_msg(&["b"]),
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "next"}
        ]}));
        let g = tool_groups(&m);
        assert_eq!(g.members_of(1), &[1, 2, 3]);
        assert_eq!(g.group_of(2), g.group_of(3));
        assert_eq!(g.members_of(0), &[0]);
        assert_eq!(g.members_of(4), &[4]);
    }

    #[test]
    fn fold_units_never_split_a_call_from_its_result_and_feed_plan_cut() {
        let m = msgs(json!({"messages": [
            {"role": "user", "content": "q1"},
            use_msg(&["a"]),
            result_msg(&["a"]),
            {"role": "assistant", "content": "answer 1"},
            {"role": "user", "content": "q2"},
            use_msg(&["b", "c"]),
            result_msg(&["b", "c"]),
            use_msg(&["d"]),
            result_msg(&["d"])
        ]}));
        let units = fold_units(&m);
        // Turn 1 is one unit; the running turn splits into its prompt and its steps.
        assert_eq!(units, vec![0..4, 4..5, 5..7, 7..9]);
        let groups = tool_groups(&m);
        for u in &units {
            for i in u.clone() {
                for &member in groups.members_of(i) {
                    assert!(u.contains(&member), "unit {u:?} splits group of {i}");
                }
            }
        }
        // Costs per unit: a cut at any unit boundary keeps whole pairs.
        let costs = [100, 10, 30, 30];
        let cut = plan_cut(&costs, 70).expect("something to fold");
        assert_eq!(cut, 1);
        assert_eq!(units[cut].start, 4);
    }

    #[test]
    fn a_boundary_inside_a_group_is_dropped() {
        // The prompt between a call and its result is odd but must not split the pair.
        let m = msgs(json!({"messages": [
            use_msg(&["a"]),
            {"role": "user", "content": "interjection"},
            result_msg(&["a"]),
            {"role": "user", "content": "later"}
        ]}));
        let units = fold_units(&m);
        assert_eq!(units, vec![0..3, 3..4]);
    }

    #[test]
    fn openai_tool_messages_group_with_their_assistant_call() {
        let t = Transcript::from_openai_chat(&json!({"messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "x", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"id": "y", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "x", "content": "1"},
            {"role": "tool", "tool_call_id": "y", "content": "2"},
            {"role": "user", "content": "more"}
        ]}))
        .unwrap();
        let g = tool_groups(&t.messages);
        assert_eq!(g.members_of(1), &[1, 2, 3]);
        assert!(!t.messages[2].is_prompt());
        assert_eq!(fold_units(&t.messages), vec![0..4, 4..5]);
    }
}
