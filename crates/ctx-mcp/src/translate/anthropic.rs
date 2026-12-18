//! The Anthropic Messages request and answer for the translated (non-raw) upstream path.
//!
//! The translated path goes through ConnectLLM's provider-neutral request model, so what that
//! model cannot hold would be dropped without a word. A signed thinking block that goes missing,
//! or an `input_transformations` list that does not come back, hides a change from the caller.
//! So this module carries what the model can hold (text, images and documents, signed thinking
//! blocks with empty text, redacted thinking, tool calls and results, tools, in-place system
//! messages, and `thinking.block_binding`) and refuses the rest with a message that names it.
//!
//! The client's `anthropic-beta` flags go up in the request's `provider_betas` when the target is
//! Anthropic or Bedrock. ConnectLLM adds the ones the request needs itself (the binding controls,
//! the clearing system message). For any other target a flag is refused.

use base64::Engine as _;
use serde_json::{Map, Value, json};

use super::Target;

use connectllm::core::{
    CacheControl, ChatRequest, ChatResponse, ClearAt, ContentBlock, FinishReason, MediaKind,
    MediaSource, Message, OpaqueToken, PrefixMismatchBehavior, ReasoningBlock, ReasoningConfig,
    ReasoningEffort, Role, ToolChoice, ToolDefinition, ToolOffer, ToolReference, ToolResultContent,
};

/// The beta that `thinking.block_binding` needs. ConnectLLM adds it itself.
const BLOCK_BINDING_BETA: &str = "thinking-binding-controls-2026-08-01";
/// The beta of a system message that clears itself. ConnectLLM adds it itself.
const CLEAR_AT_BETA: &str = "mid-conversation-system-clear-at-2026-08-21";

pub(super) fn cache_control(v: &Value) -> Result<Option<CacheControl>, String> {
    match v.get("cache_control") {
        None | Some(Value::Null) => Ok(None),
        Some(cc) => match (
            cc.get("type").and_then(Value::as_str),
            cc.get("ttl").and_then(Value::as_str),
        ) {
            (Some("ephemeral"), None | Some("5m")) => Ok(Some(CacheControl::ephemeral_5m())),
            (Some("ephemeral"), Some("1h")) => Ok(Some(CacheControl::ephemeral_1h())),
            _ => Err("a `cache_control` value other than ephemeral 5m or 1h".into()),
        },
    }
}

fn text_block(b: &Value) -> Result<ContentBlock, String> {
    let text = b
        .get("text")
        .and_then(Value::as_str)
        .ok_or("a text block without text")?;
    if let Some(extra) = b.as_object().and_then(|o| {
        o.keys()
            .find(|k| !matches!(k.as_str(), "type" | "text" | "cache_control"))
    }) {
        return Err(format!("a text block with a `{extra}` field"));
    }
    Ok(match cache_control(b)? {
        Some(cc) => ContentBlock::text_cached(text, cc),
        None => ContentBlock::text(text),
    })
}

/// An `image` or `document` block as ConnectLLM's media. A field of the block that the media
/// block has no place for (a document's title, context or citations) go in its `extra`.
type Media = (
    MediaKind,
    MediaSource,
    Option<CacheControl>,
    Map<String, Value>,
);

fn media(b: &Value) -> Result<Media, String> {
    let (kind, name) = match b.get("type").and_then(Value::as_str) {
        Some("image") => (MediaKind::Image, "image"),
        _ => (MediaKind::Document, "document"),
    };
    let src = b
        .get("source")
        .ok_or_else(|| format!("an `{name}` block without a source"))?;
    let field = |k: &str| src.get(k).and_then(Value::as_str).map(str::to_owned);
    let source = match src.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let data = field("data").ok_or("a base64 source without data")?;
            let mime = field("media_type").ok_or("a base64 source without a media type")?;
            MediaSource::Bytes {
                mime_type: mime,
                data: base64::engine::general_purpose::STANDARD
                    .decode(data.as_bytes())
                    .map_err(|_| format!("an `{name}` block with data that is not base64"))?
                    .into(),
            }
        }
        Some("url") => MediaSource::Url {
            url: field("url").ok_or("a url source without a url")?,
            mime_type: None,
        },
        Some("file") => MediaSource::ProviderFileRef {
            provider: "anthropic".into(),
            file_id: field("file_id").ok_or("a file source without a file id")?,
            mime_type: None,
        },
        other => return Err(format!("an `{name}` source of type {other:?}")),
    };
    // A document's title, context and citations, and fields a later API version adds.
    let extra = ContentBlock::extra_from_wire(b, &["type", "source", "cache_control"]);
    Ok((kind, source, cache_control(b)?, extra))
}

/// The parts of a tool result that go up as ConnectLLM's `Opaque` parts, as the provider sent them.
const OPAQUE_RESULT_PARTS: &[&str] = &[
    "search_result",
    "tool_reference",
    "mcp_tool_reference",
    "mcp_toolset_reference",
];

fn tool_result_content(v: Option<&Value>) -> Result<Vec<ToolResultContent>, String> {
    match v {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![ToolResultContent::Text { text: s.clone() }]),
        Some(Value::Array(items)) => items
            .iter()
            .map(|i| match i.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(k) = i
                        .as_object()
                        .and_then(|o| o.keys().find(|k| !matches!(k.as_str(), "type" | "text")))
                    {
                        return Err(format!("a tool result text part with a `{k}` field"));
                    }
                    match i.get("text") {
                        Some(Value::String(t)) => Ok(ToolResultContent::Text { text: t.clone() }),
                        _ => Err("a tool result text part without text".to_owned()),
                    }
                }
                Some("image" | "document") => {
                    let (kind, source, cc, extra) = media(i)?;
                    if cc.is_some() {
                        return Err("a tool result image with `cache_control`".to_owned());
                    }
                    Ok(ToolResultContent::Media {
                        kind,
                        source,
                        extra,
                    })
                }
                Some(t) if OPAQUE_RESULT_PARTS.contains(&t) => Ok(ToolResultContent::Opaque {
                    provider: "anthropic".into(),
                    item: i.clone(),
                }),
                other => Err(format!(
                    "a tool result part of type {}",
                    other.unwrap_or("none")
                )),
            })
            .collect(),
        Some(_) => Err("a tool result with content of an unknown shape".into()),
    }
}

fn block(b: &Value) -> Result<ContentBlock, String> {
    let ty = b.get("type").and_then(Value::as_str).unwrap_or("");
    let str_field = |k: &str| {
        b.get(k)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| format!("a `{ty}` block without `{k}`"))
    };
    match ty {
        "text" => text_block(b),
        "thinking" => {
            let mut r = ReasoningBlock::default();
            // The text may be empty: the signature holds the reasoning.
            r.text = Some(str_field("thinking").unwrap_or_default());
            r.signature = Some(OpaqueToken::new("anthropic", str_field("signature")?));
            Ok(ContentBlock::Reasoning(r))
        }
        "redacted_thinking" => {
            let mut r = ReasoningBlock::default();
            r.signature = Some(OpaqueToken::new("anthropic", str_field("data")?));
            r.redacted = true;
            Ok(ContentBlock::Reasoning(r))
        }
        "tool_use" => Ok(ContentBlock::ToolUse {
            id: str_field("id")?,
            name: str_field("name")?,
            input: b.get("input").cloned().unwrap_or(Value::Null),
            provider_item_id: None,
            extra: ContentBlock::extra_from_wire(b, &["type", "id", "name", "input"]),
        }),
        "tool_result" => Ok(ContentBlock::ToolResult {
            tool_use_id: str_field("tool_use_id")?,
            is_error: b.get("is_error").and_then(Value::as_bool).unwrap_or(false),
            content: tool_result_content(b.get("content"))?,
            cache_control: cache_control(b)?,
            extra: ContentBlock::extra_from_wire(
                b,
                &[
                    "type",
                    "tool_use_id",
                    "content",
                    "is_error",
                    "cache_control",
                ],
            ),
        }),
        "image" | "document" => {
            let (kind, source, cache_control, extra) = media(b)?;
            Ok(ContentBlock::Media {
                kind,
                source,
                detail: None,
                cache_control,
                extra,
            })
        }
        "tool_addition" => {
            let tool = b
                .get("tool")
                .ok_or("a `tool_addition` block without `tool`")?;
            if let Some(k) = b
                .as_object()
                .and_then(|o| o.keys().find(|k| !matches!(k.as_str(), "type" | "tool")))
            {
                return Err(format!("a `tool_addition` block with a `{k}` field"));
            }
            Ok(ContentBlock::tool_addition(
                if tool.get("type").and_then(Value::as_str) == Some("tool_definition") {
                    let def = tool
                        .get("definition")
                        .ok_or("a `tool_definition` without `definition`")?;
                    // A definition with fields the model has no place for goes up as it is.
                    match self::tool(def) {
                        Ok(definition) => ToolOffer::Definition { definition },
                        Err(_) => ToolOffer::Raw {
                            definition: def.clone(),
                        },
                    }
                } else {
                    ToolOffer::Reference {
                        tool: ToolReference::from_wire(tool)
                            .ok_or("a `tool_addition` of an unknown kind of tool")?,
                    }
                },
            ))
        }
        "tool_removal" => Ok(ContentBlock::ToolRemoval {
            tool: ToolReference::from_wire(
                b.get("tool")
                    .ok_or("a `tool_removal` block without `tool`")?,
            )
            .ok_or("a `tool_removal` of an unknown kind of tool")?,
        }),
        other => Err(format!("a `{other}` content block")),
    }
}

fn content(v: Option<&Value>) -> Result<Vec<ContentBlock>, String> {
    match v {
        Some(Value::String(s)) => Ok(vec![ContentBlock::text(s.as_str())]),
        Some(Value::Array(items)) => items.iter().map(block).collect(),
        _ => Err("a message without content".into()),
    }
}

fn message(m: &Value) -> Result<Message, String> {
    let role = m.get("role").and_then(Value::as_str).unwrap_or("");
    let blocks = content(m.get("content"))?;
    match role {
        "user" => Ok(Message::new(Role::User, blocks)),
        "assistant" => Ok(Message::new(Role::Assistant, blocks)),
        "system" => {
            if blocks.iter().any(|b| {
                !matches!(
                    b,
                    ContentBlock::Text { .. }
                        | ContentBlock::ToolAddition { .. }
                        | ContentBlock::ToolRemoval { .. }
                )
            }) {
                return Err("a system message with blocks other than text and tool changes".into());
            }
            let clear = match m.get("clear_at").and_then(Value::as_str) {
                None | Some("never") => ClearAt::Never,
                Some("next_user_message") => ClearAt::NextUserMessage,
                Some(other) => return Err(format!("`clear_at` set to `{other}`")),
            };
            Ok(Message::new(Role::System, blocks).with_clear_at(clear))
        }
        other => Err(format!("a message with the role `{other}`")),
    }
}

fn tool(t: &Value) -> Result<ToolDefinition, String> {
    if let Some(k) = t.as_object().and_then(|o| {
        o.keys().find(|k| {
            !matches!(
                k.as_str(),
                "name"
                    | "description"
                    | "input_schema"
                    | "cache_control"
                    | "defer_loading"
                    | "strict"
            )
        })
    }) {
        return Err(format!("a tool definition with a `{k}` field"));
    }
    let name = t
        .get("name")
        .and_then(Value::as_str)
        .ok_or("a tool without a name")?;
    let mut def = ToolDefinition::new(
        name,
        t.get("input_schema")
            .cloned()
            .unwrap_or_else(|| json!({ "type": "object" })),
    );
    if let Some(d) = t.get("description").and_then(Value::as_str) {
        def = def.with_description(d);
    }
    def.cache_control = cache_control(t)?;
    def.defer_loading = t
        .get("defer_loading")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    def.strict = t.get("strict").and_then(Value::as_bool).unwrap_or(false);
    Ok(def)
}

fn reasoning(wire: &Value) -> Result<Option<ReasoningConfig>, String> {
    let thinking = wire.get("thinking");
    let ty = thinking.and_then(|t| t.get("type")).and_then(Value::as_str);
    let behavior = match thinking
        .and_then(|t| t.pointer("/block_binding/prefix_mismatch_behavior"))
        .filter(|b| !b.is_null())
        .and_then(Value::as_str)
    {
        None => None,
        Some("error") => Some(PrefixMismatchBehavior::Error),
        Some("drop_block") => Some(PrefixMismatchBehavior::DropBlock),
        Some(other) => return Err(format!("`prefix_mismatch_behavior` set to `{other}`")),
    };
    if let Some(o) = thinking.and_then(|t| t.as_object()) {
        if let Some(k) = o.keys().find(|k| {
            !matches!(
                k.as_str(),
                "type" | "budget_tokens" | "display" | "block_binding"
            )
        }) {
            return Err(format!("a `thinking.{k}` field"));
        }
    }
    let effort = wire
        .pointer("/output_config/effort")
        .and_then(Value::as_str)
        .map(|e| {
            serde_json::from_value::<ReasoningEffort>(json!(e))
                .map_err(|_| format!("`output_config.effort` set to `{e}`"))
        })
        .transpose()?;
    let display = thinking
        .and_then(|t| t.get("display"))
        .and_then(Value::as_str)
        .map(|d| d != "omitted");
    let mut config = match ty {
        Some("enabled" | "adaptive") => {
            let mut r = ReasoningConfig::default();
            r.effort = effort;
            if ty == Some("enabled") {
                r.effort = effort.or(Some(ReasoningEffort::Medium));
                r.budget_tokens = thinking
                    .and_then(|t| t.get("budget_tokens"))
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok());
            }
            r.include_thoughts = display.or(Some(true));
            Some(r)
        }
        _ => effort.map(|e| ReasoningConfig::default().with_effort(e)),
    };
    if let Some(b) = behavior {
        config = Some(config.unwrap_or_default().with_prefix_mismatch_behavior(b));
    }
    Ok(config)
}

/// The betas the client sent that ConnectLLM would not add by itself.
fn foreign_betas(headers: &[(String, String)]) -> Vec<String> {
    headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("anthropic-beta"))
        .flat_map(|(_, v)| v.split(','))
        .map(str::trim)
        .filter(|b| !b.is_empty() && *b != BLOCK_BINDING_BETA && *b != CLEAR_AT_BETA)
        .map(str::to_owned)
        .collect()
}

/// The request in ConnectLLM's model, or what could not be carried.
pub(crate) fn to_chat_request(
    wire: &Value,
    client_headers: &[(String, String)],
    target: Target,
) -> Result<ChatRequest, String> {
    let Some(obj) = wire.as_object() else {
        return Err("a request that is not an object".into());
    };
    if let Some(k) = obj.keys().find(|k| {
        !matches!(
            k.as_str(),
            "model"
                | "max_tokens"
                | "system"
                | "messages"
                | "tools"
                | "tool_choice"
                | "thinking"
                | "output_config"
                | "temperature"
                | "top_p"
                | "stop_sequences"
                | "stream"
        )
    }) {
        return Err(format!("the request field `{k}`"));
    }
    let betas = foreign_betas(client_headers);
    if !betas.is_empty() && !target.takes_betas {
        return Err(format!(
            "the `anthropic-beta` flags {}, which only an Anthropic or Bedrock upstream takes",
            betas.join(", ")
        ));
    }
    let mut messages = Vec::new();
    match wire.get("system") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) if s.is_empty() => {}
        Some(Value::String(s)) => messages.push(Message::system(s.as_str())),
        Some(Value::Array(items)) => {
            let blocks = items
                .iter()
                .map(text_block)
                .collect::<Result<Vec<_>, _>>()?;
            messages.push(Message::new(Role::System, blocks));
        }
        Some(_) => return Err("a `system` of an unknown shape".into()),
    }
    for m in wire
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("a request without messages")?
    {
        messages.push(message(m)?);
    }
    let model = wire
        .get("model")
        .and_then(Value::as_str)
        .ok_or("a request without a model")?;
    let mut req = ChatRequest::new(model, messages);
    if let Some(n) = wire
        .get("max_tokens")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
    {
        req = req.with_max_output_tokens(n);
    }
    if let Some(tools) = wire.get("tools").and_then(Value::as_array) {
        req = req.with_tools(tools.iter().map(tool).collect::<Result<_, _>>()?);
    }
    if let Some(tc) = wire.get("tool_choice").filter(|v| !v.is_null()) {
        if let Some(k) = tc
            .as_object()
            .and_then(|o| o.keys().find(|k| !matches!(k.as_str(), "type" | "name")))
        {
            return Err(format!("a `tool_choice.{k}` field"));
        }
        req = req.with_tool_choice(match tc.get("type").and_then(Value::as_str) {
            Some("auto") => ToolChoice::Auto,
            Some("any") => ToolChoice::Required,
            Some("none") => ToolChoice::None,
            Some("tool") => ToolChoice::Named {
                name: tc
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or("a `tool_choice` of `tool` without a name")?
                    .to_owned(),
            },
            other => return Err(format!("a `tool_choice` of {other:?}")),
        });
    }
    if let Some(t) = wire.get("temperature").and_then(Value::as_f64) {
        req = req.with_temperature(t as f32);
    }
    if let Some(t) = wire.get("top_p").and_then(Value::as_f64) {
        req = req.with_top_p(t as f32);
    }
    if let Some(s) = wire.get("stop_sequences").and_then(Value::as_array) {
        req = req.with_stop_sequences(
            s.iter()
                .filter_map(|v| v.as_str().map(str::to_owned))
                .collect(),
        );
    }
    if let Some(r) = reasoning(wire)? {
        req = req.with_reasoning(r);
    }
    // The flags the client sent go up as it sent them; ConnectLLM adds the ones the request needs.
    Ok(req.with_provider_betas(betas))
}

fn stop_reason(r: FinishReason) -> &'static str {
    match r {
        FinishReason::Length => "max_tokens",
        FinishReason::ToolCalls => "tool_use",
        FinishReason::Refusal | FinishReason::ContentFilter => "refusal",
        FinishReason::PauseTurn => "pause_turn",
        FinishReason::Compaction => "compaction",
        _ => "end_turn",
    }
}

/// The usage object of an Anthropic answer: uncached input, cache reads and writes (split by
/// TTL when the provider gave it), server tool calls and the billing mode.
fn usage(u: &connectllm::core::Usage) -> Value {
    let mut out = json!({
        "input_tokens": u.input_tokens
            .saturating_sub(u.cached_input_tokens.unwrap_or(0))
            .saturating_sub(u.cache_write_tokens.unwrap_or(0)),
        "output_tokens": u.output_tokens,
        "cache_read_input_tokens": u.cached_input_tokens.unwrap_or(0),
        "cache_creation_input_tokens": u.cache_write_tokens.unwrap_or(0),
    });
    if u.cache_write_5m_tokens.is_some() || u.cache_write_1h_tokens.is_some() {
        out["cache_creation"] = json!({
            "ephemeral_5m_input_tokens": u.cache_write_5m_tokens.unwrap_or(0),
            "ephemeral_1h_input_tokens": u.cache_write_1h_tokens.unwrap_or(0),
        });
    }
    if !u.server_tool_calls.is_empty() {
        out["server_tool_use"] = u
            .server_tool_calls
            .iter()
            .map(|(tool, n)| (format!("{tool}_requests"), json!(n)))
            .collect::<Map<_, _>>()
            .into();
    }
    for (k, v) in [
        ("service_tier", &u.service_tier),
        ("speed", &u.speed),
        ("inference_geo", &u.inference_geo),
    ] {
        if let Some(v) = v {
            out[k] = json!(v);
        }
    }
    out
}

/// The answer in the shape of the Anthropic Messages API, with signed thinking (empty text
/// included) and the `input_transformations` the provider reported.
pub(crate) fn to_anthropic_message(resp: &ChatResponse) -> Value {
    let mut content = Vec::new();
    for b in &resp.message.content {
        match b {
            ContentBlock::Text {
                text,
                citations,
                extra,
                ..
            } => {
                let mut o: Map<String, Value> = extra.clone();
                o.insert("type".into(), json!("text"));
                o.insert("text".into(), json!(text));
                let cited = connectllm::core::Citation::list_to_wire("anthropic", citations);
                if !cited.is_empty() {
                    o.insert("citations".into(), Value::Array(cited));
                }
                content.push(Value::Object(o));
            }
            ContentBlock::Reasoning(r) => {
                let Some(sig) = r.signature.as_ref().filter(|s| s.protocol == "anthropic") else {
                    continue;
                };
                content.push(if r.redacted {
                    json!({ "type": "redacted_thinking", "data": sig.value })
                } else {
                    json!({ "type": "thinking", "thinking": r.text.as_deref().unwrap_or(""),
                        "signature": sig.value })
                });
            }
            ContentBlock::ToolUse {
                id,
                name,
                input,
                extra,
                ..
            } => {
                let mut o: Map<String, Value> = extra.clone();
                o.insert("type".into(), json!("tool_use"));
                o.insert("id".into(), json!(id));
                o.insert("name".into(), json!(name));
                o.insert("input".into(), input.clone());
                content.push(Value::Object(o));
            }
            ContentBlock::Opaque { provider, item } if provider == "anthropic" => {
                content.push(item.clone());
            }
            _ => {}
        }
    }
    let mut message = json!({
        "id": resp.meta.provider_response_id.clone().unwrap_or_else(|| "msg_connectllm".into()),
        "type": "message",
        "role": "assistant",
        "model": resp.meta.resolved_model,
        "content": content,
        // The sequence that ended the answer, when the provider said which one.
        "stop_reason": match &resp.meta.stop_sequence {
            Some(_) => "stop_sequence",
            None => stop_reason(resp.finish_reason),
        },
        "stop_sequence": resp.meta.stop_sequence,
        "usage": usage(&resp.usage),
    });
    // Anthropic's own refusal details (category, explanation). The OpenAI adapters record the
    // refusal text there instead, which is already in the content.
    if let Some(d) = resp
        .meta
        .stop_details
        .as_ref()
        .filter(|d| d.is_object() && d.get("refusal").is_none())
    {
        message["stop_details"] = d.clone();
    }
    if !resp.meta.input_transformations.is_empty() {
        message["input_transformations"] = Value::Array(
            resp.meta
                .input_transformations
                .iter()
                .map(|t| t.to_value())
                .collect(),
        );
    }
    message
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: Target = Target {
        replays_responses_items: false,
        takes_betas: true,
        turns: crate::translate::TurnShape::Alternating,
    };

    #[test]
    fn a_system_message_keeps_its_place_and_its_clearing_rule() {
        let wire = json!({ "model": "m", "max_tokens": 5, "messages": [
            { "role": "user", "content": "a" },
            { "role": "system", "clear_at": "next_user_message", "content": "Be brief." }] });
        let req = to_chat_request(&wire, &[], T).unwrap();
        assert_eq!(req.messages[1].role, Role::System);
        assert_eq!(req.messages[1].clear_at, Some(ClearAt::NextUserMessage));
        let tool_blocks = json!({ "model": "m", "messages": [
            { "role": "system", "content": [{ "type": "tool_addition" }] }] });
        assert!(
            to_chat_request(&tool_blocks, &[], T)
                .unwrap_err()
                .contains("tool_addition")
        );
    }

    #[test]
    fn the_binding_setting_maps_to_the_reasoning_config() {
        let wire = json!({ "model": "m", "messages": [{ "role": "user", "content": "x" }],
            "thinking": { "type": "adaptive",
                "block_binding": { "prefix_mismatch_behavior": "error" } } });
        let req = to_chat_request(&wire, &[], T).unwrap();
        assert_eq!(
            req.reasoning.unwrap().prefix_mismatch_behavior,
            Some(PrefixMismatchBehavior::Error)
        );
    }

    #[test]
    fn images_and_documents_become_media_and_what_has_no_place_is_refused() {
        let wire = json!({ "model": "m", "messages": [{ "role": "user", "content": [
            { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "AAAA" },
              "cache_control": { "type": "ephemeral" } },
            { "type": "document", "source": { "type": "url", "url": "https://x.test/a.pdf" } },
            { "type": "document", "source": { "type": "file", "file_id": "file_1" } },
            { "type": "tool_result", "tool_use_id": "t", "content": [
                { "type": "image", "source": { "type": "url", "url": "https://x.test/i.png" } } ] } ] }] });
        let req = to_chat_request(&wire, &[], T).unwrap();
        let c = &req.messages[0].content;
        assert!(
            matches!(&c[0], ContentBlock::Media { kind: MediaKind::Image,
            source: MediaSource::Bytes { mime_type, data }, cache_control: Some(_), .. }
            if mime_type == "image/png" && data.len() == 3)
        );
        assert!(matches!(
            &c[1],
            ContentBlock::Media {
                kind: MediaKind::Document,
                source: MediaSource::Url { .. },
                ..
            }
        ));
        assert!(matches!(&c[2], ContentBlock::Media {
            source: MediaSource::ProviderFileRef { file_id, .. }, .. } if file_id == "file_1"));
        assert!(matches!(&c[3], ContentBlock::ToolResult { content, .. }
            if matches!(content[0], ToolResultContent::Media { .. })));
        for (block, what) in [
            (
                json!({ "type": "tool_result", "tool_use_id": "t", "content": [
                { "type": "video", "source": {} }] }),
                "part of type video",
            ),
            (
                json!({ "type": "tool_result", "tool_use_id": "t", "content": [
                { "type": "text", "text": "x", "citations": [] }] }),
                "`citations` field",
            ),
            (
                json!({ "type": "document",
                "source": { "type": "text", "data": "x", "media_type": "text/plain" } }),
                "source of type",
            ),
            (
                json!({ "type": "image",
                "source": { "type": "base64", "media_type": "image/png", "data": "***" } }),
                "not base64",
            ),
        ] {
            let wire =
                json!({ "model": "m", "messages": [{ "role": "user", "content": [block] }] });
            let e = to_chat_request(&wire, &[], T).unwrap_err();
            assert!(e.contains(what), "{e}");
        }
    }

    #[test]
    fn media_extras_result_parts_tool_changes_and_betas_are_carried() {
        let wire = json!({ "model": "m", "tools": [
                { "name": "a", "input_schema": {}, "defer_loading": true },
                { "name": "b", "input_schema": {} } ],
            "messages": [
            { "role": "user", "content": [
                { "type": "document", "title": "T", "context": "C", "citations": { "enabled": true },
                  "source": { "type": "url", "url": "u" } } ] },
            { "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": "t", "future": 1, "content": [
                    { "type": "search_result", "source": "s", "title": "x", "content": [] },
                    { "type": "tool_reference", "name": "a" } ] } ] },
            { "role": "system", "content": [
                { "type": "tool_addition", "tool": { "type": "tool_reference", "name": "a" } },
                { "type": "tool_addition", "tool": { "type": "tool_definition",
                    "definition": { "name": "c", "input_schema": {}, "defer_loading": true } } },
                { "type": "tool_addition", "tool": { "type": "tool_definition",
                    "definition": { "type": "mcp_toolset", "mcp_server_name": "s" } } },
                { "type": "tool_removal", "tool": { "type": "tool_reference", "name": "b" } } ] } ] });
        let hdr = [(
            "anthropic-beta".to_owned(),
            "files-api-2025-04-14, x-2".to_owned(),
        )];
        let req = to_chat_request(&wire, &hdr, T).unwrap();
        assert!(req.tools[0].defer_loading && !req.tools[1].defer_loading);
        let ContentBlock::Media { extra, .. } = &req.messages[0].content[0] else {
            panic!()
        };
        assert_eq!(extra["title"], "T");
        assert_eq!(extra["citations"]["enabled"], true);
        let ContentBlock::ToolResult { extra, content, .. } = &req.messages[1].content[0] else {
            panic!()
        };
        assert_eq!(extra["future"], 1);
        assert!(
            content
                .iter()
                .all(|c| matches!(c, ToolResultContent::Opaque { .. }))
        );
        let sys = &req.messages[2].content;
        assert!(matches!(
            &sys[0],
            ContentBlock::ToolAddition {
                tool: ToolOffer::Reference { .. }
            }
        ));
        assert!(
            matches!(&sys[1], ContentBlock::ToolAddition { tool: ToolOffer::Definition { definition } } if definition.defer_loading)
        );
        assert!(matches!(
            &sys[2],
            ContentBlock::ToolAddition {
                tool: ToolOffer::Raw { .. }
            }
        ));
        assert!(matches!(&sys[3], ContentBlock::ToolRemoval { .. }));
        assert_eq!(req.provider_betas, ["files-api-2025-04-14", "x-2"]);
        let other = Target {
            takes_betas: false,
            ..T
        };
        let e = to_chat_request(&wire, &hdr, other).unwrap_err();
        assert!(
            e.contains("files-api-2025-04-14") && e.contains("Anthropic or Bedrock"),
            "{e}"
        );
    }

    #[test]
    fn an_answer_keeps_its_refusal_details_compaction_stop_and_full_usage() {
        let m = Message::new(Role::Assistant, vec![ContentBlock::text("x")]);
        let mut resp = ChatResponse::new(m.clone(), FinishReason::Refusal);
        let details = json!({ "type": "refusal", "category": "cyber", "explanation": "e" });
        resp.meta.stop_details = Some(details.clone());
        resp.usage.input_tokens = 100;
        resp.usage.cached_input_tokens = Some(40);
        resp.usage.cache_write_tokens = Some(30);
        resp.usage.cache_write_5m_tokens = Some(10);
        resp.usage.cache_write_1h_tokens = Some(20);
        resp.usage.server_tool_calls.insert("web_search".into(), 2);
        resp.usage.service_tier = Some("priority".into());
        let out = to_anthropic_message(&resp);
        assert_eq!(out["stop_reason"], "refusal");
        assert_eq!(out["stop_details"], details);
        let u = &out["usage"];
        assert_eq!(u["input_tokens"], 30);
        assert_eq!(u["cache_creation"]["ephemeral_1h_input_tokens"], 20);
        assert_eq!(u["server_tool_use"]["web_search_requests"], 2);
        assert_eq!(u["service_tier"], "priority");

        // An OpenAI refusal's details hold the text already in the content.
        resp.meta.stop_details = Some(json!({ "type": "refusal", "refusal": "x" }));
        assert!(to_anthropic_message(&resp).get("stop_details").is_none());
        let out = to_anthropic_message(&ChatResponse::new(m.clone(), FinishReason::Compaction));
        assert_eq!(out["stop_reason"], "compaction");
        assert_eq!(out["stop_sequence"], Value::Null);

        // The stop sequence that fired, when the provider said which one.
        let mut resp = ChatResponse::new(m, FinishReason::Stop);
        assert_eq!(to_anthropic_message(&resp)["stop_reason"], "end_turn");
        resp.meta.stop_sequence = Some("###".into());
        let out = to_anthropic_message(&resp);
        assert_eq!(out["stop_reason"], "stop_sequence");
        assert_eq!(out["stop_sequence"], "###");
    }
}
