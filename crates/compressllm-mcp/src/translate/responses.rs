//! OpenAI Responses on the translated path.
//!
//! Reasoning, compaction and server-side items replay only to a Responses endpoint, so for any
//! other target they are refused rather than dropped.

use serde_json::{Value, json};

use connectllm::core::{
    ChatRequest, ChatResponse, Citation, ContentBlock, FinishReason, MediaKind, MediaSource,
    Message, OpaqueToken, ReasoningBlock, ReasoningConfig, ReasoningEffort, Role, ToolChoice,
    ToolDefinition, ToolResultContent,
};

use super::{
    OpenAiCitation, Target, TurnShape, Unrendered, arguments_string, cache_write_details,
    logprob_wire, openai_citation, parse_arguments, refusal_blocks, split_logprobs, unix_now,
    unknown_key, url_source,
};

const TOP: &[&str] = &[
    "model",
    "input",
    "instructions",
    "tools",
    "tool_choice",
    "max_output_tokens",
    "reasoning",
    "temperature",
    "top_p",
    "stream",
    "store",
    "include",
    "prompt_cache_key",
    "parallel_tool_calls",
    "service_tier",
    "safety_identifier",
    "text",
    "metadata",
    "user",
    "truncation",
    "top_logprobs",
];

/// The `include` entry that asks for the answer's token log probabilities.
const LOGPROBS_INCLUDE: &str = "message.output_text.logprobs";

/// Request fields the model has no field for, sent as they are. They are Responses fields, so a
/// target that does not speak Responses refuses them.
const RESPONSES_ONLY: &[&str] = &["text", "truncation"];

fn parts(v: Option<&Value>, assistant: bool) -> Result<Vec<ContentBlock>, String> {
    match v {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![ContentBlock::text(s.as_str())]),
        Some(Value::Array(a)) => a.iter().map(|p| item_part(p, assistant)).collect(),
        Some(_) => Err("message content of an unknown shape".into()),
    }
}

fn item_part(p: &Value, assistant: bool) -> Result<ContentBlock, String> {
    match p.get("type").and_then(Value::as_str) {
        Some(t @ ("input_text" | "output_text")) => {
            if (t == "output_text") != assistant && t == "output_text" {
                return Err("an `output_text` part in a message of the user".into());
            }
            if let Some(k) = unknown_key(p, &["type", "text", "annotations", "logprobs"]) {
                return Err(format!("a text part with a `{k}` field"));
            }
            let listed = |k: &str| p.get(k).and_then(Value::as_array).filter(|a| !a.is_empty());
            if t == "input_text" {
                for k in ["annotations", "logprobs"] {
                    if listed(k).is_some() {
                        return Err(format!("an `input_text` part with `{k}`"));
                    }
                }
            }
            let text = p
                .get("text")
                .and_then(Value::as_str)
                .ok_or("a text part without text")?;
            // An earlier answer's citations stay on its text. Its log probabilities are what
            // the model reported about its own output, not part of the conversation, so they
            // do not go back up.
            let citations = listed("annotations")
                .into_iter()
                .flatten()
                .map(|a| {
                    Citation::from_wire("open_responses", a).ok_or("an annotation of no shape")
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(ContentBlock::text_with_citations(text, citations))
        }
        Some("refusal") if assistant => {
            if let Some(k) = unknown_key(p, &["type", "refusal"]) {
                return Err(format!("a refusal part with a `{k}` field"));
            }
            // A refusal is what the model said; it goes back as its text.
            Ok(ContentBlock::text(
                p.get("refusal")
                    .and_then(Value::as_str)
                    .ok_or("a refusal part without `refusal`")?,
            ))
        }
        Some("input_image") => {
            if let Some(k) = unknown_key(p, &["type", "image_url", "file_id", "detail"]) {
                return Err(format!("an image part with a `{k}` field"));
            }
            let source = match (p.get("image_url").and_then(Value::as_str), p.get("file_id")) {
                (Some(url), None) => url_source(url)?,
                (None, Some(id)) => MediaSource::ProviderFileRef {
                    provider: "openai".into(),
                    file_id: id
                        .as_str()
                        .ok_or("an image `file_id` that is not a string")?
                        .into(),
                    mime_type: None,
                },
                _ => return Err("an image part that is not exactly one of url or file id".into()),
            };
            let detail = p
                .get("detail")
                .and_then(Value::as_str)
                .filter(|d| *d != "auto")
                .map(str::to_owned);
            Ok(ContentBlock::Media {
                kind: MediaKind::Image,
                source,
                detail,
                cache_control: None,
                extra: Default::default(),
            })
        }
        Some("input_file") => {
            if let Some(k) = unknown_key(p, &["type", "file_url", "file_id", "file_data"]) {
                return Err(format!("a file part with a `{k}` field"));
            }
            let source = match (
                p.get("file_url").and_then(Value::as_str),
                p.get("file_id").and_then(Value::as_str),
                p.get("file_data").and_then(Value::as_str),
            ) {
                (Some(url), None, None) => url_source(url)?,
                (None, Some(id), None) => MediaSource::ProviderFileRef {
                    provider: "openai".into(),
                    file_id: id.into(),
                    mime_type: None,
                },
                (None, None, Some(data)) if data.starts_with("data:") => url_source(data)?,
                _ => {
                    return Err("a file part that is not exactly one of url, id or data URL".into());
                }
            };
            Ok(ContentBlock::Media {
                kind: MediaKind::Document,
                source,
                detail: None,
                cache_control: None,
                extra: Default::default(),
            })
        }
        other => Err(format!("a `{}` content part", other.unwrap_or("untyped"))),
    }
}

fn output_content(v: &Value) -> Result<Vec<ToolResultContent>, String> {
    match v {
        Value::String(s) => Ok(vec![ToolResultContent::Text { text: s.clone() }]),
        Value::Array(a) => a
            .iter()
            .map(|p| match item_part(p, false)? {
                ContentBlock::Text { text, .. } => Ok(ToolResultContent::Text { text }),
                ContentBlock::Media { kind, source, .. } => Ok(ToolResultContent::Media {
                    kind,
                    source,
                    extra: Default::default(),
                }),
                _ => Err("a tool output part of an unknown kind".to_owned()),
            })
            .collect(),
        _ => Err("a tool output of an unknown shape".into()),
    }
}

fn gate(target: Target, what: &str) -> Result<(), String> {
    if target.replays_responses_items {
        Ok(())
    } else {
        Err(format!(
            "{what}, which only an upstream that speaks OpenAI Responses can take back"
        ))
    }
}

/// The input items as messages. The items a model produced in a row are grouped the way the
/// target's protocol groups an answer (see [`TurnShape`]), always in their order: a Responses
/// target gets every assistant `message` item back as its own item, a Chat target gets text
/// with the calls that follow it, and an alternating protocol gets the whole run as one turn.
fn input_messages(input: &Value, target: Target) -> Result<Vec<Message>, String> {
    let items = match input {
        Value::String(s) => {
            return Ok(vec![Message::new(
                Role::User,
                vec![ContentBlock::text(s.as_str())],
            )]);
        }
        Value::Array(a) => a,
        _ => return Err("an `input` of an unknown shape".into()),
    };
    let mut out: Vec<Message> = Vec::new();
    let mut run: Vec<ContentBlock> = Vec::new();
    fn flush(out: &mut Vec<Message>, run: &mut Vec<ContentBlock>) {
        if !run.is_empty() {
            out.push(Message::new(Role::Assistant, std::mem::take(run)));
        }
    }
    for item in items {
        let ty =
            item.get("type")
                .and_then(Value::as_str)
                .unwrap_or(if item.get("role").is_some() {
                    "message"
                } else {
                    ""
                });
        match ty {
            "message" => {
                if let Some(k) =
                    unknown_key(item, &["type", "role", "content", "id", "status", "phase"])
                {
                    return Err(format!("a message with a `{k}` field"));
                }
                let role = item.get("role").and_then(Value::as_str).unwrap_or("");
                let role = match role {
                    "assistant" => Role::Assistant,
                    "user" => Role::User,
                    "system" => Role::System,
                    "developer" => Role::Developer,
                    other => return Err(format!("a message with the role `{other}`")),
                };
                let mut blocks = parts(item.get("content"), role == Role::Assistant)?;
                // An answer's `phase` (commentary or final answer) goes back with its text, so a
                // Responses target sees the item as it wrote it. Ids and status stay behind:
                // the ids a client holds may be ones this proxy made up.
                if let Some(phase) = item.get("phase") {
                    if role != Role::Assistant {
                        return Err("a `phase` on a message that is not the assistant's".into());
                    }
                    for b in &mut blocks {
                        if let ContentBlock::Text { provider_item, .. } = b {
                            provider_item.insert("phase".into(), phase.clone());
                        }
                    }
                }
                if role == Role::Assistant {
                    let starts_turn = match target.turns {
                        TurnShape::Items => true,
                        // Reasoning leads the text of its own turn.
                        TurnShape::ChatTurns => {
                            run.iter().any(|b| !matches!(b, ContentBlock::Reasoning(_)))
                        }
                        TurnShape::Alternating => false,
                    };
                    if starts_turn {
                        flush(&mut out, &mut run);
                    }
                    run.extend(blocks);
                    if target.turns == TurnShape::Items {
                        flush(&mut out, &mut run);
                    }
                } else {
                    flush(&mut out, &mut run);
                    out.push(Message::new(role, blocks));
                }
            }
            "reasoning" => {
                gate(target, "a `reasoning` item")?;
                if let Some(k) = unknown_key(
                    item,
                    &["type", "id", "summary", "encrypted_content", "status"],
                ) {
                    return Err(format!("a `reasoning` item with a `{k}` field"));
                }
                let id = item.get("id").and_then(Value::as_str);
                let enc = item.get("encrypted_content").and_then(Value::as_str);
                if id.is_none() && enc.is_none() {
                    return Err(
                        "a `reasoning` item with neither an id nor encrypted content".into(),
                    );
                }
                let mut summary = Vec::new();
                for s in item
                    .get("summary")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    if s.get("type").and_then(Value::as_str) != Some("summary_text") {
                        return Err("a reasoning summary part that is not `summary_text`".into());
                    }
                    summary.push(s.get("text").and_then(Value::as_str).unwrap_or_default());
                }
                let mut token = OpaqueToken::new("open_responses", enc.unwrap_or_default());
                if let Some(id) = id {
                    token = token.with_item_id(id);
                }
                let mut block = ReasoningBlock::default();
                block.summary = summary.into_iter().map(str::to_owned).collect();
                block.signature = Some(token);
                run.push(ContentBlock::Reasoning(block));
            }
            "function_call" => {
                if let Some(k) = unknown_key(
                    item,
                    &["type", "id", "call_id", "name", "arguments", "status"],
                ) {
                    return Err(format!("a `function_call` with a `{k}` field"));
                }
                run.push(ContentBlock::ToolUse {
                    id: item
                        .get("call_id")
                        .and_then(Value::as_str)
                        .ok_or("a `function_call` without `call_id`")?
                        .to_owned(),
                    name: item
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    input: parse_arguments(
                        item.get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("{}"),
                    ),
                    provider_item_id: item.get("id").and_then(Value::as_str).map(str::to_owned),
                    extra: Default::default(),
                });
            }
            "function_call_output" => {
                if let Some(k) = unknown_key(item, &["type", "id", "call_id", "output", "status"]) {
                    return Err(format!("a `function_call_output` with a `{k}` field"));
                }
                flush(&mut out, &mut run);
                out.push(Message::new(
                    Role::Tool,
                    vec![ContentBlock::ToolResult {
                        tool_use_id: item
                            .get("call_id")
                            .and_then(Value::as_str)
                            .ok_or("a `function_call_output` without `call_id`")?
                            .to_owned(),
                        is_error: false,
                        content: output_content(item.get("output").unwrap_or(&Value::Null))?,
                        cache_control: None,
                        extra: Default::default(),
                    }],
                ));
            }
            "compaction" => {
                gate(target, "a `compaction` item")?;
                let enc = item
                    .get("encrypted_content")
                    .and_then(Value::as_str)
                    .ok_or("a `compaction` item without encrypted content")?;
                let mut token = OpaqueToken::new("open_responses", enc);
                if let Some(id) = item.get("id").and_then(Value::as_str) {
                    token = token.with_item_id(id);
                }
                run.push(ContentBlock::Compaction { token });
            }
            "" => return Err("an input item without a type".into()),
            other => {
                gate(target, &format!("an input item of type `{other}`"))?;
                run.push(ContentBlock::opaque("open_responses", item.clone()));
            }
        }
    }
    flush(&mut out, &mut run);
    Ok(out)
}

fn tool(t: &Value) -> Result<ToolDefinition, String> {
    if t.get("type").and_then(Value::as_str) != Some("function") {
        return Err(format!(
            "a tool of type `{}`",
            t.get("type").and_then(Value::as_str).unwrap_or("none")
        ));
    }
    if let Some(k) = unknown_key(t, &["type", "name", "description", "parameters", "strict"]) {
        return Err(format!("a tool with a `{k}` field"));
    }
    let mut def = ToolDefinition::new(
        t.get("name")
            .and_then(Value::as_str)
            .ok_or("a tool without a name")?,
        t.get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({ "type": "object" })),
    );
    if let Some(d) = t.get("description").and_then(Value::as_str) {
        def = def.with_description(d);
    }
    if let Some(s) = t.get("strict").and_then(Value::as_bool) {
        def = def.with_strict(s);
    }
    Ok(def)
}

pub(super) fn to_chat_request(wire: &Value, target: Target) -> Result<ChatRequest, String> {
    if !wire.is_object() {
        return Err("a request that is not an object".into());
    }
    if let Some(k) = unknown_key(wire, TOP) {
        return Err(format!("the request field `{k}`"));
    }
    if !target.replays_responses_items {
        for k in RESPONSES_ONLY {
            if wire.get(*k).is_some() {
                return Err(format!(
                    "the request field `{k}`, which only an upstream that speaks OpenAI Responses takes"
                ));
            }
        }
    }
    let include = match wire.get("include") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => a.iter().collect(),
        Some(v) => return Err(format!("`include` set to {v}")),
    };
    for inc in &include {
        match inc.as_str() {
            Some(LOGPROBS_INCLUDE) => {}
            Some("reasoning.encrypted_content") if !target.replays_responses_items => {
                return Err(
                    "`include` of reasoning.encrypted_content, which only an upstream that speaks OpenAI Responses takes"
                        .into(),
                );
            }
            Some("reasoning.encrypted_content") => {}
            _ => return Err(format!("`include` of {inc}")),
        }
    }
    let mut messages = Vec::new();
    if let Some(i) = wire
        .get("instructions")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        messages.push(Message::system(i));
    }
    messages.extend(input_messages(
        wire.get("input").ok_or("a request without `input`")?,
        target,
    )?);
    let model = wire
        .get("model")
        .and_then(Value::as_str)
        .ok_or("a request without a model")?;
    let mut req = ChatRequest::new(model, messages);
    if let Some(n) = wire
        .get("max_output_tokens")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
    {
        req = req.with_max_output_tokens(n);
    }
    if let Some(tools) = wire.get("tools").and_then(Value::as_array) {
        req = req.with_tools(tools.iter().map(tool).collect::<Result<_, _>>()?);
    }
    match wire.get("tool_choice") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => {
            req = req.with_tool_choice(match s.as_str() {
                "auto" => ToolChoice::Auto,
                "none" => ToolChoice::None,
                "required" => ToolChoice::Required,
                other => return Err(format!("a `tool_choice` of `{other}`")),
            });
        }
        Some(tc) => {
            if tc.get("type").and_then(Value::as_str) != Some("function") {
                return Err("a `tool_choice` that is not a function".into());
            }
            req = req.with_tool_choice(ToolChoice::Named {
                name: tc
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or("a `tool_choice` without a name")?
                    .to_owned(),
            });
        }
    }
    if let Some(t) = wire.get("temperature").and_then(Value::as_f64) {
        req = req.with_temperature(t as f32);
    }
    if let Some(t) = wire.get("top_p").and_then(Value::as_f64) {
        req = req.with_top_p(t as f32);
    }
    let mut cfg: Option<ReasoningConfig> = None;
    if let Some(r) = wire.get("reasoning").filter(|r| !r.is_null()) {
        if let Some(k) = unknown_key(r, &["effort", "summary"]) {
            return Err(format!("`reasoning` with a `{k}` field"));
        }
        if r.get("summary")
            .is_some_and(|s| !s.is_null() && s != "auto")
        {
            return Err("a `reasoning.summary` other than `auto`".into());
        }
        let mut c = ReasoningConfig::default();
        if let Some(e) = r.get("effort").and_then(Value::as_str) {
            c = c.with_effort(
                serde_json::from_value::<ReasoningEffort>(json!(e))
                    .map_err(|_| format!("`reasoning.effort` set to `{e}`"))?,
            );
        }
        cfg = Some(c);
    }
    if include
        .iter()
        .any(|i| i.as_str() == Some("reasoning.encrypted_content"))
    {
        // The upstream adapter asks for encrypted reasoning whenever reasoning is configured.
        cfg.get_or_insert_with(ReasoningConfig::default);
    }
    if let Some(c) = cfg {
        req = req.with_reasoning(c);
    }
    // Responses returns log probabilities when they are included; `top_logprobs` says how many
    // alternatives come with each token.
    let top = match wire.get("top_logprobs") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .and_then(|n| u8::try_from(n).ok())
                .ok_or_else(|| format!("`top_logprobs` set to {v}"))?,
        ),
    };
    if top.is_some() || include.iter().any(|i| i.as_str() == Some(LOGPROBS_INCLUDE)) {
        req = req.with_logprobs(top.unwrap_or(0));
    }
    if let Some(key) = wire.get("prompt_cache_key").and_then(Value::as_str) {
        req = req.with_cache_affinity(key);
    }
    req.store = wire.get("store").and_then(Value::as_bool);
    req.parallel_tool_calls = wire.get("parallel_tool_calls").and_then(Value::as_bool);
    req.service_tier = wire
        .get("service_tier")
        .and_then(Value::as_str)
        .map(str::to_owned);
    req.safety_identifier = wire
        .get("safety_identifier")
        .and_then(Value::as_str)
        .map(str::to_owned);
    for k in ["text", "metadata", "user", "truncation"] {
        if let Some(v) = wire.get(k) {
            req.extra_params.insert(k.to_owned(), v.clone());
        }
    }
    Ok(req)
}

/// The annotations of a text block: a Responses citation as Responses sent it, another
/// provider's web source as a `url_citation` over the block. A citation without a web address
/// has no Responses form and is counted in `skipped`.
fn annotations(text: &str, citations: &[Citation], skipped: &mut Unrendered) -> Vec<Value> {
    let chars = text.chars().count();
    let mut out = Vec::new();
    for c in citations {
        if c.protocol == "open_responses" {
            out.push(c.to_wire());
            continue;
        }
        match openai_citation(c, chars) {
            Some(OpenAiCitation::Url {
                url,
                title,
                span: (start, end),
            }) => out.push(json!({ "type": "url_citation", "start_index": start,
                "end_index": end, "url": url, "title": title })),
            Some(OpenAiCitation::ResponsesOnly(wire)) => out.push(wire),
            None => skipped.citations += 1,
        }
    }
    out
}

/// The answer as a Responses response.
///
/// Each text block is one `output_text` part with its citations as `annotations` and its share
/// of the token log probabilities (see [`split_logprobs`]); a refusal the provider marked is a
/// `refusal` part. Log probabilities of an answer with no text have no place and are counted in
/// `skipped`, as are citations without a web address.
pub(super) fn to_response(resp: &ChatResponse, skipped: &mut Unrendered) -> Value {
    let refused = refusal_blocks(resp);
    let lens: Vec<usize> = resp
        .message
        .content
        .iter()
        .zip(&refused)
        .filter_map(|(b, r)| match b {
            ContentBlock::Text { text, .. } if !r => Some(text.len()),
            _ => None,
        })
        .collect();
    let mut logprobs = split_logprobs(&lens, &resp.logprobs).into_iter();
    if lens.is_empty() {
        skipped.logprobs += resp.logprobs.len();
    }
    let rid = resp
        .meta
        .provider_response_id
        .as_deref()
        .unwrap_or("connectllm");
    let rid = rid.strip_prefix("resp_").unwrap_or(rid).to_owned();
    let mut output: Vec<Value> = Vec::new();
    let mut text = String::new();
    let mut parts: Vec<Value> = Vec::new();
    // The provider's own fields of the message item being built (OpenAI's `id`, `status` and
    // `phase`). Text with different fields came from different items and stays apart.
    let mut fields = serde_json::Map::new();
    // A message item without the provider's id gets one, which the SDKs require. No message id
    // is ever sent back up.
    let flush = |output: &mut Vec<Value>,
                 parts: &mut Vec<Value>,
                 fields: &mut serde_json::Map<String, Value>| {
        let fields = std::mem::take(fields);
        if !parts.is_empty() {
            let mut item = json!({
                "id": format!("msg_{rid}_{}", output.len()), "type": "message",
                "role": "assistant", "status": "completed",
            });
            for (k, v) in fields {
                if !matches!(k.as_str(), "type" | "role" | "content") {
                    item[k] = v;
                }
            }
            item["content"] = Value::Array(std::mem::take(parts));
            output.push(item);
        }
    };
    for (b, is_refusal) in resp.message.content.iter().zip(refused) {
        if let ContentBlock::Text { provider_item, .. } = b {
            if !parts.is_empty() && &fields != provider_item {
                flush(&mut output, &mut parts, &mut fields);
            }
            fields.clone_from(provider_item);
        }
        match b {
            ContentBlock::Text { text: t, .. } if is_refusal => {
                parts.push(json!({ "type": "refusal", "refusal": t }));
            }
            ContentBlock::Text {
                text: t, citations, ..
            } => {
                text.push_str(t);
                let lp: Vec<Value> = logprobs
                    .next()
                    .unwrap_or_default()
                    .iter()
                    .map(|t| logprob_wire(t, true))
                    .collect();
                parts.push(json!({ "type": "output_text", "text": t,
                    "annotations": annotations(t, citations, skipped), "logprobs": lp }));
            }
            ContentBlock::Reasoning(r) => {
                if r.signature
                    .as_ref()
                    .is_some_and(|s| s.protocol != "open_responses")
                {
                    continue;
                }
                flush(&mut output, &mut parts, &mut fields);
                // Every summary part as it came; visible reasoning text from another protocol
                // has no other place, so it becomes the one part.
                let parts_or_text: Vec<&String> = if r.summary.is_empty() {
                    r.text.iter().collect()
                } else {
                    r.summary.iter().collect()
                };
                let summary: Vec<Value> = parts_or_text
                    .into_iter()
                    .map(|t| json!({ "type": "summary_text", "text": t }))
                    .collect();
                let mut item = json!({ "type": "reasoning", "summary": summary });
                if let Some(sig) = &r.signature {
                    if let Some(id) = &sig.item_id {
                        item["id"] = json!(id);
                    }
                    if !sig.value.is_empty() {
                        item["encrypted_content"] = json!(sig.value);
                    }
                }
                output.push(item);
            }
            ContentBlock::ToolUse {
                id,
                name,
                input,
                provider_item_id,
                ..
            } => {
                flush(&mut output, &mut parts, &mut fields);
                let mut item = json!({
                    "type": "function_call", "call_id": id, "name": name,
                    "arguments": arguments_string(input), "status": "completed",
                });
                if let Some(pid) = provider_item_id {
                    item["id"] = json!(pid);
                }
                output.push(item);
            }
            ContentBlock::Compaction { token } if token.protocol == "open_responses" => {
                flush(&mut output, &mut parts, &mut fields);
                let mut item = json!({ "type": "compaction", "encrypted_content": token.value });
                if let Some(id) = &token.item_id {
                    item["id"] = json!(id);
                }
                output.push(item);
            }
            ContentBlock::Opaque { provider, item } if provider == "open_responses" => {
                flush(&mut output, &mut parts, &mut fields);
                output.push(item.clone());
            }
            _ => {}
        }
    }
    flush(&mut output, &mut parts, &mut fields);
    let spelled_out = output.iter().any(|i| {
        i["content"]
            .as_array()
            .is_some_and(|c| c.iter().any(|p| p["type"] == "refusal"))
    });
    let (status, incomplete) = match resp.finish_reason {
        FinishReason::Length => ("incomplete", json!({ "reason": "max_output_tokens" })),
        FinishReason::ContentFilter => ("incomplete", json!({ "reason": "content_filter" })),
        // A refusal without a refusal part (Anthropic's safety stop) reads as a filtered answer.
        FinishReason::Refusal if !spelled_out => {
            ("incomplete", json!({ "reason": "content_filter" }))
        }
        _ => ("completed", Value::Null),
    };
    let u = &resp.usage;
    let mut input_details = json!({ "cached_tokens": u.cached_input_tokens.unwrap_or(0) });
    cache_write_details(u, &mut input_details);
    let mut out = json!({
        "id": resp.meta.provider_response_id.clone().unwrap_or_else(|| "resp_connectllm".into()),
        "object": "response",
        "created_at": unix_now(),
        "status": status,
        "incomplete_details": incomplete,
        "model": resp.meta.resolved_model,
        "output_text": text,
        "output": output,
        "usage": {
            "input_tokens": u.input_tokens,
            "output_tokens": u.output_tokens,
            "total_tokens": u.input_tokens + u.output_tokens,
            "input_tokens_details": input_details,
            "output_tokens_details": { "reasoning_tokens": u.reasoning_tokens.unwrap_or(0) },
        },
    });
    if let Some(tier) = &u.service_tier {
        out["service_tier"] = json!(tier);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use connectllm::core::TokenLogProb;

    const RESPONSES: Target = Target {
        replays_responses_items: true,
        takes_betas: false,
        turns: TurnShape::Items,
    };
    const OTHER: Target = Target {
        replays_responses_items: false,
        takes_betas: false,
        turns: TurnShape::Alternating,
    };
    const CHAT: Target = Target {
        turns: TurnShape::ChatTurns,
        ..OTHER
    };

    /// Each message's blocks, as `t:<text>` and `c:<call id>`.
    fn shapes(req: &ChatRequest) -> Vec<Vec<String>> {
        req.messages
            .iter()
            .map(|m| {
                m.content
                    .iter()
                    .map(|b| match b {
                        ContentBlock::Text { text, .. } => format!("t:{text}"),
                        ContentBlock::ToolUse { id, .. } => format!("c:{id}"),
                        _ => "other".to_owned(),
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn the_models_items_are_grouped_the_way_the_target_groups_an_answer() {
        let w = json!({ "model": "m", "input": [
            { "role": "user", "content": "go" },
            { "type": "message", "role": "assistant", "id": "msg_1",
              "content": [{ "type": "output_text", "text": "a" }] },
            { "type": "message", "role": "assistant", "id": "msg_2",
              "content": [{ "type": "output_text", "text": "b" }] },
            { "type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}" },
            { "type": "function_call", "call_id": "c2", "name": "f", "arguments": "{}" },
            { "type": "message", "role": "assistant",
              "content": [{ "type": "output_text", "text": "c" }] },
            { "type": "function_call_output", "call_id": "c1", "output": "o" } ] });
        let s = |v: &[&str]| v.iter().map(|x| (*x).to_owned()).collect::<Vec<_>>();
        // Responses: each message item stays one item; calls follow as items of their own.
        assert_eq!(
            shapes(&to_chat_request(&w, RESPONSES).unwrap()),
            [
                s(&["t:go"]),
                s(&["t:a"]),
                s(&["t:b"]),
                s(&["c:c1", "c:c2"]),
                s(&["t:c"]),
                vec!["other".to_owned()],
            ]
        );
        // Chat: text with the calls after it, and text after a call starts a new message.
        assert_eq!(
            shapes(&to_chat_request(&w, CHAT).unwrap()),
            [
                s(&["t:go"]),
                s(&["t:a"]),
                s(&["t:b", "c:c1", "c:c2"]),
                s(&["t:c"]),
                vec!["other".to_owned()],
            ]
        );
        // Alternating roles: one turn, in order.
        assert_eq!(
            shapes(&to_chat_request(&w, OTHER).unwrap()),
            [
                s(&["t:go"]),
                s(&["t:a", "t:b", "c:c1", "c:c2", "t:c"]),
                vec!["other".to_owned()],
            ]
        );
    }

    fn wire() -> Value {
        json!({ "model": "m", "reasoning": { "effort": "low" }, "include": ["reasoning.encrypted_content"],
            "input": [
                { "role": "user", "content": [
                    { "type": "input_text", "text": "hi" },
                    { "type": "input_image", "image_url": "data:image/png;base64,AAAA" } ] },
                { "type": "reasoning", "id": "rs_1", "summary": [{ "type": "summary_text", "text": "s" }],
                  "encrypted_content": "ENC" },
                { "type": "function_call", "id": "fc_1", "call_id": "c1", "name": "f", "arguments": "{\"a\":1}" },
                { "type": "function_call_output", "call_id": "c1", "output": "out" },
                { "type": "web_search_call", "id": "ws_1", "status": "completed" } ] })
    }

    #[test]
    fn reasoning_calls_results_images_and_server_items_are_carried_to_a_responses_endpoint() {
        let req = to_chat_request(&wire(), RESPONSES).unwrap();
        let roles: Vec<_> = req.messages.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            [Role::User, Role::Assistant, Role::Tool, Role::Assistant]
        );
        let ContentBlock::Reasoning(r) = &req.messages[1].content[0] else {
            panic!()
        };
        let sig = r.signature.as_ref().unwrap();
        assert_eq!(
            (sig.value.as_str(), sig.item_id.as_deref()),
            ("ENC", Some("rs_1"))
        );
        assert!(matches!(&req.messages[1].content[1],
            ContentBlock::ToolUse { id, provider_item_id, .. } if id == "c1" && provider_item_id.as_deref() == Some("fc_1")));
        assert!(matches!(
            req.messages[3].content[0],
            ContentBlock::Opaque { .. }
        ));
        assert!(matches!(
            req.messages[0].content[1],
            ContentBlock::Media { .. }
        ));
    }

    #[test]
    fn items_only_a_responses_endpoint_takes_back_are_refused_for_any_other() {
        let e = to_chat_request(&wire(), OTHER).unwrap_err();
        assert!(e.contains("include") || e.contains("reasoning"), "{e}");
        let mut w = wire();
        w.as_object_mut().unwrap().remove("include");
        let e = to_chat_request(&w, OTHER).unwrap_err();
        assert!(e.contains("`reasoning` item"), "{e}");
        // Plain turns, calls and results still go.
        let plain = json!({ "model": "m", "input": [
            { "role": "user", "content": "x" },
            { "type": "function_call", "call_id": "c", "name": "f", "arguments": "{}" },
            { "type": "function_call_output", "call_id": "c", "output": "o" } ] });
        assert!(to_chat_request(&plain, OTHER).is_ok());
    }

    #[test]
    fn what_the_model_cannot_hold_is_named() {
        for (bad, what) in [
            (
                json!({ "model": "m", "input": "x", "tools": [{ "type": "web_search" }] }),
                "web_search",
            ),
            (
                json!({ "model": "m", "input": "x", "background": true }),
                "background",
            ),
            (
                json!({ "model": "m", "input": [{ "type": "reasoning", "summary": [] }] }),
                "neither an id",
            ),
            (
                json!({ "model": "m", "input": "x", "reasoning": { "summary": "detailed" } }),
                "summary",
            ),
        ] {
            let e = to_chat_request(&bad, RESPONSES).unwrap_err();
            assert!(e.contains(what), "{e}");
        }
    }

    #[test]
    fn an_answer_renders_its_items_in_order_with_reasoning_and_calls() {
        let mut block = ReasoningBlock::default();
        block.summary = vec!["s".into()];
        block.signature = Some(OpaqueToken::new("open_responses", "ENC").with_item_id("rs_1"));
        let m = Message::new(
            Role::Assistant,
            vec![
                ContentBlock::Reasoning(block),
                ContentBlock::text("hello"),
                ContentBlock::ToolUse {
                    id: "c1".into(),
                    name: "f".into(),
                    input: json!({ "a": 1 }),
                    provider_item_id: Some("fc_1".into()),
                    extra: Default::default(),
                },
            ],
        );
        let out = to_response(
            &ChatResponse::new(m, FinishReason::ToolCalls),
            &mut Unrendered::default(),
        );
        let kinds: Vec<_> = out["output"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| i["type"].clone())
            .collect();
        assert_eq!(
            kinds,
            [json!("reasoning"), json!("message"), json!("function_call")]
        );
        assert_eq!(out["output"][0]["encrypted_content"], "ENC");
        assert_eq!(out["output"][0]["id"], "rs_1");
        assert_eq!(out["output"][2]["arguments"], "{\"a\":1}");
        assert_eq!(out["output_text"], "hello");
    }

    #[test]
    fn reasoning_summary_parts_go_up_and_come_back_as_separate_parts() {
        let w = json!({ "model": "m", "input": [
            { "type": "reasoning", "id": "rs_1", "encrypted_content": "ENC",
              "summary": [{ "type": "summary_text", "text": "one" },
                          { "type": "summary_text", "text": "two" }] },
            { "type": "message", "role": "user", "content": "go on" }] });
        let req = to_chat_request(&w, RESPONSES).unwrap();
        let ContentBlock::Reasoning(r) = &req.messages[0].content[0] else {
            panic!("{:?}", req.messages[0]);
        };
        assert_eq!(r.summary, ["one", "two"]);

        let out = to_response(
            &ChatResponse::new(
                Message::new(Role::Assistant, vec![ContentBlock::Reasoning(r.clone())]),
                FinishReason::Stop,
            ),
            &mut Unrendered::default(),
        );
        assert_eq!(
            out["output"][0]["summary"],
            json!([{ "type": "summary_text", "text": "one" },
                   { "type": "summary_text", "text": "two" }])
        );
    }

    #[test]
    fn an_answers_phase_goes_up_with_its_text_and_the_ids_it_holds_stay_behind() {
        let w = json!({ "model": "m", "input": [
            { "type": "message", "role": "user", "content": "hi" },
            { "type": "message", "role": "assistant", "id": "msg_1", "status": "completed",
              "phase": "commentary", "content": [{ "type": "output_text", "text": "working" }] },
            { "type": "message", "role": "user", "content": "and?" }] });
        for target in [RESPONSES, CHAT, OTHER] {
            let req = to_chat_request(&w, target).unwrap();
            let ContentBlock::Text { provider_item, .. } = &req.messages[1].content[0] else {
                panic!("{:?}", req.messages[1]);
            };
            let mut want = serde_json::Map::new();
            want.insert("phase".into(), json!("commentary"));
            assert_eq!(provider_item, &want);
        }
        let user_phase = json!({ "model": "m", "input": [
            { "type": "message", "role": "user", "phase": "final_answer", "content": "hi" }] });
        let e = to_chat_request(&user_phase, RESPONSES).unwrap_err();
        assert!(e.contains("phase"), "{e}");
    }

    #[test]
    fn an_answers_message_items_keep_the_providers_id_status_and_phase() {
        let item = |id: &str, phase: &str| {
            let mut m = serde_json::Map::new();
            m.insert("id".into(), json!(id));
            m.insert("status".into(), json!("completed"));
            m.insert("phase".into(), json!(phase));
            m
        };
        let text = |t: &str, fields: &serde_json::Map<String, Value>| {
            let mut b = ContentBlock::text(t);
            if let ContentBlock::Text { provider_item, .. } = &mut b {
                provider_item.clone_from(fields);
            }
            b
        };
        let a = item("msg_a", "commentary");
        let b = item("msg_b", "final_answer");
        let m = Message::new(
            Role::Assistant,
            vec![
                text("x", &a),
                text("y", &a),
                text("z", &b),
                ContentBlock::text("w"),
            ],
        );
        let out = to_response(
            &ChatResponse::new(m, FinishReason::Stop),
            &mut Unrendered::default(),
        );
        let items = out["output"].as_array().unwrap();
        assert_eq!(items.len(), 3, "{items:?}");
        assert_eq!(items[0]["id"], "msg_a");
        assert_eq!(items[0]["phase"], "commentary");
        assert_eq!(items[0]["content"].as_array().unwrap().len(), 2);
        assert_eq!(items[1]["id"], "msg_b");
        assert_eq!(items[1]["phase"], "final_answer");
        assert_eq!(items[1]["content"][0]["text"], "z");
        // Text with no provider item gets a made-up id and no phase.
        assert!(items[2]["id"].as_str().unwrap().starts_with("msg_"));
        assert_ne!(items[2]["id"], "msg_b");
        assert!(items[2].get("phase").is_none());
        assert_eq!(items[2]["role"], "assistant");
        assert_eq!(items[2]["type"], "message");
    }

    fn token(t: &str) -> TokenLogProb {
        TokenLogProb {
            token: t.into(),
            logprob: -0.25,
            bytes: None,
            top_logprobs: Vec::new(),
        }
    }

    #[test]
    fn citations_logprobs_refusals_and_usage_render_on_their_parts() {
        let own = json!({ "type": "file_citation", "file_id": "file_1", "filename": "a.pdf",
            "index": 3 });
        let mut resp = ChatResponse::new(
            Message::new(
                Role::Assistant,
                vec![
                    ContentBlock::text_with_citations(
                        "one ",
                        vec![
                            Citation::from_wire("open_responses", &own).unwrap(),
                            Citation::from_wire(
                                "anthropic",
                                &json!({ "type": "search_result_location",
                                "source": "https://s.test/x", "title": "S" }),
                            )
                            .unwrap(),
                            Citation::from_wire(
                                "anthropic",
                                &json!({ "type": "page_location", "start_page_number": 1 }),
                            )
                            .unwrap(),
                        ],
                    ),
                    ContentBlock::text("two"),
                    ContentBlock::text("No."),
                ],
            ),
            FinishReason::Refusal,
        );
        resp.meta.stop_details = Some(json!({ "type": "refusal", "refusal": "No." }));
        resp.logprobs = vec![
            token("one"),
            token(" "),
            token("tw"),
            token("o"),
            token("!"),
        ];
        resp.usage.cache_write_tokens = Some(9);
        resp.usage.cache_write_30m_tokens = Some(9);
        let mut skipped = Unrendered::default();
        let out = to_response(&resp, &mut skipped);
        let parts = &out["output"][0]["content"];
        assert_eq!(
            parts[0]["annotations"],
            json!([own, { "type": "url_citation", "start_index": 0, "end_index": 4,
                "url": "https://s.test/x", "title": "S" }])
        );
        assert_eq!(skipped.citations, 1);
        let tokens = |i: usize| -> Vec<Value> {
            parts[i]["logprobs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| t["token"].clone())
                .collect()
        };
        assert_eq!(tokens(0), [json!("one"), json!(" ")]);
        // Tokens past the text go to the last text part, so none is lost.
        assert_eq!(tokens(1), [json!("tw"), json!("o"), json!("!")]);
        assert_eq!(parts[0]["logprobs"][0]["bytes"], json!(b"one".to_vec()));
        assert_eq!(parts[2], json!({ "type": "refusal", "refusal": "No." }));
        assert_eq!(out["output_text"], "one two");
        assert_eq!(out["status"], "completed");
        assert!(out["output"][0]["id"].as_str().unwrap().starts_with("msg_"));
        let details = &out["usage"]["input_tokens_details"];
        assert_eq!(details["cache_write_tokens"], 9);
        assert_eq!(details["cache_write_tokens_details"]["ttl_30m_tokens"], 9);

        // Without any text, log probabilities have no part to go on.
        let mut bare = ChatResponse::new(Message::new(Role::Assistant, vec![]), FinishReason::Stop);
        bare.logprobs = vec![token("a")];
        let mut skipped = Unrendered::default();
        to_response(&bare, &mut skipped);
        assert_eq!(skipped.logprobs, 1);
    }

    #[test]
    fn logprobs_are_asked_for_and_an_earlier_answers_annotations_and_refusal_go_back() {
        let req = to_chat_request(
            &json!({ "model": "m", "input": "x", "top_logprobs": 4,
                "include": ["message.output_text.logprobs"] }),
            OTHER,
        )
        .unwrap();
        assert_eq!(req.logprobs.unwrap().top_logprobs, 4);
        let req = to_chat_request(
            &json!({ "model": "m", "input": "x", "include": ["message.output_text.logprobs"] }),
            RESPONSES,
        )
        .unwrap();
        assert_eq!(req.logprobs.unwrap().top_logprobs, 0);
        let e = to_chat_request(
            &json!({ "model": "m", "input": "x", "include": ["reasoning.encrypted_content"] }),
            OTHER,
        )
        .unwrap_err();
        assert!(e.contains("include"), "{e}");

        let ann = json!({ "type": "url_citation", "start_index": 0, "end_index": 2,
            "url": "https://a.test", "title": "A" });
        let req = to_chat_request(
            &json!({ "model": "m", "input": [
                { "role": "user", "content": "x" },
                { "type": "message", "role": "assistant", "content": [
                    { "type": "output_text", "text": "hi", "annotations": [ann],
                      "logprobs": [{ "token": "hi", "logprob": -0.1, "bytes": [104, 105],
                                     "top_logprobs": [] }] },
                    { "type": "refusal", "refusal": "No." } ] } ] }),
            RESPONSES,
        )
        .unwrap();
        let [
            ContentBlock::Text { citations, .. },
            ContentBlock::Text { text, .. },
        ] = &req.messages[1].content[..]
        else {
            panic!("{:?}", req.messages[1].content)
        };
        assert_eq!(citations[0].to_wire(), ann);
        assert_eq!(text, "No.");
        let e = to_chat_request(
            &json!({ "model": "m", "input": [{ "role": "user", "content": [
                { "type": "input_text", "text": "x", "annotations": [ann] }] }] }),
            RESPONSES,
        )
        .unwrap_err();
        assert!(e.contains("annotations"), "{e}");
    }
}
