//! OpenAI Chat Completions on the translated path.

use serde_json::{Value, json};

use connectllm::core::{
    ChatRequest, ChatResponse, Citation, ContentBlock, FinishReason, MediaKind, Message,
    ReasoningBlock, ReasoningConfig, ReasoningEffort, Role, ToolChoice, ToolDefinition,
    ToolResultContent,
};

use super::{
    OpenAiCitation, Unrendered, arguments_string, cache_write_details, logprob_wire,
    openai_citation, parse_arguments, refusal_blocks, unix_now, unknown_key, url_source,
};

const TOP: &[&str] = &[
    "model",
    "messages",
    "tools",
    "tool_choice",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "stop",
    "reasoning_effort",
    "stream",
    "stream_options",
    "parallel_tool_calls",
    "store",
    "service_tier",
    "safety_identifier",
    "prompt_cache_key",
    "user",
    "metadata",
    "seed",
    "frequency_penalty",
    "presence_penalty",
    "logit_bias",
    "response_format",
    "n",
    "logprobs",
    "top_logprobs",
];

/// Request fields the model has no field for, sent as they are.
const PASSTHROUGH: &[&str] = &[
    "user",
    "metadata",
    "seed",
    "frequency_penalty",
    "presence_penalty",
    "logit_bias",
    "response_format",
];

fn part(p: &Value) -> Result<ContentBlock, String> {
    match p.get("type").and_then(Value::as_str) {
        Some("text") => {
            if let Some(k) = unknown_key(p, &["type", "text"]) {
                return Err(format!("a text part with a `{k}` field"));
            }
            Ok(ContentBlock::text(
                p.get("text")
                    .and_then(Value::as_str)
                    .ok_or("a text part without text")?,
            ))
        }
        Some("image_url") => {
            let img = p
                .get("image_url")
                .ok_or("an image part without `image_url`")?;
            if let Some(k) = unknown_key(img, &["url", "detail"]) {
                return Err(format!("an image part with a `{k}` field"));
            }
            let url = img
                .get("url")
                .and_then(Value::as_str)
                .ok_or("an image part without a url")?;
            Ok(ContentBlock::Media {
                kind: MediaKind::Image,
                source: url_source(url)?,
                detail: img.get("detail").and_then(Value::as_str).map(str::to_owned),
                cache_control: None,
                extra: Default::default(),
            })
        }
        other => Err(format!("a `{other:?}` content part")),
    }
}

fn content(v: Option<&Value>) -> Result<Vec<ContentBlock>, String> {
    match v {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![ContentBlock::text(s.as_str())]),
        Some(Value::Array(parts)) => parts.iter().map(part).collect(),
        Some(_) => Err("message content of an unknown shape".into()),
    }
}

fn message(m: &Value) -> Result<Message, String> {
    if let Some(k) = unknown_key(
        m,
        &[
            "role",
            "content",
            "name",
            "tool_calls",
            "tool_call_id",
            "reasoning_content",
            "refusal",
            "annotations",
        ],
    ) {
        return Err(format!("a message with a `{k}` field"));
    }
    let role = m.get("role").and_then(Value::as_str).unwrap_or("");
    let mut blocks = content(m.get("content"))?;
    if role != "assistant" {
        for k in ["refusal", "annotations"] {
            if m.get(k).is_some_and(|v| !v.is_null()) {
                return Err(format!("a {role} message with a `{k}` field"));
            }
        }
    }
    let mut msg = match role {
        "system" => Message::new(Role::System, blocks),
        "developer" => Message::new(Role::Developer, blocks),
        "user" => Message::new(Role::User, blocks),
        "assistant" => {
            // An earlier answer's citations stay on its text, which Chat sends as one string.
            if let Some(list) = m
                .get("annotations")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty())
            {
                let [ContentBlock::Text { citations, .. }] = blocks.as_mut_slice() else {
                    return Err("`annotations` on a message that is not a single text".into());
                };
                *citations = list
                    .iter()
                    .map(|a| {
                        Citation::from_wire("openai_chat", a).ok_or("an annotation of no shape")
                    })
                    .collect::<Result<_, _>>()?;
            }
            // A refusal is what the model said; it goes back as its text.
            if let Some(r) = m
                .get("refusal")
                .and_then(Value::as_str)
                .filter(|r| !r.is_empty())
            {
                blocks.push(ContentBlock::text(r));
            }
            if let Some(r) = m.get("reasoning_content").and_then(Value::as_str) {
                blocks.insert(0, ContentBlock::Reasoning(ReasoningBlock::text(r)));
            }
            for tc in m
                .get("tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if let Some(k) = unknown_key(tc, &["id", "type", "function"]) {
                    return Err(format!("a tool call with a `{k}` field"));
                }
                if tc.get("type").and_then(Value::as_str) != Some("function") {
                    return Err("a tool call that is not a function".into());
                }
                let f = tc.get("function").ok_or("a tool call without `function`")?;
                blocks.push(ContentBlock::ToolUse {
                    id: tc
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    name: f
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    input: parse_arguments(
                        f.get("arguments").and_then(Value::as_str).unwrap_or("{}"),
                    ),
                    provider_item_id: None,
                    extra: Default::default(),
                });
            }
            Message::new(Role::Assistant, blocks)
        }
        "tool" => {
            let mut texts = Vec::new();
            for b in &blocks {
                match b {
                    ContentBlock::Text { text, .. } => {
                        texts.push(ToolResultContent::Text { text: text.clone() })
                    }
                    _ => return Err("a tool message with content other than text".into()),
                }
            }
            Message::new(
                Role::Tool,
                vec![ContentBlock::ToolResult {
                    tool_use_id: m
                        .get("tool_call_id")
                        .and_then(Value::as_str)
                        .ok_or("a tool message without `tool_call_id`")?
                        .to_owned(),
                    is_error: false,
                    content: texts,
                    cache_control: None,
                    extra: Default::default(),
                }],
            )
        }
        other => return Err(format!("a message with the role `{other}`")),
    };
    if let Some(n) = m.get("name").and_then(Value::as_str) {
        msg.name = Some(n.to_owned());
    }
    Ok(msg)
}

fn tool(t: &Value) -> Result<ToolDefinition, String> {
    if t.get("type").and_then(Value::as_str) != Some("function") {
        return Err(format!("a tool of type {:?}", t.get("type")));
    }
    if let Some(k) = unknown_key(t, &["type", "function"]) {
        return Err(format!("a tool with a `{k}` field"));
    }
    let f = t.get("function").ok_or("a tool without `function`")?;
    if let Some(k) = unknown_key(f, &["name", "description", "parameters", "strict"]) {
        return Err(format!("a tool function with a `{k}` field"));
    }
    let mut def = ToolDefinition::new(
        f.get("name")
            .and_then(Value::as_str)
            .ok_or("a tool without a name")?,
        f.get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({ "type": "object" })),
    );
    if let Some(d) = f.get("description").and_then(Value::as_str) {
        def = def.with_description(d);
    }
    Ok(def.with_strict(f.get("strict").and_then(Value::as_bool).unwrap_or(false)))
}

/// How many alternatives per token the client asked log probabilities for, if it asked:
/// `logprobs: true` with an optional `top_logprobs`, as OpenAI takes them.
fn logprobs(wire: &Value) -> Result<Option<u8>, String> {
    let top = match wire.get("top_logprobs") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .and_then(|n| u8::try_from(n).ok())
                .ok_or_else(|| format!("`top_logprobs` set to {v}"))?,
        ),
    };
    match wire.get("logprobs") {
        Some(Value::Bool(true)) => Ok(Some(top.unwrap_or(0))),
        None | Some(Value::Null | Value::Bool(false)) => match top {
            Some(n) if n > 0 => Err("`top_logprobs` without `logprobs: true`".into()),
            _ => Ok(None),
        },
        Some(v) => Err(format!("`logprobs` set to {v}")),
    }
}

pub(super) fn to_chat_request(wire: &Value) -> Result<ChatRequest, String> {
    if !wire.is_object() {
        return Err("a request that is not an object".into());
    }
    if let Some(k) = unknown_key(wire, TOP) {
        return Err(format!("the request field `{k}`"));
    }
    if wire.get("n").is_some_and(|n| n.as_u64() != Some(1)) {
        return Err("`n` other than 1".into());
    }
    let messages = wire
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("a request without messages")?
        .iter()
        .map(message)
        .collect::<Result<Vec<_>, _>>()?;
    let model = wire
        .get("model")
        .and_then(Value::as_str)
        .ok_or("a request without a model")?;
    let mut req = ChatRequest::new(model, messages);
    if let Some(n) = wire
        .get("max_completion_tokens")
        .or_else(|| wire.get("max_tokens"))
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
            let name = tc
                .pointer("/function/name")
                .and_then(Value::as_str)
                .ok_or("a `tool_choice` of an unknown shape")?;
            req = req.with_tool_choice(ToolChoice::Named {
                name: name.to_owned(),
            });
        }
    }
    if let Some(t) = wire.get("temperature").and_then(Value::as_f64) {
        req = req.with_temperature(t as f32);
    }
    if let Some(t) = wire.get("top_p").and_then(Value::as_f64) {
        req = req.with_top_p(t as f32);
    }
    match wire.get("stop") {
        Some(Value::String(s)) => req = req.with_stop_sequences(vec![s.clone()]),
        Some(Value::Array(a)) => {
            req = req.with_stop_sequences(
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect(),
            );
        }
        _ => {}
    }
    if let Some(e) = wire.get("reasoning_effort").and_then(Value::as_str) {
        let effort = serde_json::from_value::<ReasoningEffort>(json!(e))
            .map_err(|_| format!("`reasoning_effort` set to `{e}`"))?;
        req = req.with_reasoning(ReasoningConfig::default().with_effort(effort));
    }
    if let Some(top) = logprobs(wire)? {
        req = req.with_logprobs(top);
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
    for k in PASSTHROUGH {
        if let Some(v) = wire.get(*k) {
            req.extra_params.insert((*k).to_owned(), v.clone());
        }
    }
    Ok(req)
}

/// The answer as a Chat completion.
///
/// The text blocks join into `content`, and their citations become `annotations` whose spans
/// count characters of that content. Chat shows only web sources, so a citation without a web
/// address is counted in `skipped`. A refusal the provider marked goes in `refusal`, and the
/// token log probabilities go on the choice.
pub(super) fn to_chat_completion(resp: &ChatResponse, skipped: &mut Unrendered) -> Value {
    let refused = refusal_blocks(resp);
    let mut text = String::new();
    let mut chars = 0usize;
    let mut refusal = String::new();
    let mut annotations = Vec::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    for (b, is_refusal) in resp.message.content.iter().zip(refused) {
        match b {
            ContentBlock::Text { text: t, .. } if is_refusal => refusal.push_str(t),
            ContentBlock::Text {
                text: t, citations, ..
            } => {
                let len = t.chars().count();
                for c in citations {
                    match openai_citation(c, len) {
                        Some(OpenAiCitation::Url {
                            url,
                            title,
                            span: (start, end),
                        }) => annotations.push(json!({
                            "type": "url_citation",
                            "url_citation": {
                                "start_index": chars + start, "end_index": chars + end,
                                "url": url, "title": title,
                            },
                        })),
                        Some(OpenAiCitation::ResponsesOnly(_)) | None => skipped.citations += 1,
                    }
                }
                text.push_str(t);
                chars += len;
            }
            ContentBlock::Reasoning(r) => {
                if let Some(t) = r.text.clone().or_else(|| r.summary_text()) {
                    if !reasoning.is_empty() {
                        reasoning.push('\n');
                    }
                    reasoning.push_str(&t);
                }
            }
            ContentBlock::ToolUse {
                id, name, input, ..
            } => calls.push(json!({
                "id": id,
                "type": "function",
                "function": { "name": name, "arguments": arguments_string(input) },
            })),
            _ => {}
        }
    }
    let empty = text.is_empty() && (!calls.is_empty() || !refusal.is_empty());
    let mut message = json!({
        "role": "assistant",
        "content": if empty { Value::Null } else { json!(text) },
    });
    if !refusal.is_empty() {
        message["refusal"] = json!(refusal);
    }
    if !annotations.is_empty() {
        message["annotations"] = Value::Array(annotations);
    }
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    if !reasoning.is_empty() {
        message["reasoning_content"] = json!(reasoning);
    }
    let finish = match resp.finish_reason {
        FinishReason::Length => "length",
        FinishReason::ToolCalls => "tool_calls",
        FinishReason::ContentFilter => "content_filter",
        // OpenAI ends a refusal it spells out normally; a refusal without one (Anthropic's
        // safety stop) reads as a filtered answer.
        FinishReason::Refusal if refusal.is_empty() => "content_filter",
        _ => "stop",
    };
    let mut choice = json!({ "index": 0, "message": message, "finish_reason": finish,
        "logprobs": Value::Null });
    if !resp.logprobs.is_empty() {
        let tokens: Vec<Value> = resp
            .logprobs
            .iter()
            .map(|t| logprob_wire(t, false))
            .collect();
        // The tokens of an answer that is only a refusal are the refusal's.
        choice["logprobs"] = if text.is_empty() && !refusal.is_empty() {
            json!({ "content": Value::Null, "refusal": tokens })
        } else {
            json!({ "content": tokens, "refusal": Value::Null })
        };
    }
    let u = &resp.usage;
    let mut usage = json!({
        "prompt_tokens": u.input_tokens,
        "completion_tokens": u.output_tokens,
        "total_tokens": u.input_tokens + u.output_tokens,
        "prompt_tokens_details": { "cached_tokens": u.cached_input_tokens.unwrap_or(0) },
    });
    cache_write_details(u, &mut usage["prompt_tokens_details"]);
    if let Some(r) = u.reasoning_tokens {
        usage["completion_tokens_details"] = json!({ "reasoning_tokens": r });
    }
    let mut out = json!({
        "id": resp.meta.provider_response_id.clone().unwrap_or_else(|| "chatcmpl_connectllm".into()),
        "object": "chat.completion",
        "created": unix_now(),
        "model": resp.meta.resolved_model,
        "choices": [choice],
        "usage": usage,
    });
    if let Some(tier) = &u.service_tier {
        out["service_tier"] = json!(tier);
    }
    if let Some(fp) = &resp.meta.model_fingerprint {
        out["system_fingerprint"] = json!(fp);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use connectllm::core::{TokenLogProb, TopLogProb};

    #[test]
    fn tool_calls_results_images_and_reasoning_are_carried_and_the_rest_is_named() {
        let wire = json!({ "model": "m", "max_completion_tokens": 9, "user": "u1",
            "messages": [
                { "role": "system", "content": "s" },
                { "role": "user", "content": [
                    { "type": "text", "text": "look" },
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA", "detail": "low" } } ] },
                { "role": "assistant", "content": null, "tool_calls": [
                    { "id": "c1", "type": "function", "function": { "name": "f", "arguments": "{\"a\":1}" } } ] },
                { "role": "tool", "tool_call_id": "c1", "content": "out" } ] });
        let req = to_chat_request(&wire).unwrap();
        assert_eq!(req.messages.len(), 4);
        assert!(matches!(
            req.messages[1].content[1],
            ContentBlock::Media { .. }
        ));
        assert!(matches!(&req.messages[2].content[0],
            ContentBlock::ToolUse { id, input, .. } if id == "c1" && input["a"] == 1));
        assert_eq!(req.messages[3].role, Role::Tool);
        assert_eq!(req.extra_params["user"], "u1");

        for (bad, what) in [
            (
                json!({ "model": "m", "messages": [], "functions": [] }),
                "functions",
            ),
            (json!({ "model": "m", "n": 2, "messages": [] }), "`n`"),
            (
                json!({ "model": "m", "messages": [{ "role": "user", "content": [
                    { "type": "input_audio", "input_audio": {} }] }] }),
                "input_audio",
            ),
            (
                json!({ "model": "m", "messages": [{ "role": "tool", "tool_call_id": "c",
                    "content": [{ "type": "image_url", "image_url": { "url": "u" } }] }] }),
                "tool message",
            ),
        ] {
            let e = to_chat_request(&bad).unwrap_err();
            assert!(e.contains(what), "{e}");
        }
    }

    #[test]
    fn an_answer_with_tool_calls_and_reasoning_renders_as_a_chat_completion() {
        let mut m = Message::new(
            Role::Assistant,
            vec![
                ContentBlock::Reasoning(ReasoningBlock::text("thought")),
                ContentBlock::ToolUse {
                    id: "c1".into(),
                    name: "f".into(),
                    input: json!({ "a": 1 }),
                    provider_item_id: None,
                    extra: Default::default(),
                },
            ],
        );
        m.name = None;
        let out = to_chat_completion(
            &ChatResponse::new(m, FinishReason::ToolCalls),
            &mut Unrendered::default(),
        );
        let msg = &out["choices"][0]["message"];
        assert_eq!(msg["content"], Value::Null);
        assert_eq!(msg["tool_calls"][0]["function"]["arguments"], "{\"a\":1}");
        assert_eq!(msg["reasoning_content"], "thought");
        assert_eq!(out["choices"][0]["finish_reason"], "tool_calls");
    }

    fn cite(protocol: &str, wire: Value) -> Citation {
        Citation::from_wire(protocol, &wire).unwrap()
    }

    fn token(t: &str, bytes: Option<Vec<u8>>) -> TokenLogProb {
        TokenLogProb {
            token: t.into(),
            logprob: -0.5,
            bytes,
            top_logprobs: vec![TopLogProb {
                token: "x".into(),
                logprob: -2.0,
                bytes: None,
            }],
        }
    }

    #[test]
    fn citations_become_annotations_over_the_joined_content_and_logprobs_go_on_the_choice() {
        let m = Message::new(
            Role::Assistant,
            vec![
                ContentBlock::text("Héllo "),
                ContentBlock::text_with_citations(
                    "world",
                    vec![
                        cite(
                            "anthropic",
                            json!({ "type": "web_search_result_location",
                            "url": "https://a.test", "title": "A", "encrypted_index": "E" }),
                        ),
                        cite(
                            "bedrock",
                            json!({ "title": "B",
                            "location": { "web": { "url": "https://b.test" } } }),
                        ),
                        cite(
                            "anthropic",
                            json!({ "type": "char_location", "cited_text": "w",
                            "document_index": 0, "start_char_index": 0, "end_char_index": 1 }),
                        ),
                    ],
                ),
            ],
        );
        let mut resp = ChatResponse::new(m, FinishReason::Stop);
        resp.logprobs = vec![token("Héllo", None), token(" world", Some(vec![32]))];
        resp.usage.cache_write_tokens = Some(7);
        resp.usage.service_tier = Some("flex".into());
        let mut skipped = Unrendered::default();
        let out = to_chat_completion(&resp, &mut skipped);
        let msg = &out["choices"][0]["message"];
        assert_eq!(msg["content"], "Héllo world");
        assert_eq!(
            msg["annotations"],
            json!([
                { "type": "url_citation", "url_citation": { "start_index": 6, "end_index": 11,
                    "url": "https://a.test", "title": "A" } },
                { "type": "url_citation", "url_citation": { "start_index": 6, "end_index": 11,
                    "url": "https://b.test", "title": "B" } },
            ])
        );
        // The document passage has no Chat form.
        assert_eq!(skipped.citations, 1);
        let lp = &out["choices"][0]["logprobs"];
        assert_eq!(lp["content"][0]["token"], "Héllo");
        assert_eq!(lp["content"][0]["bytes"], Value::Null);
        assert_eq!(lp["content"][1]["bytes"], json!([32]));
        assert_eq!(lp["content"][1]["top_logprobs"][0]["token"], "x");
        assert_eq!(
            out["usage"]["prompt_tokens_details"]["cache_write_tokens"],
            7
        );
        assert_eq!(out["service_tier"], "flex");
        assert!(out["created"].as_u64().unwrap() > 0);
    }

    #[test]
    fn a_marked_refusal_goes_in_refusal_and_an_unmarked_one_reads_as_filtered() {
        let m = Message::new(Role::Assistant, vec![ContentBlock::text("I can't.")]);
        let mut resp = ChatResponse::new(m.clone(), FinishReason::Refusal);
        resp.meta.stop_details = Some(json!({ "type": "refusal", "refusal": "I can't." }));
        let out = to_chat_completion(&resp, &mut Unrendered::default());
        let msg = &out["choices"][0]["message"];
        assert_eq!(msg["content"], Value::Null);
        assert_eq!(msg["refusal"], "I can't.");
        assert_eq!(out["choices"][0]["finish_reason"], "stop");

        let mut resp = ChatResponse::new(m, FinishReason::Refusal);
        resp.meta.stop_details = Some(json!({ "type": "refusal", "category": "cyber" }));
        let out = to_chat_completion(&resp, &mut Unrendered::default());
        assert_eq!(out["choices"][0]["message"]["content"], "I can't.");
        assert!(out["choices"][0]["message"].get("refusal").is_none());
        assert_eq!(out["choices"][0]["finish_reason"], "content_filter");
    }

    #[test]
    fn logprobs_are_asked_for_and_an_earlier_answers_citations_and_refusal_go_back() {
        let req = to_chat_request(&json!({ "model": "m", "logprobs": true, "top_logprobs": 3,
            "messages": [{ "role": "user", "content": "x" }] }))
        .unwrap();
        assert_eq!(req.logprobs.unwrap().top_logprobs, 3);
        let req = to_chat_request(&json!({ "model": "m", "logprobs": false,
            "messages": [{ "role": "user", "content": "x" }] }))
        .unwrap();
        assert!(req.logprobs.is_none());
        let e = to_chat_request(&json!({ "model": "m", "top_logprobs": 2,
            "messages": [{ "role": "user", "content": "x" }] }))
        .unwrap_err();
        assert!(e.contains("top_logprobs"), "{e}");

        let ann = json!({ "type": "url_citation", "url_citation": { "start_index": 0,
            "end_index": 2, "url": "https://a.test", "title": "A" } });
        let req = to_chat_request(&json!({ "model": "m", "messages": [
            { "role": "user", "content": "x" },
            { "role": "assistant", "content": "hi", "annotations": [ann] },
            { "role": "assistant", "content": null, "refusal": "No." } ] }))
        .unwrap();
        let ContentBlock::Text { citations, .. } = &req.messages[1].content[0] else {
            panic!()
        };
        assert_eq!(citations[0].protocol, "openai_chat");
        assert_eq!(citations[0].to_wire(), ann);
        assert!(matches!(&req.messages[2].content[..],
            [ContentBlock::Text { text, .. }] if text == "No."));
        let e = to_chat_request(&json!({ "model": "m", "messages": [
            { "role": "user", "content": "x", "refusal": "No." } ] }))
        .unwrap_err();
        assert!(e.contains("refusal"), "{e}");
    }
}
