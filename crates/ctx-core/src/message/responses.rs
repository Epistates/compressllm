//! OpenAI Responses `input` items in the message model.
//!
//! The Responses API takes a flat list of items, not messages. This module reads that list into
//! [`Message`]s and writes the same JSON back.
//!
//! - A `message` item with the role user, system or developer is one message. Its content parts
//!   are `input_text` and `input_image`; `input_file` and anything else stay opaque.
//! - A `function_call_output` or `custom_tool_call_output` item is one tool message holding one
//!   [`Part::ToolResult`]. Any other `*_output` item, and `mcp_approval_response`, is a tool
//!   message with an opaque part.
//! - Everything the model produced is one assistant message per run of consecutive items: a
//!   `reasoning` item is a [`Part::Thinking`] (its `encrypted_content` is the signature), a
//!   `function_call` or `custom_tool_call` is a [`Part::ToolUse`], and any other item (an
//!   assistant `message`, a `compaction`, a server tool call, an `item_reference`) is an opaque
//!   part holding the item exactly. A reasoning item must stay with the items that follow it, so
//!   a run is kept or folded as one message.
//!
//! State the proxy cannot see (`previous_response_id`, `conversation`) is not part of `input`.
//! The proxy forwards such a request untouched.

use serde_json::{Map, Value, json};

use super::{
    ContentShape, Extra, ImageSource, Message, MessageError, Part, Role, Transcript, bad,
    extra_without, parse_data_url, render_content, str_of,
};

impl Transcript {
    /// Reads `instructions` and `input` of an OpenAI Responses request body.
    pub fn from_openai_responses(body: &Value) -> Result<Self, MessageError> {
        let obj = body
            .as_object()
            .ok_or_else(|| MessageError("request is not an object".into()))?;
        let (system, system_shape) = match obj.get("instructions") {
            None => (Vec::new(), ContentShape::Absent),
            Some(Value::Null) => (Vec::new(), ContentShape::Null),
            Some(Value::String(s)) => (vec![Part::text(s.clone())], ContentShape::String),
            Some(_) => return bad("instructions is not a string"),
        };
        let (messages, bare_input) = match obj.get("input") {
            Some(Value::String(s)) => (vec![Message::text(Role::User, s.clone())], true),
            Some(Value::Array(items)) => (messages_from_items(items)?, false),
            _ => return bad("input is neither a string nor an array"),
        };
        Ok(Self {
            system,
            system_shape,
            messages,
            bare_input,
        })
    }

    /// The `instructions` and `input` of an OpenAI Responses request.
    pub fn to_openai_responses(&self) -> (Option<Value>, Value) {
        let instructions = if self.system.is_empty() && self.system_shape == ContentShape::Absent {
            None
        } else {
            Some(render_content(
                &self.system,
                self.system_shape,
                responses_part_json,
            ))
        };
        let input = match self.messages.as_slice() {
            [m] if self.bare_input && m.role == Role::User && m.extra.is_empty() => {
                match render_content(&m.parts, m.shape, responses_part_json) {
                    s @ Value::String(_) => s,
                    _ => Value::Array(self.items()),
                }
            }
            _ => Value::Array(self.items()),
        };
        (instructions, input)
    }

    fn items(&self) -> Vec<Value> {
        self.messages
            .iter()
            .flat_map(message_to_responses)
            .collect()
    }
}

fn messages_from_items(items: &[Value]) -> Result<Vec<Message>, MessageError> {
    let mut out = Vec::new();
    let mut run: Vec<Part> = Vec::new();
    fn flush(run: &mut Vec<Part>, out: &mut Vec<Message>) {
        if !run.is_empty() {
            out.push(Message {
                role: Role::Assistant,
                parts: std::mem::take(run),
                shape: ContentShape::Array,
                extra: Extra::new(),
            });
        }
    }
    for item in items {
        let Some(obj) = item.as_object() else {
            run.push(Part::Opaque(item.clone()));
            continue;
        };
        let ty = str_of(obj, "type").unwrap_or(if obj.contains_key("role") {
            "message"
        } else {
            ""
        });
        match ty {
            "message" => {
                let role = match str_of(obj, "role") {
                    Some("user") => Role::User,
                    Some("system") => Role::System,
                    Some("developer") => Role::Developer,
                    // An assistant message, or a role this model does not know.
                    _ => {
                        run.push(Part::Opaque(item.clone()));
                        continue;
                    }
                };
                flush(&mut run, &mut out);
                let (parts, shape) = responses_content(obj.get("content"))?;
                out.push(Message {
                    role,
                    parts,
                    shape,
                    extra: extra_without(obj, &["role", "content"]),
                });
            }
            "function_call_output" | "custom_tool_call_output" => {
                flush(&mut run, &mut out);
                out.push(tool_message(item, obj, ty)?);
            }
            t if t.ends_with("_output") || t == "mcp_approval_response" => {
                flush(&mut run, &mut out);
                out.push(opaque_tool_message(item));
            }
            "reasoning" => run.push(reasoning_part(obj)),
            "function_call" | "custom_tool_call" => run.push(tool_use_part(item, obj, ty)),
            _ => run.push(Part::Opaque(item.clone())),
        }
    }
    flush(&mut run, &mut out);
    Ok(out)
}

fn opaque_tool_message(item: &Value) -> Message {
    Message {
        role: Role::Tool,
        parts: vec![Part::Opaque(item.clone())],
        shape: ContentShape::Array,
        extra: Extra::new(),
    }
}

fn tool_message(item: &Value, obj: &Map<String, Value>, ty: &str) -> Result<Message, MessageError> {
    let Some(call_id) = str_of(obj, "call_id") else {
        return Ok(opaque_tool_message(item));
    };
    let (content, shape) = match obj.get("output") {
        None | Some(Value::String(_) | Value::Array(_) | Value::Null) => {
            responses_content(obj.get("output"))?
        }
        Some(_) => return Ok(opaque_tool_message(item)),
    };
    let mut extra = extra_without(obj, &["call_id", "output", "type"]);
    if ty != "function_call_output" {
        extra.insert("type".into(), json!(ty));
    }
    Ok(Message {
        role: Role::Tool,
        parts: vec![Part::ToolResult {
            tool_use_id: call_id.to_owned(),
            content,
            shape,
            is_error: None,
            cache_control: None,
            extra,
        }],
        shape: ContentShape::Array,
        extra: Extra::new(),
    })
}

fn reasoning_part(obj: &Map<String, Value>) -> Part {
    let text = obj
        .get("summary")
        .and_then(Value::as_array)
        .map(|s| {
            s.iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    let signature = str_of(obj, "encrypted_content").map(ToOwned::to_owned);
    let mut extra = extra_without(obj, &["type", "encrypted_content"]);
    if signature.is_none() {
        // A `null` or other non-string value is kept as it was.
        if let Some(v) = obj.get("encrypted_content") {
            extra.insert("encrypted_content".into(), v.clone());
        }
    }
    Part::Thinking {
        text,
        signature,
        redacted_data: None,
        extra,
    }
}

fn tool_use_part(item: &Value, obj: &Map<String, Value>, ty: &str) -> Part {
    let args_key = if ty == "function_call" {
        "arguments"
    } else {
        "input"
    };
    let (Some(id), Some(name), Some(args)) = (
        str_of(obj, "call_id"),
        str_of(obj, "name"),
        str_of(obj, args_key),
    ) else {
        return Part::Opaque(item.clone());
    };
    let input = if ty == "function_call" {
        serde_json::from_str(args).unwrap_or_else(|_| json!(args))
    } else {
        json!(args)
    };
    let mut extra = extra_without(obj, &["call_id", "name", args_key, "type"]);
    if ty != "function_call" {
        extra.insert("type".into(), json!(ty));
    }
    Part::ToolUse {
        id: id.to_owned(),
        name: name.to_owned(),
        input,
        raw_input: Some(args.to_owned()),
        cache_control: None,
        extra,
    }
}

fn responses_content(v: Option<&Value>) -> Result<(Vec<Part>, ContentShape), MessageError> {
    Ok(match v {
        None => (Vec::new(), ContentShape::Absent),
        Some(Value::Null) => (Vec::new(), ContentShape::Null),
        Some(Value::String(s)) => (vec![Part::text(s.clone())], ContentShape::String),
        Some(Value::Array(a)) => (a.iter().map(responses_part).collect(), ContentShape::Array),
        Some(_) => return bad("content is neither a string, an array nor null"),
    })
}

fn responses_part(v: &Value) -> Part {
    let Some(obj) = v.as_object() else {
        return Part::Opaque(v.clone());
    };
    match str_of(obj, "type") {
        Some("input_text") => {
            let Some(text) = str_of(obj, "text") else {
                return Part::Opaque(v.clone());
            };
            Part::Text {
                text: text.to_owned(),
                cache_control: None,
                // The part keeps its `type` and any other key (`prompt_cache_breakpoint`).
                extra: extra_without(obj, &["text"]),
            }
        }
        Some("input_image") if !obj.contains_key("file_id") => {
            let Some(url) = str_of(obj, "image_url") else {
                return Part::Opaque(v.clone());
            };
            if obj.get("detail").is_some_and(|d| !d.is_string()) {
                return Part::Opaque(v.clone());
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
                detail: str_of(obj, "detail").map(ToOwned::to_owned),
                cache_control: None,
                extra: extra_without(obj, &["type", "image_url", "detail"]),
            }
        }
        _ => Part::Opaque(v.clone()),
    }
}

fn responses_part_json(p: &Part) -> Value {
    match p {
        Part::Text { text, extra, .. } => {
            let mut obj = extra.clone();
            obj.entry("type").or_insert_with(|| json!("input_text"));
            obj.insert("text".into(), json!(text));
            Value::Object(obj)
        }
        Part::Image {
            source,
            detail,
            extra,
            ..
        } => {
            let url = match source {
                ImageSource::Base64 { media_type, data } => {
                    format!("data:{media_type};base64,{data}")
                }
                ImageSource::Url { url } => url.clone(),
                ImageSource::Other(v) => return v.clone(),
            };
            let mut obj = extra.clone();
            obj.insert("type".into(), json!("input_image"));
            obj.insert("image_url".into(), json!(url));
            if let Some(d) = detail {
                obj.insert("detail".into(), json!(d));
            }
            Value::Object(obj)
        }
        Part::Opaque(v) => v.clone(),
        // Calls, results and reasoning are items of their own, never content parts.
        other => item_json(other),
    }
}

/// The item one part stands for.
fn item_json(p: &Part) -> Value {
    match p {
        Part::Thinking {
            signature, extra, ..
        } => {
            let mut obj = extra.clone();
            obj.insert("type".into(), json!("reasoning"));
            if let Some(s) = signature {
                obj.insert("encrypted_content".into(), json!(s));
            }
            Value::Object(obj)
        }
        Part::ToolUse {
            id,
            name,
            input,
            raw_input,
            extra,
            ..
        } => {
            let custom = str_of(extra, "type") == Some("custom_tool_call");
            let mut obj = extra.clone();
            obj.entry("type").or_insert_with(|| json!("function_call"));
            obj.insert("call_id".into(), json!(id));
            obj.insert("name".into(), json!(name));
            let args = raw_input.clone().unwrap_or_else(|| match input {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            });
            obj.insert(
                if custom { "input" } else { "arguments" }.into(),
                json!(args),
            );
            Value::Object(obj)
        }
        Part::ToolResult {
            tool_use_id,
            content,
            shape,
            extra,
            ..
        } => {
            let mut obj = extra.clone();
            obj.entry("type")
                .or_insert_with(|| json!("function_call_output"));
            obj.insert("call_id".into(), json!(tool_use_id));
            match render_content(content, *shape, responses_part_json) {
                Value::Null if *shape == ContentShape::Absent => {}
                v => {
                    obj.insert("output".into(), v);
                }
            }
            Value::Object(obj)
        }
        Part::Opaque(v) => v.clone(),
        // Text and images in an assistant message become an assistant `message` item.
        other => json!({
            "type": "message",
            "role": "assistant",
            "content": [responses_part_json(other)],
        }),
    }
}

/// Writes one message as the Responses items it stands for. An assistant message is a run of
/// items, a tool message is one item, and any other message is one `message` item.
pub fn message_to_responses(m: &Message) -> Vec<Value> {
    match m.role {
        Role::Assistant | Role::Tool => m.parts.iter().map(item_json).collect(),
        Role::User | Role::System | Role::Developer => {
            let mut obj = m.extra.clone();
            obj.insert(
                "role".into(),
                json!(match m.role {
                    Role::System => "system",
                    Role::Developer => "developer",
                    _ => "user",
                }),
            );
            match render_content(&m.parts, m.shape, responses_part_json) {
                Value::Null if m.shape == ContentShape::Absent => {}
                v => {
                    obj.insert("content".into(), v);
                }
            }
            vec![Value::Object(obj)]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::tool_groups;

    fn roundtrip(body: &Value) -> Transcript {
        let t = Transcript::from_openai_responses(body).expect("readable");
        let (instructions, input) = t.to_openai_responses();
        assert_eq!(&input, &body["input"]);
        assert_eq!(instructions.as_ref(), body.get("instructions"));
        t
    }

    fn agent_turn() -> Value {
        json!({
            "model": "gpt-5",
            "instructions": "You are a coding agent.",
            "input": [
                { "type": "message", "role": "developer", "content": "Be brief." },
                { "role": "user", "content": [
                    { "type": "input_text", "text": "look at this", "prompt_cache_breakpoint": { "ttl": "5m" } },
                    { "type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo=", "detail": "high" },
                    { "type": "input_image", "image_url": "https://example.com/a.png" },
                    { "type": "input_image", "file_id": "file-abc", "detail": "auto" },
                    { "type": "input_file", "filename": "a.pdf", "file_data": "data:application/pdf;base64,JVBERi0=" }
                ]},
                { "type": "reasoning", "id": "rs_01", "summary": [{ "type": "summary_text", "text": "Plan the read." }],
                  "encrypted_content": "gAAAAABo+/Zq==\u{200b}Zz" },
                { "type": "reasoning", "id": "rs_02", "summary": [], "encrypted_content": null },
                { "type": "message", "id": "msg_01", "status": "completed", "role": "assistant",
                  "content": [{ "type": "output_text", "text": "Reading.", "annotations": [], "logprobs": [] }] },
                { "type": "function_call", "id": "fc_01", "call_id": "call_a", "name": "read",
                  "arguments": "{\"path\": \"a.rs\",\"n\":1.50}", "status": "completed" },
                { "type": "function_call", "call_id": "call_b", "name": "read", "arguments": "{}" },
                { "type": "function_call_output", "call_id": "call_a", "output": "fn a() {}" },
                { "type": "function_call_output", "call_id": "call_b", "output": [
                    { "type": "input_text", "text": "fn b() {}" },
                    { "type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo=" }
                ]},
                { "type": "custom_tool_call", "call_id": "call_c", "name": "apply_patch", "input": "*** Begin Patch" },
                { "type": "custom_tool_call_output", "call_id": "call_c", "output": "done" },
                { "type": "computer_call", "id": "cu_1", "call_id": "call_d", "action": { "type": "screenshot" }, "pending_safety_checks": [] },
                { "type": "computer_call_output", "call_id": "call_d",
                  "output": { "type": "computer_screenshot", "image_url": "https://example.com/s.png" } },
                { "type": "web_search_call", "id": "ws_1", "status": "completed", "action": { "type": "search", "query": "q" } },
                { "type": "compaction", "id": "cmp_1", "encrypted_content": "opaque==" },
                { "type": "message", "role": "assistant", "content": [{ "type": "refusal", "refusal": "no" }] },
                { "type": "some_future_item", "payload": { "x": [1, 2] } },
                { "role": "user", "content": "thanks" }
            ]
        })
    }

    #[test]
    fn a_realistic_agent_request_round_trips_item_for_item() {
        roundtrip(&agent_turn());
    }

    #[test]
    fn a_bare_string_input_and_an_empty_list_round_trip() {
        roundtrip(&json!({ "input": "hello" }));
        let t = roundtrip(&json!({ "input": [] }));
        assert!(t.messages.is_empty());
        roundtrip(&json!({ "input": [{ "role": "user", "content": "hello" }] }));
    }

    #[test]
    fn a_bare_string_and_a_one_item_list_stay_different() {
        let a = Transcript::from_openai_responses(&json!({ "input": "x" })).unwrap();
        let b = Transcript::from_openai_responses(
            &json!({ "input": [{ "role": "user", "content": "x" }] }),
        )
        .unwrap();
        assert!(a.bare_input && !b.bare_input);
        assert_ne!(a.to_openai_responses().1, b.to_openai_responses().1);
    }

    #[test]
    fn items_read_into_the_roles_and_parts_the_planner_needs() {
        let t = Transcript::from_openai_responses(&agent_turn()).unwrap();
        let roles: Vec<Role> = t.messages.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            [
                Role::Developer,
                Role::User,
                // reasoning, reasoning, assistant message, two calls
                Role::Assistant,
                Role::Tool,
                Role::Tool,
                // custom call
                Role::Assistant,
                Role::Tool,
                // computer call
                Role::Assistant,
                Role::Tool,
                // web search, compaction, refusal, future item
                Role::Assistant,
                Role::User,
            ]
        );
        let run = &t.messages[2];
        assert!(run.has_thinking(), "reasoning is a thinking part");
        assert!(matches!(
            &run.parts[0],
            Part::Thinking { signature: Some(s), text, .. }
                if s == "gAAAAABo+/Zq==\u{200b}Zz" && text == "Plan the read."
        ));
        assert!(
            matches!(&run.parts[2], Part::Opaque(_)),
            "assistant text is kept whole"
        );
        assert_eq!(run.tool_use_ids().collect::<Vec<_>>(), ["call_a", "call_b"]);
        assert!(t.messages[1].is_prompt());
        assert!(!t.messages[3].is_prompt(), "a tool output starts no turn");
        assert!(
            matches!(&t.messages[1].parts[1], Part::Image { detail: Some(d), .. } if d == "high")
        );
    }

    #[test]
    fn calls_stay_with_their_outputs_including_provider_specific_ones() {
        let t = Transcript::from_openai_responses(&agent_turn()).unwrap();
        let groups = tool_groups(&t.messages);
        // The run with both function calls and the two outputs.
        assert_eq!(groups.members_of(2), [2, 3, 4]);
        assert_eq!(groups.members_of(5), [5, 6], "custom tool call");
        assert_eq!(groups.members_of(7), [7, 8], "computer call and its output");
    }

    #[test]
    fn a_reasoning_item_stays_in_the_message_of_the_items_after_it() {
        let t = Transcript::from_openai_responses(&json!({ "input": [
            { "role": "user", "content": "go" },
            { "type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "E1" },
            { "type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}" }
        ]}))
        .unwrap();
        assert_eq!(t.messages.len(), 2);
        assert!(t.messages[1].has_thinking() && t.messages[1].tool_use_ids().count() == 1);
    }

    #[test]
    fn an_edited_user_message_keeps_its_item_keys() {
        let mut t = Transcript::from_openai_responses(&json!({ "input": [
            { "type": "message", "id": "m1", "role": "user", "content": "old" }
        ]}))
        .unwrap();
        if let Part::Text { text, .. } = &mut t.messages[0].parts[0] {
            *text = "new".into();
        }
        assert_eq!(
            t.to_openai_responses().1,
            json!([{ "type": "message", "id": "m1", "role": "user", "content": "new" }])
        );
    }

    #[test]
    fn a_tool_output_with_a_new_text_stays_a_function_call_output() {
        let mut t = Transcript::from_openai_responses(&json!({ "input": [
            { "type": "function_call_output", "id": "fco_1", "call_id": "c1",
              "output": [{ "type": "input_text", "text": "old" }] }
        ]}))
        .unwrap();
        if let Part::ToolResult { content, shape, .. } = &mut t.messages[0].parts[0] {
            *content = vec![Part::text("stub")];
            *shape = ContentShape::String;
        }
        assert_eq!(
            t.to_openai_responses().1,
            json!([{ "type": "function_call_output", "id": "fco_1", "call_id": "c1", "output": "stub" }])
        );
    }

    #[test]
    fn input_that_is_neither_a_string_nor_a_list_is_unreadable() {
        assert!(Transcript::from_openai_responses(&json!({ "input": 3 })).is_err());
        assert!(Transcript::from_openai_responses(&json!({})).is_err());
    }
}
