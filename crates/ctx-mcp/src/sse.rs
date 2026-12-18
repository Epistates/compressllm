//! Server-sent-event handling for the proxy: reading an upstream stream as it passes through, and
//! building a stream from a complete response for upstreams that cannot stream.

use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::conversation::{
    Dialect, anthropic_assistant_text, chat_assistant_text, response_assistant_text,
    responses_assistant_text,
};

/// Largest single line kept while reading a stream. Longer lines are dropped, not buffered.
const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;

/// What the proxy learned from a finished stream.
#[derive(Debug, Default)]
pub(crate) struct StreamSummary {
    /// The assistant turn in the same text form the request parser produces.
    pub assistant_text: Option<String>,
    /// The merged `usage` object, if the stream carried one.
    pub usage: Option<Value>,
}

#[derive(Debug)]
enum AnthropicBlock {
    Text(String),
    Tool {
        id: String,
        name: String,
        json: String,
    },
    Other,
}

#[derive(Debug, Default)]
struct ChatCall {
    id: String,
    name: String,
    arguments: String,
}

/// Reads an SSE stream as its bytes pass by, without changing them, and collects the assistant
/// turn and token usage.
#[derive(Debug)]
pub(crate) struct SseAccumulator {
    dialect: Dialect,
    line: Vec<u8>,
    overflowed: bool,
    data: Vec<String>,
    usage: Option<Value>,
    blocks: BTreeMap<u64, AnthropicBlock>,
    chat_text: String,
    chat_refusal: String,
    chat_calls: BTreeMap<u64, ChatCall>,
    resp_text: String,
    resp_items: Vec<Value>,
    resp_completed: Option<Value>,
}

impl SseAccumulator {
    pub(crate) fn new(dialect: Dialect) -> Self {
        Self {
            dialect,
            line: Vec::new(),
            overflowed: false,
            data: Vec::new(),
            usage: None,
            blocks: BTreeMap::new(),
            chat_text: String::new(),
            chat_refusal: String::new(),
            chat_calls: BTreeMap::new(),
            resp_text: String::new(),
            resp_items: Vec::new(),
            resp_completed: None,
        }
    }

    pub(crate) fn push(&mut self, chunk: &[u8]) {
        for &b in chunk {
            if b == b'\n' {
                if self.overflowed {
                    self.overflowed = false;
                } else {
                    let mut line = std::mem::take(&mut self.line);
                    if line.last() == Some(&b'\r') {
                        line.pop();
                    }
                    self.handle_line(&line);
                }
                self.line.clear();
            } else if !self.overflowed {
                if self.line.len() >= MAX_LINE_BYTES {
                    self.overflowed = true;
                    self.line.clear();
                } else {
                    self.line.push(b);
                }
            }
        }
    }

    fn handle_line(&mut self, line: &[u8]) {
        if line.is_empty() {
            self.dispatch();
        } else if let Some(rest) = line.strip_prefix(b"data:") {
            let rest = rest.strip_prefix(b" ").unwrap_or(rest);
            self.data.push(String::from_utf8_lossy(rest).into_owned());
        }
    }

    fn dispatch(&mut self) {
        if self.data.is_empty() {
            return;
        }
        let payload = self.data.join("\n");
        self.data.clear();
        if payload.trim() == "[DONE]" {
            return;
        }
        if let Ok(event) = serde_json::from_str::<Value>(&payload) {
            self.handle_event(&event);
        }
    }

    fn merge_usage(&mut self, usage: &Value) {
        let Some(new) = usage.as_object() else {
            return;
        };
        let cur = self.usage.get_or_insert_with(|| json!({}));
        if let Some(obj) = cur.as_object_mut() {
            for (k, v) in new {
                if !v.is_null() {
                    obj.insert(k.clone(), v.clone());
                }
            }
        }
    }

    fn handle_event(&mut self, ev: &Value) {
        match self.dialect {
            Dialect::AnthropicMessages => self.handle_anthropic(ev),
            Dialect::OpenAiChat => self.handle_chat(ev),
            Dialect::OpenAiResponses => self.handle_responses(ev),
        }
    }

    fn handle_anthropic(&mut self, ev: &Value) {
        match ev.get("type").and_then(Value::as_str) {
            Some("message_start") => {
                if let Some(u) = ev.get("message").and_then(|m| m.get("usage")) {
                    self.merge_usage(u);
                }
            }
            Some("content_block_start") => {
                let idx = ev.get("index").and_then(Value::as_u64).unwrap_or(0);
                let blk = ev.get("content_block");
                let ty = blk
                    .and_then(|b| b.get("type"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let text_of = |k: &str| {
                    blk.and_then(|b| b.get(k))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned()
                };
                let block = match ty {
                    "text" => AnthropicBlock::Text(text_of("text")),
                    "tool_use" | "server_tool_use" => AnthropicBlock::Tool {
                        id: text_of("id"),
                        name: text_of("name"),
                        json: String::new(),
                    },
                    _ => AnthropicBlock::Other,
                };
                self.blocks.insert(idx, block);
            }
            Some("content_block_delta") => {
                let idx = ev.get("index").and_then(Value::as_u64).unwrap_or(0);
                let delta = ev.get("delta");
                match (self.blocks.get_mut(&idx), delta) {
                    (Some(AnthropicBlock::Text(t)), Some(d)) => {
                        if let Some(s) = d.get("text").and_then(Value::as_str) {
                            t.push_str(s);
                        }
                    }
                    (Some(AnthropicBlock::Tool { json, .. }), Some(d)) => {
                        if let Some(s) = d.get("partial_json").and_then(Value::as_str) {
                            json.push_str(s);
                        }
                    }
                    _ => {}
                }
            }
            Some("message_delta") => {
                if let Some(u) = ev.get("usage") {
                    self.merge_usage(u);
                }
            }
            _ => {}
        }
    }

    fn handle_chat(&mut self, ev: &Value) {
        if let Some(u) = ev.get("usage") {
            self.merge_usage(u);
        }
        let Some(delta) = ev
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .and_then(|c| c.get("delta"))
        else {
            return;
        };
        if let Some(s) = delta.get("content").and_then(Value::as_str) {
            self.chat_text.push_str(s);
        }
        if let Some(s) = delta.get("refusal").and_then(Value::as_str) {
            self.chat_refusal.push_str(s);
        }
        if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
            for call in calls {
                let idx = call.get("index").and_then(Value::as_u64).unwrap_or(0);
                let entry = self.chat_calls.entry(idx).or_default();
                if let Some(id) = call.get("id").and_then(Value::as_str) {
                    entry.id = id.to_owned();
                }
                if let Some(f) = call.get("function") {
                    if let Some(n) = f.get("name").and_then(Value::as_str) {
                        entry.name.push_str(n);
                    }
                    if let Some(a) = f.get("arguments").and_then(Value::as_str) {
                        entry.arguments.push_str(a);
                    }
                }
            }
        }
    }

    fn handle_responses(&mut self, ev: &Value) {
        match ev.get("type").and_then(Value::as_str) {
            Some("response.output_text.delta") => {
                if let Some(s) = ev.get("delta").and_then(Value::as_str) {
                    self.resp_text.push_str(s);
                }
            }
            Some("response.output_item.done") => {
                if let Some(item) = ev.get("item") {
                    self.resp_items.push(item.clone());
                }
            }
            Some("response.completed" | "response.incomplete") => {
                if let Some(resp) = ev.get("response") {
                    if let Some(u) = resp.get("usage") {
                        self.merge_usage(u);
                    }
                    self.resp_completed = Some(resp.clone());
                }
            }
            _ => {}
        }
    }

    pub(crate) fn finish(mut self) -> StreamSummary {
        // A stream that ends without a trailing blank line still carries a last event.
        if !self.line.is_empty() && !self.overflowed {
            let line = std::mem::take(&mut self.line);
            self.handle_line(&line);
        }
        self.dispatch();
        let assistant_text = match self.dialect {
            Dialect::AnthropicMessages => {
                let blocks: Vec<Value> = self
                    .blocks
                    .values()
                    .filter_map(|b| match b {
                        AnthropicBlock::Text(t) => Some(json!({"type": "text", "text": t})),
                        AnthropicBlock::Tool { id, name, json } => {
                            let input = if json.trim().is_empty() {
                                json!({})
                            } else {
                                serde_json::from_str(json).unwrap_or_else(|_| json!({}))
                            };
                            Some(
                                json!({"type": "tool_use", "id": id, "name": name, "input": input}),
                            )
                        }
                        AnthropicBlock::Other => None,
                    })
                    .collect();
                anthropic_assistant_text(&blocks)
            }
            Dialect::OpenAiChat => {
                let calls: Vec<Value> = self
                    .chat_calls
                    .values()
                    .map(|c| {
                        json!({
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": c.arguments}
                        })
                    })
                    .collect();
                let mut msg = json!({"content": self.chat_text, "refusal": self.chat_refusal});
                if !calls.is_empty() {
                    msg["tool_calls"] = Value::Array(calls);
                }
                chat_assistant_text(&msg)
            }
            Dialect::OpenAiResponses => self
                .resp_completed
                .as_ref()
                .and_then(|r| response_assistant_text(Dialect::OpenAiResponses, r))
                .or_else(|| responses_assistant_text(&self.resp_items))
                .or_else(|| {
                    if self.resp_text.is_empty() {
                        None
                    } else {
                        Some(self.resp_text.clone())
                    }
                }),
        };
        StreamSummary {
            assistant_text,
            usage: self.usage,
        }
    }
}

/// The event sequence OpenAI Responses streams for `body`, a complete response: the response
/// opens, each output item is added, filled and done in order, and the response completes (or
/// ends incomplete). Text comes as one delta per part, with that part's log probabilities, and
/// each annotation as its own `response.output_text.annotation.added` event. Items other than
/// messages and function calls are added and done whole.
fn responses_frames(body: &Value) -> Vec<String> {
    let mut frames = Vec::new();
    let mut seq = 0u64;
    let mut emit = |ty: &str, mut ev: Value| {
        ev["type"] = json!(ty);
        ev["sequence_number"] = json!(seq);
        seq += 1;
        frames.push(format!("event: {ty}\ndata: {ev}\n\n"));
    };
    let mut opened = body.clone();
    opened["status"] = json!("in_progress");
    opened["output"] = json!([]);
    opened["usage"] = Value::Null;
    opened["output_text"] = json!("");
    emit("response.created", json!({ "response": opened }));
    emit("response.in_progress", json!({ "response": opened }));

    let items = body
        .get("output")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    for (oi, item) in items.iter().enumerate() {
        let item_id = item.get("id").cloned().unwrap_or(Value::Null);
        match item.get("type").and_then(Value::as_str) {
            Some("message") => {
                let mut added = item.clone();
                added["status"] = json!("in_progress");
                added["content"] = json!([]);
                emit(
                    "response.output_item.added",
                    json!({ "output_index": oi, "item": added }),
                );
                let parts = item
                    .get("content")
                    .and_then(Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                for (ci, part) in parts.iter().enumerate() {
                    let at = json!({ "item_id": item_id, "output_index": oi, "content_index": ci });
                    let with = |extra: Value| {
                        let mut ev = at.clone();
                        for (k, v) in extra.as_object().into_iter().flatten() {
                            ev[k] = v.clone();
                        }
                        ev
                    };
                    if part.get("type").and_then(Value::as_str) == Some("refusal") {
                        let refusal = part.get("refusal").cloned().unwrap_or(json!(""));
                        emit(
                            "response.content_part.added",
                            with(json!({ "part": { "type": "refusal", "refusal": "" } })),
                        );
                        emit("response.refusal.delta", with(json!({ "delta": refusal })));
                        emit("response.refusal.done", with(json!({ "refusal": refusal })));
                    } else {
                        let text = part.get("text").cloned().unwrap_or(json!(""));
                        let logprobs = part.get("logprobs").cloned().unwrap_or(json!([]));
                        emit(
                            "response.content_part.added",
                            with(json!({ "part": { "type": "output_text", "text": "",
                                "annotations": [], "logprobs": [] } })),
                        );
                        emit(
                            "response.output_text.delta",
                            with(json!({ "delta": text, "logprobs": logprobs })),
                        );
                        let annotations = part
                            .get("annotations")
                            .and_then(Value::as_array)
                            .map(Vec::as_slice)
                            .unwrap_or_default();
                        for (ai, a) in annotations.iter().enumerate() {
                            emit(
                                "response.output_text.annotation.added",
                                with(json!({ "annotation_index": ai, "annotation": a })),
                            );
                        }
                        emit(
                            "response.output_text.done",
                            with(json!({ "text": text, "logprobs": logprobs })),
                        );
                    }
                    emit("response.content_part.done", with(json!({ "part": part })));
                }
            }
            Some("function_call") => {
                let mut added = item.clone();
                added["status"] = json!("in_progress");
                added["arguments"] = json!("");
                emit(
                    "response.output_item.added",
                    json!({ "output_index": oi, "item": added }),
                );
                let args = item.get("arguments").cloned().unwrap_or(json!(""));
                emit(
                    "response.function_call_arguments.delta",
                    json!({ "item_id": item_id, "output_index": oi, "delta": args }),
                );
                emit(
                    "response.function_call_arguments.done",
                    json!({ "item_id": item_id, "output_index": oi, "arguments": args }),
                );
            }
            _ => emit(
                "response.output_item.added",
                json!({ "output_index": oi, "item": item }),
            ),
        }
        emit(
            "response.output_item.done",
            json!({ "output_index": oi, "item": item }),
        );
    }
    let end = match body.get("status").and_then(Value::as_str) {
        Some("incomplete") => "response.incomplete",
        Some("failed") => "response.failed",
        _ => "response.completed",
    };
    emit(end, json!({ "response": body }));
    frames
}

/// Builds SSE frames from a complete response. Only for upstreams that cannot stream; the
/// frames are not incremental.
pub fn synthesized_sse_frames(dialect: Dialect, body: &Value) -> Vec<String> {
    let mut frames = Vec::new();
    match dialect {
        Dialect::AnthropicMessages => {
            let id = body
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("msg_stream");
            let model = body
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("claude");
            let start = json!({
                "type": "message_start",
                "message": {
                    "id": id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "usage": body.get("usage").cloned().unwrap_or_else(|| json!({}))
                }
            });
            frames.push(format!("event: message_start\ndata: {start}\n\n"));

            if let Some(blocks) = body.get("content").and_then(Value::as_array) {
                for (idx, blk) in blocks.iter().enumerate() {
                    let ty = blk.get("type").and_then(Value::as_str).unwrap_or("text");
                    if ty == "tool_use" {
                        let start_blk = json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": blk.get("id").cloned().unwrap_or(json!("call")),
                                "name": blk.get("name").cloned().unwrap_or(json!("tool")),
                                "input": {}
                            }
                        });
                        frames.push(format!("event: content_block_start\ndata: {start_blk}\n\n"));
                        let input_str = blk
                            .get("input")
                            .map(|v| serde_json::to_string(v).unwrap_or_default())
                            .unwrap_or_else(|| "{}".to_owned());
                        let delta = json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": { "type": "input_json_delta", "partial_json": input_str }
                        });
                        frames.push(format!("event: content_block_delta\ndata: {delta}\n\n"));
                    } else if ty == "thinking" || ty == "redacted_thinking" {
                        // The block goes out whole, with its signature and empty text intact.
                        let start_blk = if ty == "thinking" {
                            json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": { "type": "thinking", "thinking": "", "signature": "" }
                            })
                        } else {
                            json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": blk
                            })
                        };
                        frames.push(format!("event: content_block_start\ndata: {start_blk}\n\n"));
                        if ty == "thinking" {
                            let text = blk.get("thinking").and_then(Value::as_str).unwrap_or("");
                            let delta = json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": { "type": "thinking_delta", "thinking": text }
                            });
                            frames.push(format!("event: content_block_delta\ndata: {delta}\n\n"));
                            let sig = blk.get("signature").and_then(Value::as_str).unwrap_or("");
                            let delta = json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": { "type": "signature_delta", "signature": sig }
                            });
                            frames.push(format!("event: content_block_delta\ndata: {delta}\n\n"));
                        }
                    } else {
                        let start_blk = json!({
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": { "type": "text", "text": "" }
                        });
                        frames.push(format!("event: content_block_start\ndata: {start_blk}\n\n"));
                        let text = blk.get("text").and_then(Value::as_str).unwrap_or("");
                        let delta = json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": { "type": "text_delta", "text": text }
                        });
                        frames.push(format!("event: content_block_delta\ndata: {delta}\n\n"));
                    }
                    let stop_blk = json!({ "type": "content_block_stop", "index": idx });
                    frames.push(format!("event: content_block_stop\ndata: {stop_blk}\n\n"));
                }
            }

            let mut msg_delta = json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": body.get("stop_reason").cloned().unwrap_or(json!("end_turn"))
                },
                "usage": body.get("usage").cloned().unwrap_or_else(|| json!({}))
            });
            for k in ["input_transformations", "stop_details", "stop_sequence"] {
                if let Some(v) = body.get(k) {
                    msg_delta["delta"][k] = v.clone();
                }
            }
            frames.push(format!("event: message_delta\ndata: {msg_delta}\n\n"));
            frames.push("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n".to_owned());
        }
        Dialect::OpenAiResponses => frames = responses_frames(body),
        Dialect::OpenAiChat => {
            let id = body
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("chatcmpl_stream");
            let model = body
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("default");
            let msg = body
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|c| c.first())
                .and_then(|c| c.get("message"));
            let mut delta = json!({ "role": "assistant" });
            // Annotations and a refusal ride on the delta, as OpenAI streams them.
            for k in ["content", "refusal", "annotations", "reasoning_content"] {
                if let Some(v) = msg.and_then(|m| m.get(k)) {
                    delta[k] = v.clone();
                }
            }
            if let Some(calls) = msg
                .and_then(|m| m.get("tool_calls"))
                .and_then(Value::as_array)
            {
                // A streamed call names the slot it fills, which a whole call does not.
                delta["tool_calls"] = Value::Array(
                    calls
                        .iter()
                        .enumerate()
                        .map(|(i, c)| {
                            let mut c = c.clone();
                            c["index"] = json!(i);
                            c
                        })
                        .collect(),
                );
            }
            let finish = body
                .pointer("/choices/0/finish_reason")
                .cloned()
                .unwrap_or_else(|| json!("stop"));
            let created = body.get("created").cloned().unwrap_or(json!(0));
            let mut chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "logprobs": body.pointer("/choices/0/logprobs").cloned().unwrap_or(Value::Null),
                    "finish_reason": serde_json::Value::Null
                }]
            });
            let mut stop_chunk = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": finish
                }],
                "usage": body.get("usage").cloned().unwrap_or(serde_json::Value::Null)
            });
            for k in ["service_tier", "system_fingerprint"] {
                if let Some(v) = body.get(k) {
                    chunk[k] = v.clone();
                    stop_chunk[k] = v.clone();
                }
            }
            frames.push(format!("data: {chunk}\n\n"));
            frames.push(format!("data: {stop_chunk}\n\n"));
            frames.push("data: [DONE]\n\n".to_owned());
        }
    }
    frames
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed_in_chunks(acc: &mut SseAccumulator, raw: &str, size: usize) {
        for part in raw.as_bytes().chunks(size) {
            acc.push(part);
        }
    }

    #[test]
    fn anthropic_stream_text_tools_and_usage_survive_any_chunking() {
        let raw = concat!(
            "event: message_start\n",
            "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m\",\"usage\":{\"input_tokens\":12,\"cache_read_input_tokens\":9000,\"cache_creation_input_tokens\":300,\"output_tokens\":1}}}\n\n",
            "event: content_block_start\n",
            "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hel\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"lo\"}}\n\n",
            "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"read\",\"input\":{}}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"p\\\":\"}}\n\n",
            "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"a\\\"}\"}}\n\n",
            "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":40}}\n\n",
            "data: {\"type\":\"message_stop\"}\n\n",
        );
        for size in [1, 7, 64, raw.len()] {
            let mut acc = SseAccumulator::new(Dialect::AnthropicMessages);
            feed_in_chunks(&mut acc, raw, size);
            let s = acc.finish();
            assert_eq!(
                s.assistant_text.as_deref(),
                Some("Hello\n[tool_use read(t1): {\"p\":\"a\"}]"),
                "chunk size {size}"
            );
            let usage = s.usage.unwrap();
            assert_eq!(usage["input_tokens"], 12);
            assert_eq!(usage["cache_read_input_tokens"], 9000);
            assert_eq!(usage["output_tokens"], 40);
        }
    }

    #[test]
    fn openai_chat_stream_collects_text_tool_calls_and_usage() {
        let raw = concat!(
            "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"Hi \"}}]}\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"there\"}}]}\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"ls\",\"arguments\":\"{\\\"a\\\"\"}}]}}]}\r\n\r\n",
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\":1}\"}}]}}]}\r\n\r\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":321,\"completion_tokens\":9}}\r\n\r\n",
            "data: [DONE]\r\n\r\n",
        );
        let mut acc = SseAccumulator::new(Dialect::OpenAiChat);
        feed_in_chunks(&mut acc, raw, 5);
        let s = acc.finish();
        assert_eq!(
            s.assistant_text.as_deref(),
            Some("Hi there\n[tool_call ls(c1): {\"a\":1}]")
        );
        assert_eq!(s.usage.unwrap()["prompt_tokens"], 321);
    }

    #[test]
    fn responses_stream_uses_the_completed_response() {
        let raw = concat!(
            "event: response.output_text.delta\n",
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"partial\"}\n\n",
            "event: response.completed\n",
            "data: {\"type\":\"response.completed\",\"response\":{\"output\":[{\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"final answer\"}]}],\"usage\":{\"input_tokens\":77,\"output_tokens\":3}}}\n\n",
        );
        let mut acc = SseAccumulator::new(Dialect::OpenAiResponses);
        feed_in_chunks(&mut acc, raw, 11);
        let s = acc.finish();
        assert_eq!(s.assistant_text.as_deref(), Some("final answer"));
        assert_eq!(s.usage.unwrap()["input_tokens"], 77);
    }

    #[test]
    fn an_unterminated_last_event_is_still_read() {
        let mut acc = SseAccumulator::new(Dialect::OpenAiChat);
        acc.push(b"data: {\"choices\":[{\"delta\":{\"content\":\"tail\"}}]}");
        assert_eq!(acc.finish().assistant_text.as_deref(), Some("tail"));
    }

    #[test]
    fn synthesized_frames_read_back_to_the_same_text() {
        let body = json!({
            "id": "msg_1", "model": "m",
            "content": [{"type": "text", "text": "one"},
                        {"type": "tool_use", "id": "t", "name": "n", "input": {"k": 1}}],
            "usage": {"input_tokens": 4, "output_tokens": 2}
        });
        let mut acc = SseAccumulator::new(Dialect::AnthropicMessages);
        for f in synthesized_sse_frames(Dialect::AnthropicMessages, &body) {
            acc.push(f.as_bytes());
        }
        let s = acc.finish();
        assert_eq!(
            s.assistant_text.as_deref(),
            Some("one\n[tool_use n(t): {\"k\":1}]")
        );
        assert_eq!(s.usage.unwrap()["input_tokens"], 4);
    }

    #[test]
    fn a_synthesized_chat_stream_numbers_its_tool_calls_and_keeps_the_finish_reason() {
        let body = json!({ "id": "c", "model": "m", "choices": [{ "index": 0,
            "finish_reason": "tool_calls",
            "message": { "role": "assistant", "content": null, "reasoning_content": "why",
                "tool_calls": [{ "id": "a", "type": "function",
                    "function": { "name": "f", "arguments": "{}" } }] } }] });
        let frames = synthesized_sse_frames(Dialect::OpenAiChat, &body);
        let first: Value =
            serde_json::from_str(frames[0].trim().strip_prefix("data: ").unwrap()).unwrap();
        let delta = &first["choices"][0]["delta"];
        assert_eq!(delta["tool_calls"][0]["index"], 0);
        assert_eq!(delta["reasoning_content"], "why");
        let last: Value =
            serde_json::from_str(frames[1].trim().strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(last["choices"][0]["finish_reason"], "tool_calls");
    }

    /// The JSON of each frame's `data:` line.
    fn events(frames: &[String]) -> Vec<Value> {
        frames
            .iter()
            .filter_map(|f| f.lines().find_map(|l| l.strip_prefix("data: ")))
            .filter(|d| *d != "[DONE]")
            .map(|d| serde_json::from_str(d).unwrap())
            .collect()
    }

    #[test]
    fn a_synthesized_chat_stream_carries_annotations_logprobs_and_a_refusal() {
        let ann = json!([{ "type": "url_citation", "url_citation": { "start_index": 0,
            "end_index": 2, "url": "https://a.test", "title": "A" } }]);
        let lp = json!({ "content": [{ "token": "hi", "logprob": -0.1, "bytes": null,
            "top_logprobs": [] }], "refusal": null });
        let body = json!({ "id": "c", "model": "m", "created": 5, "service_tier": "flex",
            "choices": [{ "index": 0, "finish_reason": "stop", "logprobs": lp,
            "message": { "role": "assistant", "content": "hi", "annotations": ann,
                "refusal": "but no" } }] });
        let ev = events(&synthesized_sse_frames(Dialect::OpenAiChat, &body));
        let first = &ev[0]["choices"][0];
        assert_eq!(first["delta"]["annotations"], ann);
        assert_eq!(first["delta"]["refusal"], "but no");
        assert_eq!(first["logprobs"], lp);
        assert_eq!(ev[0]["created"], 5);
        assert_eq!(ev[1]["service_tier"], "flex");
        let mut acc = SseAccumulator::new(Dialect::OpenAiChat);
        for f in synthesized_sse_frames(Dialect::OpenAiChat, &body) {
            acc.push(f.as_bytes());
        }
        assert_eq!(acc.finish().assistant_text.as_deref(), Some("hi\nbut no"));
    }

    #[test]
    fn a_synthesized_responses_stream_opens_fills_and_closes_every_item() {
        let ann = json!({ "type": "url_citation", "start_index": 0, "end_index": 2,
            "url": "https://a.test", "title": "A" });
        let lp = json!([{ "token": "hi", "logprob": -0.1, "bytes": [104, 105],
            "top_logprobs": [] }]);
        let body = json!({ "id": "resp_1", "object": "response", "status": "completed",
            "output": [
                { "id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
                  "content": [
                    { "type": "output_text", "text": "hi", "annotations": [ann], "logprobs": lp },
                    { "type": "refusal", "refusal": "no" } ] },
                { "type": "function_call", "id": "fc_1", "call_id": "c1", "name": "f",
                  "arguments": "{}", "status": "completed" } ],
            "usage": { "input_tokens": 3, "output_tokens": 2 } });
        let ev = events(&synthesized_sse_frames(Dialect::OpenAiResponses, &body));
        let kinds: Vec<&str> = ev.iter().map(|e| e["type"].as_str().unwrap()).collect();
        assert_eq!(
            kinds,
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.annotation.added",
                "response.output_text.done",
                "response.content_part.done",
                "response.content_part.added",
                "response.refusal.delta",
                "response.refusal.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",
                "response.completed",
            ]
        );
        let seq: Vec<u64> = ev
            .iter()
            .map(|e| e["sequence_number"].as_u64().unwrap())
            .collect();
        assert_eq!(seq, (0..ev.len() as u64).collect::<Vec<_>>());
        assert_eq!(ev[4]["logprobs"], lp);
        assert_eq!(ev[4]["item_id"], "msg_1");
        assert_eq!(ev[5]["annotation"], ann);
        assert_eq!(ev[5]["annotation_index"], 0);
        assert_eq!(ev[12]["item"], body["output"][0]);
        assert_eq!(ev[17]["response"], body);
        let mut acc = SseAccumulator::new(Dialect::OpenAiResponses);
        for f in synthesized_sse_frames(Dialect::OpenAiResponses, &body) {
            acc.push(f.as_bytes());
        }
        let s = acc.finish();
        assert_eq!(
            s.assistant_text.as_deref(),
            Some("hi\nno\n[tool_call f(c1): {}]")
        );
        assert_eq!(s.usage.unwrap()["input_tokens"], 3);

        let mut cut = body.clone();
        cut["status"] = json!("incomplete");
        let ev = events(&synthesized_sse_frames(Dialect::OpenAiResponses, &cut));
        assert_eq!(ev.last().unwrap()["type"], "response.incomplete");
    }
}
