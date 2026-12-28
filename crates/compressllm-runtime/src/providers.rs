use std::collections::{BTreeMap, BTreeSet, VecDeque};

use compressllm_core::{
    AssembledPrompt, KernelError, LsmLevel, ProviderCacheProfile, TurnRole,
    assembler::DefaultProviderRenderer,
    assembler::ProviderPayload,
    assembler::ProviderRenderer,
    assembler::RenderedBlock,
    message::{ContentShape, Extra, Message, Part, Role, message_to_responses},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Provider-ready rendered wire payload with explicit cache breakpoints & hit tracking metadata.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderWireOutput {
    pub profile: ProviderCacheProfile,
    pub payload: Value,
    pub prefix_units: Vec<CacheUnit>,
    pub total_tokens: u64,
    pub prompt_cache_key: String,
    pub tool_schema_hash: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct CacheUnit {
    pub role: String,
    pub text: String,
    pub tokens: u64,
    pub is_ephemeral_tail: bool,
}

/// Original client messages, already written in the target dialect, that stand in for the text
/// blocks of the turns they cover.
///
/// The kernel keeps every message as text. A host that still holds the structured message (tool
/// calls, tool results, images, reasoning blocks) can pass it here, so the model receives the real
/// thing for what the kernel kept word for word. The host decides which messages qualify, and a
/// message must be given whole: all of its turns, and for a tool call its results too.
///
/// For the OpenAI renderer an entry may be a JSON array. It stands for several wire items that
/// were one client message, and is written as those items in order. The Anthropic renderer takes
/// objects only.
#[derive(Clone, Debug, Default)]
pub struct NativeHistory {
    entries: Vec<Value>,
    by_turn: BTreeMap<u64, usize>,
}

impl NativeHistory {
    /// Sends `message` in place of the verbatim blocks of `turns`.
    pub fn push(&mut self, message: Value, turns: &[u64]) {
        let idx = self.entries.len();
        self.entries.push(message);
        for t in turns {
            self.by_turn.insert(*t, idx);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn index_of(&self, turn: u64) -> Option<usize> {
        self.by_turn.get(&turn).copied()
    }
}

/// One Anthropic message under construction.
struct AnthropicGroup {
    role: String,
    parts: Vec<Value>,
    /// Keys of the client's message besides `role` and `content`.
    extra: serde_json::Map<String, Value>,
    /// Text blocks are not merged into a sealed message.
    sealed: bool,
}

impl AnthropicGroup {
    fn plain(role: &str, parts: Vec<Value>) -> Self {
        Self {
            role: role.to_owned(),
            parts,
            extra: serde_json::Map::new(),
            sealed: false,
        }
    }

    fn native(message: &Value, cached: bool) -> Self {
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .to_owned();
        let mut parts = match message.get("content") {
            Some(Value::Array(a)) => a.clone(),
            Some(Value::String(s)) => vec![json!({ "type": "text", "text": s })],
            _ => Vec::new(),
        };
        if cached {
            // Reasoning blocks cannot carry a cache marker; put it on the last block that can.
            if let Some(part) = parts.iter_mut().rev().find(|p| {
                !matches!(
                    p.get("type").and_then(Value::as_str),
                    Some("thinking" | "redacted_thinking")
                ) && p.is_object()
            }) {
                part["cache_control"] = json!({ "type": "ephemeral" });
            }
        }
        let extra = message
            .as_object()
            .map(|o| {
                o.iter()
                    .filter(|(k, _)| k.as_str() != "role" && k.as_str() != "content")
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect()
            })
            .unwrap_or_default();
        Self {
            role,
            parts,
            extra,
            sealed: true,
        }
    }

    fn into_json(self) -> Value {
        let mut obj = self.extra;
        obj.insert("role".into(), json!(self.role));
        obj.insert("content".into(), Value::Array(self.parts));
        Value::Object(obj)
    }
}

#[derive(Clone, Debug)]
pub struct AnthropicRenderer {
    pub model: String,
    pub max_tokens: u32,
}

impl Default for AnthropicRenderer {
    fn default() -> Self {
        Self {
            model: "claude-sonnet-4-6".into(),
            max_tokens: 4096,
        }
    }
}

impl ProviderRenderer for AnthropicRenderer {
    fn render(&self, assembled: &AssembledPrompt) -> Result<ProviderPayload, KernelError> {
        DefaultProviderRenderer {
            profile: ProviderCacheProfile::Anthropic,
        }
        .render(assembled)
    }
}

impl AnthropicRenderer {
    /// Emits Anthropic Messages JSON:
    /// - `system`: strictly `L-Pin` ONLY (1st cache_control breakpoint).
    /// - `messages`: coalesces alternating turns while keeping Breakpoint #4 right AFTER `L0`
    ///   and BEFORE the post-turn `[TAIL]` text block so Turn N's user/tool content stays cached!
    pub fn render_wire(
        &self,
        assembled: &AssembledPrompt,
        tools: &[Value],
    ) -> Result<ProviderWireOutput, KernelError> {
        self.render_wire_with(assembled, tools, &NativeHistory::default())
    }

    /// [`Self::render_wire`], sending each message in `native` in place of the text blocks of the
    /// turns it covers. A native message is never merged with its neighbors, and the cache
    /// breakpoint of any block it covers lands on its last block that can carry one.
    pub fn render_wire_with(
        &self,
        assembled: &AssembledPrompt,
        tools: &[Value],
        native: &NativeHistory,
    ) -> Result<ProviderWireOutput, KernelError> {
        let payload = self.render(assembled)?;
        let mut units = Vec::new();

        let mut system_json = Vec::new();
        for (i, blk) in assembled.system_l_pin.iter().enumerate() {
            let mut obj = json!({ "type": "text", "text": blk.text });
            if i + 1 == assembled.system_l_pin.len() {
                obj["cache_control"] = json!({ "type": "ephemeral" });
            }
            system_json.push(obj);
            units.push(CacheUnit {
                role: "system".into(),
                text: blk.text.clone(),
                tokens: blk.calibrated_tokens,
                is_ephemeral_tail: false,
            });
        }

        // Partition history vs strictly post-turn ephemeral tail.
        let mut stable_history: Vec<(TurnRole, String, bool, Option<u64>)> = Vec::new();
        for blk in assembled
            .history_l3
            .iter()
            .chain(assembled.history_l2.iter())
            .chain(assembled.history_l1.iter())
            .chain(assembled.history_l0.iter())
        {
            let is_bp =
                payload.cache_breakpoints.contains(&stable_history.len()) || blk.cache_breakpoint;
            stable_history.push((blk.role, blk.text.clone(), is_bp, blk.source_turn));
            units.push(CacheUnit {
                role: role_str(blk.role).into(),
                text: blk.text.clone(),
                tokens: blk.calibrated_tokens,
                is_ephemeral_tail: false,
            });
        }

        // Coalesce consecutive same-role messages for Anthropic turn alternation while preserving breakpoints
        // and keeping at most 3 breakpoints in messages (+1 in system = 4 total).
        let mut msg_groups: Vec<AnthropicGroup> = Vec::new();
        let max_msg_bps = 4usize.saturating_sub(usize::from(!system_json.is_empty()));
        let mut total_bp_indices: Vec<usize> = stable_history
            .iter()
            .enumerate()
            .filter_map(|(i, (_, _, bp, _))| if *bp { Some(i) } else { None })
            .collect();
        while total_bp_indices.len() > max_msg_bps {
            total_bp_indices.remove(0);
        }
        let bp_set: BTreeSet<usize> = total_bp_indices.into_iter().collect();
        // A native message is cached if a breakpoint falls on any block it covers.
        let mut native_bp: BTreeSet<usize> = BTreeSet::new();
        for (idx, (_, _, _, turn)) in stable_history.iter().enumerate() {
            if let Some(n) = turn.and_then(|t| native.index_of(t))
                && bp_set.contains(&idx)
            {
                native_bp.insert(n);
            }
        }
        let mut native_emitted: BTreeSet<usize> = BTreeSet::new();

        for (idx, (role, text, _, turn)) in stable_history.into_iter().enumerate() {
            if let Some(n) = turn.and_then(|t| native.index_of(t)) {
                if native_emitted.insert(n) {
                    msg_groups.push(AnthropicGroup::native(
                        &native.entries[n],
                        native_bp.contains(&n),
                    ));
                }
                continue;
            }
            let r = match role {
                TurnRole::Assistant => "assistant",
                TurnRole::User | TurnRole::Tool | TurnRole::System => "user",
            };
            let mut part = json!({ "type": "text", "text": text });
            if bp_set.contains(&idx) {
                part["cache_control"] = json!({ "type": "ephemeral" });
            }
            if let Some(g) = msg_groups.last_mut()
                && g.role == r
                && !g.sealed
            {
                g.parts.push(part);
                continue;
            }
            msg_groups.push(AnthropicGroup::plain(r, vec![part]));
        }

        // Append Ephemeral Post-Turn Tail strictly AFTER L0 breakpoint without disturbing L0 blocks.
        if !assembled.ephemeral_post_turn_tail.is_empty() {
            let mut tail_parts = Vec::new();
            for t in &assembled.ephemeral_post_turn_tail {
                tail_parts.push(json!({ "type": "text", "text": t.text }));
                units.push(CacheUnit {
                    role: "tail".into(),
                    text: t.text.clone(),
                    tokens: t.calibrated_tokens,
                    is_ephemeral_tail: true,
                });
            }
            // Text after the tool results of a user message is allowed, so the tail may join a
            // native message.
            if let Some(g) = msg_groups.last_mut() {
                if g.role == "user" {
                    g.parts.extend(tail_parts);
                } else {
                    msg_groups.push(AnthropicGroup::plain("user", tail_parts));
                }
            } else {
                msg_groups.push(AnthropicGroup::plain("user", tail_parts));
            }
        }

        let messages_json: Vec<Value> = msg_groups
            .into_iter()
            .map(AnthropicGroup::into_json)
            .collect();

        let wire = json!({
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system_json,
            "tools": tools,
            "messages": messages_json,
        });

        Ok(ProviderWireOutput {
            profile: ProviderCacheProfile::Anthropic,
            payload: wire,
            prefix_units: units,
            total_tokens: assembled.total_calibrated_tokens,
            prompt_cache_key: assembled.cache_key_material.clone(),
            tool_schema_hash: assembled.tool_schema_hash,
        })
    }
}

#[derive(Clone, Debug)]
pub struct OpenAiRenderer {
    pub model: String,
    pub max_tokens: u32,
}

impl Default for OpenAiRenderer {
    fn default() -> Self {
        Self {
            model: "gpt-4o".into(),
            max_tokens: 4096,
        }
    }
}

impl ProviderRenderer for OpenAiRenderer {
    fn render(&self, assembled: &AssembledPrompt) -> Result<ProviderPayload, KernelError> {
        DefaultProviderRenderer {
            profile: ProviderCacheProfile::OpenAi,
        }
        .render(assembled)
    }
}

impl OpenAiRenderer {
    pub fn render_wire(
        &self,
        assembled: &AssembledPrompt,
        tools: &[Value],
    ) -> Result<ProviderWireOutput, KernelError> {
        self.render_wire_with(assembled, tools, &NativeHistory::default())
    }

    /// [`Self::render_wire`], sending each message in `native` in place of the text blocks of the
    /// turns it covers.
    pub fn render_wire_with(
        &self,
        assembled: &AssembledPrompt,
        tools: &[Value],
        native: &NativeHistory,
    ) -> Result<ProviderWireOutput, KernelError> {
        let _ = self.render(assembled)?;
        let mut messages = Vec::new();
        let mut units = Vec::new();
        let mut native_emitted: BTreeSet<usize> = BTreeSet::new();

        for blk in &assembled.system_l_pin {
            if !blk.trust_mask.is_high_integrity() || blk.level != LsmLevel::LPin {
                return Err(KernelError::ChannelIsolationViolation(
                    "OpenAI system channel attempted to include non-L-Pin block".into(),
                ));
            }
            messages.push(json!({ "role": "system", "content": blk.text }));
            units.push(CacheUnit {
                role: "system".into(),
                text: blk.text.clone(),
                tokens: blk.calibrated_tokens,
                is_ephemeral_tail: false,
            });
        }

        for blk in assembled
            .history_l3
            .iter()
            .chain(assembled.history_l2.iter())
            .chain(assembled.history_l1.iter())
            .chain(assembled.history_l0.iter())
        {
            let r = role_str(blk.role);
            match blk.source_turn.and_then(|t| native.index_of(t)) {
                Some(n) => {
                    if native_emitted.insert(n) {
                        match &native.entries[n] {
                            // One client message that is several wire items (a run of
                            // Responses items) goes out as those items, in order.
                            Value::Array(items) => messages.extend(items.iter().cloned()),
                            one => messages.push(one.clone()),
                        }
                    }
                }
                None => match blk.role {
                    TurnRole::Tool => {
                        let call_id = blk
                            .source_handle
                            .map(|h| h.to_string())
                            .or_else(|| blk.source_turn.map(|t| format!("turn_{t}")))
                            .unwrap_or_else(|| "tool".into());
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": blk.text,
                        }));
                    }
                    _ => messages.push(json!({ "role": r, "content": blk.text })),
                },
            }
            units.push(CacheUnit {
                role: r.into(),
                text: blk.text.clone(),
                tokens: blk.calibrated_tokens,
                is_ephemeral_tail: false,
            });
        }

        for t in &assembled.ephemeral_post_turn_tail {
            messages.push(json!({ "role": "user", "content": t.text }));
            units.push(CacheUnit {
                role: "tail".into(),
                text: t.text.clone(),
                tokens: t.calibrated_tokens,
                is_ephemeral_tail: true,
            });
        }

        let wire = json!({
            "model": self.model,
            "max_tokens": self.max_tokens,
            "prompt_cache_key": assembled.cache_key_material,
            "tools": tools,
            "messages": messages,
        });

        Ok(ProviderWireOutput {
            profile: ProviderCacheProfile::OpenAi,
            payload: wire,
            prefix_units: units,
            total_tokens: assembled.total_calibrated_tokens,
            prompt_cache_key: assembled.cache_key_material.clone(),
            tool_schema_hash: assembled.tool_schema_hash,
        })
    }
}

#[derive(Clone, Debug)]
pub struct GeminiRenderer {
    pub model: String,
    pub max_output_tokens: u32,
}

impl Default for GeminiRenderer {
    fn default() -> Self {
        Self {
            model: "gemini-2.5-pro".into(),
            max_output_tokens: 4096,
        }
    }
}

impl ProviderRenderer for GeminiRenderer {
    fn render(&self, assembled: &AssembledPrompt) -> Result<ProviderPayload, KernelError> {
        DefaultProviderRenderer {
            profile: ProviderCacheProfile::Gemini,
        }
        .render(assembled)
    }
}

impl GeminiRenderer {
    pub fn render_wire(
        &self,
        assembled: &AssembledPrompt,
    ) -> Result<ProviderWireOutput, KernelError> {
        self.render_wire_with(assembled, &[], &NativeHistory::default())
    }

    /// [`Self::render_wire`], emitting `tools` as `functionDeclarations` when non-empty,
    /// substituting `native` messages for the verbatim turns they cover, coalescing consecutive
    /// same-role `contents` entries while preserving `parts`, and emitting `cachedContent` reuse
    /// metadata.
    pub fn render_wire_with(
        &self,
        assembled: &AssembledPrompt,
        tools: &[Value],
        native: &NativeHistory,
    ) -> Result<ProviderWireOutput, KernelError> {
        let _ = self.render(assembled)?;
        let mut sys_parts = Vec::new();
        let mut units = Vec::new();

        for blk in &assembled.system_l_pin {
            if !blk.trust_mask.is_high_integrity() || blk.level != LsmLevel::LPin {
                return Err(KernelError::ChannelIsolationViolation(
                    "Gemini systemInstruction attempted to include non-L-Pin block".into(),
                ));
            }
            sys_parts.push(json!({ "text": blk.text }));
            units.push(CacheUnit {
                role: "system".into(),
                text: blk.text.clone(),
                tokens: blk.calibrated_tokens,
                is_ephemeral_tail: false,
            });
        }

        let mut contents: Vec<Value> = Vec::new();
        let mut native_emitted: BTreeSet<usize> = BTreeSet::new();
        let push_content = |contents: &mut Vec<Value>, role: &str, mut parts: Vec<Value>| {
            if let Some(last) = contents.last_mut().and_then(Value::as_object_mut)
                && last.len() == 2
                && last.get("role").and_then(Value::as_str) == Some(role)
                && let Some(existing) = last.get_mut("parts").and_then(Value::as_array_mut)
            {
                existing.append(&mut parts);
                return;
            }
            contents.push(json!({ "role": role, "parts": parts }));
        };
        let push_native = |contents: &mut Vec<Value>, item: &Value| {
            if let Some(obj) = item.as_object()
                && obj.len() == 2
                && let (Some(role), Some(Value::Array(parts))) =
                    (obj.get("role").and_then(Value::as_str), obj.get("parts"))
            {
                push_content(contents, role, parts.clone());
            } else {
                contents.push(item.clone());
            }
        };

        for blk in assembled
            .history_l3
            .iter()
            .chain(assembled.history_l2.iter())
            .chain(assembled.history_l1.iter())
            .chain(assembled.history_l0.iter())
        {
            let r = match blk.role {
                TurnRole::Assistant => "model",
                _ => "user",
            };
            match blk.source_turn.and_then(|t| native.index_of(t)) {
                Some(n) => {
                    if native_emitted.insert(n) {
                        match &native.entries[n] {
                            Value::Array(items) => {
                                for item in items {
                                    push_native(&mut contents, item);
                                }
                            }
                            one => push_native(&mut contents, one),
                        }
                    }
                }
                None => push_content(&mut contents, r, vec![json!({ "text": blk.text })]),
            }
            units.push(CacheUnit {
                role: r.into(),
                text: blk.text.clone(),
                tokens: blk.calibrated_tokens,
                is_ephemeral_tail: false,
            });
        }
        for t in &assembled.ephemeral_post_turn_tail {
            push_content(&mut contents, "user", vec![json!({ "text": t.text })]);
            units.push(CacheUnit {
                role: "tail".into(),
                text: t.text.clone(),
                tokens: t.calibrated_tokens,
                is_ephemeral_tail: true,
            });
        }

        let cached_content_prefix_hash = hex::encode(assembled.prefix_hash);
        let mut wire = json!({
            "model": self.model,
            "generationConfig": { "maxOutputTokens": self.max_output_tokens },
            "systemInstruction": { "parts": sys_parts },
            "contents": contents,
            "cacheMetadata": {
                "cached_content_prefix_hash": cached_content_prefix_hash,
                "prompt_cache_key": assembled.cache_key_material,
                "tool_schema_hash": hex::encode(assembled.tool_schema_hash),
            },
        });
        if !tools.is_empty() {
            let declarations: Vec<Value> = tools
                .iter()
                .map(to_gemini_function_declaration)
                .collect();
            wire["tools"] = json!([{ "functionDeclarations": declarations }]);
        }

        Ok(ProviderWireOutput {
            profile: ProviderCacheProfile::Gemini,
            payload: wire,
            prefix_units: units,
            total_tokens: assembled.total_calibrated_tokens,
            prompt_cache_key: assembled.cache_key_material.clone(),
            tool_schema_hash: assembled.tool_schema_hash,
        })
    }
}

fn to_gemini_function_declaration(tool: &Value) -> Value {
    let source = if let Some(inner) = tool.get("function").and_then(Value::as_object) {
        inner
    } else if let Some(obj) = tool.as_object() {
        obj
    } else {
        return tool.clone();
    };
    let mut out = serde_json::Map::new();
    for (k, v) in source {
        if k == "input_schema" && !source.contains_key("parameters") {
            out.insert("parameters".into(), v.clone());
        } else {
            out.insert(k.clone(), v.clone());
        }
    }
    Value::Object(out)
}

/// Renderer targeting the OpenAI Responses API (`/v1/responses`), bridging
/// [`compressllm_core::message::message_to_responses`].
#[derive(Clone, Debug)]
pub struct OpenAiResponsesRenderer {
    pub model: String,
    pub max_output_tokens: u32,
}

impl Default for OpenAiResponsesRenderer {
    fn default() -> Self {
        Self {
            model: "gpt-4.1".into(),
            max_output_tokens: 4096,
        }
    }
}

impl ProviderRenderer for OpenAiResponsesRenderer {
    fn render(&self, assembled: &AssembledPrompt) -> Result<ProviderPayload, KernelError> {
        DefaultProviderRenderer {
            profile: ProviderCacheProfile::OpenAi,
        }
        .render(assembled)
    }
}

impl OpenAiResponsesRenderer {
    pub fn render_wire(
        &self,
        assembled: &AssembledPrompt,
        tools: &[Value],
    ) -> Result<ProviderWireOutput, KernelError> {
        self.render_wire_with(assembled, tools, &NativeHistory::default())
    }

    pub fn render_wire_with(
        &self,
        assembled: &AssembledPrompt,
        tools: &[Value],
        native: &NativeHistory,
    ) -> Result<ProviderWireOutput, KernelError> {
        let _ = self.render(assembled)?;
        let mut units = Vec::new();
        let mut sys_lines = Vec::with_capacity(assembled.system_l_pin.len());
        for blk in &assembled.system_l_pin {
            if !blk.trust_mask.is_high_integrity() || blk.level != LsmLevel::LPin {
                return Err(KernelError::ChannelIsolationViolation(
                    "OpenAI Responses instructions attempted to include non-L-Pin block".into(),
                ));
            }
            sys_lines.push(blk.text.as_str());
            units.push(CacheUnit {
                role: "system".into(),
                text: blk.text.clone(),
                tokens: blk.calibrated_tokens,
                is_ephemeral_tail: false,
            });
        }

        let mut input: Vec<Value> = Vec::new();
        let mut native_emitted: BTreeSet<usize> = BTreeSet::new();

        for blk in assembled
            .history_l3
            .iter()
            .chain(assembled.history_l2.iter())
            .chain(assembled.history_l1.iter())
            .chain(assembled.history_l0.iter())
        {
            let r = role_str(blk.role);
            match blk.source_turn.and_then(|t| native.index_of(t)) {
                Some(n) => {
                    if native_emitted.insert(n) {
                        match &native.entries[n] {
                            Value::Array(items) => input.extend(items.iter().cloned()),
                            one => input.push(one.clone()),
                        }
                    }
                }
                None => {
                    let msg = match blk.role {
                        TurnRole::Assistant => Message {
                            role: Role::Assistant,
                            parts: vec![Part::text(blk.text.clone())],
                            shape: ContentShape::Array,
                            extra: Extra::new(),
                        },
                        TurnRole::Tool => {
                            let call_id = blk
                                .source_handle
                                .map(|h| h.to_string())
                                .or_else(|| blk.source_turn.map(|t| format!("turn_{t}")))
                                .unwrap_or_else(|| "tool".into());
                            Message {
                                role: Role::Tool,
                                parts: vec![Part::ToolResult {
                                    tool_use_id: call_id,
                                    content: vec![Part::text(blk.text.clone())],
                                    shape: ContentShape::String,
                                    is_error: None,
                                    cache_control: None,
                                    extra: Extra::new(),
                                }],
                                shape: ContentShape::Array,
                                extra: Extra::new(),
                            }
                        }
                        TurnRole::User | TurnRole::System => {
                            Message::text(Role::User, blk.text.clone())
                        }
                    };
                    input.extend(message_to_responses(&msg));
                }
            }
            units.push(CacheUnit {
                role: r.into(),
                text: blk.text.clone(),
                tokens: blk.calibrated_tokens,
                is_ephemeral_tail: false,
            });
        }

        for t in &assembled.ephemeral_post_turn_tail {
            input.extend(message_to_responses(&Message::text(
                Role::User,
                t.text.clone(),
            )));
            units.push(CacheUnit {
                role: "tail".into(),
                text: t.text.clone(),
                tokens: t.calibrated_tokens,
                is_ephemeral_tail: true,
            });
        }

        let mut wire = json!({
            "model": self.model,
            "max_output_tokens": self.max_output_tokens,
            "prompt_cache_key": assembled.cache_key_material,
            "tools": tools,
            "input": input,
        });
        if !sys_lines.is_empty() {
            wire["instructions"] = json!(sys_lines.join("\n"));
        }

        Ok(ProviderWireOutput {
            profile: ProviderCacheProfile::OpenAi,
            payload: wire,
            prefix_units: units,
            total_tokens: assembled.total_calibrated_tokens,
            prompt_cache_key: assembled.cache_key_material.clone(),
            tool_schema_hash: assembled.tool_schema_hash,
        })
    }
}

#[derive(Clone, Debug, Default)]
pub struct VllmRadixRenderer {
    pub inner: OpenAiRenderer,
}

impl ProviderRenderer for VllmRadixRenderer {
    fn render(&self, assembled: &AssembledPrompt) -> Result<ProviderPayload, KernelError> {
        DefaultProviderRenderer {
            profile: ProviderCacheProfile::VllmRadix,
        }
        .render(assembled)
    }
}

impl VllmRadixRenderer {
    pub fn render_wire(
        &self,
        assembled: &AssembledPrompt,
        tools: &[Value],
    ) -> Result<ProviderWireOutput, KernelError> {
        let mut out = self.inner.render_wire(assembled, tools)?;
        out.profile = ProviderCacheProfile::VllmRadix;
        Ok(out)
    }
}

/// [`render_for_profile`], with client messages sent as they are in place of the text of the turns
/// they cover. Only the Anthropic and OpenAI chat shapes carry them; other profiles render text.
pub fn render_for_profile_with(
    profile: ProviderCacheProfile,
    assembled: &AssembledPrompt,
    tools: &[Value],
    native: &NativeHistory,
) -> Result<ProviderWireOutput, KernelError> {
    match profile {
        ProviderCacheProfile::Anthropic => {
            AnthropicRenderer::default().render_wire_with(assembled, tools, native)
        }
        ProviderCacheProfile::OpenAi => {
            OpenAiRenderer::default().render_wire_with(assembled, tools, native)
        }
        ProviderCacheProfile::Gemini => {
            GeminiRenderer::default().render_wire_with(assembled, tools, native)
        }
        ProviderCacheProfile::VllmRadix => {
            let mut out = OpenAiRenderer::default().render_wire_with(assembled, tools, native)?;
            out.profile = ProviderCacheProfile::VllmRadix;
            Ok(out)
        }
        other => render_for_profile(other, assembled, tools),
    }
}

pub fn render_for_profile(
    profile: ProviderCacheProfile,
    assembled: &AssembledPrompt,
    tools: &[Value],
) -> Result<ProviderWireOutput, KernelError> {
    match profile {
        ProviderCacheProfile::Anthropic => {
            AnthropicRenderer::default().render_wire(assembled, tools)
        }
        ProviderCacheProfile::OpenAi => OpenAiRenderer::default().render_wire(assembled, tools),
        ProviderCacheProfile::Gemini => GeminiRenderer::default().render_wire_with(
            assembled,
            tools,
            &NativeHistory::default(),
        ),
        ProviderCacheProfile::VllmRadix => {
            VllmRadixRenderer::default().render_wire(assembled, tools)
        }
        other => Err(KernelError::InvariantViolation(format!(
            "no renderer for cache profile {other:?}"
        ))),
    }
}

fn role_str(role: TurnRole) -> &'static str {
    match role {
        TurnRole::System => "system",
        TurnRole::User => "user",
        TurnRole::Assistant => "assistant",
        TurnRole::Tool => "tool",
    }
}

/// Cache predictions for one provider, model and tenant. Repeated prefix
/// extensions retain only the new fingerprints, never copies of the transcript.
#[derive(Clone, Debug, Default)]
pub struct KvCacheSimulator {
    prefixes: BTreeSet<[u8; 32]>,
    order: VecDeque<[u8; 32]>,
    warmup: u64,
    pub total_input_tokens: u64,
    pub total_cached_hit_tokens: u64,
    pub turn_count: u64,
}

fn fingerprints(wire: &ProviderWireOutput) -> impl Iterator<Item = ([u8; 32], u64)> + '_ {
    let mut hash = blake3::Hasher::new();
    hash.update(&wire.tool_schema_hash);
    hash.update(&[wire.profile as u8]);
    let mut tokens = 0u64;
    wire.prefix_units
        .iter()
        .take_while(|u| !u.is_ephemeral_tail)
        .map(move |unit| {
            for field in [&unit.role, &unit.text] {
                hash.update(&(field.len() as u64).to_le_bytes());
                hash.update(field.as_bytes());
            }
            tokens = tokens.saturating_add(unit.tokens);
            (*hash.finalize().as_bytes(), tokens)
        })
}

impl KvCacheSimulator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn observe_turn(&mut self, wire: &ProviderWireOutput) -> u64 {
        const MAX_PREFIXES: usize = 65_536;
        let mut hit = 0;
        for (digest, tokens) in fingerprints(wire) {
            if self.prefixes.insert(digest) {
                self.order.push_back(digest);
                if self.order.len() > MAX_PREFIXES
                    && let Some(old) = self.order.pop_front()
                {
                    self.prefixes.remove(&old);
                }
            } else {
                hit = tokens;
            }
        }
        let total = wire
            .prefix_units
            .iter()
            .fold(0u64, |s, u| s.saturating_add(u.tokens));
        if self.turn_count == 0 {
            self.warmup = total;
        }
        self.total_input_tokens = self.total_input_tokens.saturating_add(total);
        self.total_cached_hit_tokens = self.total_cached_hit_tokens.saturating_add(hit);
        self.turn_count = self.turn_count.saturating_add(1);
        hit
    }

    /// Choose between two host-approved views without priming either cache.
    /// The first request pays for misses. Future requests are assumed to
    /// reuse the stable prefix, with ephemeral units always paid at full price.
    /// The host must account separately for framing, generation and any ML cost.
    pub fn prefer_compact(
        &self,
        intact: &ProviderWireOutput,
        compact: &ProviderWireOutput,
        cached_price_bps: u16,
        requests: u16,
    ) -> bool {
        if intact.profile != compact.profile || intact.tool_schema_hash != compact.tool_schema_hash
        {
            return false;
        }
        let cost = |view: &ProviderWireOutput| {
            let mut hit = 0;
            let mut stable = 0;
            for (digest, tokens) in fingerprints(view) {
                if self.prefixes.contains(&digest) {
                    hit = tokens;
                }
                stable = tokens;
            }
            let total = view
                .prefix_units
                .iter()
                .map(|u| u128::from(u.tokens))
                .sum::<u128>();
            let price = |cached: u64| {
                (total - u128::from(cached)) * 10_000
                    + u128::from(cached) * u128::from(cached_price_bps)
            };
            price(hit) + price(stable) * u128::from(requests.saturating_sub(1))
        };
        cost(compact) < cost(intact)
    }

    /// Cumulative prefix-cache hit ratio across turns (`cached_tokens / total_input_tokens`).
    pub fn prefix_hit_ratio(&self) -> f64 {
        if self.total_input_tokens == 0 {
            0.0
        } else {
            self.total_cached_hit_tokens as f64 / self.total_input_tokens as f64
        }
    }

    /// Hit ratio excluding turn 1 cold-start warmup (`total_cached / (total_input - turn1_tokens)`).
    pub fn steady_state_hit_ratio(&self) -> f64 {
        let denom = self.total_input_tokens.saturating_sub(self.warmup);
        if denom == 0 {
            0.0
        } else {
            self.total_cached_hit_tokens as f64 / denom as f64
        }
    }
}

pub fn blocks_summary_text(blocks: &[RenderedBlock]) -> String {
    blocks
        .iter()
        .map(|b| b.text.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}
