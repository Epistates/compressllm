//! Keeping the thinking of a conversation valid on models that bind it to the prompt.
//!
//! A model with preserved thinking signs each thinking block with a fingerprint of everything
//! before it: `system`, `tools` and every earlier message (thinking blocks themselves are not
//! compared). A request whose prefix changed after a block was produced fails the check, and the
//! provider answers 400 ("bound to a different conversation") or, on some models, lets the stale
//! block through unnoticed.
//!
//! The proxy rewrites the prefix when it folds, and a client's history can change under it in
//! other ways (a revoked blob, a tool list that moved). So it remembers what it last sent for a
//! conversation, as hashes, and compares each new prompt with that record:
//!
//! - Everything before the first message that differs keeps its thinking.
//! - Thinking at or after the first difference goes, with the thinking of any message beyond the
//!   one the previous request's answer produced (a request the proxy never saw made it).
//! - Thinking the proxy removed once stays removed, because the client sends the original every
//!   time and a block that is out must stay out.
//! - A change to `tools` is a change before everything. A change to `system` alone, with the
//!   messages unchanged, is held back: the proxy keeps sending the `system` of the last request,
//!   so rules the kernel pinned in the meantime wait for a fold and the thinking stays valid.
//! - A conversation with no record yet has nothing proven, so its thinking goes.
//!
//! The record is written only after the provider accepted the request.
//!
//! OpenAI Responses models from GPT-6.2 on treat `reasoning` items (with `encrypted_content`) the
//! same way, except that the provider drops a stale item without an error. The item still costs
//! input tokens and wire bytes, so [`reconcile_responses`] applies the same rules to the `input`
//! items and `instructions`, and the proxy reports the count in the same header. Chat Completions
//! carries no reasoning items, so it has nothing to check.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Whether the proxy treats the model of a request as one with preserved thinking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PreservedThinking {
    /// Ask the upstream client's model catalog, and fall back to the rules for model ids.
    #[default]
    Auto,
    /// Treat every Anthropic Messages request as one with preserved thinking.
    On,
    /// Never remove or hold anything: thinking goes up as the kernel renders it.
    Off,
}

impl std::str::FromStr for PreservedThinking {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "auto" => Ok(Self::Auto),
            "on" => Ok(Self::On),
            "off" => Ok(Self::Off),
            _ => Err(format!("expected auto, on or off, got `{s}`")),
        }
    }
}

/// Whether a model id names a model with preserved thinking: Fable and Mythos 5.1 and later,
/// Opus, Sonnet and Haiku 5.5 and later. It reads ids as written by the Claude API, Bedrock and
/// Vertex (`claude-opus-5-5`, `anthropic.claude-sonnet-5-5-v1:0`, `claude-opus-5.5@20261201`). A
/// bare `claude-fable` or `claude-mythos` is an alias for the newest, which qualifies.
pub fn model_has_preserved_thinking(id: &str) -> bool {
    let id = id.to_ascii_lowercase();
    for (family, floor) in [
        ("fable", (5, 1)),
        ("mythos", (5, 1)),
        ("opus", (5, 5)),
        ("sonnet", (5, 5)),
        ("haiku", (5, 5)),
    ] {
        let Some(at) = id.find(family) else { continue };
        let rest = &id[at + family.len()..];
        return match version_after(rest) {
            Some(v) => v >= floor,
            None => matches!(family, "fable" | "mythos"),
        };
    }
    false
}

/// Whether a model id names an OpenAI model whose Responses reasoning is bound to the prompt:
/// GPT-6.2 and later (`gpt-6.2`, `gpt-6-2-codex`, `openai/gpt-7`).
pub fn model_has_preserved_reasoning(id: &str) -> bool {
    let id = id.to_ascii_lowercase();
    let Some(at) = id.find("gpt") else {
        return false;
    };
    version_after(&id[at + 3..]).is_some_and(|v| v >= (6, 2))
}

/// The `major.minor` that follows a family name, or `None` if no version follows. A run of six or
/// more digits is a date, not a minor version.
fn version_after(rest: &str) -> Option<(u32, u32)> {
    let rest = rest.trim_start_matches(['-', '.', '_']);
    let major_len = rest.bytes().take_while(u8::is_ascii_digit).count();
    if major_len == 0 || major_len > 2 {
        return None;
    }
    let major = rest[..major_len].parse().ok()?;
    let after = &rest[major_len..];
    let Some(after) = after.strip_prefix(['-', '.', '_']) else {
        return Some((major, 0));
    };
    let minor_len = after.bytes().take_while(u8::is_ascii_digit).count();
    if minor_len == 0 || minor_len > 2 {
        return Some((major, 0));
    }
    Some((major, after[..minor_len].parse().ok()?))
}

/// What the proxy last sent upstream for a conversation, kept small: the system prompt as sent,
/// and a hash of the tools and of each message that ignores thinking blocks and `cache_control`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PrefixRecord {
    system: Value,
    system_hash: String,
    tools_hash: String,
    messages: Vec<MessageRecord>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct MessageRecord {
    hash: String,
    /// Whether the message went up with its thinking blocks.
    thinking: bool,
}

/// The outcome of [`reconcile`].
pub(crate) struct Reconciled {
    /// Thinking blocks the client sent that are not in the prompt: those taken out because of a
    /// change in this request, and those an earlier change took out and that stay out.
    pub removed: usize,
    /// The part of `removed` that this request's changes took out.
    pub newly_removed: usize,
    /// Whether the proxy kept sending the previous `system` instead of the kernel's new one.
    pub held_system: bool,
    /// What this prompt looks like, to store once the provider accepts it.
    pub record: PrefixRecord,
}

fn is_thinking_block(block: &Value) -> bool {
    matches!(
        block.get("type").and_then(Value::as_str),
        Some("thinking" | "redacted_thinking")
    )
}

fn content_blocks(message: &Value) -> &[Value] {
    message
        .get("content")
        .and_then(Value::as_array)
        .map_or(&[], Vec::as_slice)
}

/// Feeds `v` to `h` in a form that does not depend on key order, leaving out `cache_control`.
fn feed(h: &mut blake3::Hasher, v: &Value) {
    match v {
        Value::Null => {
            h.update(b"n");
        }
        Value::Bool(b) => {
            h.update(&[b'b', u8::from(*b)]);
        }
        Value::Number(n) => {
            let s = n.to_string();
            h.update(b"d");
            h.update(&(s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
        }
        Value::String(s) => {
            h.update(b"s");
            h.update(&(s.len() as u64).to_le_bytes());
            h.update(s.as_bytes());
        }
        Value::Array(a) => {
            h.update(b"[");
            h.update(&(a.len() as u64).to_le_bytes());
            for x in a {
                feed(h, x);
            }
        }
        Value::Object(o) => {
            let mut keys: Vec<&String> = o.keys().filter(|k| *k != "cache_control").collect();
            keys.sort();
            h.update(b"{");
            h.update(&(keys.len() as u64).to_le_bytes());
            for k in keys {
                h.update(&(k.len() as u64).to_le_bytes());
                h.update(k.as_bytes());
                feed(h, &o[k]);
            }
        }
    }
}

fn hash_value(v: Option<&Value>) -> String {
    let mut h = blake3::Hasher::new();
    feed(&mut h, v.unwrap_or(&Value::Null));
    h.finalize().to_hex().to_string()
}

/// The hash of a message with its thinking blocks left out.
fn hash_message(message: &Value) -> String {
    let mut h = blake3::Hasher::new();
    match message.as_object() {
        Some(o) => {
            let mut keys: Vec<&String> = o
                .keys()
                .filter(|k| *k != "content" && *k != "cache_control")
                .collect();
            keys.sort();
            for k in keys {
                h.update(&(k.len() as u64).to_le_bytes());
                h.update(k.as_bytes());
                feed(&mut h, &o[k]);
            }
            match o.get("content") {
                Some(Value::Array(blocks)) => {
                    h.update(b"A");
                    for b in blocks.iter().filter(|b| !is_thinking_block(b)) {
                        feed(&mut h, b);
                    }
                }
                other => {
                    h.update(b"C");
                    feed(&mut h, other.unwrap_or(&Value::Null));
                }
            }
        }
        None => feed(&mut h, message),
    }
    h.finalize().to_hex().to_string()
}

/// What the comparison with the previous request decided.
struct Plan {
    /// The units before this index may keep their thinking.
    keep_below: usize,
    /// Whether the previous system prompt was put back in `wire`.
    held_system: bool,
}

/// Compares the prompt with the record. `field` is the key of the system prompt in `wire`
/// (`system` for Anthropic, `instructions` for Responses) and `hashes` the hash of each unit
/// (message or item) with its thinking left out.
fn plan(
    prior: Option<&PrefixRecord>,
    wire: &mut Value,
    field: &str,
    tools_hash: &str,
    hashes: &[String],
) -> Plan {
    let mut keep_below = 0;
    let mut held_system = false;
    if let Some(r) = prior {
        let same = hashes
            .iter()
            .zip(&r.messages)
            .take_while(|(h, m)| **h == m.hash)
            .count();
        let extends = same == r.messages.len();
        keep_below = if extends { same + 1 } else { same };
        if tools_hash != r.tools_hash {
            keep_below = 0;
        } else if hash_value(wire.get(field)) != r.system_hash {
            if extends {
                // Nothing the model read has changed, only what the kernel would add to the
                // system prompt. Send the old one again until a fold changes the messages.
                held_system = true;
                if let Some(obj) = wire.as_object_mut() {
                    if r.system.is_null() {
                        obj.remove(field);
                    } else {
                        obj.insert(field.to_owned(), r.system.clone());
                    }
                }
            } else {
                keep_below = 0;
            }
        }
    }
    Plan {
        keep_below,
        held_system,
    }
}

/// Checks the thinking of an Anthropic Messages prompt against what was last sent for the
/// conversation, removes what can no longer be valid, and returns the record to keep.
///
/// `wire` is the finished request body. Only its `system`, `tools` and `messages` change.
pub(crate) fn reconcile(prior: Option<&PrefixRecord>, wire: &mut Value) -> Reconciled {
    let tools_hash = hash_value(wire.get("tools"));
    let hashes: Vec<String> = wire
        .get("messages")
        .and_then(Value::as_array)
        .map(|m| m.iter().map(hash_message).collect())
        .unwrap_or_default();
    let Plan {
        keep_below,
        held_system,
    } = plan(prior, wire, "system", &tools_hash, &hashes);

    let mut removed = 0;
    let mut newly_removed = 0;
    let mut sent_thinking = Vec::new();
    if let Some(messages) = wire.get_mut("messages").and_then(Value::as_array_mut) {
        for (j, message) in messages.iter_mut().enumerate() {
            let out_before = prior
                .and_then(|r| r.messages.get(j))
                .is_some_and(|m| !m.thinking);
            let has = content_blocks(message).iter().any(is_thinking_block);
            if has && (j >= keep_below || out_before) {
                let n = strip_thinking(message);
                removed += n;
                if !out_before {
                    newly_removed += n;
                }
            }
            sent_thinking.push(content_blocks(message).iter().any(is_thinking_block));
        }
    }

    let record = PrefixRecord {
        system: wire.get("system").cloned().unwrap_or(Value::Null),
        system_hash: hash_value(wire.get("system")),
        tools_hash,
        messages: hashes
            .into_iter()
            .zip(sent_thinking)
            .map(|(hash, thinking)| MessageRecord { hash, thinking })
            .collect(),
    };
    Reconciled {
        removed,
        newly_removed,
        held_system,
        record,
    }
}

/// Whether an item is the client's own and so ends the run of items a reasoning item leads.
fn ends_model_run(item: &Value) -> bool {
    matches!(
        item.get("role").and_then(Value::as_str),
        Some("user" | "system" | "developer")
    )
}

fn is_reasoning_item(item: &Value) -> bool {
    item.get("type").and_then(Value::as_str) == Some("reasoning")
}

/// The same check for an OpenAI Responses prompt. The provider drops a `reasoning` item whose
/// prefix changed without saying so, and the item still costs its input tokens and wire bytes, so
/// the proxy takes it out and says so.
///
/// A reasoning item belongs to the first item of the model after it, and its prefix is every
/// item before that. A unit here is such an item with the reasoning items in front of it. `wire`
/// is the finished request body; only its `instructions`, `tools` and `input` change.
pub(crate) fn reconcile_responses(prior: Option<&PrefixRecord>, wire: &mut Value) -> Reconciled {
    let tools_hash = hash_value(wire.get("tools"));
    let hashes: Vec<String> = wire
        .get("input")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter(|i| !is_reasoning_item(i))
                .map(|i| hash_value(Some(i)))
                .collect()
        })
        .unwrap_or_default();
    let Plan {
        keep_below,
        held_system,
    } = plan(prior, wire, "instructions", &tools_hash, &hashes);

    let mut removed = 0;
    let mut newly_removed = 0;
    let mut sent_thinking = vec![false; hashes.len()];
    if let Some(input) = wire.get_mut("input").and_then(Value::as_array_mut) {
        // `unit` counts the items that are no reasoning items before the current one.
        let mut unit = 0;
        // Whether the items now passing followed a reasoning item that was taken out.
        let mut orphaned = false;
        let mut out = Vec::with_capacity(input.len());
        for mut item in std::mem::take(input) {
            if is_reasoning_item(&item) {
                let out_before = prior
                    .and_then(|r| r.messages.get(unit))
                    .is_some_and(|m| !m.thinking);
                if unit >= keep_below || out_before {
                    removed += 1;
                    if !out_before {
                        newly_removed += 1;
                    }
                    orphaned = true;
                } else {
                    if let Some(t) = sent_thinking.get_mut(unit) {
                        *t = true;
                    }
                    orphaned = false;
                    out.push(item);
                }
                continue;
            }
            unit += 1;
            if orphaned {
                if ends_model_run(&item) {
                    orphaned = false;
                } else if let Some(o) = item.as_object_mut() {
                    // The provider refuses an item that names its reasoning item (`fc_...`
                    // after `rs_...`) when that item is missing. The id is optional on input.
                    o.remove("id");
                }
            }
            out.push(item);
        }
        *input = out;
    }
    let record = PrefixRecord {
        system: wire.get("instructions").cloned().unwrap_or(Value::Null),
        system_hash: hash_value(wire.get("instructions")),
        tools_hash,
        messages: hashes
            .into_iter()
            .zip(sent_thinking)
            .map(|(hash, thinking)| MessageRecord { hash, thinking })
            .collect(),
    };
    Reconciled {
        removed,
        newly_removed,
        held_system,
        record,
    }
}

/// Removes the thinking blocks of a message and returns how many went. A message left with no
/// content gets a short note, because the provider rejects an empty one.
fn strip_thinking(message: &mut Value) -> usize {
    let Some(blocks) = message.get_mut("content").and_then(Value::as_array_mut) else {
        return 0;
    };
    let before = blocks.len();
    blocks.retain(|b| !is_thinking_block(b));
    let removed = before - blocks.len();
    if blocks.is_empty() {
        blocks.push(serde_json::json!({ "type": "text", "text": "[reasoning removed]" }));
    }
    removed
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn model_ids_are_read_the_way_the_providers_write_them() {
        for yes in [
            "claude-opus-5-5",
            "claude-opus-5-5-20261201",
            "claude-opus-5.5",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
            "claude-fable-5-1",
            "claude-fable-5-2",
            "claude-mythos-5-1",
            "claude-fable",
            "claude-mythos",
            "anthropic.claude-sonnet-5-5-v1:0",
            "us.anthropic.claude-opus-5-6-v1:0",
            "claude-opus-6",
            "CLAUDE-OPUS-5-5",
            "claude-opus-5-5@20261201",
        ] {
            assert!(model_has_preserved_thinking(yes), "{yes}");
        }
        for no in [
            "claude-opus-5",
            "claude-opus-5-20260101",
            "claude-opus-4-7",
            "claude-sonnet-4-6",
            "claude-sonnet-5",
            "claude-haiku-4-5",
            "claude-3-5-sonnet-20241022",
            "claude-opus-4-1-20250805",
            "claude-fable-5-0",
            "claude-opus",
            "gpt-4.1",
            "",
        ] {
            assert!(!model_has_preserved_thinking(no), "{no}");
        }
    }

    #[test]
    fn openai_model_ids_with_bound_reasoning_are_those_from_gpt_6_2() {
        for yes in [
            "gpt-6.2",
            "gpt-6-2",
            "gpt-6.2-codex",
            "gpt-6.3",
            "gpt-7",
            "openai/GPT-6.2",
        ] {
            assert!(model_has_preserved_reasoning(yes), "{yes}");
        }
        for no in [
            "gpt-6",
            "gpt-6.1",
            "gpt-5.5",
            "gpt-5",
            "gpt-4o",
            "gpt-6-20261201",
            "claude-opus-5-5",
            "",
        ] {
            assert!(!model_has_preserved_reasoning(no), "{no}");
        }
    }

    fn wire(system: &str, messages: Vec<Value>) -> Value {
        json!({
            "system": [{ "type": "text", "text": system, "cache_control": { "type": "ephemeral" } }],
            "tools": [{ "name": "t", "description": "d", "input_schema": {} }],
            "messages": messages,
        })
    }

    fn assistant(sig: &str) -> Value {
        json!({ "role": "assistant", "content": [
            { "type": "thinking", "thinking": "", "signature": sig },
            { "type": "text", "text": "ok" }
        ] })
    }

    fn user(t: &str) -> Value {
        json!({ "role": "user", "content": t })
    }

    fn sigs(w: &Value) -> Vec<String> {
        w["messages"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|m| content_blocks(m).to_vec())
            .filter(is_thinking_block)
            .map(|b| b["signature"].as_str().unwrap().to_owned())
            .collect()
    }

    #[test]
    fn a_conversation_with_no_record_loses_its_thinking() {
        let mut w = wire("s", vec![user("a"), assistant("S0"), user("b")]);
        let r = reconcile(None, &mut w);
        assert_eq!(r.removed, 1);
        assert!(sigs(&w).is_empty());
        assert!(!r.record.messages[1].thinking);
    }

    #[test]
    fn a_request_that_extends_the_last_one_keeps_every_block_including_the_new_answer() {
        let mut first = wire("s", vec![user("a")]);
        let prior = reconcile(None, &mut first).record;
        let mut second = wire("s", vec![user("a"), assistant("S0"), user("b")]);
        let r = reconcile(Some(&prior), &mut second);
        assert_eq!(r.removed, 0);
        assert_eq!(sigs(&second), ["S0"]);
        let mut third = wire(
            "s",
            vec![
                user("a"),
                assistant("S0"),
                user("b"),
                assistant("S1"),
                user("c"),
            ],
        );
        let r = reconcile(Some(&r.record), &mut third);
        assert_eq!(r.removed, 0);
        assert_eq!(sigs(&third), ["S0", "S1"]);
    }

    #[test]
    fn a_changed_message_takes_the_thinking_at_and_after_it_and_it_stays_out() {
        let mut a = wire("s", vec![user("a")]);
        let p0 = reconcile(None, &mut a).record;
        let mut b = wire("s", vec![user("a"), assistant("S0"), user("b")]);
        let p1 = reconcile(Some(&p0), &mut b).record;
        let mut c = wire(
            "s",
            vec![
                user("a"),
                assistant("S0"),
                user("b"),
                assistant("S1"),
                user("c"),
            ],
        );
        let p2 = reconcile(Some(&p1), &mut c).record;
        // A fold rewrites the first message.
        let mut d = wire(
            "s",
            vec![
                user("a summary"),
                assistant("S0"),
                user("b"),
                assistant("S1"),
                user("c"),
                assistant("S2"),
                user("d"),
            ],
        );
        let r = reconcile(Some(&p2), &mut d);
        assert_eq!(r.removed, 3, "all of it follows the change");
        assert!(sigs(&d).is_empty());
        // The next request sends the originals again; the proxy takes them out again.
        let mut e = wire(
            "s",
            vec![
                user("a summary"),
                assistant("S0"),
                user("b"),
                assistant("S1"),
                user("c"),
                assistant("S2"),
                user("d"),
                assistant("S3"),
                user("e"),
            ],
        );
        let r = reconcile(Some(&r.record), &mut e);
        assert_eq!(r.removed, 3);
        assert_eq!(
            sigs(&e),
            ["S3"],
            "only the block made after the change stays"
        );
    }

    #[test]
    fn thinking_before_a_late_change_stays() {
        let mut a = wire("s", vec![user("a")]);
        let p0 = reconcile(None, &mut a).record;
        let mut b = wire("s", vec![user("a"), assistant("S0"), user("b")]);
        let p1 = reconcile(Some(&p0), &mut b).record;
        let mut c = wire(
            "s",
            vec![
                user("a"),
                assistant("S0"),
                user("b"),
                assistant("S1"),
                user("c"),
            ],
        );
        let p2 = reconcile(Some(&p1), &mut c).record;
        let mut d = wire(
            "s",
            vec![
                user("a"),
                assistant("S0"),
                user("B!"),
                assistant("S1"),
                user("c"),
            ],
        );
        let r = reconcile(Some(&p2), &mut d);
        assert_eq!(r.removed, 1);
        assert_eq!(sigs(&d), ["S0"]);
    }

    #[test]
    fn a_system_change_alone_is_held_back_and_a_tools_change_takes_everything() {
        let mut a = wire("s", vec![user("a")]);
        let p0 = reconcile(None, &mut a).record;
        let mut b = wire("s", vec![user("a"), assistant("S0"), user("b")]);
        let p1 = reconcile(Some(&p0), &mut b).record;
        let mut c = wire(
            "s plus a pinned rule",
            vec![user("a"), assistant("S0"), user("b")],
        );
        let r = reconcile(Some(&p1), &mut c);
        assert!(r.held_system);
        assert_eq!(c["system"][0]["text"], "s");
        assert_eq!(r.removed, 0);

        let mut d = wire("s", vec![user("a"), assistant("S0"), user("b")]);
        d["tools"] = json!([{ "name": "other", "input_schema": {} }]);
        let r = reconcile(Some(&p1), &mut d);
        assert_eq!(r.removed, 1);
    }

    #[test]
    fn a_system_change_with_a_changed_message_is_taken_and_costs_the_thinking() {
        let mut a = wire("s", vec![user("a")]);
        let p0 = reconcile(None, &mut a).record;
        let mut b = wire("s", vec![user("a"), assistant("S0"), user("b")]);
        let p1 = reconcile(Some(&p0), &mut b).record;
        let mut c = wire("new", vec![user("folded"), assistant("S0"), user("b")]);
        let r = reconcile(Some(&p1), &mut c);
        assert!(!r.held_system);
        assert_eq!(c["system"][0]["text"], "new");
        assert_eq!(r.removed, 1);
    }

    #[test]
    fn thinking_beyond_the_answer_of_the_last_request_is_not_trusted() {
        let mut a = wire("s", vec![user("a")]);
        let p0 = reconcile(None, &mut a).record;
        // Two answers appeared that this proxy never saw requests for.
        let mut b = wire(
            "s",
            vec![
                user("a"),
                assistant("S0"),
                user("b"),
                assistant("S1"),
                user("c"),
            ],
        );
        let r = reconcile(Some(&p0), &mut b);
        assert_eq!(sigs(&b), ["S0"]);
        assert_eq!(r.removed, 1);
    }

    #[test]
    fn a_message_left_empty_gets_a_note_and_redacted_blocks_go_too() {
        let mut w = wire(
            "s",
            vec![
                user("a"),
                json!({ "role": "assistant", "content": [
                    { "type": "redacted_thinking", "data": "xyz" },
                    { "type": "thinking", "signature": "no text field" }
                ] }),
                user("b"),
            ],
        );
        let r = reconcile(None, &mut w);
        assert_eq!(r.removed, 2);
        assert_eq!(
            w["messages"][1]["content"][0]["text"],
            "[reasoning removed]"
        );
    }

    fn rwire(instructions: &str, input: Vec<Value>) -> Value {
        json!({ "instructions": instructions, "tools": [{ "name": "t" }], "input": input })
    }

    fn answer(n: &str) -> Vec<Value> {
        vec![
            json!({ "type": "reasoning", "id": format!("rs_{n}"), "summary": [],
                "encrypted_content": format!("E{n}") }),
            json!({ "type": "message", "role": "assistant", "id": format!("m_{n}"),
                "content": [{ "type": "output_text", "text": n }] }),
        ]
    }

    fn enc(w: &Value) -> Vec<String> {
        w["input"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|i| is_reasoning_item(i))
            .map(|i| i["encrypted_content"].as_str().unwrap().to_owned())
            .collect()
    }

    #[test]
    fn responses_reasoning_is_kept_while_the_prefix_extends_and_goes_when_it_changes() {
        let mut a = rwire("s", vec![user("a")]);
        let p0 = reconcile_responses(None, &mut a).record;
        let mut input = vec![user("a")];
        input.extend(answer("0"));
        input.push(user("b"));
        let mut b = rwire("s", input.clone());
        let r1 = reconcile_responses(Some(&p0), &mut b);
        assert_eq!((r1.removed, enc(&b)), (0, vec!["E0".to_owned()]));
        assert_eq!(b["input"], json!(input), "untouched input is byte-exact");

        input.extend(answer("1"));
        input.push(user("c"));
        let mut c = rwire("s", input.clone());
        let r2 = reconcile_responses(Some(&r1.record), &mut c);
        assert_eq!((r2.removed, enc(&c)), (0, vec!["E0".into(), "E1".into()]));

        // A fold rewrites the first item: everything after it loses its reasoning, for good.
        input[0] = user("a summary");
        let mut d = rwire("s", input.clone());
        let r3 = reconcile_responses(Some(&r2.record), &mut d);
        assert_eq!((r3.removed, r3.newly_removed), (2, 2));
        assert!(enc(&d).is_empty());
        assert_eq!(d["input"].as_array().unwrap().len(), 5);
        // The items the removed reasoning led lose their ids and keep everything else; the
        // user's message after them is not touched.
        let items = d["input"].as_array().unwrap();
        assert!(items[1].get("id").is_none() && items[1]["role"] == "assistant");
        assert_eq!(items[1]["content"][0]["text"], "0");
        let mut e = rwire("s", input);
        let r4 = reconcile_responses(Some(&r3.record), &mut e);
        assert_eq!((r4.removed, r4.newly_removed), (2, 0), "stays out");
    }

    #[test]
    fn a_removed_reasoning_item_takes_the_ids_of_the_items_it_led_and_nothing_else() {
        let call = json!({ "type": "function_call", "id": "fc_1", "call_id": "call_1",
            "name": "read", "arguments": "{}" });
        let out = json!({ "type": "function_call_output", "call_id": "call_1", "output": "ok" });
        let rs = |n: &str| {
            json!({ "type": "reasoning", "id": format!("rs_{n}"), "summary": [],
            "encrypted_content": format!("E{n}") })
        };
        let msg = json!({ "type": "message", "role": "assistant", "id": "m_2",
            "content": [{ "type": "output_text", "text": "done" }] });
        let input = vec![
            user("a"),
            rs("1"),
            call.clone(),
            out.clone(),
            rs("2"),
            msg.clone(),
            user("b"),
        ];
        let mut a = rwire("s", vec![user("a")]);
        let p0 = reconcile_responses(None, &mut a).record;
        // No record for the later items: every reasoning item goes.
        let mut w = rwire("s", input.clone());
        let r = reconcile_responses(Some(&p0), &mut w);
        assert_eq!(r.removed, 1, "only the first fits the record's extension");
        let items = w["input"].as_array().unwrap();
        // Reasoning 1 sat right after the proven prefix and is kept; 2 is beyond it.
        assert_eq!(items[1]["id"], "rs_1");
        assert_eq!(
            items[2]["id"], "fc_1",
            "the kept reasoning keeps its call's id"
        );
        assert!(
            items[4].get("id").is_none(),
            "the message lost its id: {items:?}"
        );
        assert_eq!(items[4]["content"], msg["content"]);

        let mut w = rwire("s", input);
        let r = reconcile_responses(None, &mut w);
        assert_eq!(r.removed, 2);
        let items = w["input"].as_array().unwrap();
        assert_eq!(items.len(), 5);
        assert!(items[1].get("id").is_none());
        assert_eq!(items[1]["call_id"], "call_1");
        assert_eq!(items[1]["arguments"], "{}");
        assert_eq!(items[2], out, "outputs are left as they are");
        assert!(items[3].get("id").is_none());
        assert_eq!(items[4], user("b"));
    }

    #[test]
    fn responses_instructions_are_held_and_a_tools_change_takes_all_reasoning() {
        let mut a = rwire("s", vec![user("a")]);
        let p0 = reconcile_responses(None, &mut a).record;
        let mut input = vec![user("a")];
        input.extend(answer("0"));
        input.push(user("b"));
        let mut b = rwire("s", input.clone());
        let p1 = reconcile_responses(Some(&p0), &mut b).record;
        let mut c = rwire("s plus a rule", input.clone());
        let r = reconcile_responses(Some(&p1), &mut c);
        assert!(r.held_system);
        assert_eq!(c["instructions"], "s");
        assert_eq!(enc(&c), ["E0"]);
        let mut d = rwire("s", input);
        d["tools"] = json!([{ "name": "other" }]);
        assert_eq!(reconcile_responses(Some(&p1), &mut d).removed, 1);
    }

    #[test]
    fn hashes_ignore_cache_control_and_key_order_but_not_text() {
        let a = json!({ "role": "user", "content": [
            { "type": "text", "text": "x", "cache_control": { "type": "ephemeral" } } ] });
        let b = json!({ "content": [{ "text": "x", "type": "text" }], "role": "user" });
        let c = json!({ "role": "user", "content": [{ "type": "text", "text": "y" }] });
        assert_eq!(hash_message(&a), hash_message(&b));
        assert_ne!(hash_message(&a), hash_message(&c));
    }
}
