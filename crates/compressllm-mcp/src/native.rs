//! Choosing which client messages go upstream as the client sent them.
//!
//! The kernel holds every message as text and decides what stays word for word. A message that
//! stays can be sent as the structured message it was (tool calls, tool results, images, thinking
//! blocks with their signatures) instead of its text form. The rules:
//!
//! - A message goes out as sent only if every turn the kernel took from it is still in the
//!   verbatim part of the prompt. A folded message is not sent; its summary stands for it.
//! - A tool call and its results stand or fall together. If one message of such a group is not
//!   sent as sent, none is, and the group appears as the kernel's text. A provider rejects a result
//!   without its call and a call without its result, so no half is ever sent.
//! - A message is sent whole: a thinking block keeps its signature and its place in the turn
//!   that owns it, and is never kept without that turn.
//! - The assistant messages of a tool loop still running (everything after the last prompt) are
//!   pinned when they carry thinking blocks. A provider requires those blocks back unchanged, or
//!   it rejects the request (Anthropic answers 400 when the loop continues without them), and the
//!   block is bound to the text of its message. So a pinned message goes out exactly as the
//!   client sent it, even when the kernel scrubbed or externalized some of its text. That exposes
//!   nothing new: the upstream produced the message itself. Tool results are different. They come
//!   from the user's machine, so a result in a pinned group still shows the kernel's text.
//! - Thinking of older assistant messages is optional. A message that is shown as text loses its
//!   thinking, which the providers allow. The thinking blocks that are sent must still form an
//!   unbroken run up to the newest one, so once an older message drops its thinking, every
//!   message before it drops its own as well. Models that bind thinking to the whole prefix need
//!   more than this, and the `thinking` module handles them after the prompt is built.
//! - A system message in the middle of an Anthropic conversation is a message like any other and
//!   stays where it is. It is no prompt, so it does not end the tool loop before it.
//! - Text the kernel changed (a secret it removed, a long tool output it replaced with a handle)
//!   is not sent in its original form. A tool result or user message gets the kernel's text in
//!   place of its own, and keeps its other blocks (images, other tool results). An assistant
//!   message whose text changed is shown as the kernel's text instead.
//! - An image stays verbatim while its message is sent as sent. Once the message is folded, the
//!   kernel's stub says an image was there and its bytes are in the blob store.
//! - The client's `cache_control` markers are dropped: the kernel places the provider's cache
//!   breakpoints, and the provider limits how many there may be.

use std::collections::BTreeMap;

use serde_json::Value;

use compressllm_core::assembler::RenderedBlock;
use compressllm_core::message::tool_groups;
use compressllm_core::message::{
    ContentShape, Message, Part, Role, message_to_anthropic, message_to_openai,
    message_to_responses,
};
use compressllm_runtime::providers::NativeHistory;

use crate::conversation::{ClientMessage, Dialect, SeenMessage, Slot};

/// How the kernel's version of one message compares with the client's.
enum Fit {
    /// Send the client's message, with these swaps of text the kernel changed.
    Send(Vec<(Slot, String)>),
    /// Do not send it as sent.
    Demote,
}

/// `pinned` marks a message whose thinking blocks the provider requires: the kernel's rewording
/// of its text does not demote it.
fn fit(msg: &ClientMessage, seen: &SeenMessage, l0: &BTreeMap<u64, String>, pinned: bool) -> Fit {
    if msg.turns.len() != seen.turns.len() || seen.turns.iter().all(Option::is_none) {
        return Fit::Demote;
    }
    let mut swaps = Vec::new();
    for (turn, seq) in msg.turns.iter().zip(&seen.turns) {
        let Some(seq) = seq else { continue };
        let Some(shown) = l0.get(seq) else {
            return Fit::Demote;
        };
        if turn.image.is_some() || *shown == turn.text || pinned {
            continue;
        }
        match turn.slot {
            Slot::Other => return Fit::Demote,
            // A swap that has no part to land on would send the original text out.
            Slot::ToolResult(k)
                if !matches!(
                    msg.neutral.as_ref().and_then(|n| n.parts.get(k)),
                    Some(Part::ToolResult { .. })
                ) =>
            {
                return Fit::Demote;
            }
            slot => swaps.push((slot, shown.clone())),
        }
    }
    Fit::Send(swaps)
}

fn render(
    dialect: Dialect,
    original: &Message,
    swaps: &[(Slot, String)],
    drop_thinking: bool,
) -> Value {
    let mut m = original.clone();
    m.strip_cache_control();
    if drop_thinking {
        m.parts.retain(|p| !p.is_thinking());
    }
    for (slot, text) in swaps {
        match slot {
            Slot::ToolResult(k) => {
                if let Some(Part::ToolResult { content, shape, .. }) = m.parts.get_mut(*k) {
                    let images: Vec<Part> = content
                        .iter()
                        .filter(|p| matches!(p, Part::Image { .. }))
                        .cloned()
                        .collect();
                    let mut new = vec![Part::text(text.clone())];
                    *shape = if images.is_empty() {
                        ContentShape::String
                    } else {
                        ContentShape::Array
                    };
                    new.extend(images);
                    *content = new;
                }
            }
            Slot::UserText => {
                let mut first = true;
                m.parts.retain_mut(|p| match p {
                    Part::Text { text: t, .. } if first => {
                        first = false;
                        t.clone_from(text);
                        true
                    }
                    Part::Text { .. } => false,
                    _ => true,
                });
                if first {
                    m.parts.insert(0, Part::text(text.clone()));
                }
            }
            Slot::Other => {}
        }
    }
    match dialect {
        Dialect::AnthropicMessages => message_to_anthropic(&m),
        Dialect::OpenAiChat => message_to_openai(&m),
        // A run of the model's items is several items, sent together.
        Dialect::OpenAiResponses => Value::Array(message_to_responses(&m)),
    }
}

/// The messages to send as the client sent them, given what the kernel kept word for word.
///
/// `l0` is the verbatim part of the assembled prompt. `seen` is the proxy's record of the kernel
/// turns of each message, in the order of `messages`.
pub(crate) fn plan_native(
    dialect: Dialect,
    messages: &[ClientMessage],
    seen: &[SeenMessage],
    l0: &[RenderedBlock],
) -> NativeHistory {
    let mut native = NativeHistory::default();
    if seen.len() < messages.len() || messages.iter().any(|m| m.neutral.is_none()) {
        return native;
    }
    let mut shown: BTreeMap<u64, String> = BTreeMap::new();
    for b in l0 {
        if let Some(t) = b.source_turn {
            shown.entry(t).or_default().push_str(&b.text);
        }
    }
    let neutral: Vec<Message> = messages.iter().filter_map(|m| m.neutral.clone()).collect();
    let active_loop = active_loop_start(&neutral);
    let fits: Vec<Fit> = messages
        .iter()
        .zip(seen)
        .enumerate()
        .map(|(i, (m, s))| {
            let pinned =
                i >= active_loop && neutral[i].role == Role::Assistant && neutral[i].has_thinking();
            fit(m, s, &shown, pinned)
        })
        .collect();
    let groups = tool_groups(&neutral);
    let sent: Vec<bool> = (0..fits.len())
        .map(|i| {
            matches!(fits[i], Fit::Send(_))
                && groups
                    .members_of(i)
                    .iter()
                    .all(|&j| matches!(fits[j], Fit::Send(_)))
        })
        .collect();
    // Walking from the newest message back, the first assistant message with thinking that is
    // not sent as sent breaks the run: older thinking must go too.
    let mut broken = false;
    let mut drop_thinking = vec![false; fits.len()];
    for i in (0..fits.len()).rev() {
        if neutral[i].role != Role::Assistant || !neutral[i].has_thinking() {
            continue;
        }
        if !sent[i] {
            broken = true;
        } else if broken {
            drop_thinking[i] = true;
        }
    }
    for (i, f) in fits.iter().enumerate() {
        let Fit::Send(swaps) = f else { continue };
        if !sent[i] {
            continue;
        }
        let turns: Vec<u64> = seen[i].turns.iter().flatten().copied().collect();
        native.push(
            render(dialect, &neutral[i], swaps, drop_thinking[i]),
            &turns,
        );
    }
    native
}

/// The index of the first message of the tool loop still running: the message after the last
/// prompt. It is the length of the list when the last message is a prompt, so no loop runs.
///
/// A system message in the middle of a conversation is not a prompt: an operator appends one after
/// the tool results of a running loop, and the loop goes on.
fn active_loop_start(messages: &[Message]) -> usize {
    messages
        .iter()
        .rposition(|m| m.is_prompt() && m.role != Role::System)
        .map_or(0, |p| p + 1)
}
