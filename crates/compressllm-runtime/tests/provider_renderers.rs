use compressllm_core::algebra::{AuthorityTier, TrustMask};
use compressllm_core::assembler::{AssembledPrompt, RenderedBlock};
use compressllm_core::{HandleId, LsmLevel, ProviderCacheProfile, TurnRole};
use compressllm_runtime::providers::{
    GeminiRenderer, NativeHistory, OpenAiRenderer, OpenAiResponsesRenderer, render_for_profile,
    render_for_profile_with,
};
use serde_json::{Value, json};

fn block(
    role: TurnRole,
    level: LsmLevel,
    text: &str,
    source_turn: Option<u64>,
    source_handle: Option<HandleId>,
) -> RenderedBlock {
    let trust = match role {
        TurnRole::System => AuthorityTier::System,
        TurnRole::User => AuthorityTier::User,
        TurnRole::Assistant => AuthorityTier::Assistant,
        TurnRole::Tool => AuthorityTier::ToolOutput,
    };
    RenderedBlock {
        role,
        text: text.to_owned(),
        trust_mask: TrustMask::from_tier(trust),
        level,
        calibrated_tokens: 10,
        guard_tokens: 10,
        cache_breakpoint: false,
        source_turn,
        source_handle,
    }
}

fn sample_assembled() -> AssembledPrompt {
    AssembledPrompt {
        system_l_pin: vec![block(
            TurnRole::System,
            LsmLevel::LPin,
            "Stay concise.",
            None,
            None,
        )],
        history_l3: vec![],
        history_l2: vec![],
        history_l1: vec![],
        history_l0: vec![
            block(
                TurnRole::User,
                LsmLevel::L0,
                "First user part.",
                Some(1),
                None,
            ),
            block(
                TurnRole::User,
                LsmLevel::L0,
                "Second user part.",
                Some(2),
                None,
            ),
            block(
                TurnRole::Assistant,
                LsmLevel::L0,
                "First model reply.",
                Some(3),
                None,
            ),
            block(
                TurnRole::Assistant,
                LsmLevel::L0,
                "Second model part.",
                Some(4),
                None,
            ),
            block(
                TurnRole::Tool,
                LsmLevel::L0,
                "{\"ok\":true}",
                Some(5),
                Some(HandleId::main(5)),
            ),
        ],
        ephemeral_post_turn_tail: vec![block(
            TurnRole::User,
            LsmLevel::L0,
            "[Stale: #1 superseded]",
            None,
            None,
        )],
        prefix_hash: [0xab; 32],
        total_calibrated_tokens: 70,
        total_guard_tokens: 70,
        effective_limit: 4096,
        tool_schema_hash: [0xcd; 32],
        cache_key_material: "sess:abababababababab".into(),
    }
}

fn sample_tools() -> Vec<Value> {
    vec![json!({
        "name": "ctx_read",
        "description": "Read a handle.",
        "input_schema": {
            "type": "object",
            "properties": { "ref_id": { "type": "string" } },
            "required": ["ref_id"]
        }
    })]
}

#[test]
fn gemini_renderer_emits_tools_coalesces_roles_and_exposes_cache_metadata() {
    let assembled = sample_assembled();
    let tools = sample_tools();
    let wire = GeminiRenderer::default()
        .render_wire_with(&assembled, &tools, &NativeHistory::default())
        .unwrap();

    // Existing render_wire delegates cleanly without tools.
    let no_tools = GeminiRenderer::default().render_wire(&assembled).unwrap();
    assert!(no_tools.payload.get("tools").is_none());

    // Function declarations emitted and input_schema normalized to parameters.
    let decls = wire.payload["tools"][0]["functionDeclarations"]
        .as_array()
        .expect("functionDeclarations array");
    assert_eq!(decls.len(), 1);
    assert_eq!(decls[0]["name"], "ctx_read");
    assert!(decls[0].get("parameters").is_some());
    assert!(decls[0].get("input_schema").is_none());

    // Consecutive same-role blocks coalesced while preserving parts in order.
    let contents = wire.payload["contents"].as_array().unwrap();
    assert_eq!(
        contents.len(),
        3,
        "expected user, model, user; got {contents:?}"
    );
    assert_eq!(contents[0]["role"], "user");
    assert_eq!(contents[0]["parts"].as_array().unwrap().len(), 2);
    assert_eq!(contents[0]["parts"][0]["text"], "First user part.");
    assert_eq!(contents[0]["parts"][1]["text"], "Second user part.");
    assert_eq!(contents[1]["role"], "model");
    assert_eq!(contents[1]["parts"].as_array().unwrap().len(), 2);
    assert_eq!(contents[2]["role"], "user");
    // Tool block + ephemeral tail coalesced into trailing user content block.
    assert_eq!(contents[2]["parts"].as_array().unwrap().len(), 2);

    // Explicit cachedContent prefix hash metadata.
    assert_eq!(
        wire.payload["cacheMetadata"]["cached_content_prefix_hash"],
        hex::encode(assembled.prefix_hash)
    );

    // render_for_profile wires tools through for Gemini.
    let via_profile = render_for_profile(ProviderCacheProfile::Gemini, &assembled, &tools).unwrap();
    assert_eq!(via_profile.payload["tools"], wire.payload["tools"]);
}

#[test]
fn gemini_renderer_substitutes_native_history_via_render_for_profile_with() {
    let assembled = sample_assembled();
    let tools = sample_tools();
    let mut native = NativeHistory::default();
    native.push(
        json!({
            "role": "user",
            "parts": [{
                "functionResponse": {
                    "name": "ctx_read",
                    "response": { "ok": true }
                }
            }]
        }),
        &[5],
    );

    let wire =
        render_for_profile_with(ProviderCacheProfile::Gemini, &assembled, &tools, &native).unwrap();
    let contents = wire.payload["contents"].as_array().unwrap();
    let last_parts = contents.last().unwrap()["parts"].as_array().unwrap();
    assert_eq!(last_parts[0]["functionResponse"]["name"], "ctx_read");
    assert_eq!(last_parts[1]["text"], "[Stale: #1 superseded]");
}

#[test]
fn openai_renderer_preserves_tool_role_without_native_history() {
    let assembled = sample_assembled();
    let wire = OpenAiRenderer::default()
        .render_wire(&assembled, &sample_tools())
        .unwrap();
    let messages = wire.payload["messages"].as_array().unwrap();
    let tool_msg = messages
        .iter()
        .find(|m| m["role"] == "tool")
        .expect("tool role must be preserved even without NativeHistory");
    assert_eq!(tool_msg["tool_call_id"], "#5");
    assert_eq!(tool_msg["content"], "{\"ok\":true}");

    assert!(
        wire.prefix_units
            .iter()
            .any(|u| u.role == "tool" && u.text == "{\"ok\":true}")
    );
}

#[test]
fn openai_responses_renderer_emits_instructions_input_tools_and_cache_key() {
    let assembled = sample_assembled();
    let tools = sample_tools();
    let wire = OpenAiResponsesRenderer::default()
        .render_wire(&assembled, &tools)
        .unwrap();

    assert_eq!(wire.payload["instructions"], "Stay concise.");
    assert_eq!(
        wire.payload["prompt_cache_key"],
        assembled.cache_key_material
    );
    assert_eq!(wire.payload["tools"].as_array().unwrap().len(), 1);

    let input = wire.payload["input"].as_array().unwrap();
    assert_eq!(input.len(), 6);
    assert_eq!(input[0]["role"], "user");
    assert_eq!(input[0]["content"], "First user part.");
    assert_eq!(input[2]["type"], "message");
    assert_eq!(input[2]["role"], "assistant");
    assert_eq!(input[4]["type"], "function_call_output");
    assert_eq!(input[4]["call_id"], "#5");
    assert_eq!(input[4]["output"], "{\"ok\":true}");
    assert_eq!(input[5]["role"], "user");
    assert_eq!(input[5]["content"], "[Stale: #1 superseded]");
}

#[test]
fn openai_responses_renderer_spreads_array_native_history_items() {
    let assembled = sample_assembled();
    let mut native = NativeHistory::default();
    native.push(
        json!([
            { "type": "reasoning", "id": "rs_1", "encrypted_content": "abc==" },
            { "type": "function_call", "call_id": "call_5", "name": "ctx_read", "arguments": "{}" }
        ]),
        &[3, 4],
    );
    let wire = OpenAiResponsesRenderer::default()
        .render_wire_with(&assembled, &[], &native)
        .unwrap();
    let input = wire.payload["input"].as_array().unwrap();
    assert!(
        input
            .iter()
            .any(|i| i["type"] == "reasoning" && i["id"] == "rs_1")
    );
    assert!(
        input
            .iter()
            .any(|i| i["type"] == "function_call" && i["call_id"] == "call_5")
    );
    assert_eq!(
        input.iter().filter(|i| i["id"] == "rs_1").count(),
        1,
        "native entry spanning multiple turns must emit once"
    );
}
