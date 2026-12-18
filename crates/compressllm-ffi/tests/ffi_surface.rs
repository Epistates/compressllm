use std::ffi::{CStr, CString};

use serde_json::{Value, json};

use compressllm_ffi::{
    SessionBridge, ctx_session_exec, ctx_session_free, ctx_session_new, ctx_string_free,
    ctx_version,
};

const TEST_TENANT_HEX: &str = "7777777777777777777777777777777777777777777777777777777777777777";

#[test]
fn session_bridge_json_roundtrip() {
    let cfg = json!({
        "tenant_hex": TEST_TENANT_HEX,
        "session_tag": "ffi-bridge-test",
        "max_tokens": 32000,
        "cache_profile": "Anthropic"
    })
    .to_string();

    let mut bridge = SessionBridge::from_config_json(Some(&cfg)).expect("valid config");

    let pin_resp: Value = serde_json::from_str(
        &bridge.execute_json(
            &json!({
                "op": "pin_constraint",
                "text": "Always keep L-Pin in system role.",
                "authority": "system"
            })
            .to_string(),
        ),
    )
    .unwrap();
    assert_eq!(pin_resp["ok"], true);

    let ingest_resp: Value = serde_json::from_str(
        &bridge.execute_json(
            &json!({
                "op": "ingest_turn",
                "role": "user",
                "content": "Check crates/compressllm-core/src/kernel.rs invariants I1..I8.",
                "entities": ["crates/compressllm-core/src/kernel.rs"]
            })
            .to_string(),
        ),
    )
    .unwrap();
    assert_eq!(ingest_resp["ok"], true);

    let tail_resp: Value = serde_json::from_str(
        &bridge.execute_json(
            &json!({
                "op": "attach_ephemeral_tail",
                "text": "[hint] post-turn tail stays after L0"
            })
            .to_string(),
        ),
    )
    .unwrap();
    assert_eq!(tail_resp["ok"], true);

    let assemble_resp: Value =
        serde_json::from_str(&bridge.execute_json(r#"{"op":"assemble","profile":"OpenAi"}"#))
            .unwrap();
    assert_eq!(assemble_resp["ok"], true);
    assert_eq!(
        assemble_resp["data"]["assembled"]["system_l_pin"][0]["text"],
        "Always keep L-Pin in system role."
    );
    assert_eq!(
        assemble_resp["data"]["assembled"]["ephemeral_post_turn_tail"][0]["text"],
        "[hint] post-turn tail stays after L0"
    );

    let fork_resp: Value =
        serde_json::from_str(&bridge.execute_json(r#"{"op":"fork_branch","new_branch_id":2}"#))
            .unwrap();
    assert_eq!(fork_resp["ok"], true);

    let stats_resp: Value =
        serde_json::from_str(&bridge.execute_json(r#"{"op":"stats","branch_id":2}"#)).unwrap();
    assert_eq!(stats_resp["ok"], true);
    assert_eq!(stats_resp["data"]["turn_seq"], 2);

    let bad_resp: Value =
        serde_json::from_str(&bridge.execute_json(r#"{"op":"unknown_op"}"#)).unwrap();
    assert_eq!(bad_resp["ok"], false);
    assert!(bad_resp["error"].is_string());
}

#[test]
fn c_abi_lifecycle_and_null_guards() {
    unsafe {
        // Null free calls must be safe no-ops.
        ctx_session_free(std::ptr::null_mut());
        ctx_string_free(std::ptr::null_mut());

        // Malformed config JSON returns NULL rather than panicking.
        let bad_cfg = CString::new("{invalid").unwrap();
        assert!(ctx_session_new(bad_cfg.as_ptr(), std::ptr::null_mut()).is_null());

        // The failure reason is returned through `error_out` when the host asks for it.
        let mut err: *mut std::os::raw::c_char = std::ptr::null_mut();
        assert!(ctx_session_new(bad_cfg.as_ptr(), &mut err).is_null());
        assert!(!err.is_null());
        assert!(
            CStr::from_ptr(err)
                .to_str()
                .unwrap()
                .contains("invalid config JSON")
        );
        ctx_string_free(err);

        // A config without a tenant key is refused: there is no default key.
        assert!(ctx_session_new(std::ptr::null(), std::ptr::null_mut()).is_null());
        let no_key = CString::new(r#"{"session_tag":"x"}"#).unwrap();
        assert!(ctx_session_new(no_key.as_ptr(), std::ptr::null_mut()).is_null());

        let keyed = CString::new(format!(r#"{{"tenant_hex":"{TEST_TENANT_HEX}"}}"#)).unwrap();
        let handle = ctx_session_new(keyed.as_ptr(), std::ptr::null_mut());
        assert!(!handle.is_null());

        // Null handle returns a structured error JSON string (caller still owns string).
        let stats_cmd = CString::new(r#"{"op":"stats"}"#).unwrap();
        let null_err_ptr = ctx_session_exec(std::ptr::null_mut(), stats_cmd.as_ptr());
        assert!(!null_err_ptr.is_null());
        let null_err_val: Value =
            serde_json::from_str(CStr::from_ptr(null_err_ptr).to_str().unwrap()).unwrap();
        assert_eq!(null_err_val["ok"], false);
        ctx_string_free(null_err_ptr);

        // Execute pin + ingest + stats across the C ABI.
        for cmd_str in [
            r#"{"op":"pin_constraint","text":"Strict C ABI safety","authority":"system"}"#,
            r#"{"op":"ingest_turn","role":"user","content":"Hello via C ABI"}"#,
        ] {
            let c_cmd = CString::new(cmd_str).unwrap();
            let out_ptr = ctx_session_exec(handle, c_cmd.as_ptr());
            assert!(!out_ptr.is_null());
            let parsed: Value =
                serde_json::from_str(CStr::from_ptr(out_ptr).to_str().unwrap()).unwrap();
            assert_eq!(parsed["ok"], true);
            ctx_string_free(out_ptr);
        }

        let stats_ptr = ctx_session_exec(handle, stats_cmd.as_ptr());
        let stats_val: Value =
            serde_json::from_str(CStr::from_ptr(stats_ptr).to_str().unwrap()).unwrap();
        assert_eq!(stats_val["ok"], true);
        assert_eq!(stats_val["data"]["turn_seq"], 2);
        ctx_string_free(stats_ptr);

        ctx_session_free(handle);
    }
}

#[test]
fn unknown_authority_or_sensitivity_is_an_error_not_a_default() {
    let mut bridge =
        SessionBridge::from_config_json(Some(&format!(r#"{{"tenant_hex":"{TEST_TENANT_HEX}"}}"#)))
            .unwrap();
    for cmd in [
        r#"{"op":"ingest_turn","role":"user","content":"x","sensitivity":"secret"}"#,
        r#"{"op":"ingest_turn","role":"user","content":"x","authority":"admin"}"#,
        r#"{"op":"pin_constraint","text":"x","sensitivity":"private"}"#,
        r#"{"op":"pin_constraint","text":"x","authority":"root"}"#,
    ] {
        let resp: Value = serde_json::from_str(&bridge.execute_json(cmd)).unwrap();
        assert_eq!(resp["ok"], false, "{cmd}");
        let err = resp["error"].as_str().unwrap();
        assert!(err.contains("unknown"), "{err}");
    }
    // Nothing was ingested by the rejected commands.
    let stats: Value = serde_json::from_str(&bridge.execute_json(r#"{"op":"stats"}"#)).unwrap();
    assert_eq!(stats["data"]["turn_seq"], 0);

    let ok: Value = serde_json::from_str(&bridge.execute_json(
        r#"{"op":"ingest_turn","role":"user","content":"x","sensitivity":"Restricted"}"#,
    ))
    .unwrap();
    assert_eq!(ok["ok"], true);
}

#[test]
fn concurrent_calls_on_one_handle_are_serialized() {
    const THREADS: usize = 8;
    const PER_THREAD: usize = 10;
    unsafe {
        let keyed = CString::new(format!(r#"{{"tenant_hex":"{TEST_TENANT_HEX}"}}"#)).unwrap();
        let handle = ctx_session_new(keyed.as_ptr(), std::ptr::null_mut());
        assert!(!handle.is_null());
        let addr = handle as usize;
        let workers: Vec<_> = (0..THREADS)
            .map(|t| {
                std::thread::spawn(move || {
                    let handle = addr as *mut compressllm_ffi::CtxSessionHandle;
                    for i in 0..PER_THREAD {
                        let cmd = CString::new(format!(
                            r#"{{"op":"ingest_turn","role":"user","content":"thread {t} turn {i}"}}"#
                        ))
                        .unwrap();
                        let out = ctx_session_exec(handle, cmd.as_ptr());
                        let v: Value =
                            serde_json::from_str(CStr::from_ptr(out).to_str().unwrap()).unwrap();
                        assert_eq!(v["ok"], true);
                        ctx_string_free(out);
                    }
                })
            })
            .collect();
        for w in workers {
            w.join().unwrap();
        }
        let stats_cmd = CString::new(r#"{"op":"stats"}"#).unwrap();
        let out = ctx_session_exec(handle, stats_cmd.as_ptr());
        let v: Value = serde_json::from_str(CStr::from_ptr(out).to_str().unwrap()).unwrap();
        assert_eq!(v["data"]["turn_seq"], (THREADS * PER_THREAD) as u64);
        ctx_string_free(out);
        ctx_session_free(handle);
    }
}

#[test]
fn version_function_reports_the_crate_version() {
    let v = unsafe { CStr::from_ptr(ctx_version()) };
    assert_eq!(v.to_str().unwrap(), env!("CARGO_PKG_VERSION"));
}
