use compressllm_compactors::{
    CompositeSegmenter, ScrubMode, SecretPiiScrubber, Tier0Deterministic, diff::UnifiedDiffResult,
    diff::unified_line_diff, segmenters::ast::AstCodeSegmenter,
    segmenters::log::clean_log_for_display, toc::SmartPage1TocBuilder,
};
use compressllm_core::{
    AuthorityTier, BlobId, BlobKind, BranchId, DataFormat, DefaultHeuristicEstimator, HandleId,
    KernelEvent, SensitivityTier, SessionConfig, SessionKernel, TokenEstimator, TurnRole,
    segment::Segmenter,
};
use smallvec::SmallVec;

#[test]
fn ast_segmenter_extracts_rust_python_and_typescript_symbols_losslessly() {
    let ast = AstCodeSegmenter::new();
    let est = DefaultHeuristicEstimator;

    let rust_src = r#"use std::fmt;

pub struct AuthConfig {
    pub leeway_secs: u64,
}

pub fn validate_jwt(token: &str, cfg: &AuthConfig) -> bool {
    !token.is_empty() && cfg.leeway_secs <= 300
}
"#;
    let rs_atoms = ast.segment_code(
        BlobId([1u8; 32]),
        "src/auth.rs",
        rust_src.as_bytes(),
        400,
        &est,
    );
    assert_eq!(rs_atoms.len(), 2);
    assert_eq!(
        rs_atoms[0].label.as_deref(),
        Some("src/auth.rs::AuthConfig")
    );
    assert_eq!(
        rs_atoms[1].label.as_deref(),
        Some("src/auth.rs::validate_jwt")
    );
    let joined_rs: String = rs_atoms.iter().map(|a| a.text.as_str()).collect();
    assert_eq!(joined_rs, rust_src);

    let py_src = "import os\n\nclass TokenStore:\n    def get(self, k):\n        return None\n\ndef verify_exp(ts):\n    return ts > 0\n";
    let py_atoms = ast.segment_code(
        BlobId([2u8; 32]),
        "auth/store.py",
        py_src.as_bytes(),
        400,
        &est,
    );
    assert_eq!(py_atoms.len(), 2);
    assert_eq!(
        py_atoms[0].label.as_deref(),
        Some("auth/store.py::TokenStore")
    );
    assert_eq!(
        py_atoms[1].label.as_deref(),
        Some("auth/store.py::verify_exp")
    );
    let joined_py: String = py_atoms.iter().map(|a| a.text.as_str()).collect();
    assert_eq!(joined_py, py_src);

    let ts_src = "export interface SessionUser { id: string; }\n\nexport function checkRole(u: SessionUser): boolean {\n  return u.id.length > 0;\n}\n";
    let ts_atoms = ast.segment_code(
        BlobId([3u8; 32]),
        "web/session.ts",
        ts_src.as_bytes(),
        400,
        &est,
    );
    assert_eq!(ts_atoms.len(), 2);
    assert_eq!(
        ts_atoms[0].label.as_deref(),
        Some("web/session.ts::SessionUser")
    );
    assert_eq!(
        ts_atoms[1].label.as_deref(),
        Some("web/session.ts::checkRole")
    );
    let joined_ts: String = ts_atoms.iter().map(|a| a.text.as_str()).collect();
    assert_eq!(joined_ts, ts_src);
}

#[test]
fn log_cleaning_and_structured_table_segmentation() {
    let noisy_log = "\x1b[32mCompiling\x1b[0m pkg v0.1\n\
        Downloading 10%\rDownloading 50%\rDownloading 100%\n\
        thread 'main' panicked at src/lib.rs:10\n\
          at frame_loop()\n\
          at frame_loop()\n\
          at frame_loop()\n\
          at frame_loop()\n\
        FAILED test_auth\n";

    let cleaned = clean_log_for_display(noisy_log);
    assert!(!cleaned.contains("\x1b[32m"));
    assert!(cleaned.contains("Downloading 100%"));
    assert!(!cleaned.contains("Downloading 10%"));
    assert!(cleaned.contains("3 identical lines collapsed"));
    assert!(cleaned.contains("FAILED test_auth"));

    let seg = CompositeSegmenter::new();
    let est = DefaultHeuristicEstimator;
    let mut table = String::from("| endpoint | status | latency |\n|---|---|---|\n");
    for i in 0..30 {
        table.push_str(&format!("| /v1/item/{i} | 200 | {i}ms |\n"));
    }
    let atoms = seg.segment(
        BlobId([4u8; 32]),
        &BlobKind::StructuredData {
            format: DataFormat::MarkdownTable,
        },
        table.as_bytes(),
        300,
        &est,
    );
    assert!(atoms.len() >= 2);
    for a in &atoms {
        assert!(
            a.label
                .as_deref()
                .unwrap()
                .contains("| endpoint | status |")
        );
    }
}

#[test]
fn secret_scrubber_redacts_and_escalates_sensitivity() {
    let raw = b"export AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE\nexport GH=ghp_1234567890abcdef1234567890\n";

    let redactor = SecretPiiScrubber::new(ScrubMode::Redact);
    let redacted = redactor.scan_and_apply(raw, SensitivityTier::Internal);
    assert_eq!(redacted.findings.len(), 2);
    let s = std::str::from_utf8(&redacted.bytes).unwrap();
    assert!(s.contains("[REDACTED_SECRET:AWS_KEY]"));
    assert!(s.contains("[REDACTED_SECRET:GITHUB_TOKEN]"));
    assert!(!s.contains("AKIAIOSFODNN7EXAMPLE"));

    let escalator = SecretPiiScrubber::new(ScrubMode::EscalateToRestricted);
    let esc = escalator.scan_and_apply(raw, SensitivityTier::Internal);
    assert_eq!(esc.effective_sensitivity, SensitivityTier::Restricted);
    assert_eq!(esc.bytes.as_slice(), raw.as_slice());
}

/// Phase 2 Exit Gate:
/// 40-turn realistic repeated-file-read coding trace proving:
/// 1) >50% lossless token reduction strictly via zero-LLM `Tier0Deterministic`,
/// 2) 100% raw byte reconstruction (`I1`) in `SessionKernel`,
/// 3) 0 KV-prefix cache breaks (`I4`) on prior `L0` pieces during forward-only file dedup.
#[test]
fn phase2_exit_gate_repeated_file_read_trace_cuts_over_50_percent_losslessly() {
    let tier0 = Tier0Deterministic::new(ScrubMode::Redact, 600);
    let est = DefaultHeuristicEstimator;
    let mut kernel = SessionKernel::new(SessionConfig::new(
        compressllm_core::TenantKey::from_bytes([0x5a; 32]),
    ))
    .unwrap();

    let make_large_rust_file = |leeway: u64| {
        let mut s = String::from("// src/auth.rs\nuse std::collections::BTreeMap;\n\n");
        for i in 0..35 {
            s.push_str(&format!(
                "pub fn handler_{i}(input: &str) -> bool {{\n    let len = input.len();\n    len > {i}\n}}\n\n"
            ));
        }
        s.push_str(&format!(
            "pub fn active_buggy_fn(clock_skew: u64) -> bool {{\n    clock_skew <= {leeway}\n}}\n"
        ));
        s
    };

    let rs_v1 = make_large_rust_file(0);
    let rs_v2 = make_large_rust_file(300);
    let huge_log = {
        let mut l = String::from("\x1b[31mCompiling auth v0.1.0\x1b[0m\n");
        for i in 0..80 {
            l.push_str("  at runtime::executor::poll_frame(0xdeadbeef)\n");
            if i == 75 {
                l.push_str("FAILED test_clock_skew (exit=1)\n");
            }
        }
        l
    };

    let mut raw_tokens_total = 0u64;
    let mut tier0_tokens_total = 0u64;
    let mut expected_raw_bytes = Vec::new();
    let mut prev_snapshot: Option<(String, HandleId)> = None;
    let mut first_prefix_snapshot: Option<Vec<String>> = None;

    for turn in 1..=40u64 {
        let (kind, uri, bytes) = if turn % 4 == 1 {
            let src = if turn < 20 { &rs_v1 } else { &rs_v2 };
            (
                BlobKind::CodeSnapshot {
                    uri: "src/auth.rs".into(),
                    live_resource: true,
                },
                Some("src/auth.rs"),
                src.as_bytes().to_vec(),
            )
        } else if turn % 4 == 2 {
            (BlobKind::LogOutput, None, huge_log.as_bytes().to_vec())
        } else {
            let msg = format!(
                "Turn {turn}: inspected handler and verifying src/auth.rs::active_buggy_fn behavior."
            );
            (BlobKind::TurnText, None, msg.into_bytes())
        };

        let raw_str = std::str::from_utf8(&bytes).unwrap();
        raw_tokens_total += est.estimate(raw_str).estimated;

        let bid = compressllm_core::wire::hash_blob(&kernel.config().tenant, b"bench", &bytes);
        let atoms = tier0.segment(bid, &kind, &bytes, 400, &est);
        let handle = HandleId::main(turn as u32);
        let prev_ref = prev_snapshot.as_ref().map(|(s, h)| (s.as_str(), *h));
        let prep = tier0.prepare_ingest(
            uri,
            prev_ref,
            &kind,
            &bytes,
            SensitivityTier::Internal,
            handle,
            400,
            &est,
            &atoms,
        );
        tier0_tokens_total += est.estimate(&prep.prompt_text).estimated;

        if uri.is_some() {
            prev_snapshot = Some((raw_str.to_owned(), handle));
        }

        // Also feed into SessionKernel and assert forward-only L0 prefix stability!
        expected_raw_bytes.extend_from_slice(&bytes);
        kernel
            .step(
                KernelEvent::IngestTurn {
                    branch_id: BranchId::MAIN,
                    role: if matches!(kind, BlobKind::TurnText) {
                        TurnRole::User
                    } else {
                        TurnRole::Tool
                    },
                    authority: AuthorityTier::ToolOutput,
                    sensitivity: prep.sensitivity,
                    kind,
                    bytes,
                    entities: SmallVec::new(),
                    timestamp_ns: turn * 100,
                },
                &est,
            )
            .unwrap();

        if turn == 2 {
            let prompt = kernel.assemble(BranchId::MAIN, &est).unwrap();
            first_prefix_snapshot =
                Some(prompt.history_l0.iter().map(|b| b.text.clone()).collect());
        } else if turn == 5 {
            // Turn 5 re-reads `src/auth.rs`; turns 1..=2 in L0 MUST stay byte-identical (0 prefix break!)
            let prompt = kernel.assemble(BranchId::MAIN, &est).unwrap();
            let snap = first_prefix_snapshot.as_ref().unwrap();
            assert_eq!(prompt.history_l0[0].text, snap[0]);
            assert_eq!(prompt.history_l0[1].text, snap[1]);
        }
    }

    let reduction_pct = 100.0 * (1.0 - (tier0_tokens_total as f64 / raw_tokens_total as f64));
    assert!(
        tier0_tokens_total * 2 < raw_tokens_total,
        "expected >50% Tier 0 lossless token reduction, got {reduction_pct:.1}% ({tier0_tokens_total}/{raw_tokens_total})"
    );
    assert_eq!(
        kernel.reconstruct_raw(BranchId::MAIN).unwrap(),
        expected_raw_bytes
    );

    // Check SmartPage1Toc + UnifiedDiff sanity
    let toc = SmartPage1TocBuilder::build(
        &tier0.segment(
            BlobId([8u8; 32]),
            &BlobKind::CodeSnapshot {
                uri: "src/auth.rs".into(),
                live_resource: true,
            },
            rs_v1.as_bytes(),
            300,
            &est,
        ),
        300,
        &est,
        5,
    )
    .unwrap();
    assert!(toc.contains("ToC"));
    assert!(matches!(
        unified_line_diff(&rs_v1, &rs_v2, 16),
        UnifiedDiffResult::Changed {
            added: 1,
            removed: 1,
            ..
        }
    ));
}
