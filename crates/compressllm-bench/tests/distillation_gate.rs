use std::collections::BTreeSet;

use serde_json::Value;

use compressllm_bench::{
    DistillationFailureKind, export_dpo_jsonl, export_sft_jsonl, render_distillation_markdown,
    run_failure_driven_distillation,
};

#[test]
fn failure_driven_distillation_is_deterministic_and_covers_all_classes() {
    let r1 = run_failure_driven_distillation(42);
    let r2 = run_failure_driven_distillation(42);
    assert_eq!(r1, r2);

    assert_eq!(r1.ecc_catch_rate, 1.0);
    assert_eq!(r1.samples.len(), 4);

    let categories: BTreeSet<DistillationFailureKind> =
        r1.samples.iter().map(|s| s.failure_kind).collect();
    assert!(categories.contains(&DistillationFailureKind::PolarityFlip));
    assert!(categories.contains(&DistillationFailureKind::DroppedLiteral));
    assert!(categories.contains(&DistillationFailureKind::ConstraintOmission));
    assert!(categories.contains(&DistillationFailureKind::StaleSupersedeConfusion));
}

#[test]
fn distillation_jsonl_exporters_and_markdown_are_valid() {
    let report = run_failure_driven_distillation(42);

    let sft = export_sft_jsonl(&report);
    let sft_lines: Vec<&str> = sft.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(sft_lines.len(), 4);
    for line in sft_lines {
        let v: Value = serde_json::from_str(line).expect("valid SFT JSON line");
        let msgs = v["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["role"], "user");
        assert_eq!(msgs[2]["role"], "assistant");
    }

    let dpo = export_dpo_jsonl(&report);
    let dpo_lines: Vec<&str> = dpo.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(dpo_lines.len(), 4);
    for line in dpo_lines {
        let v: Value = serde_json::from_str(line).expect("valid DPO JSON line");
        assert!(v["prompt"].is_string());
        assert!(v["chosen"].is_string());
        assert!(v["rejected"].is_string());
        assert_ne!(v["chosen"], v["rejected"]);
    }

    let md = render_distillation_markdown(&report);
    assert!(md.contains("ACON Failure-Driven Distillation"));
    assert!(md.contains("100.0%"));
}
