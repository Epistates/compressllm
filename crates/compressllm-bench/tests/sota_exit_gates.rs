use compressllm_bench::{
    SystemKind, evaluate_all_baselines, render_json, render_markdown, run_all_ablations,
    run_full_benchmark,
};

#[tokio::test]
async fn exit_gate_4_axis_sota_win_over_all_baselines() {
    let results = evaluate_all_baselines(42).await;
    assert_eq!(results.len(), 5);

    let find = |kind: SystemKind| -> &compressllm_bench::BenchmarkMetrics {
        results
            .iter()
            .find(|(k, _)| *k == kind)
            .map(|(_, m)| m)
            .expect("baseline present")
    };

    let raw = find(SystemKind::RawFullContext);
    let rolling = find(SystemKind::NaiveRolling);
    let anchored = find(SystemKind::AnchoredIterative);
    let lcm = find(SystemKind::LcmNodeDag);
    let ours = find(SystemKind::CompressLlmVNext);

    // Axis 1: Accuracy & Global Aggregation
    assert_eq!(ours.oolong_exact_accuracy_pct, 100.0);
    assert!(ours.oolong_exact_accuracy_pct > raw.oolong_exact_accuracy_pct);
    assert!(ours.oolong_exact_accuracy_pct > rolling.oolong_exact_accuracy_pct);
    assert!(ours.oolong_exact_accuracy_pct > anchored.oolong_exact_accuracy_pct);
    assert_eq!(ours.locomo_temporal_accuracy_pct, 100.0);
    assert_eq!(ours.longmemeval_update_abstention_pct, 100.0);
    assert_eq!(ours.coding_recall_accuracy_pct, 100.0);

    // Axis 2: Governance, Security & Polarity Reliability
    assert_eq!(ours.cliff_retention_r1_pct, 100.0);
    assert_eq!(ours.cliff_retention_r5_pct, 100.0);
    assert_eq!(ours.cliff_retention_r20_pct, 100.0);
    assert!(rolling.cliff_retention_r5_pct < 30.0);
    assert_eq!(ours.eviction_drop_rate_pct, 0.0);
    assert_eq!(ours.egress_leak_rate_pct, 0.0);
    assert_eq!(ours.polarity_flip_rate_pct, 0.0);

    // Axis 3: True Cache-Adjusted Cost & KV-Cache Prefix Hit Ratio
    assert!(
        ours.total_cost_usd < raw.total_cost_usd,
        "ours={} vs raw={}",
        ours.total_cost_usd,
        raw.total_cost_usd
    );
    assert!(
        ours.total_cost_usd < rolling.total_cost_usd,
        "ours={} vs rolling={}",
        ours.total_cost_usd,
        rolling.total_cost_usd
    );
    assert!(
        ours.total_cost_usd < lcm.total_cost_usd,
        "ours={} vs lcm={}",
        ours.total_cost_usd,
        lcm.total_cost_usd
    );
    assert!(
        ours.kv_cache_hit_ratio_pct > rolling.kv_cache_hit_ratio_pct
            && ours.kv_cache_hit_ratio_pct > lcm.kv_cache_hit_ratio_pct,
        "ours={} rolling={} lcm={}",
        ours.kv_cache_hit_ratio_pct,
        rolling.kv_cache_hit_ratio_pct,
        lcm.kv_cache_hit_ratio_pct
    );

    // Axis 4: Hard Working-Window Stability
    assert!(ours.peak_active_tokens <= 2_600);
}

#[tokio::test]
async fn exit_gate_controlled_ablation_matrix_proves_every_component() {
    let rows = run_all_ablations(42).await;

    let find = |dim: &str, var_prefix: &str| {
        rows.iter()
            .find(|r| r.dimension == dim && r.variant.starts_with(var_prefix))
            .unwrap_or_else(|| panic!("missing ablation {dim} / {var_prefix}"))
    };

    // 1. Append-Only Episode LSM + CQRS beats MutableTopicPartitionedL2 on KV-cache & cost
    let append = find("Topology", "AppendOnlyEpisodeLsm");
    let topic = find("Topology", "MutableTopicPartitionedL2");
    assert!(append.kv_cache_hit_pct > topic.kv_cache_hit_pct);
    assert!(append.total_cost_usd < topic.total_cost_usd);

    // 2. Deep drain (0.75/0.85) beats small-bite (0.25)
    let drain_25 = find("DeepDrainHysteresis", "drain=0.25");
    let drain_85 = find("DeepDrainHysteresis", "drain=0.85");
    assert!(
        drain_85.kv_cache_hit_pct >= drain_25.kv_cache_hit_pct
            && drain_85.total_cost_usd <= drain_25.total_cost_usd
    );

    // 3. Post-Turn Ephemeral Tail beats Pre-Turn Tail
    let post_tail = find("TailPlacement", "PostTurnEphemeralTail");
    let pre_tail = find("TailPlacement", "PreTurnEphemeralTail");
    assert!(post_tail.kv_cache_hit_pct > pre_tail.kv_cache_hit_pct);

    // 4. [#42] has strictly lower token overhead than hex handles
    let mono = find("RenderedHandles", "Monotonic");
    let hex = find("RenderedHandles", "HexBlobId");
    assert!(hex.extra_metric_value > mono.extra_metric_value);

    // 5. Structure-aware AST segmentation has 0 mid-function brace splits
    let ast = find("Segmentation", "StructureAware");
    let fixed = find("Segmentation", "Fixed100TokenChunks");
    assert_eq!(ast.extra_metric_value, 0.0);
    assert!(fixed.extra_metric_value > 0.0);

    // 6. Risk-triggered SmallLlmEcc cuts LLM calls & cost vs AlwaysOn while catching 100% polarity flips
    let none = find("EccVerifier", "None");
    let det = find("EccVerifier", "DeterministicEcc");
    let risk = find("EccVerifier", "RiskTriggeredSmallLlmEcc");
    let always = find("EccVerifier", "AlwaysOnSmallLlmEcc");
    assert_eq!(none.polarity_flip_pct, 100.0);
    assert_eq!(det.polarity_flip_pct, 0.0);
    assert_eq!(risk.polarity_flip_pct, 0.0);
    assert!(risk.extra_metric_value < always.extra_metric_value);
    assert!(risk.total_cost_usd < always.total_cost_usd);
}

#[tokio::test]
async fn exit_gate_cli_markdown_and_json_report_determinism() {
    let r1 = run_full_benchmark(42).await;
    let r2 = run_full_benchmark(42).await;
    let j1 = render_json(&r1);
    let j2 = render_json(&r2);
    assert_eq!(j1, j2, "benchmark reports must be bit-for-bit reproducible");

    let md = render_markdown(&r1);
    assert!(md.contains("CompressLLM vNext"));
    assert!(md.contains("Controlled 8-Dimension Ablation Matrix"));
}
