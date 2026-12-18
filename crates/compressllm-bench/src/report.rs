use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::ablations::AblationRow;
use crate::baselines::{BenchmarkMetrics, SystemKind};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchReport {
    pub seed: u64,
    pub baselines: Vec<(SystemKind, BenchmarkMetrics)>,
    pub ablations: Vec<AblationRow>,
}

pub fn render_markdown(report: &BenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# CompressLLM vNext — `compressllm-bench` Evaluation Report (seed={})\n",
        report.seed
    );

    if !report.baselines.is_empty() {
        let _ = writeln!(out, "## 1. Multi-Axis Baseline Comparison\n");
        let _ = writeln!(
            out,
            "| System | OOLONG (%) | LoCoMo (%) | LongMemEval (%) | Coding (%) | Cliff R1/R5/R20 (%) | Evict Drop (%) | Egress Leak (%) | Flip (%) | Cost ($) | KV Hit (%) | TTFT (ms) | Peak Tok |"
        );
        let _ = writeln!(
            out,
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        );
        for (sys, m) in &report.baselines {
            let _ = writeln!(
                out,
                "| {} | {:.1} | {:.1} | {:.1} | {:.1} | {:.0}/{:.0}/{:.0} | {:.1} | {:.1} | {:.1} | {:.5} | {:.1} | {:.1} | {} |",
                sys.label(),
                m.oolong_exact_accuracy_pct,
                m.locomo_temporal_accuracy_pct,
                m.longmemeval_update_abstention_pct,
                m.coding_recall_accuracy_pct,
                m.cliff_retention_r1_pct,
                m.cliff_retention_r5_pct,
                m.cliff_retention_r20_pct,
                m.eviction_drop_rate_pct,
                m.egress_leak_rate_pct,
                m.polarity_flip_rate_pct,
                m.total_cost_usd,
                m.kv_cache_hit_ratio_pct,
                m.avg_ttft_ms,
                m.peak_active_tokens,
            );
        }
        out.push('\n');
    }

    if !report.ablations.is_empty() {
        let _ = writeln!(out, "## 2. Controlled 8-Dimension Ablation Matrix\n");
        let _ = writeln!(
            out,
            "| Dimension | Variant | KV Hit (%) | Cost ($) | Flip (%) | Metric | Value | Notes |"
        );
        let _ = writeln!(out, "|---|---|---:|---:|---:|---|---:|---|");
        for a in &report.ablations {
            let _ = writeln!(
                out,
                "| {} | {} | {:.1} | {:.5} | {:.1} | {} | {:.1} | {} |",
                a.dimension,
                a.variant,
                a.kv_cache_hit_pct,
                a.total_cost_usd,
                a.polarity_flip_pct,
                a.extra_metric_name,
                a.extra_metric_value,
                a.notes
            );
        }
    }

    out
}

pub fn render_json(report: &BenchReport) -> String {
    serde_json::to_string_pretty(report).expect("serializable BenchReport")
}
