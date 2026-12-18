#![forbid(unsafe_code)]

//! Multi-axis SOTA evaluation, controlled ablation harness, external dataset loaders,
//! optional ACON-style failure-driven distillation, `connectllm::Catalog` pricing profiles,
//! and multi-provider live `connectllm` evaluation runner (`run_live_eval`).

pub mod ablations;
pub mod baselines;
pub mod billing;
pub mod datasets;
pub mod distill;
pub mod external_datasets;
#[cfg(feature = "connectllm")]
pub mod live_eval;
pub mod report;

pub use ablations::{AblationRow, run_all_ablations};
pub use baselines::{BenchmarkMetrics, SystemKind, evaluate_all_baselines};
pub use billing::{BillingAccumulator, PricingProfile};
pub use datasets::BenchmarkSuiteInputs;
pub use distill::{
    DistillationFailureKind, DistillationReport, DistillationSample, DistilledGuideline,
    export_dpo_jsonl, export_sft_jsonl, render_distillation_markdown,
    run_failure_driven_distillation,
};
pub use external_datasets::{
    ExternalConversation, ExternalQaItem, ExternalTurn, load_locomo_file, load_locomo_json,
    load_longmemeval_file, load_longmemeval_json, token_f1_score,
};
#[cfg(feature = "connectllm")]
pub use live_eval::{
    CategoryMetrics, LiveEvalConfig, LiveEvalReport, LiveSystemKind, LiveSystemSummary,
    QuestionTraceRecord, discover_lmstudio_embedding_model, discover_lmstudio_reasoning_options,
    parse_judge_verdict, parse_live_systems, render_live_eval_markdown, run_live_claude_eval,
    run_live_eval, run_live_eval_with_client, select_conversations, strip_think_tags,
};
pub use report::{BenchReport, render_json, render_markdown};

pub async fn run_full_benchmark(seed: u64) -> BenchReport {
    let baselines = evaluate_all_baselines(seed).await;
    let ablations = run_all_ablations(seed).await;
    BenchReport {
        seed,
        baselines,
        ablations,
    }
}
