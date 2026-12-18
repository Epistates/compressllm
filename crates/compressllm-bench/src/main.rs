#![forbid(unsafe_code)]

use compressllm_bench::{
    BenchReport, evaluate_all_baselines, export_dpo_jsonl, export_sft_jsonl,
    render_distillation_markdown, render_json, render_markdown, run_all_ablations,
    run_failure_driven_distillation, run_full_benchmark,
};

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut suite = "all".to_owned();
    let mut format = "markdown".to_owned();
    let mut seed = 42u64;
    let mut dataset_path: Option<String> = None;
    let mut compactor_model = "claude-haiku-4-5-20251001".to_owned();
    let mut answer_model = "claude-sonnet-4-6".to_owned();
    let mut budget_usd = 25.0_f64;
    let mut vcr_dir = ".bench-vcr".to_owned();
    let mut max_conversations = 10usize;
    let mut max_questions = 50usize;
    let mut window_tokens = 2_400u64;
    let mut provider = "anthropic".to_owned();
    let mut base_url: Option<String> = None;
    let mut judge_model: Option<String> = None;
    let mut answer_max_tokens = 1_024u32;
    let mut judge_max_tokens = 512u32;
    let mut reasoning_effort: Option<String> = None;
    let mut compactor_reasoning_effort: Option<String> = None;
    let mut answer_reasoning_effort: Option<String> = None;
    let mut judge_reasoning_effort: Option<String> = None;
    let mut recall_max_samples = 12usize;
    let mut systems_arg = "raw,compressllm".to_owned();
    let mut concurrency = 4usize;
    let mut stratified = true;
    let mut trace_out: Option<String> = None;
    let mut show_progress = true;
    let mut embed_model: Option<String> = None;
    let mut embed_provider: Option<String> = None;
    let mut embed_base_url: Option<String> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--suite" if i + 1 < args.len() => {
                suite = args[i + 1].clone();
                i += 2;
            }
            "--format" if i + 1 < args.len() => {
                format = args[i + 1].clone();
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse::<u64>().unwrap_or(42);
                i += 2;
            }
            "--dataset" if i + 1 < args.len() => {
                dataset_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--compactor-model" if i + 1 < args.len() => {
                compactor_model = args[i + 1].clone();
                i += 2;
            }
            "--answer-model" if i + 1 < args.len() => {
                answer_model = args[i + 1].clone();
                i += 2;
            }
            "--judge-model" if i + 1 < args.len() => {
                judge_model = Some(args[i + 1].clone());
                i += 2;
            }
            "--answer-max-tokens" if i + 1 < args.len() => {
                answer_max_tokens = args[i + 1].parse::<u32>().unwrap_or(1_024);
                i += 2;
            }
            "--judge-max-tokens" if i + 1 < args.len() => {
                judge_max_tokens = args[i + 1].parse::<u32>().unwrap_or(512);
                i += 2;
            }
            "--reasoning-effort" if i + 1 < args.len() => {
                reasoning_effort = Some(args[i + 1].clone());
                i += 2;
            }
            "--compactor-reasoning-effort" if i + 1 < args.len() => {
                compactor_reasoning_effort = Some(args[i + 1].clone());
                i += 2;
            }
            "--answer-reasoning-effort" if i + 1 < args.len() => {
                answer_reasoning_effort = Some(args[i + 1].clone());
                i += 2;
            }
            "--judge-reasoning-effort" if i + 1 < args.len() => {
                judge_reasoning_effort = Some(args[i + 1].clone());
                i += 2;
            }
            "--recall-max-samples" if i + 1 < args.len() => {
                recall_max_samples = args[i + 1].parse::<usize>().unwrap_or(12);
                i += 2;
            }
            "--systems" if i + 1 < args.len() => {
                systems_arg = args[i + 1].clone();
                i += 2;
            }
            "--concurrency" if i + 1 < args.len() => {
                concurrency = args[i + 1].parse::<usize>().unwrap_or(4);
                i += 2;
            }
            "--no-stratified" => {
                stratified = false;
                i += 1;
            }
            "--trace-out" if i + 1 < args.len() => {
                trace_out = Some(args[i + 1].clone());
                i += 2;
            }
            "--quiet" => {
                show_progress = false;
                i += 1;
            }
            "--budget-usd" if i + 1 < args.len() => {
                budget_usd = args[i + 1].parse::<f64>().unwrap_or(25.0);
                i += 2;
            }
            "--vcr-dir" if i + 1 < args.len() => {
                vcr_dir = args[i + 1].clone();
                i += 2;
            }
            "--max-conversations" if i + 1 < args.len() => {
                max_conversations = args[i + 1].parse::<usize>().unwrap_or(10);
                i += 2;
            }
            "--max-questions" if i + 1 < args.len() => {
                max_questions = args[i + 1].parse::<usize>().unwrap_or(50);
                i += 2;
            }
            "--window-tokens" if i + 1 < args.len() => {
                window_tokens = args[i + 1].parse::<u64>().unwrap_or(2_400);
                i += 2;
            }
            "--provider" if i + 1 < args.len() => {
                provider = args[i + 1].clone();
                i += 2;
            }
            "--embed-model" if i + 1 < args.len() => {
                embed_model = Some(args[i + 1].clone());
                i += 2;
            }
            "--embed-provider" if i + 1 < args.len() => {
                embed_provider = Some(args[i + 1].clone());
                i += 2;
            }
            "--embed-base-url" if i + 1 < args.len() => {
                embed_base_url = Some(args[i + 1].clone());
                i += 2;
            }
            "--base-url" if i + 1 < args.len() => {
                base_url = Some(args[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }

    if suite == "distill" {
        let report = run_failure_driven_distillation(seed);
        match format.as_str() {
            "sft-jsonl" => println!("{}", export_sft_jsonl(&report)),
            "dpo-jsonl" => println!("{}", export_dpo_jsonl(&report)),
            "json" => println!(
                "{}",
                serde_json::to_string_pretty(&report).unwrap_or_default()
            ),
            _ => println!("{}", render_distillation_markdown(&report)),
        }
        return;
    }

    if suite == "live-locomo" || suite == "live-longmemeval" {
        run_live_cli(LiveCliOpts {
            suite,
            format,
            provider,
            base_url,
            dataset_path,
            compactor_model,
            answer_model,
            judge_model,
            answer_max_tokens,
            judge_max_tokens,
            reasoning_effort,
            compactor_reasoning_effort,
            answer_reasoning_effort,
            judge_reasoning_effort,
            recall_max_samples,
            systems_arg,
            concurrency,
            stratified,
            budget_usd,
            vcr_dir,
            max_conversations,
            max_questions,
            window_tokens,
            trace_out,
            show_progress,
            embed_model,
            embed_provider,
            embed_base_url,
        })
        .await;
        return;
    }

    let report = match suite.as_str() {
        "baselines" => BenchReport {
            seed,
            baselines: evaluate_all_baselines(seed).await,
            ablations: Vec::new(),
        },
        "ablations" => BenchReport {
            seed,
            baselines: Vec::new(),
            ablations: run_all_ablations(seed).await,
        },
        _ => run_full_benchmark(seed).await,
    };

    match format.as_str() {
        "json" => println!("{}", render_json(&report)),
        _ => println!("{}", render_markdown(&report)),
    }
}

#[cfg_attr(
    not(feature = "connectllm"),
    allow(
        dead_code,
        reason = "read only by the live evaluation, which needs connectllm"
    )
)]
struct LiveCliOpts {
    suite: String,
    format: String,
    provider: String,
    base_url: Option<String>,
    dataset_path: Option<String>,
    compactor_model: String,
    answer_model: String,
    judge_model: Option<String>,
    answer_max_tokens: u32,
    judge_max_tokens: u32,
    reasoning_effort: Option<String>,
    compactor_reasoning_effort: Option<String>,
    answer_reasoning_effort: Option<String>,
    judge_reasoning_effort: Option<String>,
    recall_max_samples: usize,
    systems_arg: String,
    concurrency: usize,
    stratified: bool,
    budget_usd: f64,
    vcr_dir: String,
    max_conversations: usize,
    max_questions: usize,
    window_tokens: u64,
    trace_out: Option<String>,
    show_progress: bool,
    embed_model: Option<String>,
    embed_provider: Option<String>,
    embed_base_url: Option<String>,
}

async fn run_live_cli(opts: LiveCliOpts) {
    #[cfg(feature = "connectllm")]
    {
        use compressllm_bench::{
            LiveEvalConfig, load_locomo_file, load_longmemeval_file, parse_live_systems,
            render_live_eval_markdown, run_live_eval,
        };
        use std::path::Path;

        let Some(path) = opts.dataset_path.as_deref() else {
            eprintln!(
                "error: --dataset <path> is required for --suite {}",
                opts.suite
            );
            std::process::exit(2);
        };
        let loaded = if opts.suite == "live-locomo" {
            load_locomo_file(Path::new(path))
        } else {
            load_longmemeval_file(Path::new(path))
        };
        let convs = match loaded {
            Ok(c) => c,
            Err(e) => {
                eprintln!("error loading dataset: {e}");
                std::process::exit(2);
            }
        };

        let cfg = LiveEvalConfig {
            provider: opts.provider,
            base_url: opts.base_url,
            dataset_name: opts.suite,
            compactor_model: opts.compactor_model,
            answer_model: opts.answer_model,
            judge_model: opts.judge_model,
            answer_max_tokens: opts.answer_max_tokens,
            judge_max_tokens: opts.judge_max_tokens,
            reasoning_effort: opts.reasoning_effort,
            compactor_reasoning_effort: opts.compactor_reasoning_effort,
            answer_reasoning_effort: opts.answer_reasoning_effort,
            judge_reasoning_effort: opts.judge_reasoning_effort,
            recall_max_samples: opts.recall_max_samples,
            systems: parse_live_systems(&opts.systems_arg),
            concurrency: opts.concurrency,
            stratified: opts.stratified,
            budget_usd: opts.budget_usd,
            vcr_dir: opts.vcr_dir.into(),
            max_conversations: opts.max_conversations,
            max_questions_per_conv: opts.max_questions,
            working_budget_tokens: opts.window_tokens,
            trace_out: opts.trace_out.map(Into::into),
            show_progress: opts.show_progress,
            embed_model: opts.embed_model,
            embed_provider: opts.embed_provider,
            embed_base_url: opts.embed_base_url,
        };

        match run_live_eval(&convs, &cfg).await {
            Ok(report) => {
                if opts.format == "json" {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&report).unwrap_or_default()
                    );
                } else {
                    println!("{}", render_live_eval_markdown(&report));
                }
            }
            Err(e) => {
                eprintln!("live evaluation error: {e}");
                std::process::exit(1);
            }
        }
    }

    #[cfg(not(feature = "connectllm"))]
    {
        let _ = opts;
        eprintln!(
            "error: live suites require building with `connectllm` enabled (e.g. `cargo run -p compressllm-bench --features bpe -- --suite live-locomo --provider anthropic --dataset <path>`)"
        );
        std::process::exit(2);
    }
}
