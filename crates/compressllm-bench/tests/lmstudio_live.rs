#![forbid(unsafe_code)]
#![cfg(feature = "connectllm")]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use compressllm_bench::{
    LiveEvalConfig, LiveSystemKind, discover_lmstudio_reasoning_options, load_longmemeval_file,
    parse_judge_verdict, parse_live_systems, render_live_eval_markdown, run_live_eval,
};
use compressllm_compactors::{
    CompactorStage, ConnectLlmCaller, PromptCompactorStage, build_provider_client,
};
use compressllm_core::{
    AtomId, AuthorityTier, BlobId, BlobKind, BranchId, CompactionJob, JobId, LsmLevel,
    SensitivityTier, SourceSpan,
    algebra::{TrustMask, VersionVector},
    align::TaggedAtom,
    segment::LogicalAtom,
};
use connectllm::prelude::{CallContext, ChatRequest, Message, ReasoningConfig, ReasoningEffort};
use smallvec::SmallVec;

const DEFAULT_FAST_MODEL: &str = "qwen3.5-0.8b-weight-space-programming";
const QWEN4_MODEL: &str = "qwen/qwen4-35b-a3b";

/// `ReasoningConfig` is non-exhaustive, so it is built from its default.
fn reasoning(effort: ReasoningEffort) -> ReasoningConfig {
    let mut config = ReasoningConfig::default();
    config.effort = Some(effort);
    config
}

fn unique_temp_vcr_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "compressllm-bench-{tag}-{}-{nanos}",
        std::process::id()
    ))
}

fn lmstudio_base_url() -> Option<String> {
    std::env::var("LMSTUDIO_URL")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

#[tokio::test]
#[ignore = "requires local LM Studio server at http://127.0.0.1:1234"]
async fn lmstudio_param_matrix_and_kv_prefix_reuse() {
    let base = lmstudio_base_url();
    let (client, endpoint, _budget) = build_provider_client(
        "lmstudio",
        base.as_deref(),
        SensitivityTier::Restricted,
        None,
        None,
    )
    .expect("build lmstudio client");

    let caps = discover_lmstudio_reasoning_options(&client, &endpoint).await;
    let fast_caps = caps
        .get(DEFAULT_FAST_MODEL)
        .expect("0.8b model should be discovered in LM Studio /api/v1/models");
    assert!(
        fast_caps.iter().any(|o| o == "off"),
        "expected 'off' in allowed_options for {DEFAULT_FAST_MODEL}: {fast_caps:?}"
    );
    eprintln!("[caps] {DEFAULT_FAST_MODEL} allowed_options = {fast_caps:?}");

    // 1. Fast model with ReasoningEffort::None + store: false
    let ctx = CallContext::pinned(&endpoint, DEFAULT_FAST_MODEL);
    let mut req_none = ChatRequest::new(
        DEFAULT_FAST_MODEL,
        vec![Message::user(
            "Question: What color is the sky?\nGold answer: blue\nPredicted answer: blue\nReply strictly with CORRECT or INCORRECT.",
        )],
    )
    .with_system("You are a strict semantic equivalence judge. Reply only CORRECT or INCORRECT.")
    .with_temperature(0.0)
    .with_max_output_tokens(128)
    .with_reasoning(reasoning(ReasoningEffort::None));
    req_none
        .extra_params
        .insert("store".into(), serde_json::Value::Bool(false));

    let resp_none = client.chat(&ctx, req_none).await.expect("none chat");
    assert_eq!(resp_none.usage.reasoning_tokens.unwrap_or(0), 0);
    assert!(
        resp_none.meta.provider_response_id.is_none(),
        "expected stateless response when store=false, got {:?}",
        resp_none.meta.provider_response_id
    );
    assert_eq!(parse_judge_verdict(&resp_none.text()), Some(true));
    eprintln!(
        "[0.8b none+store=false] lat={}ms ttft={:?}ms text={:?}",
        resp_none.meta.total_latency_ms,
        resp_none.meta.ttft_ms,
        resp_none.text()
    );

    // 2. Fast model with ReasoningEffort::Low + 1024 tokens (connectllm safely maps Low -> "on")
    let mut req_low = ChatRequest::new(
        DEFAULT_FAST_MODEL,
        vec![Message::user(
            "Question: What color is the sky?\nGold answer: blue\nPredicted answer: blue\nReply strictly with CORRECT or INCORRECT.",
        )],
    )
    .with_system("You are a strict semantic equivalence judge. Reply only CORRECT or INCORRECT.")
    .with_temperature(0.0)
    .with_max_output_tokens(1024)
    .with_reasoning(reasoning(ReasoningEffort::Low));
    req_low
        .extra_params
        .insert("store".into(), serde_json::Value::Bool(false));

    let resp_low = client.chat(&ctx, req_low).await.expect("low chat");
    assert_eq!(parse_judge_verdict(&resp_low.text()), Some(true));
    eprintln!(
        "[0.8b low->on] lat={}ms rtok={:?} out={} text={:?}",
        resp_low.meta.total_latency_ms,
        resp_low.usage.reasoning_tokens,
        resp_low.usage.output_tokens,
        resp_low.text()
    );

    // 3. Optional qwen4-35b-a3b capability check with native reasoning="low"
    if caps
        .get(QWEN4_MODEL)
        .is_some_and(|opts| opts.iter().any(|o| o == "low"))
    {
        let q4_ctx = CallContext::pinned(&endpoint, QWEN4_MODEL);
        let mut q4_req = ChatRequest::new(
            QWEN4_MODEL,
            vec![Message::user(
                "Question: What color is the sky?\nGold answer: blue\nPredicted answer: blue\nReply strictly with CORRECT or INCORRECT.",
            )],
        )
        .with_system("You are a strict semantic equivalence judge. Reply only CORRECT or INCORRECT.")
        .with_temperature(0.0)
        .with_max_output_tokens(256)
        .with_reasoning(reasoning(ReasoningEffort::Low));
        q4_req
            .extra_params
            .insert("store".into(), serde_json::Value::Bool(false));
        q4_req
            .extra_params
            .insert("reasoning".into(), serde_json::Value::String("low".into()));

        let q4_resp = client.chat(&q4_ctx, q4_req).await.expect("qwen4 low chat");
        assert_eq!(parse_judge_verdict(&q4_resp.text()), Some(true));
        eprintln!(
            "[qwen4 low] lat={}ms ttft={:?}ms rtok={:?} text={:?}",
            q4_resp.meta.total_latency_ms,
            q4_resp.meta.ttft_ms,
            q4_resp.usage.reasoning_tokens,
            q4_resp.text()
        );
    }

    // 4. Shared ~1k token prefix KV cache TTFT comparison
    let shared_prefix = "Session log entry: The user works as a distributed systems engineer in Seattle, owns a blue Subaru Outback, and attended a Rust conference in Portland on March 14, 2024. ".repeat(25);
    let queries = [
        ("What car does the user own?", "Subaru"),
        ("Where was the Rust conference?", "Portland"),
    ];
    for (idx, (q, expected_sub)) in queries.iter().enumerate() {
        let mut kv_req = ChatRequest::new(
            DEFAULT_FAST_MODEL,
            vec![Message::user(format!("{shared_prefix}\nQuestion: {q}"))],
        )
        .with_system("Answer concisely in under 10 words using only facts above.")
        .with_temperature(0.0)
        .with_max_output_tokens(64)
        .with_reasoning(reasoning(ReasoningEffort::None));
        kv_req
            .extra_params
            .insert("store".into(), serde_json::Value::Bool(false));
        let kv_resp = client.chat(&ctx, kv_req).await.expect("kv prefix call");
        let answer = kv_resp.text();
        eprintln!(
            "[KV call {}] lat={}ms ttft={:?}ms in={} answer={:?}",
            idx + 1,
            kv_resp.meta.total_latency_ms,
            kv_resp.meta.ttft_ms,
            kv_resp.usage.input_tokens,
            answer
        );
        assert!(
            answer
                .to_ascii_lowercase()
                .contains(&expected_sub.to_ascii_lowercase()),
            "expected answer {answer:?} to contain {expected_sub:?}"
        );
    }
}

#[tokio::test]
#[ignore = "requires local LM Studio server at http://127.0.0.1:1234"]
async fn lmstudio_compactor_preserves_temporal_and_incident_facts() {
    let base = lmstudio_base_url();
    let (client, endpoint, _budget) = build_provider_client(
        "lmstudio",
        base.as_deref(),
        SensitivityTier::Restricted,
        None,
        None,
    )
    .expect("build lmstudio client");

    let caller = ConnectLlmCaller::from_client(
        client,
        endpoint,
        DEFAULT_FAST_MODEL,
        SensitivityTier::Internal,
    )
    .with_reasoning_effort(ReasoningEffort::None);

    let stage = PromptCompactorStage::new("lmstudio.compactor", Arc::new(caller));

    let t1 = "[Session 1 | 2023/03/15 (Wed) 10:00] User: Took my new car for its first service on March 15th; the dealership checkup went smoothly.";
    let t2 = "[Session 2 | 2023/03/22 (Wed) 14:30] User: A week after the first service, I noticed the GPS system was not functioning correctly. Also attended the 'Data Analysis using Python' webinar two months ago and the 'Effective Time Management' workshop last Saturday.";

    let job = CompactionJob {
        job_id: JobId(1),
        branch_id: BranchId::MAIN,
        target_level: LsmLevel::L1,
        generation: 0,
        covered_piece_ids: Vec::new(),
        turn_range: 1..3,
        timestamp_range: (1_000, 2_000),
        tagged_atoms: vec![
            TaggedAtom {
                tag_index: 1,
                atom: LogicalAtom {
                    atom_id: AtomId(1),
                    span: SourceSpan::new(
                        BlobId([1u8; 32]),
                        0..t1.len() as u64,
                        1..2,
                        Some(AtomId(1)),
                    )
                    .unwrap(),
                    text: t1.to_owned(),
                    label: Some("Session 1".into()),
                },
                raw_tokens: 32,
                kind: BlobKind::TurnText,
                entities: SmallVec::new(),
                deps: VersionVector::default(),
            },
            TaggedAtom {
                tag_index: 2,
                atom: LogicalAtom {
                    atom_id: AtomId(2),
                    span: SourceSpan::new(
                        BlobId([2u8; 32]),
                        0..t2.len() as u64,
                        1..2,
                        Some(AtomId(2)),
                    )
                    .unwrap(),
                    text: t2.to_owned(),
                    label: Some("Session 2".into()),
                },
                raw_tokens: 48,
                kind: BlobKind::TurnText,
                entities: SmallVec::new(),
                deps: VersionVector::default(),
            },
        ],
        deps: VersionVector::default(),
        entities: SmallVec::new(),
        trust_mask: TrustMask::from_tier(AuthorityTier::User),
        max_sensitivity: SensitivityTier::Internal,
        budget_tokens: 512,
    };

    let draft = stage.compact(&job).await.expect("compaction succeeds");
    eprintln!("[Compacted draft]\n{}", draft.text);
    assert!(!draft.text.trim().is_empty());
    assert!(draft.text.contains('['));
    let lower = draft.text.to_ascii_lowercase();
    assert!(
        lower.contains("gps") || lower.contains("service") || lower.contains("march"),
        "expected compacted output to retain key incident/temporal facts: {}",
        draft.text
    );
}

fn env_opt(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn build_env_eval_config(
    default_systems: Vec<LiveSystemKind>,
    default_max_convs: usize,
    default_stratified: bool,
    tag: &str,
) -> (LiveEvalConfig, Option<PathBuf>, bool) {
    let compactor_model =
        env_opt("LMSTUDIO_COMPACTOR_MODEL").unwrap_or_else(|| DEFAULT_FAST_MODEL.to_owned());
    let answer_model =
        env_opt("LMSTUDIO_ANSWER_MODEL").unwrap_or_else(|| DEFAULT_FAST_MODEL.to_owned());
    let judge_model = env_opt("LMSTUDIO_JUDGE_MODEL");
    let compactor_reasoning =
        env_opt("LMSTUDIO_COMPACTOR_REASONING").unwrap_or_else(|| "none".to_owned());
    let answer_reasoning =
        env_opt("LMSTUDIO_ANSWER_REASONING").unwrap_or_else(|| "none".to_owned());
    let judge_reasoning = env_opt("LMSTUDIO_JUDGE_REASONING").unwrap_or_else(|| "none".to_owned());
    let max_conversations = env_opt("LMSTUDIO_MAX_CONVS")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default_max_convs);
    let recall_max_samples = env_opt("LMSTUDIO_RECALL_SAMPLES")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(12);
    let concurrency = env_opt("LMSTUDIO_CONCURRENCY")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(4);
    let stratified = env_opt("LMSTUDIO_STRATIFIED")
        .and_then(|s| s.parse::<bool>().ok())
        .unwrap_or(default_stratified);
    let systems = env_opt("LMSTUDIO_SYSTEMS")
        .map(|s| parse_live_systems(&s))
        .unwrap_or(default_systems);
    let custom_vcr = env_opt("LMSTUDIO_VCR_DIR");
    let cleanup_vcr = custom_vcr.is_none();
    let vcr_dir = custom_vcr
        .map(PathBuf::from)
        .unwrap_or_else(|| unique_temp_vcr_dir(tag));
    let trace_out = env_opt("LMSTUDIO_TRACE_OUT").map(PathBuf::from);
    let report_out = env_opt("LMSTUDIO_REPORT_OUT").map(PathBuf::from);

    let working_budget_tokens = env_opt("LMSTUDIO_WINDOW_TOKENS")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(2_400);
    let embed_model = env_opt("LMSTUDIO_EMBED_MODEL");

    let cfg = LiveEvalConfig {
        provider: "lmstudio".to_owned(),
        base_url: lmstudio_base_url(),
        dataset_name: "live-longmemeval".to_owned(),
        compactor_model,
        answer_model,
        judge_model,
        answer_max_tokens: 1_024,
        judge_max_tokens: 256,
        reasoning_effort: Some("none".to_owned()),
        compactor_reasoning_effort: Some(compactor_reasoning),
        answer_reasoning_effort: Some(answer_reasoning),
        judge_reasoning_effort: Some(judge_reasoning),
        recall_max_samples,
        systems,
        concurrency,
        stratified,
        budget_usd: 25.0,
        vcr_dir,
        max_conversations,
        max_questions_per_conv: 1,
        working_budget_tokens,
        trace_out,
        show_progress: true,
        embed_model,
        embed_provider: None,
        embed_base_url: None,
    };
    (cfg, report_out, cleanup_vcr)
}

#[tokio::test]
#[ignore = "requires local LM Studio server at http://127.0.0.1:1234"]
async fn lmstudio_longmemeval_iteration_harness() {
    let dataset_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../datasets/longmemeval_oracle.json");
    let convs = load_longmemeval_file(&dataset_path).expect("load longmemeval_oracle.json");

    let (cfg, report_out, cleanup_vcr) = build_env_eval_config(
        vec![
            LiveSystemKind::RawFullContext,
            LiveSystemKind::CompressLlmVNext,
        ],
        5,
        true,
        "lmstudio-live",
    );

    let report = run_live_eval(&convs, &cfg)
        .await
        .expect("live eval succeeds");
    let md = render_live_eval_markdown(&report);
    eprintln!("{md}");
    if let Some(path) = report_out {
        std::fs::write(&path, &md).expect("write report_out markdown");
    }
    if cleanup_vcr {
        let _ = std::fs::remove_dir_all(&cfg.vcr_dir);
    }

    assert_eq!(report.results.len(), cfg.systems.len());
    for sys in &report.results {
        assert_eq!(
            sys.empty_answer_count, 0,
            "{} had empty answers",
            sys.system_name
        );
        assert_eq!(
            sys.reasoning_truncated_answers, 0,
            "{} had truncated reasoning answers",
            sys.system_name
        );
        assert_eq!(
            sys.reasoning_truncated_judges, 0,
            "{} had truncated reasoning judges",
            sys.system_name
        );
        assert_eq!(
            sys.unparseable_judges, 0,
            "{} had unparseable judges",
            sys.system_name
        );
    }

    if let (Some(raw), Some(cmp)) = (
        report
            .results
            .iter()
            .find(|r| r.system_name == LiveSystemKind::RawFullContext.display_name()),
        report
            .results
            .iter()
            .find(|r| r.system_name == LiveSystemKind::CompressLlmVNext.display_name()),
    ) {
        assert_eq!(
            cmp.recall_hit_count, cmp.questions_evaluated,
            "expected 100% recall hit rate, got {}/{}",
            cmp.recall_hit_count, cmp.questions_evaluated
        );
        let compression_ratio =
            raw.total_input_tokens as f64 / cmp.total_input_tokens.max(1) as f64;
        assert!(
            compression_ratio >= 2.0,
            "expected input compression ratio >= 2.0x, got {compression_ratio:.2}x"
        );
    }
}

#[tokio::test]
#[ignore = "requires local LM Studio server at http://127.0.0.1:1234"]
async fn lmstudio_competitor_benchmark_parallel() {
    let dataset_path = env_opt("LMSTUDIO_DATASET")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../datasets/longmemeval_oracle.json")
        });
    let convs = load_longmemeval_file(&dataset_path).expect("load LongMemEval dataset");

    let (cfg, report_out, cleanup_vcr) =
        build_env_eval_config(LiveSystemKind::ALL.to_vec(), 30, true, "lmstudio-comp");

    let report = run_live_eval(&convs, &cfg)
        .await
        .expect("parallel competitor benchmark succeeds");
    let md = render_live_eval_markdown(&report);
    eprintln!("{md}");
    if let Some(path) = report_out {
        std::fs::write(&path, &md).expect("write report_out markdown");
    }
    if cleanup_vcr {
        let _ = std::fs::remove_dir_all(&cfg.vcr_dir);
    }

    assert_eq!(report.results.len(), cfg.systems.len());
    for sys in &report.results {
        assert_eq!(
            sys.empty_answer_count, 0,
            "{} had empty answers",
            sys.system_name
        );
        assert_eq!(
            sys.reasoning_truncated_answers, 0,
            "{} had truncated reasoning answers",
            sys.system_name
        );
        assert_eq!(
            sys.reasoning_truncated_judges, 0,
            "{} had truncated reasoning judges",
            sys.system_name
        );
        assert_eq!(
            sys.unparseable_judges, 0,
            "{} had unparseable judges",
            sys.system_name
        );
    }

    if let (Some(raw), Some(cmp)) = (
        report
            .results
            .iter()
            .find(|r| r.system_name == LiveSystemKind::RawFullContext.display_name()),
        report
            .results
            .iter()
            .find(|r| r.system_name == LiveSystemKind::CompressLlmVNext.display_name()),
    ) {
        assert_eq!(
            cmp.recall_hit_count, cmp.questions_evaluated,
            "expected 100% recall hit rate, got {}/{}",
            cmp.recall_hit_count, cmp.questions_evaluated
        );
        let compression_ratio =
            raw.total_input_tokens as f64 / cmp.total_input_tokens.max(1) as f64;
        assert!(
            compression_ratio >= 2.0,
            "expected input compression ratio >= 2.0x, got {compression_ratio:.2}x"
        );
    }
}
