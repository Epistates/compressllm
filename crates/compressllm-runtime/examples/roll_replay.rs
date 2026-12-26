//! Offline runtime half of scripts.roll_replay. One independent draft per line.
use compressllm_core::{
    AssembledPrompt, AuthorityTier, BlobKind, BranchId, EstimatorChoice, SensitivityTier,
    TenantKey, TokenBudget, TurnRole, ViewOptions, ranking::EvidenceRanker,
};
use compressllm_runtime::{
    ContextSessionBuilder, PersonaPreset, RuntimeConfig, surface::RecallArgs,
};
use compressllm_store::InMemoryStore;
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead};
use std::sync::Arc;

const MAIN: BranchId = BranchId::MAIN;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    draft: String,
    questions: Vec<String>,
    budgets: Vec<u64>,
}

#[derive(Serialize)]
struct View {
    guard: u64,
    blocks: Vec<String>,
    read: bool,
}

fn record(view: AssembledPrompt, read: bool) -> View {
    assert!(view.total_guard_tokens <= view.effective_limit);
    assert!(view.system_l_pin.is_empty() && view.ephemeral_post_turn_tail.is_empty());
    let mut total = 0;
    let blocks = view
        .history_l0
        .into_iter()
        .chain(view.history_l1)
        .chain(view.history_l2)
        .chain(view.history_l3)
        .map(|b| {
            total += b.guard_tokens;
            b.text
        })
        .collect();
    assert_eq!(total, view.total_guard_tokens);
    View {
        guard: total,
        blocks,
        read,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Fresh,
    Recent,
    Cold,
    Indexed,
}

async fn replay(input: &Request, stage: Stage) -> (Vec<View>, Vec<View>) {
    let roll = matches!(stage, Stage::Cold | Stage::Indexed);
    let indexed = stage == Stage::Indexed;
    let store = Arc::new(InMemoryStore::new());
    let open = || {
        let (mut config, mut policy) = RuntimeConfig::from_persona(
            PersonaPreset::CodingAgentHarness,
            TenantKey::from_bytes([0x95; 32]),
            "roll-replay",
        );
        config.index_history = indexed;
        config.budget = TokenBudget::new(8192)
            .with_safety_margin(0, 0)
            .with_page_token_limit(8192);
        config.externalize_above_tokens = 8192;
        config.defer_first_roll = !roll;
        config.l0_soft_watermark_bps = 100;
        config.l0_hard_cap_bps = 100;
        policy.estimator = EstimatorChoice::Heuristic;
        policy.sync_compaction = true;
        policy.auto_embed_on_ingest = false;
        policy.enable_llm_ecc = false;
        ContextSessionBuilder::new(store.clone(), config, policy).open_or_create(MAIN)
    };
    let session = open().await.unwrap();
    session
        .ingest_turn(
            MAIN,
            TurnRole::Assistant,
            AuthorityTier::Assistant,
            SensitivityTier::Internal,
            BlobKind::TurnText,
            input.draft.as_bytes().to_vec(),
            Default::default(),
            1,
        )
        .await
        .unwrap();
    let source = {
        let kernel = session.kernel.lock().await;
        let branch = kernel.branch(MAIN).unwrap();
        assert_eq!(branch.l0().is_empty(), roll);
        assert_eq!(!branch.l1().is_empty(), roll);
        assert_eq!(branch.indexed_history().0, usize::from(indexed));
        branch.latest_handle().unwrap()
    };
    if stage != Stage::Fresh {
        session
            .ingest_turn(
                MAIN,
                TurnRole::User,
                AuthorityTier::User,
                SensitivityTier::Internal,
                BlobKind::TurnText,
                b"Continue.".to_vec(),
                Default::default(),
                2,
            )
            .await
            .unwrap();
    }
    if stage == Stage::Recent {
        assert_eq!(
            session.kernel.lock().await.branch(MAIN).unwrap().l0().len(),
            2
        );
    }
    let session = if roll {
        session.evict_cold_blobs().await;
        let missing = session
            .kernel
            .lock()
            .await
            .evicted_blobs_for_handle(MAIN, source)
            .unwrap();
        assert_eq!(missing.len(), usize::from(!indexed));
        session.snapshot_now().await.unwrap();
        drop(session);
        open().await.unwrap()
    } else {
        session
    };
    let mut results = Vec::new();
    let mut expanded = Vec::new();
    for &limit in &input.budgets {
        let budget = TokenBudget::new(limit).with_safety_margin(0, 0);
        for question in &input.questions {
            let options = ViewOptions {
                ranking: Some((question, &EvidenceRanker::LONGMEMEVAL)),
                ..Default::default()
            };
            let view = session.compile(MAIN, &budget, options).await.unwrap();
            if roll {
                assert_eq!(view.history_l0.len(), 1);
                assert_eq!(view.history_l0[0].text, "Continue.");
                // Observe the kernel request separately. No writes occur
                // between this measurement and the runtime read.
                let (_, request) = session
                    .kernel
                    .lock()
                    .await
                    .compile_with_recall(MAIN, &budget, session.estimator.as_ref(), options, None)
                    .unwrap();
                assert!(!indexed || request.is_none());
                let v = session
                    .compile_with_recall(MAIN, &budget, options)
                    .await
                    .unwrap();
                assert_eq!(v.history_l0, view.history_l0);
                assert_eq!(v.history_l2, view.history_l2);
                assert_eq!(v.history_l3, view.history_l3);
                assert_eq!(v.history_l1.len(), view.history_l1.len());
                expanded.push(record(v, request.is_some()));
            }
            results.push(record(view, false));
        }
    }
    let missing = session
        .kernel
        .lock()
        .await
        .evicted_blobs_for_handle(MAIN, source)
        .unwrap();
    assert_eq!(missing.len(), usize::from(roll && !indexed));
    let restored = session
        .execute_recall(
            MAIN,
            RecallArgs {
                target: source.to_string(),
                query: None,
                page: Some(1),
            },
        )
        .await
        .unwrap();
    assert_eq!(restored.len(), input.draft.len());
    assert!(restored == input.draft, "draft changed");
    (results, expanded)
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    for line in io::stdin().lock().lines() {
        let input: Request = serde_json::from_str(&line.unwrap()).unwrap();
        let output = [
            replay(&input, Stage::Fresh).await,
            replay(&input, Stage::Recent).await,
            replay(&input, Stage::Cold).await,
            replay(&input, Stage::Indexed).await,
        ];
        println!("{}", serde_json::to_string(&output).unwrap());
    }
}
