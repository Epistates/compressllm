//! Deterministic host receipts interleaved with ordinary compactable tool output.
use compressllm_core::*;

const MAIN: BranchId = BranchId::MAIN;
const EST: DefaultHeuristicEstimator = DefaultHeuristicEstimator;

fn kernel() -> SessionKernel {
    let config =
        SessionConfig::new(TenantKey::from_bytes([61; 32])).with_budget(TokenBudget::new(2048));
    SessionKernel::new(config).unwrap()
}

fn commit(k: &mut SessionKernel, operation: u64, edits: Vec<FileEdit>) -> u64 {
    let expected = k.branch(MAIN).unwrap().commit_head();
    k.commit_edits(EditBatch {
        expected,
        merge: None,
        operation,
        sensitivity: SensitivityTier::Internal,
        edits,
    })
    .unwrap()
    .id
}

fn create(path: &str, text: &str) -> FileEdit {
    FileEdit::Create {
        path: path.into(),
        text: text.into(),
    }
}

fn edit(path: &str, offset: usize, old: &str, new: &str) -> FileEdit {
    FileEdit::Replace {
        path: path.into(),
        offset: offset as u64,
        old: old.into(),
        new: new.into(),
    }
}

fn tool(k: &mut SessionKernel, branch: BranchId, text: &str) {
    let turn = TurnInput::new(
        branch,
        TurnRole::Tool,
        BlobKind::ToolPair {
            tool_name: "fixture.test".into(),
        },
        text.as_bytes().to_vec(),
        0,
    );
    let mut pending = k.ingest_turn(turn, &EST).unwrap().effects;
    while let Some(effect) = pending.pop() {
        if let Effect::RunCompactionJob(job) = effect {
            pending.extend(
                k.complete_compaction(job.job_id, Err(CompactionFailure::Timeout), &EST)
                    .unwrap()
                    .effects,
            );
        }
    }
}

fn verify_restore() {
    let mut k = kernel();
    let base = commit(&mut k, 0, vec![create("a", "α\r\n"), create("b", "off")]);
    let mut expected = vec![(base, "α", "off")];
    for i in 1..=64 {
        let (from, to, old, new) = if i % 2 == 1 {
            ("α", "beta", "off", "on")
        } else {
            ("beta", "α", "on", "off")
        };
        let id = commit(
            &mut k,
            i,
            vec![edit("a", 0, from, to), edit("b", 0, old, new)],
        );
        expected.push((id, to, new));
        tool(
            &mut k,
            MAIN,
            &format!(
                "Run {i} on revision {id}. {}",
                "fixture test output ".repeat(12)
            ),
        );
    }
    let snap = k.to_snapshot(false);
    assert_eq!(snap.journal.batches.len(), 3);
    let bytes = serde_json::to_vec(&snap).unwrap();
    let saved = SessionKernel::from_snapshot(serde_json::from_slice(&bytes).unwrap()).unwrap();
    let branch = saved.branch(MAIN).unwrap();
    assert!(!branch.l1().is_empty() || !branch.l2().is_empty() || !branch.l3().is_empty());
    assert!(branch.l0().len() < 64);
    for &(id, a, b) in &expected {
        assert_eq!(
            saved.workspace_file_at(MAIN, id, "a").unwrap().unwrap(),
            format!("{a}\r\n")
        );
        assert_eq!(saved.workspace_file_at(MAIN, id, "b").unwrap().unwrap(), b);
    }
    assert_eq!(branch.workspace_file("a").unwrap(), Some("α\r\n"));
    assert_eq!(branch.workspace_file("b").unwrap(), Some("off"));
    println!(
        "{} checkouts verified after restore, {} distinct batch payloads, 128 edits after baseline, 0 net changes",
        expected.len(),
        snap.journal.batches.len()
    );
}

fn probe_merge() {
    let mut k = kernel();
    tool(&mut k, MAIN, "A");
    let child = k.fork_branch(MAIN, None).unwrap();
    for text in ["B", "A", "B"] {
        tool(&mut k, child, text);
    }
    k.merge_branch(child, MAIN).unwrap();
    k.merge_branch(child, MAIN).unwrap();
    assert_eq!(k.reconstruct_raw(MAIN).unwrap(), b"ABAB");
    println!(
        "merged turn occurrences after two merges: {}",
        k.branch(MAIN).unwrap().ingested_order().len()
    );
}

fn compare_views() {
    let old = (0..128)
        .map(|i| format!("let x{i} = 0;\n"))
        .collect::<String>();
    let path = "src/example.rs";
    let mut k = kernel();
    let base = commit(&mut k, 1, vec![create(path, &old)]);
    let mut new = old.clone();
    let mut edits = Vec::new();
    for i in [1, 126] {
        let offset = new.find(&format!("x{i} = 0")).unwrap() + format!("x{i} = ").len();
        edits.push(edit(path, offset, "0", "1"));
        new.replace_range(offset..offset + 1, "1");
    }
    let end = commit(&mut k, 2, edits);
    assert_eq!(
        k.branch(MAIN).unwrap().workspace_file(path).unwrap(),
        Some(new.as_str())
    );
    let diff::UnifiedDiffResult::Changed { diff_text, .. } =
        diff::unified_line_diff(&old, &new, 16)
    else {
        unreachable!()
    };
    let bpe = TiktokenEstimator::cl100k_base().unwrap();
    let delta = k.workspace_delta(MAIN, base, 2048, &bpe).unwrap();
    assert_eq!(delta.through, end);
    assert_eq!(delta.stop, None);
    assert!(!diff_text.contains("x126 = 1"));
    println!(
        "cl100k tokens: whole {}, bounded preview {} (second edit omitted), complete delta {}",
        bpe.estimate(&new).estimated,
        bpe.estimate(&diff_text).estimated,
        delta.estimated_tokens
    );
}

/// Each input line is an independent, unlabeled observed buffer plus receipts.
/// The scorer keeps the candidate edits and reference checkout out of this process.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Trace {
    base: String,
    edits: Vec<FileEdit>,
    budget: u64,
}

fn views(trace: Trace, bpe: &dyn TokenEstimator) -> serde_json::Value {
    let mut k = kernel();
    let base = commit(&mut k, 0, vec![create("f", &trace.base)]);
    let mut rows = String::new();
    for (i, change) in trace.edits.into_iter().enumerate() {
        let id = commit(&mut k, i as u64 + 1, vec![change]);
        let edits = k.edits_at(MAIN, id).unwrap();
        rows.push_str(&serde_json::to_string(&edits).unwrap());
        rows.push('\n');
    }
    let branch = k.branch(MAIN).unwrap();
    let current = branch.workspace_file("f").unwrap().unwrap();
    let delta = k.workspace_delta(MAIN, base, trace.budget, bpe).unwrap();
    let preview = match diff::unified_line_diff(&trace.base, current, 16) {
        diff::UnifiedDiffResult::Changed { diff_text, .. } => diff_text,
        diff::UnifiedDiffResult::Unchanged => String::new(),
    };
    serde_json::json!({"current":current, "delta":delta,"preview":preview,"rows":rows})
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--views") {
        let bpe = TiktokenEstimator::cl100k_base().unwrap();
        for line in std::io::stdin().lines() {
            let trace = serde_json::from_str(&line.unwrap()).expect("trace JSON");
            println!("{}", views(trace, &bpe));
        }
        return;
    }
    verify_restore();
    probe_merge();
    compare_views();
}

#[test]
fn replay_against_known_buffers() {
    main();
}
