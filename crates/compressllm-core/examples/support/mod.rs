use compressllm_core::*;

pub const B: BranchId = BranchId::MAIN;

pub fn session(context: u64) -> SessionKernel {
    let mut config = SessionConfig::new(TenantKey::from_bytes([26; 32]));
    config.budget = TokenBudget::new(context)
        .with_safety_margin(0, 0)
        .with_page_token_limit(128);
    config.index_history = true;
    // Keep scheduling observable jobs while forcing the same fallback on every fold.
    config.circuit_breaker_threshold = u32::MAX;
    SessionKernel::new(config).unwrap()
}

pub fn ingest(
    k: &mut SessionKernel,
    est: &dyn TokenEstimator,
    role: TurnRole,
    text: &str,
) -> usize {
    let input = TurnInput::new(B, role, BlobKind::TurnText, text.as_bytes().to_vec(), 1);
    let mut queue = k.ingest_turn(input, est).unwrap().effects;
    let mut jobs = 0;
    while let Some(effect) = queue.pop() {
        if let Effect::RunCompactionJob(job) = effect {
            jobs += 1;
            queue.extend(
                k.complete_compaction(job.job_id, Err(CompactionFailure::Timeout), est)
                    .unwrap()
                    .effects,
            );
        }
    }
    jobs
}

pub fn pressure(
    k: &mut SessionKernel,
    est: &dyn TokenEstimator,
    phase: usize,
    turns: usize,
) -> usize {
    let mut count = 0;
    for i in 0..turns {
        let line = format!(
            "Build {phase}/{i} reported {}test results.",
            "unchanged ".repeat(50)
        );
        count += ingest(k, est, TurnRole::Tool, &line);
    }
    assert!(count > 0, "the fixture must cross a compaction boundary");
    count
}
