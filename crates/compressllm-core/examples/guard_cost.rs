//! Batch the native heuristic guard for offline prompt experiments.
use compressllm_core::{DefaultHeuristicEstimator, TokenCalibrator, assembler::guard_tokens};
use std::io;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let blocks: Vec<String> = serde_json::from_reader(io::stdin().lock())?;
    let cal = TokenCalibrator::default();
    let costs: Vec<_> = blocks
        .iter()
        .map(|text| guard_tokens(text, &DefaultHeuristicEstimator, &cal))
        .collect();
    serde_json::to_writer(io::stdout().lock(), &costs)?;
    Ok(())
}
