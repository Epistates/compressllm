# Code snapshot compaction

Run `sh challenges/diff/check.sh` with a POSIX shell and stable Rust supporting edition 2024. With AptLLM installed, `aptllm --challenge diff baseline` runs the same evaluator.

Change only the implementation in `crates/compressllm-compactors/src/diff.rs`. Preserve its tests. The check requires byte-exact hunks and edit counts for single-line replacements near the beginning, middle and end of different snapshots. It also exercises unchanged inputs and the module's existing tests. Lower cumulative requested heap bytes wins. Reallocations charge their full new size. Compare the same compiler and architecture, then check runtime, multi-edit and Unicode cases independently.

For a broader offline regression review, run

```sh
cargo run --locked -p compressllm-bench --no-default-features -- --suite baselines --format json --seed 42
```

These five strategies provide context for retrieval and retention experiments. The allocation score alone says nothing about recall. Validate the underlying measurements and hold out seeds before using a quality metric for optimization.
