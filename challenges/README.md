# Code snapshot diffs

An agent may read a large file repeatedly while making small edits. Each read can trigger a [snapshot comparison](../crates/compressllm-core/src/diff.rs). This challenge measures the heap traffic needed to show what changed. The [kernel](../crates/compressllm-core/src/kernel.rs), [compactor](../crates/compressllm-compactors/src/tier0.rs) and [runtime](../crates/compressllm-runtime/src/session.rs) all use the measured function.

## Reproduce a measurement

Use a clean checkout with the [pinned Rust toolchain](../rust-toolchain.toml) already installed. From the repository root, run the native evaluator with a POSIX shell. It uses only the standard library and generated text. No Cargo dependencies, credentials, datasets or inference are needed.

```sh
rustc -Vv
sh challenges/diff/check.sh
```

For a fingerprint and comparable scores, install the [checksum-verified AptLLM CLI v0.3.1](https://github.com/aptllm/aptllm-cli/tree/v0.3.1#install) with Node.js 24 or newer. Review the [manifest](diff/aptllm.json), [script](diff/check.sh), [evaluator](diff/evaluate.rs) and candidate first. The CLI copies declared files into a temporary directory. The code still runs with your local permissions. Use an isolated environment without sensitive access.

```sh
aptllm scan .
aptllm --challenge diff check
for pass in 1 2 3; do
    aptllm --challenge diff baseline || exit 1
done
```

No account or hosted connection is required. The [CI workflow](../.github/workflows/measure.yml) runs the named challenge and reports the score. Compare only runs with matching benchmark fingerprints, compiler versions and target architectures.

## What counts

Lower cumulative **requested heap bytes** wins. We replace one line at zero-based positions 7, 1,024 and 16,370 in files of 128, 2,048 and 16,384 lines respectively. Each call has a 16-line change budget. The counter sums all three calls and charges the full new size of every reallocation. Input generation, expected strings, unchanged checks and tests are outside the measured windows. The score cannot establish peak memory, latency or agent accuracy.

The evaluator requires byte-exact output, headers and change counts. Separate tests check repeated lines, empty files, insertions, deletions, Unicode clipping and elision across separated changes. For a negative control in a disposable **baseline** checkout, change `max_hunk_lines.max(4)` to `max_hunk_lines.max(6)` in the solution. The budget test must fail and the command must exit without a score.

## Contribute a candidate

1. Record the baseline commit, toolchain, fingerprint and three scores.
2. Edit only `crates/compressllm-core/src/diff.rs`. Preserve existing tests. Keep the measured code general and avoid special cases for fixtures. Changes to the fixtures or scoring belong in separate reviews.
3. Repeat the checks and run `cargo test --locked --workspace --all-features`. Report all scores and any regressions. Check runtime separately on different edit positions and larger replacements. There is no hidden confirmation split.
4. Include the tradeoff in your pull request. For changes to handoff quality, use the [compaction evaluations](../docs/public-benchmarks.md) separately.
