# Improve standalone handoffs with Compact-Bench E2

For a Rust-only first challenge, an agent prompt and focused tests across the workspace, see [Contributing](../CONTRIBUTING.md).

Can a coding agent still find the issue, revision or path it needs after compaction? [Compact-Bench E2](https://github.com/cai-jianfeng/compact-bench) checks for recurring details in a handoff. Run the project tests or measure the full writer with Rust and Python. For a paired comparison of the [identifier policy](../crates/compressllm-core/src/handoff/identifiers.rs), [AptLLM](https://github.com/aptllm/aptllm-cli) can test an uncommitted edit against a Git revision. Neither path requires an account or model.

## Set up once

Use Python 3.13 and the [pinned Rust toolchain](../rust-toolchain.toml) from the repository root. Review the [adapter](../scripts/retention.py) and [upstream code and data](../docs/public-benchmarks.md#offline-reproduction) before preparing the public fixtures.

```sh
rustc -Vv
cargo fetch --locked
python3.13 -m venv datasets/compaction-evals/venv
. datasets/compaction-evals/venv/bin/activate
python3 -m pip install --only-binary=:all: tiktoken==0.14.0
python3 -I -B scripts/retention.py --prepare
```

Preparation reuses local files under `datasets/compaction-evals` and downloads missing inputs to `~/.cache/compressllm/compact-bench-e2`. The evaluator checks SHA-256 digests of the corpus, harness and vocabulary before scoring offline.

## Test a change

Add a regression case outside the benchmark data. Keep the evaluation rules and fixed inputs unchanged. The first two commands run without benchmark data. The last two measure the whole working tree and include reference methods and bootstrap intervals.

```sh
python3 -B -m unittest scripts.test_retention scripts.test_preservation
cargo test --locked --offline --workspace --all-features
cargo build --locked --offline --release -p compressllm-ffi
python3 -I -B scripts/retention.py
```

For a faster run without reference methods, `python3 -I -B scripts/retention.py --aptllm` builds and tests the local writer and emits the two recall percentages. This flag selects the adapter output format. It requires no CLI or manifest. Use separate Cargo target directories for different checkouts.

## Check the staged build

For a quick start with Rust alone, [try pins](../CONTRIBUTING.md#compare-an-edit-with-aptllm). For coding, continuity and recovery, install Python 3.11 or newer and run `cargo fetch --locked` once. For E2, follow the Python 3.13 setup above.

A valid fingerprint tells you which files were selected. Run a baseline to check that those files can actually build and score. After reviewing the code, use an isolated checkout without credentials.

```sh
python3 -I -B challenges/test_stage.py
aptllm check --all
aptllm --challenge coding baseline
```

After E2 setup, `aptllm baseline --all` exercises all five tasks. This can take several minutes. The [staging helper](stage.py) builds a temporary copy with the original lockfile, source, integration tests and scoring programs. It omits unrelated Cargo example targets and the optional AST test target in the compactors crate from the temporary manifests. Run the full workspace tests above to cover the other targets. Adding a module or a new Cargo target requires reviewing the fixed inputs. Run the checks above before sharing a result.

## Compare an identifier edit with AptLLM

Use Git, Node.js 24+ and the [checksum-verified AptLLM CLI v0.14.1](https://github.com/aptllm/aptllm-cli/tree/v0.14.1#install). Keep the Python environment active. Review the [manifest](e2/aptllm.json) and both solutions. Run trusted revisions in an isolated environment without credentials. The CLI stages files in a temporary directory and executes code with your permissions.

```sh
aptllm --challenge e2 check
aptllm --challenge e2 baseline
aptllm --challenge e2 compare --base HEAD --dry-run
aptllm --challenge e2 compare --base HEAD --repeat 3 --progress
```

The [native comparison](https://github.com/aptllm/aptllm-cli/tree/v0.14.1#compare-an-edit-without-a-checkout) reads the base file directly from Git and snapshots the working file and evaluator. The command above runs three pairs, alternating which version goes first. It records the base commit, both file hashes, fingerprint, raw scores and gains in percentage points. Use `--base origin/main` with a current local ref for a committed change. Matching solution hashes mean the two runs tested identical code. AptLLM leaves Git refs, the index and the working tree alone. Check `changedInputs` for differences in the fixed inputs between the working tree and base.

To replay the [identifier ranking experiment](../docs/public-benchmarks.md#identifier-ranking), run `aptllm --challenge e2 compare --base 7e64c61 --repeat 3 --progress` from this revision with the base commit in local Git history. The base predates the challenge, so AptLLM reports the new manifest and revised adapter in `changedInputs`. Progress goes to stderr and the paired JSON goes to stdout.

[Native CI](../.github/workflows/measure.yml) runs the project tests and full E2 report independently. A [separate advisory workflow](../.github/workflows/compare-policy.yml) compares policies on PRs that touch the solution. Both arms share changes elsewhere in the writer. Use the native report for broader edits. Compare historical results only under matching fingerprints and toolchains. Include the scores, environment, user benefit and any regressions in your PR.

The [optional reporting workflow](../.github/workflows/aptllm-report.yml) covers E2 only. The warnings about missing pins, coding, continuity and recovery from `aptllm check --all` reflect this deliberate choice. The separate reporting job requires the repository variable `APTLLM_PLATFORM_ORIGIN`. Local comparisons and PR measurements need no connection. Use `aptllm setup --all --dry-run` to preview changes when adding a challenge. Preserve the Python, Rust and fixture setup in the evaluation job.

## Read the result

- **Score** is the percentage of labelled literals present in the output, averaged equally over all 146 public sessions at a local 1,024-token cl100k cap. Higher is better. The 4,096-token result is reported separately and carries zero weight.
- The Rust writer receives only the capped history. The adapter checks upstream transcript parity, requires nonempty handoffs within both caps, and applies the upstream case-sensitive substring rule. The [handoff tests](../crates/compressllm-core/tests/handoff.rs) must pass before scoring. Disabling identifier collection in a disposable copy should fail that check.
- These public sessions guide development. Repetition checks determinism. It cannot establish generalization, successful repairs, repeated-compaction accuracy or a leaderboard rank. See the [full report](../docs/public-benchmarks.md#coding-sessions) for reference methods and protocol differences.

Once you freeze a candidate, [prepare Compact-Bench E1 handoffs](../docs/task-preservation.md) for the repair test. The offline check verifies all 35 pairs. Live repairs require a separate isolated worker and inference. They contribute no points to the E2 challenge.
