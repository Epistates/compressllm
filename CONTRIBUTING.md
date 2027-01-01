# Improve CompressLLM

Start with a user-visible failure. For example, an agent needs the initial goal and the latest correction after a checkpoint. Can it keep more complete requests without exceeding the space available?

## First run in a fresh checkout

From the repository root, use [Rust 1.101.0](rust-toolchain.toml) and a POSIX shell. Once the toolchain is installed this takes no dependency fetch, model, account or dataset.

```sh
sh challenges/pins/check.sh
```

The command runs the folding tests and prints JSON. [The evaluator](challenges/pins/evaluate.rs) rotates 12 requests through seven character budgets. Each of the 84 cases earns the fraction of complete requests retained, or zero for overflow. Higher mean retention and fewer overflows are better. The first and last requests must stay. The evaluator checks wording, order, escaped headings, omission counts and an additional roomy control. These are synthetic development cases. They measure Unicode characters, not model tokens.

**First issue to try** — [`render_pinned`](crates/compressllm-core/src/fold.rs) estimates a fixed cost per request. Headings and notices for gaps take real space. At `7e64c61` the first case used 311 characters for a 288-character budget. The baseline was 28.17% with 46 overflows. Try accounting for actual rendering costs. Check a new example with several gaps and a correction near the end. Keep the original goal even when a very small budget makes overflow unavoidable.

## Compare an edit with AptLLM

Use Git, Node.js 24+ and the [verified AptLLM CLI 0.14.1](https://github.com/aptllm/aptllm-cli/tree/v0.14.1#install). Review the manifest and both solutions before running them in an isolated checkout without credentials. The CLI runs project code with your permissions.

```sh
aptllm scan .
aptllm --challenge pins guide
aptllm --challenge pins check
aptllm --challenge pins baseline
# Edit render_pinned in crates/compressllm-core/src/fold.rs, then run
aptllm --challenge pins compare --base HEAD --dry-run
aptllm --challenge pins compare --base HEAD --repeat 3 --progress
```

For `pins`, the evaluator needs only a shell and Rust. The other four evaluators use a temporary Cargo workspace. See the [staged build checks](challenges/README.md#check-the-staged-build) for Python and dependency setup. A successful comparison can still be a tie. Check the outcome of every pair and the secondary metrics before proposing a change.

| Challenge | Editable production file | What to improve |
| --- | --- | --- |
| [pins](challenges/pins/aptllm.json) | [fold.rs](crates/compressllm-core/src/fold.rs) | Retain whole user requests within the rendered character budget. |
| [continuity](challenges/continuity/aptllm.json) | [relations.rs](crates/compressllm-core/src/handoff/relations.rs) | [Carry instructions and corrections across 20 handoffs](#keep-instructions-across-handoffs). Run `sh challenges/continuity/check.sh` after `cargo fetch --locked`. |
| [recovery](challenges/recovery/aptllm.json) | [recovery.rs](crates/compressllm-core/src/kernel/notes/recovery.rs) | Rank the requested user instruction first after restart. Run `cargo fetch --locked` once, then `sh challenges/recovery/check.sh` offline. |
| [coding](challenges/coding/aptllm.json) | [handoff.rs](crates/compressllm-core/src/handoff.rs) | [Keep the requested evidence tied to its source](#keep-code-and-file-locations-together). Run `sh challenges/coding/check.sh` after `cargo fetch --locked`. |
| [e2](challenges/e2/aptllm.json) | [identifiers.rs](crates/compressllm-core/src/handoff/identifiers.rs) | Keep paths, revisions and settings in coding handoffs. [Prepare the public data](challenges/README.md#set-up-once) before scoring 146 sessions at 1,024 and 4,096 tokens. |

Run `aptllm check --only pins,recovery,continuity,coding` to validate the dataset-free manifests. Use `aptllm --challenge recovery guide` for a copyable agent task. If a comparison preview says `identical: true`, check your solution path and base before spending time on paired builds.

The [advisory PR workflow](.github/workflows/compare-policy.yml) compares changed solutions independently of native CI. Hosted reporting remains optional and covers E2 only.

Each comparison varies only the named solution. Both arms use the current evaluator and fixed inputs. Check `changedInputs` and the two solution hashes. The working arm includes any edits already present in that file. After committing, replace `HEAD` with the original base revision. Keep tests, evaluation rules and fixture changes separate from the optimization. Repetitions check stability. They do not turn development cases into unseen tests.

## Keep code and file locations together

Two files define `parse`. Can the next agent tell which definition is public? The [coding replay](crates/compressllm-core/examples/coding.rs) asks three different questions about each of six tool outputs covering definitions, failures, calls, settings, diffs and imports. Each question runs with three line rotations at 48, 64, 80 and 96 heuristic tokens. These 216 cases reuse 18 questions.

```sh
cargo fetch --locked
sh challenges/coding/check.sh
# Edit record priority or History::pack in handoff.rs
aptllm --challenge coding compare --base HEAD --progress
```

**Linked** counts exact tool lines answering the question, including the file and line number. **Locations** counts all three file locations wherever retained, including the identifier index. Every requested line fits with the user request and exit status. The evaluator checks both protected records, source fidelity, order, roles and budget.

The starting policy retained 113/216 requested lines and 630/648 locations. A trial halved the identifier allowance when a tool record with a path fit in half that space. It kept 124/216 requested lines but only 596/648 locations. We kept the original policy. Try using the request to choose which line to preserve. Check a new case with the same symbol in two packages and run continuity after changing shared packing logic. E2 measures literal recall separately.

## Keep instructions across handoffs

The [continuity replay](crates/compressllm-core/examples/continuity.rs) passes only the last handoff and new turns to the writer. Six synthetic conversations each run at 80, 104 and 128 heuristic tokens. The cap drops by 24 tokens on cycles 3, 8 and 15. Every cycle checks the cap, exact source lines, roles, chronology, latest request and latest result.

```sh
cargo fetch --locked
sh challenges/continuity/check.sh
# Edit the ranking or revision links in handoff/relations.rs
aptllm --challenge continuity compare --base HEAD --progress
```

At cycles 2, 5, 10 and 20, **standing** counts the fraction of three original instructions still present. **Current** counts checkpoints containing the latest user version and no earlier version. These are repeated observations of six stories. Read stderr for stale or missing revisions.

The starting policy kept 147/216 standing instructions and 57/72 clean revisions. Treating commands beginning with keep, preserve, use, retain or avoid as rules improved standing to 177/216 but reduced current to 56/72. We rejected that tradeoff. Try distinguishing a lasting constraint from a replaced preference. Check a new example where a correction affects one region and leaves another unchanged. Report both metrics and inspect individual losses.

## Try a retrieval problem

The [recovery fixture](crates/compressllm-core/examples/recovery_rank.rs) asks 12 questions, each with three related instructions. It restores the session and tries all six arrival orders for each question. The ranker sees the query and user history. The evaluator keeps the answer key. The score is the percentage with the correct source first. Also check how often the source appears anywhere in the 32-token page using the default heuristic estimator. The native command prints both counts per question. These are 12 synthetic questions with repeated orderings, not 72 independent tasks.

```sh
cargo fetch --locked
sh challenges/recovery/check.sh
# Edit the ranking in SessionKernel::recovery_offer
aptllm --challenge recovery compare --base HEAD --progress
```

On the starting policy, the correct quote came first in 37/72 orderings and appeared somewhere in 42/72. A trial favoring shorter text on equal multi-term matches raised first place to 39/72 but cut availability to 39/72. We kept the original policy. Review both metrics and the per-question results before proposing a change.

Try distinguishing a request to document a procedure from the procedure itself. Check cases where a longer answer beats a short reminder and vice versa. Preserve eligibility, quote fidelity, source tickets and the empty-query audit order. Keep the [compaction and repair example](docs/recovery.md#controlled-omission-study) as an independent check.

## Give this task to a coding agent

Paste this into a coding agent with the checkout open. A local model works through an editor or agent that can read files, apply a patch and run shell commands. AptLLM measures the proposals. The agent chooses edits. No inference service is needed by these benchmarks.

> Read CONTRIBUTING.md and work on pins. Inspect git status and preserve existing work. Review the evaluator, run the native baseline and record the starting revision. Try up to three independent ideas in render_pinned. State the hypothesis before each edit. Run sh challenges/pins/check.sh after each. Keep only improvements that preserve the contract and do not increase overflows. Do not tune to fixture strings, weaken tests or edit the evaluator. Check a new case outside the fixture. If AptLLM is installed, compare the best edit against the starting revision with three pairs. Stop on a failed guard and investigate. Report the diff, scores, tradeoffs and tests. Leave the changes for review without committing, pushing, downloading data or calling another model.

For a chat-only local model, give it the function and its contract, ask for one patch at a time, review the patch and feed back the native JSON and first overflow. Keep execution under your control.

## Other places to contribute

Run `cargo fetch --locked` once before offline Cargo work. Each row gives a focused first check. These tests exercise behavior directly. Use the [experiment catalog](docs/experiments.md) for larger studies and their data requirements.

| User outcome | Start in | Run from the root |
| --- | --- | --- |
| Keep constraints across repeated handoffs | [handoff](crates/compressllm-core/src/handoff.rs) | `cargo test --locked -p compressllm-core --features bpe --test handoff` |
| Reject unsafe or oversized proposed rewrites | [planner](crates/compressllm-core/src/handoff/planner.rs) | `cargo test --locked -p compressllm-core --test hybrid_handoff` |
| Recover a missed instruction after restart | [recovery](crates/compressllm-core/src/kernel/notes/recovery.rs) | `cargo run --locked -p compressllm-core --features bpe --example recovery` |
| Keep checks tied to the right edit or revert | [kernel](crates/compressllm-core/src/kernel) | `cargo test --locked -p compressllm-core --test ordered_commits --test working_state` |
| Keep diffs and code boundaries intact | [segmenters](crates/compressllm-compactors/src/segmenters) | `cargo test --locked -p compressllm-compactors --test tier0_coding_trace` |
| Reject invented citations and limit lookup calls | [lookup](crates/compressllm-compactors/src/lookup.rs) | `cargo test --locked -p compressllm-compactors --test lookup` |
| Remove one branch without losing another | [stores](crates/compressllm-store/src) | `cargo test --locked -p compressllm-store --test branch_index` |
| Resume after a crash | [persistence](crates/compressllm-runtime/src/persist.rs) | `cargo test --locked -p compressllm-runtime --test durability` |
| Preserve host API behavior | [bridge](crates/compressllm-ffi/src/bridge.rs) | `cargo test --locked -p compressllm-ffi --test ffi_surface` |

## Submit a change

Run `cargo test --locked --workspace` before submitting. Include a regression test, a short example of what improves for a user, the command and base revision, before/after results and any regressions. For scored changes include both metrics, the budget, fingerprint and paired results when available. A small counterexample is useful even without a score gain. Keep private transcripts, generated results and credentials out of the PR. [Repair evaluation](docs/task-preservation.md) is separate and live inference is optional.
