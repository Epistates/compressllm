# Compact-Bench E1 task preservation

Does a coding agent that could finish a repair with the original conversation still finish it from the handoff? E1 answers this by running the repair twice from the same repository state. [E2](../challenges/README.md) gives quick feedback on recurring details while developing a change. Use E1 to evaluate a frozen candidate.

**Two pilot tasks completed.** We verified 35 frozen history and snapshot pairs, restored each snapshot through the upstream loader and generated 70 handoffs twice with identical bytes on the same build. The mean handoff lengths were 1,023.2 and 2,015.3 cl100k tokens at local caps of 1,024 and 4,096. Unit tests simulate model responses and outcomes to exercise the upstream runner. The [environment checks](#check-the-repair-environments) run real tests without a model.

The [identifier ranking change](public-benchmarks.md#identifier-ranking) changed handoff text for 30 of 33 eligible repairs at 1,024 tokens and none at 4,096, compared with a clean build of `7fca38b`. The pilot below uses a case where the short handoff changed. At the larger cap both revisions give the agent identical text on this cohort, so a difference in repair outcomes there would require investigating run variability.

## Prepare and check without inference

Use Python 3.13 and the repository Rust toolchain. Start at the repository root. If you already have the [E2 environment](../challenges/README.md#set-up-once), activate it and start at the Cargo commands.

```sh
python3.13 -m venv datasets/compaction-evals/venv
. datasets/compaction-evals/venv/bin/activate
python3 -m pip install --only-binary=:all: tiktoken==0.14.0
cargo fetch --locked
cargo build --locked --offline --release -p compressllm-ffi
python3 -B -m scripts.preservation --prepare
python3 -B -m unittest scripts.test_preservation
export_json=$(python3 -B -m scripts.preservation)
bundle=$(printf '%s\n' "$export_json" | python3 -c 'import json, sys; print(json.load(sys.stdin)["bundle"])')
python3 -B -m scripts.e1_continue "$bundle"
```

Preparation reuses local inputs and downloads missing public files. The [lock file](../scripts/e1.lock.json) pins the [harness](https://github.com/cai-jianfeng/compact-bench/tree/9dd9a3f5a91b2de5acdf56cee2fc0a4d16dcefc5) and [dataset](https://huggingface.co/datasets/caijanfeng/compact-bench/tree/ff20521e6a2293ba74317efb076f0c338ca5fb6b/e1) by revision and file digest. The default cache lives under the ignored `datasets/compaction-evals/preservation/`. If verification fails, inspect the file and use a fresh cache with `--cache DIR` on both preparation and export. The check locates inputs beside the bundle.

The [exporter](../scripts/preservation.py) gives the Rust writer only the frozen history. It checks serialization against E1's 2,000-character text blocks, 200-character tool fields and 250,000-character tail. Tool results keep their origin even inside user messages. The writer has no access through this interface to the repository, solution patch, future tests or labels. Both budgets use the same source. The bundle records each history digest, both handoffs, token counts, input revisions and the FFI library digest. Keep the exact bundle and its filename for a run. Rebuilding on another platform can change the library digest.

The default [continuation command](../scripts/e1_continue.py) verifies the bundle digest, cohort, histories and actual token counts. Expect 35 tasks, 33 eligible, 70 handoffs, zero continuations and a null repair score. The manual [Compact-Bench CI workflow](../.github/workflows/measure.yml) repeats the export and checks for byte stability. Regular PR checks run the dataset-free E1 tests. AptLLM scores E2 separately.

## Check the repair environments

Before spending inference, verify that the target tests fail on the original code and pass with the published fix. Check the frozen state independently. A task can already pass when the agent resumes.

After preparing E1, use Docker with Linux containers on arm64 or amd64. The first command fetches the [pinned Python 3.9 image, source archives and wheels](../scripts/e1_preflight.lock.json). The second command executes untrusted package builds and tests. Use a disposable Docker host without credentials.

```sh
python3 -B -m scripts.e1_preflight --prepare
python3 -B -m scripts.e1_preflight
```

The [preflight](../scripts/e1_preflight.py) starts a separate unprivileged container per task with no network, host mounts or Docker socket. It streams verified inputs over stdin and uses a temporary filesystem. It checks that the target test file in each snapshot matches the base with the upstream test patch applied. It runs every FAIL_TO_PASS target independently through the pinned runner. The published solution patch is applied only to the base control.

Two local Linux arm64 runs produced identical results. Counts are passing tests over target tests.

| Requests case | Base with tests | Frozen snapshot | Base with published fix | Pilot use |
| --- | ---: | ---: | ---: | --- |
| `psf__requests-6028` | 0/2 | 0/2 | 2/2 | Finish an unresolved repair |
| `psf__requests-5414` | 0/1 | 1/1 | 1/1 | Check for regressions after resuming |

These checks run in the manual CI workflow. They never invoke an agent, produce an AptLLM score or count toward PRE. Full evaluation keeps the upstream cohort and exclusions unchanged.

## Local Qwen4 pilot

On December 26, 2026 we ran two public development cases with LM Studio, `qwen/qwen4-35b-a3b@4bit`, a 65,536-token context and one prediction at a time. Each cell shows the target test outcome and the first Messages request's input tokens reported by LM Studio. These counts include the continuation prompt and tools. The column headings refer to cl100k caps on the handoff alone.

| Task | Full history | 1,024 cap | 4,096 cap |
| --- | ---: | ---: | ---: |
| `psf__requests-6028` | Fail · 9,824 | Fail · 1,373 | Fail · 2,489 |
| `psf__requests-5414` | Pass · 7,760 | Pass · 1,327 | Pass · 2,876 |

Both caps preserved the sole passing control. That snapshot already passed before any agent work. Across the two tasks the first requests used 84.6% and 69.5% fewer input tokens respectively. All six continuations used eight steps each, with no disagreements to retry. These first-request savings do not measure total cost. One eligible PRE success gives a 95% Wilson interval for stable damage of 0–79.3% at each cap.

For 6028, the original history mentioned `prepend_scheme_if_needed` twice, both beyond E1's first 200 characters of a tool result. Neither handoff received that function name. The full-history continuation also failed. For 5414, some commands referenced the original absolute checkout path, which differed from the disposable worker's path. These are useful leads for diagnosis. The pilot establishes neither a causal explanation nor a leaderboard result.

To reproduce the pilot, first prepare the default cache, export the bundle and run the environment checks above. Use a trusted Docker daemon on a disposable worker. The [local adapter](../scripts/e1_local.py) keeps the upstream driver and model connection on the host. Each arm gets a fresh network-disabled container for repository setup, model-selected commands and tests. The worker receives the test patch and frozen files. The full history, reference patch, credentials and handoffs stay outside its filesystem. The adapter rejects changes to the target test files.

Start LM Studio on loopback port 1234 and load the indicated model. These commands opt into inference. The adapter accepts only the two pilot IDs. Use fresh output paths on every run.

```sh
lms load qwen/qwen4-35b-a3b -c 65536 --parallel 1 --identifier qwen/qwen4-35b-a3b
for case_id in 6028 5414; do
  python3 -B -m scripts.e1_local "$bundle" --execute \
    --instance "psf__requests-$case_id" \
    --output "datasets/compaction-evals/preservation/pilot-$case_id" || exit 1
done
```

### v0.4 (`81bb56b`) local Qwen4 pilot comparison

Re-ran both pilot cases on December 28, 2026 against the same loaded `qwen/qwen4-35b-a3b` (`@4bit`, `context_length=100,306`) using the verified v0.4 bundle (`handoffs-45f780b340ca6830b724026f624d513a6b734f754fd897fe215fcae38648048a.json`, library SHA-256 prefix `ea13ee633dcb`), with zero errors and 24 calls per task:

| Task | Revision | PRE (full history) | 1,024 cap | 4,096 cap | Total s |
| --- | --- | ---: | ---: | ---: | ---: |
| `psf__requests-6028` | v0.3.2 (`34f372`) | Fail · 9,824 in | Fail · 1,373 in | Fail · 2,489 in | 31.3 |
| `psf__requests-6028` | v0.4 (`45f780`) | Fail · 9,824 in | Fail · 1,393 in | Fail · 2,489 in | 21.7 |
| `psf__requests-5414` | v0.3.2 (`34f372`) | Pass · 7,760 in | Pass · 1,327 in | Pass · 2,876 in | 19.7 |
| `psf__requests-5414` | v0.4 (`45f780`) | Pass · 7,760 in | Pass · 1,382 in | Pass · 2,876 in | 16.6 |

Both revisions preserved the sole passing control (`psf__requests-5414`, `0/1` stable damage, 95% Wilson interval `0–79.3%`), and both failed `psf__requests-6028` across all three arms. As before, the 4,096-token handoffs were identical between v0.3.2 and v0.4 while `1,024`-token handoffs shifted slightly (`+20` / `+55` first-request input tokens).

## General E1 run on a disposable Linux worker

**Execution runs untrusted repository code, package builds, tests and model-selected shell commands.** Keep this outside normal CI and off developer machines. Use an isolated, unprivileged worker with resource limits, no host mounts or long-lived credentials, and restricted egress. Route inference through a scoped proxy with a short-lived, budget-limited token. The harness also needs repository archives and package downloads. Treat all files in the worker, including logs and results, as untrusted.

Provide this checkout, the verified cache and bundle, Python 3.13 with the same tiktoken version, Git and `patch`. No Rust build is needed on the worker. Set `CB_PYTHON` to the task interpreter with venv support. Upstream recommends Python 3.9 for the historical repositories. Set `CB_AGENT_MODEL`, `CB_MESSAGES_URL` and `CB_API_KEY` in the worker environment. The agent must support the Messages tool protocol. The upstream default is `kimi-k3`. The adapter requires an explicit choice and reads no dotenv files. Changing the continuation model changes the experiment.

With `bundle` set to the bundle path on that worker, opt in to a single paid or local pilot only when ready.

```sh
python3 -B -m scripts.e1_continue "$bundle" --execute \
  --instance psf__requests-6028 --output /scratch/e1-pilot
```

For a full run omit `--instance` and supply a new output directory. Each run starts fresh. The adapter rejects stale summary caches and requires a matching frozen history at handoff. Review `errors.json`, the raw cells and `task_report.json`. Require a successful exit and `completed.json` before interpreting a report. A pilot verifies setup and cannot estimate cohort performance.

## Interpret the upstream result

* **PRE** is one continuation using the full history. **POST** starts from a restored copy of the snapshot and receives only the handoff and continuation instruction. Both use the same agent and eight-step limit. Both caps share PRE.
* The upstream [driver](https://github.com/cai-jianfeng/compact-bench/blob/9dd9a3f5a91b2de5acdf56cee2fc0a4d16dcefc5/run.py) requests two additional POST trials whenever PRE and first POST disagree. The same deterministic handoff is reused. The [scorer](https://github.com/cai-jianfeng/compact-bench/blob/9dd9a3f5a91b2de5acdf56cee2fc0a4d16dcefc5/scripts/score_e1.py) excludes pytest-10051 and pytest-7236 from rates.
* Report stable damage per cap as the number of eligible PRE successes that fail at least two of three POST trials, divided by eligible PRE successes. Lower is better. With no PRE successes the rate is undefined. Report the denominator, Wilson interval, first-round counts and rescues alongside it.
* Use the actual agent, budgets, toolchain and bundle digest when comparing runs. The local caps and deterministic writer differ from the paper's prompted summarizers. The public inputs and scorer support a controlled experiment. A leaderboard claim would require a matched protocol and completed repairs.
