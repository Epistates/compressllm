# Public benchmark standing on December 24, 2026

**CompressLLM has no verified public rank.** The best evidence for repeated compaction comes from an earlier Qwen4 writer on eight public histories. The current branch reproduces an earlier coding-session recall result. The [work refresh experiment](work-sync.md) measures reconstruction and bytes. Its host-supplied records and retained state fall outside the standalone compaction protocol.

## Repeated compaction

The [CompactBench Elite 2.0.1 board](https://compactbench.com/leaderboard) lists one ranked submission, starter-template at **62.4%** (95% interval 60.0–64.6). The sectioned baseline scores 51.9%. The [methodology](https://compactbench.com/methodology) uses 48 fresh hidden mixed histories, five compactions, a 1,024-token artifact and a fixed Claude Haiku 5.5 reader at high effort. Each cycle can use the previous artifact and new turns. There is no private archive for a later lookup. Even first place here would establish a narrow result given the field size.

Our earlier controlled rehearsal used the [published writer](https://github.com/compactbench/compactbench/blob/6ab2d5e818ab60863d53676f159491edee03687e/submissions/UsernameLoad/starter-template/method.py) on public Practice 2.0.1 with local `qwen/qwen4-35b-a3b` for writing and reading. Both arms used one writer call per cycle and the same reader settings and artifact ceiling. We checked the score aggregates again using the archived per-history table. No new model calls.

| Practice histories 30–37, 766 probes | Score | Trap selections | Task continuity | Reference resolution |
| --- | ---: | ---: | ---: | ---: |
| Published template | 56.34% | 21/314 | 15.49% | 32.00% |
| Prior register | 57.01% | 22/314 | 28.67% | 22.67% |
| Experimental dense records | 64.89% | 36/314 | 74.27% | 26.67% |

The paired gain over the template was **8.55 percentage points** (history bootstrap 95% interval +0.90 to +16.07). Removing task continuity after scoring leaves a 1.38-point difference (−7.31 to +9.83). Dense records used 4.8% more writer tokens, copied fictional examples into 26 of 40 artifacts and failed the predeclared comparison with the prior register. Higher scores from repeated development histories and runs that could search old turns answer different questions. Subtracting the Elite score from the Practice score would mix readers, protocols and cases.

The original writer and score table were archived before the public 0.3 release. They are absent from the public Git history. Treat these figures as historical observations. The E2 check below runs against the released implementation.

## Coding sessions

The [Compact-Bench harness](https://github.com/cai-jianfeng/compact-bench) includes two useful tests for a new compactor.

* **E1 task preservation** continues a repair in the frozen repository and runs tests. The strongest backbone in the [paper's comparison](https://arxiv.org/html/2610.31710v1#S4.S2) preserved 21 of 22 previously passing repairs with Claude Opus 4.8 summaries and Kimi-K3 continuation. We have no E1 repair score. The old file-selection diagnostic stopped before editing or running tests. A comparable run needs its own full-history passing denominator and repeat checks.
* **E2 recurring details** measures literal substrings. We reran all 146 public sessions through the current Rust standalone handoff via Python FFI. Mean session recall and mean cl100k output tokens follow. These histories were used during development.

| Same transcript | 1,024 tokens | 4,096 tokens |
| --- | ---: | ---: |
| Recent suffix | 6.04% / 1,024 | 14.28% / 4,091 |
| Graph handoff | 30.16% / 1,023 | 45.09% / 4,091 |
| Identifier index using benchmark patterns | 39.77% / 734 | 44.58% / 1,004 |
| Matches in either output, diagnostic only | 44.96% | 52.77% |

Graph minus index was −9.61 points (95% paired interval −11.94 to −7.25) and +0.51 (−1.91 to +2.96). Intervals resample sessions 5,000 times with seed 1729. The last row counts the union of individual hits in the graph and index, without enforcing a combined budget. This is a measure of complementarity. The capped input itself matched 51.05%. Pattern extraction can normalize strings, so matches can exceed that figure.

The [paper's retention results](https://arxiv.org/html/2610.31710v1#S4.S3) reach 16.0% for prompted LLM summaries under different output settings. The upstream mechanical reference scored 79.11% here using up to 400,000 characters of raw JSON with no output cap. The matched index above uses the same capped transcript as the handoff and limits each identifier type to 40 sorted values. These distinctions affect the ranking. Higher literal recall alone cannot establish better repairs.

### Offline reproduction

The [adapter](../scripts/retention.py) verifies SHA-256 digests of three files. Place them under `datasets/compaction-evals`. Review the pinned Python module before running it. The adapter imports it after verifying the file digests.

| Path under `datasets/compaction-evals/` | Source |
| --- | --- |
| `data/e2/sessions.jsonl` | [146 public histories](https://huggingface.co/datasets/caijanfeng/compact-bench/resolve/ff20521e6a2293ba74317efb076f0c338ca5fb6b/e2/sessions.jsonl) |
| `repairs/harness/cb_common.py` | [Compact-Bench harness](https://raw.githubusercontent.com/cai-jianfeng/compact-bench/9dd9a3f5a91b2de5acdf56cee2fc0a4d16dcefc5/harness/cb_common.py) |
| `tokens/9b5ad71b2ce5302211f9c61530b329a4922fc6a4` | [cl100k vocabulary](https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken) |

Create the Python environment with `python3.13 -m venv datasets/compaction-evals/venv` and install `tiktoken==0.14.0` there. Run `cargo fetch --locked` if the Rust dependencies are missing. With those prerequisites in place, the adapter runs locally without model calls. Only history reaches the writer, and outputs above the ceiling fail the run. Set `CTX_FFI_LIB` to the release library if building outside the default target directory.

```sh
cargo build --release --offline --locked -p compressllm-ffi
datasets/compaction-evals/venv/bin/python -B -m scripts.retention
python3 -B -m unittest scripts.test_retention
```

## Archive-backed memory

On a local split of [LongMemEval-S](https://github.com/xiaowu0162/LongMemEval), the current retrieval example found at least one labelled turn in the top five on 69/107 questions and all labelled turns on 34/107. Term overlap reached 59 and 25. The example fits on 363 other oracle histories and skips abstentions and unlabelled questions. These are retrieval counts. We have no 500-question QA result or comparable LoCoMo result.

```sh
cargo run --offline --locked --release -p compressllm-core --example fit_ranker -- datasets/longmemeval_oracle.json datasets/longmemeval_s_cleaned.json
```

[LongMemEval-V2](https://xiaowu0162.github.io/longmemeval-v2/) is a better fit for the archive-backed architecture. It allows querying stored agent experience and scores improvements over an accuracy and latency frontier. We have no V2 run. Keep that evaluation separate from the standalone writer.

The [field survival audit](field-trace.md) replays three different writers on Practice 26–29. Repacking recovered 25 of 27 dropped evidence sets at 1,024 tokens. The larger group of 192 misses already lacked reviewed evidence before final packing. Reader performance on the new layout is unknown.

## Next decision

For a standalone candidate, first require a repeatable gain outside task continuity on already used Practice histories, with no increase in trap selections. Freeze the writer before spending fresh cases. For the harness, prioritize E1 task preservation and the cost of resuming work. The new transport only matters to that outcome if the host can identify the right work or recover it from unlabelled history. No official submission or held-out run was made in this pass.
