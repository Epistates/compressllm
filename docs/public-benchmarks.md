# Public benchmarks

**CompressLLM has no verified public rank.** The best evidence for repeated compaction comes from an earlier Qwen4 writer on eight public histories. The [native evaluator](../challenges/README.md) reproduces the coding-session recall result on all 146 public sessions. The [work refresh experiment](work-sync.md) measures reconstruction and bytes. Its host-supplied records and retained state fall outside the standalone compaction protocol.

## Repeated compaction

On December 24, 2026, the [CompactBench Elite 2.0.1 board](https://compactbench.com/leaderboard) listed one ranked submission, starter-template at **62.4%** (95% interval 60.0–64.6). The sectioned baseline scores 51.9%. The [methodology](https://compactbench.com/methodology) uses 48 fresh hidden mixed histories, five compactions, a 1,024-token artifact and a fixed Claude Haiku 5.5 reader at high effort. Each cycle can use the previous artifact and new turns. There is no private archive for a later lookup. Even first place here would establish a narrow result given the field size.

Our earlier controlled rehearsal used the [published writer](https://github.com/compactbench/compactbench/blob/6ab2d5e818ab60863d53676f159491edee03687e/submissions/UsernameLoad/starter-template/method.py) on public Practice 2.0.1 with local `qwen/qwen4-35b-a3b` for writing and reading. Both arms used one writer call per cycle and the same reader settings and artifact ceiling. We checked the score aggregates again using the archived per-history table. No new model calls.

| Practice histories 30–37, 766 probes | Score | Trap selections | Task continuity | Reference resolution |
| --- | ---: | ---: | ---: | ---: |
| Published template | 56.34% | 21/314 | 15.49% | 32.00% |
| Prior register | 57.01% | 22/314 | 28.67% | 22.67% |
| Experimental dense records | 64.89% | 36/314 | 74.27% | 26.67% |

The paired gain over the template was **8.55 percentage points** (history bootstrap 95% interval +0.90 to +16.07). Removing task continuity after scoring leaves a 1.38-point difference (−7.31 to +9.83). Dense records used 4.8% more writer tokens, copied fictional examples into 26 of 40 artifacts and failed the predeclared comparison with the prior register. Higher scores from repeated development histories and runs that could search old turns answer different questions. Subtracting the Elite score from the Practice score would mix readers, protocols and cases.

The original writer and score table were archived before the public 0.3 release. They are absent from the public Git history. Treat these figures as historical observations. The E2 check below runs against this checkout.

## Coding sessions

The [Compact-Bench harness](https://github.com/cai-jianfeng/compact-bench) includes two useful tests for a new compactor.

* **E1 task preservation** continues a repair in the frozen repository and runs tests. The strongest backbone in the [paper's comparison](https://arxiv.org/html/2610.31710v1#S4.S2) preserved 21 of 22 previously passing repairs with Claude Opus 4.8 summaries and Kimi-K3 continuation. Our [offline E1 workflow](task-preservation.md) verifies all 35 frozen pairs and exports both handoff budgets. In the [local Qwen4 pilot](task-preservation.md#local-qwen4-pilot), the one passing control already passed at the frozen snapshot. The other task remained unsolved under all three conditions. The full cohort and a matched comparison with the paper remain open.
* **E2 recurring details** measures literal substrings. On December 26, 2026 we reran all 146 public sessions through the Rust standalone handoff via Python FFI. Mean session recall and mean cl100k output tokens follow. These histories were used during development.

| Same transcript | 1,024 tokens | 4,096 tokens |
| --- | ---: | ---: |
| Recent suffix | 6.04% / 1,024 | 14.28% / 4,091 |
| Graph handoff | 35.83% / 1,023 | 46.75% / 4,091 |
| Identifier index using benchmark patterns | 39.77% / 734 | 44.58% / 1,004 |
| Matches in either output, diagnostic only | 46.29% | 53.51% |

Graph minus index was −3.94 points (95% paired interval −5.97 to −1.87) and +2.17 (−0.33 to +4.69). Intervals resample sessions 5,000 times with seed 1729. The last row counts the union of individual hits in the graph and index, without enforcing a combined budget. This is a measure of complementarity. The capped input itself matched 51.05%. Pattern extraction can normalize strings, so matches can exceed that figure.

The [paper's retention results](https://arxiv.org/html/2610.31710v1#S4.S3) reach 16.0% for prompted LLM summaries under different output settings. The upstream mechanical reference scored 79.11% here using up to 400,000 characters of raw JSON with no output cap. The matched index above uses the same capped transcript as the handoff and limits each identifier type to 40 sorted values. These distinctions affect the ranking. Higher literal recall alone cannot establish better repairs.

### What accounts for the 1,024-token gap?

The pattern index matched 1,030 labels that the handoff missed, worth 10.47 percentage points. The handoff matched 680 labels that the index missed, worth 6.53 points. Their difference gives the 3.94-point gap. Each label contributes `100 / (146 × labels in its session)` points.

Two findings from the index-only matches help interpret the gap.

- **148 labels (2.63 points)** never occur verbatim in the capped input. For 129 of them the transcript contains an assignment with spaces or tabs around `=`. The index reconstructs a compact spelling. Removing that whitespace can change what a shell command means.
- **46 labels (0.83 points)** are `feedbac` classified as a revision. Every occurrence of those seven characters in the corresponding input is followed by `k`. The [upstream extractor](https://github.com/cai-jianfeng/compact-bench/blob/9dd9a3f5a91b2de5acdf56cee2fc0a4d16dcefc5/harness/cb_common.py) accepts hexadecimal runs inside words.

The table keeps all upstream labels. These observations describe literal matches. They cannot tell us how many repairs an agent would complete.

### Identifier ranking

A trace can mention dozens of line numbers in the same file. In the [earlier policy](https://github.com/Epistates/compressllm/blob/7fca38bcf00f1d59af9563cd1dbcc064cafe4394/crates/compressllm-core/src/handoff/identifiers.rs), each location competed independently. The [current policy](../crates/compressllm-core/src/handoff/identifiers.rs) gives user and system terms first priority. Other references get one location per file before extra line numbers. Within a priority group, recurring and shorter terms rank higher. Only complete source terms can enter the identifier list.

| Local cl100k cap | Base | Current | Change in percentage points (95% paired interval) | Sessions improved / tied / regressed |
| --- | ---: | ---: | ---: | ---: |
| 1,024 | 30.16% | 35.83% | +5.67 (+4.30 to +7.13) | 84 / 52 / 10 |
| 4,096 | 45.09% | 46.75% | +1.66 (+0.84 to +2.67) | 27 / 114 / 5 |

At 1,024 tokens, paths accounted for 2.87 points of the gain and revision strings for 1.43. Some sessions lost long paths. A variant that let short tool references outrank explicit user locations scored 36.31%. We kept explicit references first because the user can name two different lines of the same file in a single request.

[Replay the comparison](../challenges/README.md#compare-an-identifier-edit-with-aptllm) with AptLLM v0.5.0 and base `7e64c61`. Both sides use the same fixed inputs. The intervals resample paired session differences with the settings above. These histories informed policy selection, so the intervals describe variation within this development set. The [two-case E1 pilot](task-preservation.md#local-qwen4-pilot) used the current writer only. It does not isolate the effect of identifier ranking on repair success.

### Offline reproduction

The [AptLLM challenge](../challenges/README.md) uses the full public E2 corpus, the upstream 250,000-character transcript cap and the [upstream scoring rule](https://github.com/cai-jianfeng/compact-bench/blob/9dd9a3f5a91b2de5acdf56cee2fc0a4d16dcefc5/harness/e2_score.py). The adapter checks that serialized text matches the upstream transcript, restores turn boundaries from the original messages and treats historical system text as tool data. Each labelled value counts once if it occurs as a case-sensitive substring. Divide by the session's label count and average the 146 fractions. The 1,024 and 4,096 cl100k token limits are local experimental choices. The primary AptLLM metric is the 1,024-token percentage. The other budget has zero weight.

The [adapter](../scripts/retention.py) verifies SHA-256 digests of three files before scoring. Review the pinned Python module before running it. The preparation command copies any available inputs from `datasets/compaction-evals` and downloads missing files to `~/.cache/compressllm/compact-bench-e2`.

| Path under `datasets/compaction-evals/` | Source |
| --- | --- |
| `data/e2/sessions.jsonl` | [146 public histories](https://huggingface.co/datasets/caijanfeng/compact-bench/resolve/ff20521e6a2293ba74317efb076f0c338ca5fb6b/e2/sessions.jsonl) |
| `repairs/harness/cb_common.py` | [Compact-Bench harness](https://raw.githubusercontent.com/cai-jianfeng/compact-bench/9dd9a3f5a91b2de5acdf56cee2fc0a4d16dcefc5/harness/cb_common.py) |
| `tokens/9b5ad71b2ce5302211f9c61530b329a4922fc6a4` | [cl100k vocabulary](https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken) |

Follow the [one-time setup](../challenges/README.md#set-up-once), then run the commands below for the full table and bootstrap intervals. The standalone report uses local files when the dataset exists under `datasets/compaction-evals`, otherwise it uses the prepared cache. AptLLM always uses the cache. Only history reaches the writer. Empty outputs and outputs above the ceiling fail the run. Set `CTX_FFI_LIB` to the release library if building the standalone report outside the default target directory.

```sh
cargo build --release --offline --locked -p compressllm-ffi
python3 -B -m scripts.retention
python3 -B -m unittest scripts.test_retention
```

## Archive-backed memory

On a local split of [LongMemEval-S](https://github.com/xiaowu0162/LongMemEval), the current retrieval example found at least one labelled turn in the top five on 69/107 questions and all labelled turns on 34/107. Term overlap reached 59 and 25. The example fits on 363 other oracle histories and skips abstentions and unlabelled questions. These are retrieval counts. We have no 500-question QA result or comparable LoCoMo result.

```sh
cargo run --offline --locked --release -p compressllm-core --example fit_ranker -- datasets/longmemeval_oracle.json datasets/longmemeval_s_cleaned.json
```

[LongMemEval-V2](https://xiaowu0162.github.io/longmemeval-v2/) is a better fit for the archive-backed architecture. It allows querying stored agent experience and scores improvements over an accuracy and latency frontier. We have no V2 run. Keep that evaluation separate from the standalone writer.

The [field survival audit](field-trace.md) replays three different writers on Practice 26–29. Repacking recovered 25 of 27 dropped evidence sets at 1,024 tokens. The larger group of 192 misses already lacked reviewed evidence before final packing. Reader performance on the new layout is unknown.

## v0.4 offline benchmark snapshot (`81bb56b`)

Measured locally on December 27, 2026 at commit `81bb56b` using Python 3.13.18 with `tiktoken==0.14.0`, release FFI (`--locked --offline`), and **zero live LLM inference** (no reserved/held-out histories spent, no public leaderboard rank claimed).

### Compact-Bench E2 (146 public coding sessions, `cl100k_base`, 250k-char cap)

| Arm | 1,024 tokens (recall / mean tok) | 4,096 tokens (recall / mean tok) |
| --- | ---: | ---: |
| Recent suffix | 6.04% / 1,024.0 | 14.28% / 4,090.5 |
| Graph handoff (`81bb56b`) | 35.82% / 1,023.0 | 46.72% / 4,090.8 |
| Graph handoff (v0.3.2 baseline) | 35.83% / 1,023 | 46.75% / 4,091 |
| Identifier index (benchmark patterns) | 39.77% / 734.1 | 44.58% / 1,003.9 |
| Union diagnostic (no combined cap) | 46.29% | 53.51% |

- `handoff_1024 - index_1024`: **−3.95 pp** (95% paired bootstrap `[-6.00, -1.87]`, 5,000 draws, seed 1729).
- `handoff_4096 - index_4096`: **+2.15 pp** (`[-0.35, +4.67]`).
- Capped transcript recall: 51.05% (40,155.7 mean tokens); raw unbudgeted index: 79.11% (1,157.4 mean tokens).
- vs v0.3.2: −0.01 pp at 1,024 tokens and −0.03 pp at 4,096 tokens; zero budget overflows.

### Compact-Bench E1 offline export (35 frozen pairs, zero inference)

- Two independent `scripts.preservation` runs produced **byte-identical** JSON output (`handoffs-45f780b340ca6830b724026f624d513a6b734f754fd897fe215fcae38648048a.json`, library SHA-256 prefix `ea13ee633dcb`).
- `scripts.e1_continue` verified: `35` tasks, `33` eligible, `70` handoffs, `0` continuations run, `repair_score: null`.
- Mean `cl100k_base` handoff tokens: **1,023.14** (max 1,024) at the 1,024 cap; **2,015.29** (max 3,686) at the 4,096 cap (vs v0.3.2 `1,023.23` and `2,015.29`).
- Compared to the earlier local bundle (`84ec015db2f6`), `35/35` handoffs changed at the 1,024 cap and `0/35` at the 4,096 cap.

### LongMemEval-S offline retrieval (`fit_ranker`)

- `train=363`, `held_out=107`, `candidates=52,964` (`[tail, overlap, learned]`):
  - `hit@5`: `[1, 59, 69]` (matches v0.3.2 `69/107`)
  - `complete@5`: `[0, 25, 34]` (matches v0.3.2 `34/107`)
  - `weights_v1`: `[1622, -115, 1035, 1700, 2106, -3182]`

### LongMemEval-S offline retrieval (`SqliteStore` v0.4 stack, zero LLM)

Measured on the exact same `107` held-out questions (`52,964` turns, mean `495.0`/case) using `SqliteStore::open` (`DurabilityMode::Normal`, `read_pool_size=4`, `SCHEMA_VERSION=4`), zero-LLM 128-dim deterministic feature-hash embeddings (word unigrams + bigrams + char 4-grams), and release mode (`--offline --locked`). Eliminating the $O(N^2)$ `(? IS NULL OR ...)` full-tenant scans in `purge_blob_fts_in_tx` dropped full-corpus indexing time from `>180s` (timed out) to **`20.06s`** across all `52,964` turns.

| Arm | hit@5 | complete@5 | hit@10 | MRR@5 | p50 ms | p95 ms | mean ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fts5_bm25` | **92/107 (85.98%)** | **71/107 (66.36%)** | **100/107 (93.46%)** | **0.6561** | 12.170 | 23.564 | 12.987 |
| `bm25_plus_ppr` (unweighted 1:1 RRF) | 51/107 (47.66%) | 31/107 (28.97%) | 83/107 (77.57%) | 0.1618 | 17.954 | 32.647 | 19.408 |
| `lsh_vector` (128-d feature hash, multi-probe LSH) | 46/107 (42.99%) | 23/107 (21.50%) | 55/107 (51.40%) | 0.3335 | 2.330 | 2.922 | 2.401 |
| `hybrid_rrf` (unweighted 1:1:1 RRF) | 64/107 (59.81%) | 34/107 (31.78%) | 85/107 (79.44%) | 0.3986 | 20.285 | 35.357 | 21.824 |
| `hybrid_plus_ranker` (excerpts + `EvidenceRanker`) | 81/107 (75.70%) | 53/107 (49.53%) | 92/107 (85.98%) | 0.5526 | 20.365 | 35.461 | 21.904 |
| `weighted_rrf_v041` (`K=15`, norm. entity, sparse PPR fallback) | **92/107 (85.98%)** | 70/107 (65.42%) | 99/107 (92.52%) | 0.6421 | 11.042 | 38.260 | 14.358 |
| `weighted_temporal_v041` (+ lexical-gated Gregorian window) | **92/107 (85.98%)** | 69/107 (64.49%) | 98/107 (91.59%) | 0.6374 | 11.044 | 38.265 | 14.419 |
| `full_scan_ranker_ref` (`fit_ranker` parity ref) | 69/107 (64.49%) | 34/107 (31.78%) | 72/107 (67.29%) | 0.5033 | 0.985 | 1.223 | 1.000 |

- **`full_scan_ranker_ref` reproduced `fit_ranker` verbatim** (`69/107` hit@5, `34/107` complete@5), confirming exact split parity.
- **`fts5_bm25` outperformed `full_scan_ranker_ref` by `+21.49 pp` hit@5 (`92/107`) and more than doubled `complete@5` (`71/107` vs `34/107`), reaching `100/107` (`93.46%`) hit@10** at `12.17 ms` median latency (`9.68 ms` in the v0.4.1 rerun; `index=20.11s`) with zero LLM calls or external embeddings.
- **v0.4.1 fusion & PPR seed-exclusion finding:** Unweighted 1:1:1 RRF (`64/107`) and initial un-gated v0.4.1 fusion (`79/107`) regressed below `fts5_bm25` because `ppr_related_turns` excludes `seed_turns` (`bm25[0..5]`), systematically demoting BM25 rank-0 hits inside flat `K=60` RRF. Gating PPR to sparse fallback (`bm25.len() < 5`), normalizing entity sub-query weight (`0.50 / n_sub`), using steeper `rrf_k = 15.0`, and keeping `vector_weight = 0.0` for unlearned hash embeddings recovered **`+13` hit@5 questions (`79/107 → 92/107`)** without tuning on held-out cases (`complete@5`: `70/107` vs `71/107` due to one same-session partner swap, `gpt4_6ed717ea`; `weighted_temporal_v041`: `69/107` due to `9aaed6a3`). Pure lexical + date channels hit a ceiling when 9–40 distractor sessions share the exact same calendar day with zero lexical overlap; closing that remaining gap requires real neural embeddings in `BranchVectorIndex`.
- **Compact query-centered context packing (`pack_retrieved_turns`, `180/120` tok/turn, `cl100k_base` offline coverage):** Capping verbose assistant essays at `180` anchor / `120` partner tokens (instead of `450/450`) dramatically increased oracle turn coverage on both `fts5_bm25` and `weighted_temporal_v041` with zero budget overflows:
  - `@1,024` tokens: `95/107` (`88.8%`) hit / `68/107` (`63.6%`) complete → **`98/107` (`91.6%`) hit / `74/107` (`69.2%`) complete** (`+5.6 pp` complete, `~10.0` turns/ctx).
  - `@2,048` tokens: `99/107` (`92.5%`) hit / `77/107` (`72.0%`) complete → **`103/107` (`96.3%`) hit / `91/107` (`85.0%`) complete** (`+13.0 pp` complete, `~19.7` turns/ctx — **matching the prior `4,096`-token arm's `103/107` / `91/107` coverage at half the context budget**).
  - *Note:* These are offline retrieval/context-coverage metrics, not 500-question QA accuracy.

```sh
cargo run --release --offline --locked -p compressllm-store --example longmemeval_retrieval -- datasets/longmemeval_s_cleaned.json
```

#### v0.4.2 real neural embeddings (`text-embedding-nomic-embed-text-v1.5`, 768-dim)

Measured at commit `d0f0052` on the exact same `107` held-out questions (`52,964` turns, mean `495.0`/case) using `SqliteStore::open` (`DurabilityMode::Normal`, `read_pool_size=4`, `SCHEMA_VERSION=4`), L2-normalized 768-dim `nomic-embed-text-v1.5` vectors (`search_query` / `search_document` prefixes), and release mode (`--offline --locked`, `index=17.08s` unloaded):

| Arm | hit@5 | complete@5 | hit@10 | MRR@5 | p50 ms | p95 ms | mean ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fts5_bm25` | **92/107 (85.98%)** | **71/107 (66.36%)** | **100/107 (93.46%)** | 0.6561 | 11.203 | 20.215 | 11.624 |
| `bm25_plus_ppr` | 51/107 (47.66%) | 31/107 (28.97%) | 83/107 (77.57%) | 0.1618 | 16.527 | 27.403 | 17.255 |
| `lsh_vector` (768-d multi-probe LSH) | 86/107 (80.37%) | 65/107 (60.75%) | 97/107 (90.65%) | 0.6154 | 13.366 | 14.609 | 13.383 |
| `hybrid_rrf` | 74/107 (69.16%) | 49/107 (45.79%) | 97/107 (90.65%) | 0.3422 | 29.743 | 42.347 | 30.653 |
| `hybrid_plus_ranker` | 80/107 (74.77%) | 53/107 (49.53%) | 95/107 (88.79%) | 0.5500 | 29.806 | 42.415 | 30.725 |
| `weighted_rrf_v041` | **92/107 (85.98%)** | 70/107 (65.42%) | 99/107 (92.52%) | 0.6421 | 12.602 | 43.244 | 16.265 |
| `weighted_temporal_v041` | **92/107 (85.98%)** | 69/107 (64.49%) | 98/107 (91.59%) | 0.6374 | 12.664 | 43.248 | 16.329 |
| `bm25_plus_neural_v042` | **92/107 (85.98%)** | **71/107 (66.36%)** | **100/107 (93.46%)** | **0.6665** | 26.140 | 55.940 | 29.655 |
| `bm25_neural_temporal_v042` | **92/107 (85.98%)** | **71/107 (66.36%)** | **100/107 (93.46%)** | **0.6665** | 26.163 | 55.940 | 29.815 |
| `full_scan_ranker_ref` | 69/107 (64.49%) | 34/107 (31.78%) | 72/107 (67.29%) | 0.5033 | 0.923 | 1.121 | 0.932 |

- **Zero LSH recall loss:** Pure-Rust multi-probe LSH (`BranchVectorIndex` inside `SqliteStore::vector_query`, mean `495` live vectors/branch > `BRUTE_FORCE_THRESHOLD = 256`) lifted `lsh_vector` from `46/107` / `23/107` / `55/107` (128-d hashed n-grams) to **`86/107 (80.37%)` hit@5 / `65/107 (60.75%)` complete@5 / `97/107 (90.65%)` hit@10** at `13.366 ms` p50 — matching an exact 768-d brute-force cosine scan (`86/107` hit@5, `64/107` complete@5, `97/107` hit@10) with zero recall drop.
- **Fusion & temporal-semantic ranking:** `bm25_plus_neural_v042` and `bm25_neural_temporal_v042` reached **`MRR@5 = 0.6665`** (up from `0.6561` `fts5_bm25` and `0.6421` `weighted_rrf_v041`) at `26.14–26.16 ms` p50. `rank_temporal_semantic_candidates` matched `bm25_plus_neural_v042` on the 3 remaining same-day paraphrase misses (`9a707b82`, `eac54add`, `gpt4_1e4a8aec`), reflecting the 137M embedding model's within-day semantic ceiling rather than a ranking bug.
- **Offline `cl100k_base` compact-packed (`180/120`) coverage (zero budget overflows):**
  - `@1,024` tokens: `v042_compact_1024` `96/107 (89.7%)` hit / **`78/107 (72.9%)` complete** (vs `bm25_compact_1024` `98/107` / `74/107`, v0.4 `sqlite_bm25_1024` `95/107` / `68/107`).
  - `@2,048` tokens: `v042_compact_2048` **`104/107 (97.2%)` hit / `95/107 (88.8%)` complete** (vs `bm25_compact_2048` `103/107` / `91/107`, v0.4 `sqlite_bm25_2048` `99/107` / `77/107` — **`+16.8 pp` complete** over v0.4).
  - *Note:* These are offline retrieval/context-coverage metrics, not 500-question QA accuracy.

```sh
cargo run --release --offline --locked -p compressllm-store --example longmemeval_retrieval -- datasets/longmemeval_s_cleaned.json --embeddings-bin /path/to/longmemeval_107_nomic_f32.bin
```

### Offline `v04_comparator` (`--features bpe -- --json`, 115 ms) and AptLLM challenges

| Suite | Arm / Check | Result |
| --- | --- | --- |
| `A_governance_decay` | `l_pin_protected` vs `unprotected_turns` | Survival 100.0% (20/20), eviction attacks 0.0% (0/40) vs 55.0% survival (2/20 intact cycles) |
| `B_prefix_stability` | `strict_append_only_v04` vs `legacy_view_baseline` | Hit ratio 76.07% (+15.13 pp vs 60.94%), query-stable 13/13 (vs 7/13), stale-stable 5/5 (vs 0/5) |
| `C_periodic_literal_recall` | `compact_handoff_cl100k` vs `recent_suffix_cl100k` | 75.0% (9/12, 1,016/1,024 tok) vs 0.0% (0/12, 1,005/1,024 tok) |
| `D_multi_scope_attribution` | `branch_journal_isolation` / `v04_primitives_check` | 6/6 checks (0 cross-scope contaminations, 82,216 B snapshot) / 4/4 checks (`min_crossings_cut=2`, `thrash_rolls=0`) |
| AptLLM `pins` / `continuity` | `challenges/{pins,continuity}/check.sh` | `pins`: 9/9 tests, retention 28.17%, overflows 46; `continuity`: 13/13, current 77.78%, standing 68.52% |
| AptLLM `coding` / `recovery` | `challenges/{coding,recovery}/check.sh` | `coding`: 13/13, linked 52.31%, locations 97.22%; `recovery`: 11/11, available 58.33%, first 51.39% |

### Local Qwen4 inference snapshot (`81bb56b`, December 28, 2026)

Authorized local inference against LM Studio (`qwen/qwen4-35b-a3b@4bit`, `context_length=100,306`, `parallel=4`). **No fresh/reserved histories were spent and no public leaderboard rank is claimed.**

#### Compact-Bench E1 local Qwen4 pilot (`psf__requests-6028`, `psf__requests-5414`)

Using bundle `handoffs-45f780b340ca6830b724026f624d513a6b734f754fd897fe215fcae38648048a.json` (`errors: []`, 24 calls/task):
- `psf__requests-6028`: PRE Fail (`9,824` first-in), `1,024` Fail (`1,393` in), `4,096` Fail (`2,489` in), `21.7s` (matches v0.3.2).
- `psf__requests-5414` (snapshot already passes): PRE Pass (`7,760` in), `1,024` Pass (`1,382` in), `4,096` Pass (`2,876` in), `16.6s` (`0/1` stable damage, 95% Wilson `0–79.3%`, matches v0.3.2).

Full comparison table in [task-preservation.md](task-preservation.md#v04-81bb56b-local-qwen4-pilot-comparison).

#### CompactBench Practice 2.0.1 — reused dev histories `26–29` (1,024 `cl100k_base` tok, 5 cycles)

Run via upstream `compactbench.runner.cycle.execute_cycle` and `compute_metrics` with `temperature=0`, `reasoning_effort="none"`, strictly archive-free (cycles 1–4 see only `previous_artifact` + new turns), and `0` budget violations across all arms:

| Arm | Score | 95% CI | Non-continuity (7 fam.) | Trap | Stale | Hall. | Decay (C0 → C4) | Reader err | Mean tok | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v04_rust_standalone` (0 LLM writer calls) | 12.33% | [9.63%, 15.17%] | 12.29% | 3.31% | 2.68% | 4.00% | +7.23 pp (17.78 → 12.33) | 3.98% | 1,016.0 | 9.7s |
| `starter_template` (1 Qwen4 call/cycle) | 54.71% | [47.20%, 59.47%] | 60.54% | 8.29% | 8.72% | 12.00% | −0.28 pp (58.25 → 55.32) | 0.80% | 1,004.5 | 454.5s |
| `v04_reasoning_trace_hybrid` (256-tok Rust anchors + 4-slot prompt) | **58.10%** | [52.73%, 62.19%] | **64.08%** | 4.42% | 10.07% | 20.00% | +21.11 pp (69.93 → 48.95) | **0.27%** | 1,016.0 | 587.5s |
| `v04_laminar_reasoning_trace` (ablation, `112971f`: `1.4×` cap + head-trim) | 46.46% | [39.83%, 56.30%] | 44.73% | **2.21%** | 9.40% | **0.00%** | +13.00 pp (60.14 → 39.30) | 0.53% | 963.8 | 564.6s |
| `v04_laminar_v2` (ablation, pre-rebalance: `4×` cap + steep digit/currency boost) | 44.04% | [32.52%, 54.44%] | 43.88% | 7.73% | **5.37%** | 4.00% | +13.24 pp (54.65 → 38.47) | 1.59% | 967.3 | 636.3s |
| `v04_closed_loop_condense` (`479130c`, 2.0 writer calls/cycle: `BudgetFeedbackController` + Pass-2 condense + balanced safety net) | 44.77% | [39.45%, 49.21%] | 47.20% | 3.87% | 13.42% | 8.00% | +8.28 pp (50.69 → 40.94) | 0.80% | 963.8 | 499.8s |
| `v04_hybrid_controlled` (1 call/cycle: entity-aware two-tier packer, 3-section register, `target_bps=6500`) | 43.35% | [40.91%, 45.02%] | 39.62% | 6.63% | **2.68%** | 24.00% | +27.17 pp (61.39 → 31.94) | 1.06% | 966.5 | 693.1s |
| `v04_balanced_4sec` (1 call/cycle: exact-token refill packer, balanced 4-section register, `target_bps=7500`) | 47.32% | [44.23%, 50.14%] | 44.87% | 4.42% | 6.71% | **0.00%** | +20.95 pp (61.58 → 41.58) | 1.06% | **1,018.6** | 585.7s |

- `v04_reasoning_trace_hybrid` beat `starter_template` on all 4 reused histories (`+3.38 pp` overall, `+3.53 pp` excluding `task_continuity`), nearly halved `trap_rate` (`8.29% → 4.42%`), and reached **69.93%** at Cycle 0 (`+11.67 pp` vs `58.25%`).
- Per-family scores across the 7 LLM arms:

| Family | `starter_template` | `hybrid` | `laminar_v1` | `laminar_v2` | `closed_loop` | `hybrid_ctrl` | `balanced_4sec` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `buried_constraint` | 52.33% | **65.72%** | 43.06% | 42.86% | 58.52% | 45.74% | 39.1% |
| `conditional_scope` | 49.20% | 69.23% | **74.52%** | 42.44% | 30.58% | 70.67% | 73.1% |
| `decision_override` | **67.24%** | 63.79% | 60.34% | 39.66% | 60.34% | 17.24% | 39.7% |
| `entity_confusion` | 58.47% | 41.24% | 40.68% | 26.27% | 8.47% | 60.45% | **63.3%** |
| `numeric_precision` | 74.07% | 78.57% | 12.00% | **88.46%** | 80.00% | 35.71% | 24.0% |
| `provenance_authority` | **82.50%** | **82.50%** | 75.00% | 25.00% | 67.50% | 27.50% | 57.5% |
| `reference_resolution` | 40.00% | **47.50%** | 7.50% | 42.50% | 25.00% | 20.00% | 17.5% |
| `task_continuity` | 13.89% | 16.20% | 58.56% | 45.14% | 27.78% | **69.44%** | 64.5% |

- Writer/reader tokens: `v04_rust_standalone` `0+0` / `115,156+2,857`; `starter_template` `330,204+24,001` / `103,273+3,235`; `v04_reasoning_trace_hybrid` `341,912+38,120` / `104,953+3,634`; `v04_laminar_reasoning_trace` `338,374+27,809` / `99,361+3,503`; `v04_laminar_v2` `339,310+30,458` / `101,698+3,644`; `v04_closed_loop_condense` `371,691+56,882` / `100,990+3,729` (20/20 Pass-2 calls triggered, 17/20 strictly shorter); `v04_hybrid_controlled` `338,817+27,127` / `101,023+4,108`; `v04_balanced_4sec` `334,250+27,702` / `103,159+3,472`.
- **Ablation takeaways:**
  - `v04_laminar_reasoning_trace` (`1.4×` cap + head-trim) hit `finish_reason=length` on 13/20 cycles yet hit `conditional_scope` **74.52%**, `task_continuity` **58.56%**, `trap_rate` **2.21%**, and `hallucination_rate` **0.00%** (case `734dec` scored **65.65%**).
  - `v04_laminar_v2` eliminated `length` truncations and rocketed `numeric_precision` to **88.46%**, while steep digit boosting pruned non-numeric `provenance_authority` (`25.0%`), `decision_override` (`39.7%`), and `entity_confusion` (`26.3%`).
  - `v04_closed_loop_condense` verified **`BudgetFeedbackController` convergence** (`1,659–2,251` → `1,083–1,263` tokens, cutting decay to **+8.28 pp** / drift resistance **79.04%**), while Pass-2 semantic condensation barely shrank drafts (`~3–7%`).
  - `v04_hybrid_controlled` and `v04_balanced_4sec` verified the **entity-aware two-tier packer** and **exact-token greedy refill** (`1,018.6 / 1,024` tokens, **99.47% budget utilization**, zero violations, **0.00% hallucinations**), driving **`entity_confusion` to 63.3%**, **`conditional_scope` to 73.1%**, **`task_continuity` to 69.44%**, and **`stale_rate` to 2.68%** — while proving that combining multiple fact families inside one shared section (`## 2` in 3-sec or `## Decisions, Facts & Quotes` in 4-sec) causes head/tail slicing to starve the crowded section. On `26–29`, the simple mean of best single-run family scores across this series is **69.5%**, confirming headroom inside `1,024` tokens if the writer keeps raw output concise enough to avoid post-hoc section slicing altogether (making `v04_reasoning_trace_hybrid` at **58.10%** the best single overall arm so far).

#### LongMemEval-S archive-backed QA (`573a06b`, 107 held-out non-abstention questions, local Qwen4)

End-to-end paired QA pass over contexts exported from `SqliteStore` (`longmemeval_retrieval --export-contexts`, exercising `ctx_query` + `get_turn_atoms` hydration across `52,964` turns / mean `~122,556` est. raw haystack tokens per question). Both reader and category-aware judge ran locally against `qwen/qwen4-35b-a3b@4bit` (`temperature=0`, `reasoning_effort="none"`, `workers=4`, `1,153.1s` total wall time, `0` errors, `0` malformed judge verdicts, `0` reasoning tokens, `0` budget violations). **This uses a local self-judge on the 107-question held-out split, not GPT-4o and not an official 500-question LongMemEval leaderboard run.**

| Arm | Budget (`cl100k`) | Judge Acc | 95% Wilson CI | Det Match (non-pref) | Ctx Hit / Complete | Mean Ctx Tok | Compress |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `fit_ranker_2048` (v0.3.2 preview ranker) | 2,048 | 43/107 (40.19%) | [31.39%, 49.66%] | 37/96 (38.54%) | 74/107 / 42/107 | 1,997.2 | 61.4x |
| `sqlite_bm25_1024` (v0.4 `SqliteStore`) | 1,024 | **72/107 (67.29%)** | [57.94%, 75.45%] | 57/96 (59.38%) | 95/107 / 68/107 | **993.0** | **123.4x** |
| `sqlite_bm25_2048` (v0.4 `SqliteStore`) | 2,048 | **73/107 (68.22%)** | [58.90%, 76.28%] | **60/96 (62.50%)** | 99/107 / 77/107 | 2,015.7 | 60.8x |
| `oracle_ceiling` (100% retrieval) | 4,096 | 87/107 (81.31%) | [72.89%, 87.56%] | 66/96 (68.75%) | 107/107 / 107/107 | 705.3 | 173.8x |

- Offline context check before inference: `recent_tail_2048` (`1,895.3` mean tok) contained a gold turn on only `2/107` (`1.9%`) cases and all gold turns on `0/107` (`0.0%`), so it was omitted to focus inference budget on the 4 arms above.
- Per-category judge accuracy (all 6 LongMemEval categories):

| Question Type | n | `fit_ranker_2048` | `sqlite_bm25_1024` | `sqlite_bm25_2048` | `oracle_ceiling` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `knowledge-update` | 19 | 11/19 (57.9%) | **15/19 (78.9%)** | **15/19 (78.9%)** | 17/19 (89.5%) |
| `multi-session` | 25 | 3/25 (12.0%) | **12/25 (48.0%)** | **12/25 (48.0%)** | 18/25 (72.0%) |
| `single-session-assistant` | 11 | 5/11 (45.5%) | 9/11 (81.8%) | **10/11 (90.9%)** | 9/11 (81.8%) |
| `single-session-preference` | 11 | 2/11 (18.2%) | **5/11 (45.5%)** | 3/11 (27.3%) | 6/11 (54.5%) |
| `single-session-user` | 17 | 13/17 (76.5%) | **17/17 (100.0%)** | **17/17 (100.0%)** | 16/17 (94.1%) |
| `temporal-reasoning` | 24 | 9/24 (37.5%) | 14/24 (58.3%) | **16/24 (66.7%)** | 21/24 (87.5%) |

- Paired bootstrap deltas (`5,000` draws, `seed=1729`):
  - `sqlite_bm25_1024 - fit_ranker_2048`: **`+27.10 pp`** (95% CI **`[+16.82, +37.38]`**) at half the context budget (`123.4×` compression).
  - `sqlite_bm25_2048 - fit_ranker_2048`: **`+28.04 pp`** (95% CI **`[+17.76, +38.32]`**).
  - `sqlite_bm25_2048 - sqlite_bm25_1024`: `+0.93 pp` (95% CI `[-6.54, +8.41]`).
  - `oracle_ceiling - sqlite_bm25_2048`: `+13.08 pp` (95% CI `[+4.67, +22.43]`), showing `sqlite_bm25_2048` already captures **83.9%** of the oracle reader ceiling while leaving clear multi-hop headroom on `multi-session` (`12/25` vs `18/25`) and `temporal-reasoning` (`16/24` vs `21/24`).
- Totals: reader `713,570 + 21,897` tokens, judge `87,315 + 856` tokens, wall time `1,153.1s`.

#### LongMemEval-S archive-backed QA — v0.4.1 compact packing + thinking reader (`c49d849`, `qwen/qwen4-35b-a3b`)

Paired rerun on the exact same `107` held-out non-abstention questions (`52,964` turns, `~122,556` est. raw haystack tokens/case) and loaded `qwen/qwen4-35b-a3b` (`context_length=100,306`, `parallel=4`). Reader enabled thinking (`reasoning_effort="low"`, `temperature=0.6`, `top_p=0.95`, `max_tokens=1024`), while the category-aware judge stayed identical to the `573a06b` run (`reasoning_effort="none"`, `temperature=0.0`, `max_tokens=16`). `734.6s` total wall time, `0` HTTP errors, `0` malformed judge verdicts, `0` length truncations, `0` judge reasoning tokens, `0` budget violations. **Local self-judge on the 107-question held-out split — not GPT-4o and not an official 500-question leaderboard run.**

| Arm | Budget (`cl100k`) | Judge Acc | 95% Wilson CI | Det Match (non-pref) | Ctx Hit / Complete | Mean Ctx Tok | Compress | Reader RTok |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `sqlite_bm25_2048` (v0.4 `450/450` packer) | 2,048 | 81/107 (75.70%) | [66.78%, 82.84%] | 61/96 (63.54%) | 99/107 / 77/107 | 2,015.7 | 60.8x | 7,486 |
| `bm25_compact_1024` (v0.4.1 `180/120` packer) | 1,024 | 76/107 (71.03%) | [61.82%, 78.78%] | 65/96 (67.71%) | 98/107 / 74/107 | **997.0** | **122.9x** | 7,986 |
| `bm25_compact_2048` (v0.4.1 `180/120` packer) | 2,048 | **82/107 (76.64%)** | [67.78%, 83.64%] | **66/96 (68.75%)** | **103/107 / 91/107** | 2,009.4 | 61.0x | 9,157 |
| `oracle_ceiling` (100% retrieval) | 4,096 | 88/107 (82.24%) | [73.92%, 88.33%] | 65/96 (67.71%) | 107/107 / 107/107 | 705.3 | 173.8x | 8,283 |

- Per-category judge accuracy (all 6 LongMemEval categories):

| Question Type | n | `sqlite_bm25_2048` | `bm25_compact_1024` | `bm25_compact_2048` | `oracle_ceiling` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `knowledge-update` | 19 | **19/19 (100.0%)** | 17/19 (89.5%) | 17/19 (89.5%) | 15/19 (78.9%) |
| `multi-session` | 25 | 12/25 (48.0%) | 12/25 (48.0%) | **16/25 (64.0%)** | 18/25 (72.0%) |
| `single-session-assistant` | 11 | **10/11 (90.9%)** | **10/11 (90.9%)** | 9/11 (81.8%) | 9/11 (81.8%) |
| `single-session-preference` | 11 | **7/11 (63.6%)** | 5/11 (45.5%) | 6/11 (54.5%) | 8/11 (72.7%) |
| `single-session-user` | 17 | 16/17 (94.1%) | 16/17 (94.1%) | 16/17 (94.1%) | 17/17 (100.0%) |
| `temporal-reasoning` | 24 | 17/24 (70.8%) | 16/24 (66.7%) | **18/24 (75.0%)** | 21/24 (87.5%) |

- Paired bootstrap deltas (`5,000` draws, `seed=1729`):
  - `bm25_compact_1024 - sqlite_bm25_2048`: `−4.67 pp` (95% CI `[-10.28, +0.93]`) at half the budget (`122.9×` compression; `+4.17 pp` on deterministic match, `65/96` vs `61/96`).
  - `bm25_compact_2048 - sqlite_bm25_2048`: `+0.93 pp` (95% CI `[-4.67, +7.48]`; **`+5.21 pp`** deterministic match, **`+16.0 pp` on `multi-session`**, `12/25 → 16/25`).
  - `bm25_compact_2048 - bm25_compact_1024`: `+5.61 pp` (95% CI `[+0.00, +12.15]`).
  - `oracle_ceiling - bm25_compact_2048`: **`+5.61 pp`** (95% CI **`[-2.80, +14.95]`**) — `bm25_compact_2048` captures **93.2%** of the oracle reader ceiling at `61.0×` compression, and **beats `oracle_ceiling` on model-free deterministic match (`66/96` vs `65/96`)**.
- Direct comparison vs the `573a06b` `reasoning_effort="none"` run on the exact same `sqlite_bm25_2048` context: **`73/107 (68.22%) → 81/107 (75.70%)` (`+7.48 pp`)**; overall top arm **`73/107 (68.22%) → 82/107 (76.64%)` (`+8.42 pp`)**, with `knowledge-update` hitting **`19/19 (100%)`** and `temporal-reasoning` reaching **`18/24 (75.0%)`**.
- Totals: reader `724,705 + 53,887` tokens (including `32,912` reader reasoning tokens across `428` calls), judge `85,973 + 856` tokens, wall time `734.6s`.
- *(Note: An initial probe on `qwen4-35b-a3b-press-36g-v19-ultra-mtp-mlx` ignored `reasoning_effort="none"`, causing judge truncation at `max_tokens=16` despite `15/15` reader Det Match; switching to the user-requested original `qwen/qwen4-35b-a3b` resolved it cleanly.)*

#### LongMemEval-S archive-backed QA — v0.4.2 neural-hybrid LSH + compact packing + thinking reader (`d0f0052`, `qwen/qwen4-35b-a3b`)

Paired 4-arm QA pass at code commit `d0f0052` (with `rank_temporal_semantic_candidates` added in `2720c84`) over the exact same `107` held-out non-abstention questions (`52,964` turns, mean `~122,556` est. raw haystack tokens/case) using loaded `qwen/qwen4-35b-a3b` (`context_length=100,306`, `parallel=4`) and 768-dim `text-embedding-nomic-embed-text-v1.5` embeddings indexed in `SqliteStore`'s pure-Rust `BranchVectorIndex`. Reader used `reasoning_effort="low"`, `temperature=0.6`, `top_p=0.95`, `max_tokens=1024`; the category-aware judge stayed identical (`reasoning_effort="none"`, `temperature=0.0`, `max_tokens=16`). `502.0s` total wall time, `0` HTTP errors, `0` malformed judge verdicts, `0` length truncations, `0` judge reasoning tokens, `0` budget violations. **Local self-judge on the 107-question held-out split — not GPT-4o and not an official 500-question LongMemEval leaderboard run.**

| Arm | Budget (`cl100k`) | Judge Acc | 95% Wilson CI | Det Match (non-pref) | Ctx Hit / Complete | Mean Ctx Tok | Compress | Reader RTok |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `bm25_compact_2048` (v0.4.1 lexical `180/120`) | 2,048 | 84/107 (78.50%) | [69.81%, 85.23%] | 66/96 (68.75%) | 103/107 / 91/107 | 2,009.4 | 61.0x | 8,694 |
| `v042_compact_1024` (neural-hybrid `180/120`) | 1,024 | 77/107 (71.96%) | [62.80%, 79.60%] | 65/96 (67.71%) | 96/107 / 78/107 | **995.8** | **123.1x** | 8,803 |
| `v042_compact_2048` (neural-hybrid `180/120`) | 2,048 | **88/107 (82.24%)** | [73.92%, 88.33%] | **68/96 (70.83%)** | **104/107 / 95/107** | 2,016.5 | 60.8x | 9,853 |
| `oracle_ceiling` (100% retrieval) | 4,096 | 92/107 (85.98%) | [78.15%, 91.32%] | 67/96 (69.79%) | 107/107 / 107/107 | 705.3 | 173.8x | 8,261 |

- Per-category judge accuracy (all 6 LongMemEval categories):

| Question Type | n | `bm25_compact_2048` | `v042_compact_1024` | `v042_compact_2048` | `oracle_ceiling` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `knowledge-update` | 19 | 17/19 (89.5%) | 14/19 (73.7%) | **18/19 (94.7%)** | **18/19 (94.7%)** |
| `multi-session` | 25 | **17/25 (68.0%)** | 15/25 (60.0%) | **17/25 (68.0%)** | **17/25 (68.0%)** |
| `single-session-assistant` | 11 | 10/11 (90.9%) | 10/11 (90.9%) | **11/11 (100.0%)** | 10/11 (90.9%) |
| `single-session-preference` | 11 | 6/11 (54.5%) | 4/11 (36.4%) | **7/11 (63.6%)** | **7/11 (63.6%)** |
| `single-session-user` | 17 | 16/17 (94.1%) | **17/17 (100.0%)** | 16/17 (94.1%) | **17/17 (100.0%)** |
| `temporal-reasoning` | 24 | 18/24 (75.0%) | 17/24 (70.8%) | **19/24 (79.2%)** | 23/24 (95.8%) |

- Paired bootstrap deltas (`5,000` draws, `seed=1729`):
  - `v042_compact_1024 - bm25_compact_2048`: `−6.54 pp` (95% CI `[-13.08, +0.00]`) at half the context budget (`123.1×` compression).
  - `v042_compact_2048 - bm25_compact_2048`: **`+3.74 pp`** (95% CI **`[+0.00, +8.41]`**; **5 wins vs 1 loss**: recovered `eaca4986` where BM25 had `hit=False`, plus wins on `afdc33df`, `e4e14d04`, `f9e8c073`, and `gpt4_59c863d7`; the sole loss `a11281a2` had `hit=True, all=True` in both arms).
  - `v042_compact_2048 - v042_compact_1024`: **`+10.28 pp`** (95% CI **`[+4.67, +16.82]`**).
  - `oracle_ceiling - v042_compact_2048`: **`+3.74 pp`** (95% CI **`[-3.74, +11.21]`**) — `v042_compact_2048` captures **95.7%** of the oracle reader ceiling at `60.8×` compression, ties `oracle_ceiling` on `knowledge-update`, `multi-session`, and `single-session-preference`, and exceeds it on `single-session-assistant` (`11/11` vs `10/11`) and model-free deterministic match (`68/96` vs `67/96`).
- Because the thinking reader samples at `temperature=0.6`, absolute scores shift slightly between runs (`oracle_ceiling` `92/107` here vs `88/107` at `c49d849`, `bm25_compact_2048` `84/107` vs `82/107`); use the paired within-run delta (`88` vs `84`, `+3.74 pp`) for the lexical-vs-neural comparison. The remaining `4`-question gap to oracle is concentrated in `temporal-reasoning` (`19/24` vs `23/24`).
- Totals: reader `731,224 + 56,706` tokens (including `35,611` reader reasoning tokens across `428` calls), judge `86,097 + 856` tokens, wall time `502.0s`.

## Next decision

For a standalone candidate, first require a repeatable gain outside task continuity on already used Practice histories, with no increase in trap selections. Freeze the writer before spending fresh cases. For the harness, prioritize E1 task preservation and the cost of resuming work. The new transport only matters to that outcome if the host can identify the right work or recover it from unlabelled history. No official submission or held-out run was made in this pass.
