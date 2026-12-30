# Changelog

## 0.4.0 (2026-12-29)

CompressLLM 0.4 adds prefix-stable rendering, neural-hybrid SQLite retrieval with pure-Rust multi-probe LSH, lossless verified folding receipts, and workload-adaptive laminar packing.

- **Prefix-cache stability & runtime surface (`compressllm-core`, `compressllm-runtime`):** Add `StrictAppendOnly` prefix policy, `PrefixCacheScheduler`, provider wire renderers (`render_for_profile`), and `ContextSession` `ctx_map` / `subtrajectory_fold` APIs.
- **Archive-backed retrieval (`compressllm-store`):** Add a SQLite WAL read pool, pure-Rust multi-probe LSH `BranchVectorIndex`, thin-tree PPR graph sparsification, weighted RRF (`fuse_weighted_rrf_lists[_with_k]`), pure-Rust Gregorian temporal query parsing (`parse_temporal_window`), multi-entity subquery decomposition, `rank_temporal_semantic_candidates`, compact query-centered context packing (`pack_retrieved_turns`), and eliminate quadratic tenant scans in scoped `index_atoms` purge.
- **Verified folding, receipts & adaptive packing (`compressllm-core`, `compressllm-compactors`, `compressllm-ffi`):** Add typed `FoldControllerReceipt` bridged losslessly to kernel `Verification` / `WorkUpdate`, factored local-triangle ECC (`LocalTriangleEccStage`), workload-adaptive laminar section packing (`packing` module and FFI `pack_sections`), `BudgetFeedbackController`, and modularized `kernel/` submodules.
- **Benchmarks ([`docs/public-benchmarks.md`](docs/public-benchmarks.md)):** Offline LongMemEval-S retrieval reached `92/107` hit@5 / `100/107` hit@10 (`MRR@5 = 0.6665`) with zero multi-probe LSH recall loss on 768-dim `text-embedding-nomic-embed-text-v1.5`. Paired local `qwen/qwen4-35b-a3b` held-out 107-question QA reached `88/107` (`82.24%`) at `2,048` tokens vs `92/107` oracle (local self-judge, not GPT-4o or an official 500-question leaderboard run). Compact-Bench E2 standalone handoff recall measured `35.82%` / `46.72%` at `1,024` / `4,096` tokens. CompressLLM has no verified public leaderboard rank.

Rust 1.101 remains the minimum supported version. Storage and wire formats are unchanged from 0.3 (`SNAPSHOT_VERSION = 9`, SQLite `SCHEMA_VERSION = 4`, canonical `WIRE_VERSION = 3`). Public Rust API additions are backwards-compatible with 0.3.x; rebuild the native FFI library and bindings together for `pack_sections` and the updated `ctx_version()`.

## 0.3.2 (2026-12-26)

- Update the workspace to async-trait 0.1.95 and refresh proc-macro2 to 1.0.112 in the lockfile.
- Update optional AptLLM comparisons and reporting to 0.6.1 and align the Node setup action at 7.2.0.

Rust 1.101 remains the minimum. Public APIs, compaction policies and storage formats are unchanged from 0.3.1.

## 0.3.1 (2026-12-26)

- Text handoffs give recurring identifiers and explicit user locations higher priority, and spread limited space across distinct files. On 146 Compact-Bench E2 sessions, mean literal recall rose from 30.16% to 35.83% at 1,024 tokens and from 45.09% to 46.75% at 4,096 tokens. [These measurements](docs/public-benchmarks.md) cover retained details. Repair accuracy remains unproven.
- Snapshot diffs scan matching lines from both ends with constant scratch space. Regression tests cover bounded output and unchanged inputs.
- [Contributors](CONTRIBUTING.md) can run five benchmarks with optional AptLLM comparisons. Four run without external datasets. The [E1 workflow](docs/task-preservation.md) supports separate evaluation of task preservation.

Public APIs and storage formats are unchanged from 0.3.0.

## 0.3.0 (2026-12-26)

CompressLLM 0.3 adds source-backed recovery for agent sessions and bounded handoffs for hosts that retain only text.

### Highlights

- Index observations by source. Review missing passages and repair a topic with a host-held ticket. See [living summaries](docs/living-summary.md).
- Track file versions and verify work against the workspace revision captured before dispatch. See [ordered commits](docs/ordered-commits.md).
- Build a text handoff from the previous handoff and new turns. Choose a deterministic path or supply a host planner. See [standalone handoffs](docs/standalone-handoffs.md).

### Breaking changes

- Use a new session and a separate store path. Back up the 0.2 store and keys together if you need to reopen it with the old software. This release provides no in-place migration. The target formats are snapshot 9, SQLite schema 4 and canonical wire 3.
- Build with Rust 1.101 or later. SmallVec 2 changes public types such as `SmallVec<[EntityId; 4]>` to `SmallVec<EntityId, 4>`. Construct them with `SmallVec::from([entity])`.
- Optional provider integrations now use ConnectLLM 0.4. Update the provider dependency alongside the runtime if your host passes its types directly.
- Rebuild the native library and use the matching C header and language wrappers. Check `ctx_version()` before loading a saved configuration.
- The coordinated release covers core, store, compactors, runtime and FFI. The earlier MCP server and benchmark driver are outside this workspace.

The experiments under `scripts/` are research tools. The conditional quote simulation does not run inside the library.
