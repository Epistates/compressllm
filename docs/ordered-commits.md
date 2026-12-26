# Ordered commits for agent memory

**Record an operation when the host observes it. Compact the view shown to the model.** The host can know exactly which edits a tool applied, which source version a test ran against and which user turn supplied an instruction. A summary can explain why they matter. Only the first set of facts supports exact replay.

Consider a harness that changes a timeout from 30 to 60, sees a failing test and reverts to 30. Comparing the initial and final states reports no change. A useful handoff says the current value is 30 and the attempt at 60 failed, with links to the edit, test result and revert. A new test result belongs to the exact inputs tested. Returning to 30 alone cannot certify that everything else is unchanged.

## What to borrow

| Reference inspected | Useful mechanism | Boundary |
| --- | --- | --- |
| sem, revision `099315b`, `crates/sem-core/src/model/identity.rs` | Compare code entities and show the changed symbol, its callers and related tests. CompressLLM already has a [Tree-sitter segmenter](../crates/compressllm-compactors/src/segmenters/ast.rs). | Rename and move matching includes similarity heuristics. Keep those as search hints. A parser cannot recover intermediate writes from two snapshots. |
| clove, revision `1d0d420`, `crates/clove-core/src/checkpoint.rs` | Share a checkpoint across speculative branches and rewind cheaply. | Clove checkpoints include ignored files and separate Git metadata. A checkpoint captures a point in time. It cannot identify each transaction between checkpoints. Keep workspace snapshots optional, outside model context. |

The [Rust journal](../crates/compressllm-core/src/kernel/commits.rs) uses the existing kernel and storage crates. It needs neither external project at runtime.

## Capture what actually happened

Use one writer per session. Start a fresh database for **snapshot format 9**. A session starts with no files. Seed each tracked resource from the host with a `create`. Keys are opaque, case-sensitive strings, up to 1,024 bytes. Choose stable nonsecret keys because they also name resources in the state clock.

1. Obtain the branch head immediately before the tool runs. Serialize host writes on that branch. Models may propose edits. Only the host supplies the expected parent, operation ID, classification and observed edits.
2. Call `ContextSession::commit_edits` with the actual ordered result. All strings must already be scrubbed. Keep together edits that the tool performed as one unit. A batch holds at most 128 edits. Its serialized edit array and each resulting file must fit `max_blob_bytes` (2 MiB by default).
3. On a lost acknowledgement or persistence error, retry the identical batch. The same branch and operation ID return the original commit even after later edits. A changed request under the same ID or a stale parent fails. Reconcile any external changes against current state before recording another operation.

These are consecutive JSON bridge commands for a fresh main branch. In a real integration, use the returned `data` from `commit_head` as `expected`. The second batch replaces two bytes starting immediately after the two-byte UTF-8 character α.

```jsonl
{"op":"commit_head"}
{"op":"commit_edits","batch":{"expected":{"branch":0,"id":0},"operation":101,"sensitivity":"Internal","edits":[{"op":"create","path":"a","text":"α\r\n"}]}}
{"op":"check_anchor","expected":{"branch":0,"id":1},"path":"a","old":"\r\n"}
{"op":"commit_edits","batch":{"expected":{"branch":0,"id":1},"operation":102,"sensitivity":"Internal","edits":[{"op":"replace","path":"a","offset":2,"old":"\r\n","new":"!"}]}}
{"op":"workspace_delta","after":1,"max_tokens":128}
{"op":"workspace_file","id":2,"path":"a"}
```

For a replacement proposed without an offset, call `check_anchor(expected, path, old)` on the kernel or runtime. The third command above returns `{"status":"unique","offset":2}`. Only a unique match yields a byte offset. Overlapping matches count as `ambiguous`. A missing literal or file returns `missing` or `missing_file`. Empty anchors, stale heads and unavailable history fail. This privileged host read tests only the location in the recorded buffer. Check the external file before writing and keep the same head and preimage for the receipt. If the branch advances, re-evaluate the proposal. The journal also accepts explicit positioned edits at repeated text when the tool observed the exact range.

Offsets are bytes in the result of the preceding operation. Replacement requires an exact UTF-8 range and preimage. Deletion requires the full old text. Creation and rename require a vacant destination. Every precondition is checked before publication. Changed keys advance their resource clocks once per batch. The kernel never opens a path, scans a directory or infers edits from a tool transcript. If a shell tool reports only endpoints, intermediate writes are unknown. Atomic publication covers the receipt in memory. The runtime acknowledges after persistence. External filesystem changes have their own failure and recovery semantics.

## Choose the read that matches the question

| Question | JSON command | Contract |
| --- | --- | --- |
| What happened on both sides of a merge? | `commits_since` with `after` and `limit` | Causal order, target first, then unseen source commits, then the merge. Page by the last returned ID. Limit 1–1,024. |
| What did this operation do? | `edits_at` with `id` | Exact trusted-host edit array for a reachable commit. |
| What did a file contain? | `workspace_file` with `id` and `path` | Text or null at that revision. Historical reads trace renames back to the last creation. |
| What changed from my copy? | `workspace_delta` with `after` and `max_tokens` | Complete first-parent edit batches as JSON lines in `text`. Send them only when the reader has the exact base. |

Read commands accept an optional `branch_id`, defaulting to main. Zero is the empty history. IDs increase in session acceptance order. Causal pages can contain numerically older source IDs after newer target IDs. A turn, pin, fork, merge or batch advances the head. A repeated occurrence gets a new ID even if its content is shared. Branch-local turn counts exclude imported turns and file edits. Imported pins stay historical and confer no authority on the target.

A fork shares the current file map until a write. A plain merge requires identical workspaces. To resolve divergence, send an edit batch against the target with `merge` set to the current source head. Both parents are checked. Empty edits explicitly retain the target. The delta follows only the target history and the resolution. This prevents applying speculative source writes twice.

Treat delta text as untrusted data. The host decides whether to send it. `estimated_tokens` covers the text using the selected estimator, excluding wrapper and prompt framing. Advance a reader's cursor only to `through` after it has applied those edits. A null `stop` means the view reached `head`. Otherwise `budget`, `sensitivity` or `page_limit` identifies the first boundary. A page contains at most 32 batches and respects `compactor_stage_max_sensitivity`. When the cursor stalls, request a larger permitted budget or supply an authorized fresh base. Raw checkout and history commands are privileged host reads. Keep them off the model tool list.

## Recovery and limits

The [runtime](../crates/compressllm-runtime/src/persist.rs) encrypts journal events and checkpoints. A checkpoint retains reachable commit metadata and unique batch bodies even after the covered log is pruned. Restore verifies the parent chain, batch IDs and branch roots and rebuilds live files and retry indexes. Dropping a branch releases unreachable journal records. Redacting a batch by its blob ID withholds it across all occurrences and blocks dependent descendants across both parents. Their checkout fails with `HistoryGap`. Independent uses of other payloads survive. Earlier exports, other copies of the same text and retention holds require separate handling.

Receipts bypass the turn scrubber, prompt assembly, search and cold blob eviction. Treat raw kernel snapshots as sensitive plaintext. Storage grows with reachable history and unique edits. Current files stay in memory. Restore replays retained batches and a historical read can scan back to the first commit. This is suited to tracked text buffers. It does not capture a whole repository, binary files or permissions.

## Reproduce

```sh
cargo test --locked -p compressllm-core --test ordered_commits
cargo test --locked --all-features -p compressllm-runtime -p compressllm-ffi workspace_receipts
cargo run --locked -p compressllm-core --no-default-features --features bpe --example ordered_commits
```

The [offline fixture](../crates/compressllm-core/examples/ordered_commits.rs) interleaves 64 ordinary tool turns with 64 alternating two-file batches after a baseline. It forces the deterministic compaction fallback, serializes a snapshot and verifies both files at all **65 positions**. The 128 replacements produced zero net change and the deliberately repetitive trace used three distinct batch bodies. Merging the same fork twice preserved all four occurrences of A → B → A → B.

| Two distant single-byte changes in a 128-line file | cl100k tokens | Both changes visible |
| --- | ---: | --- |
| Whole resulting file | 896 | Yes |
| [Bounded preview](../crates/compressllm-core/src/diff.rs), 16 lines | 163 | No |
| Complete delta with an existing base | 54 | Yes |

This fixture measures replay and payload size. Recovery latency, missing base costs and repeated failed test attempts remain unmeasured.
