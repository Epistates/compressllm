# How should a detached reader refresh current work?

**Use a fresh read for a one-off handoff. For frequent reads of a larger task list, send verified changes from the reader's actual copy.** In a 64-reminder fixture, grouping neighboring status changes saved about 20% over compressed fresh reads. With eight reminders the same policy cost 15% more. This is an offline transport experiment, with no runtime or model changes.

## What is being compared

The [reminder study](obligation-replay.md) showed why the trigger and invalidation rules matter. Here the [Rust example](../crates/compressllm-core/examples/work_sync.rs) keeps the kernel responsible for applying those rules. Compare three ways to reproduce the current visible work after each poll.

* **Replay** starts a second kernel with the same configuration and delivers every serialized `KernelEvent` since its last poll. It replays even the events that contribute no current rows. At every poll the resulting full kernel snapshot must match the original, including the journal and redactions.
* **Fresh** requests the current `work_items` map. A row carries the kind including any trigger, source handle and status under its exact key. This is sufficient to read the current result. It omits source text, the history and dependency information needed to independently project future events.
* **Grouped** sends the same current view on the first poll. Before a later request the client compares its previous full exchange size with the estimated cost of requesting an empty patch. When a patch could pay off, the host sends the shortest uncompressed reply among a full view, changed rows and changed rows with contiguous status updates grouped. Both patch forms address removals by half-open index ranges in the exact sorted base, so a deletion need not repeat a revoked key. Only rows whose kind and source still match qualify for a status-only update.

The client reconstructs each response in a separate candidate and checks its content digest before publication. The experiment compares every reconstructed view with a fresh read. All three methods agreed at all 85 polled endpoints across five synthetic traces and three polling schedules. The endpoints reuse the same histories. This checks state fidelity and says nothing about model interpretation of prose.

## Bytes over twelve polls

Each cell gives uncompressed JSON bytes followed by independently compressed bytes. Each counted request and reply is serialized. The [compression check](../research/scripts/work_sync.py) verifies the raw byte totals and applies zlib level 6 separately to each message, including small requests. The grouped policy chooses on raw sizes before compression.

| Reminders and workload | Replay | Fresh | Grouped |
| --- | ---: | ---: | ---: |
| 1 | 43,601 / 4,554 | 4,014 / 3,116 | 4,014 / 3,116 |
| 8, one conditional | 44,646 / 4,607 | 10,403 / 3,689 | 7,066 / 4,248 |
| 64, one conditional | 53,023 / 4,815 | 62,155 / 5,564 | 11,436 / 4,421 |
| 64, shared check | 53,527 / 4,820 | 70,471 / 5,553 | 12,240 / 4,451 |
| 64, shared check, quiet | 15,646 / 4,470 | 70,459 / 5,549 | 12,222 / 4,432 |

The raw reduction for 64 reminders sharing one check was 82.6%. The compressed reduction was 19.8%. Resending each changed row with a full-view fallback cost 33,784 raw bytes on that trace. Grouping helped because a single check affected many adjacent keys. Most background reminders also share one source. Independent triggers, less repetitive text and a different key ordering could change both results.

Poll frequency matters. For the noisy shared-check trace, four polls used 2,614 compressed replay bytes, 1,830 fresh and 1,630 grouped. For just the final handoff, the corresponding costs were 1,657, 455 and 455. The final read can omit all the intermediate decisions.

The totals include the session and branch, requested log position, response stamp with a BLAKE3 digest of the ordered work view, and the base stamp on update requests and patch replies. They exclude the common kernel configuration, discovery of the current log position, local persistence, connection framing and CPU time. The example keeps all checkpoints to compare methods. A real service would need a bounded cache, retention policy and a full-read fallback. It must account for the cost of producing and keeping those bases.

## Revocation and interrupted delivery

**The branch root alone did not identify the visible work.** In all five traces, revoking the passing verification moved the reminder from due to waiting. Revoking its source then removed the reminder. Both operations changed the work view while the canonical branch root stayed the same. The earlier root comparison distinguished trigger replacements. A detached reader also needs a current visibility check.

The fixture uses one trusted append-only session lineage, a host-supplied poll position and an ordered event count that survives restart. It binds patches to the session, branch, base position and digest of the client's actual view. It rejects an inconsistent base, foreign scope, unexpected result position, overlapping or invalid ranges, or a reconstructed digest mismatch. The digest checks reconstruction. Trust in the sender, freshness of the requested position and revocation delivery come from the host. A silent client cannot detect a lost final notification by itself.

At each of the ten consecutive three-checkpoint windows per trace, the receiver had the first view and was sent a patch based on the second for delivery of the third. It rejected all 50 mismatches. A full retry and a direct update from the actual base each recovered every target. For the 64-reminder noisy shared-check trace the ten failed exchanges plus full retries cost 64,441 raw bytes. Building from the acknowledged base and choosing the smaller of a grouped patch and a full reply cost 6,018 bytes in total. Never continue using an old due status after a failed refresh.

The full log includes raw turn and tool bytes, even when later revoked. Replay here is an in-memory comparison for a trusted replica with synthetic data. Sending a past event log to a detached reader could disclose material no longer visible. Removing a key from a view cannot recall previously delivered bytes.

## Reproduction

Use the first command for JSON lines with all three schedules. The optional frame export contains synthetic raw payloads. Pipe it straight into the independent byte checker.

```sh
cargo run --offline --locked -p compressllm-core --example work_sync
cargo run --offline --locked -p compressllm-core --example work_sync -- --frames | python3 -B -m research.scripts.work_sync
cargo test --offline --locked -p compressllm-core --example work_sync
python3 -B -m unittest research.scripts.test_work_sync
```

Checkpoints cover opening, same-turn trigger replacement, passing verification, a forced roll with deterministic fallback, scoped edit after serialized restart, rejected late verification, fresh pass, verification revocation, source revocation after another restart, replacement, resolution and scope closure. The quiet control substitutes one heartbeat for 24 repeated diagnostic turns. Event logging is explicitly re-enabled after restore. The four-poll schedule reads after opening, diagnostics, verification revocation and scope closure. The one-poll schedule reads only after closure.

## Bounded retention and independent sources

We added a separate trace with 64 reminders and 64 passing checks. Each has its own source and key. Each step changes a different reminder through a verification revocation, source revocation, resolution or prerequisite replacement. All checks still use the same workspace resource. The host reads current work before and after each step. The client either polls every step or repeats gaps of 1, 2, 5, 1, 8, 3, 1 and 4 steps, including the opening and final reads.

| Server strategy | Compressed bytes, 65 polls | Compressed bytes, 22 polls | Misses on 21 irregular updates |
| --- | ---: | ---: | ---: |
| Always fresh | 73,399 | 24,832 | — |
| Last 1 checkpoint | 24,637 | 19,607 | 13 |
| Last 2 checkpoints | 24,637 | 17,189 | 10 |
| Last 4 checkpoints | 24,637 | 14,133 | 6 |
| Last 8 checkpoints | 24,637 | 9,788 | 0 |
| Last acknowledged copy per reader | 24,637 | 9,788 | 0 |
| Discard that copy on any revocation | 56,624 | 23,922 | 18 |
| Track unchanged row positions per reader | 26,176 | 10,387 | 0 |

The [Rust fixture](../crates/compressllm-core/examples/work_sync/bounded.rs) checks the reconstructed current view at each poll. The [byte checker](../research/scripts/work_sync.py) models first-in-first-out eviction by checkpoint age. Each step produces one checkpoint. On a cache miss the host answers the update request with a full reply immediately. Keeping old projections can retain revoked data. These are simulated retention policies with one always-connected reader.

**Tracking positions saved 58.2% over fresh reads under irregular polling.** The server keeps the acknowledged stamp and, for each live row, its original position if unchanged. It compares sorted views at each update, drops deleted positions and marks new or changed rows for retransmission. The client copies only the specified ranges of its verified base and adds current rows. It checks the complete result before publication. A separate test reconstructs every later checkpoint from every earlier one in the original shared-check fixture.

The position map adds no historical row contents between updates. The kernel still owns an archive and the client still holds the previous view. The fixture also holds a full copy for the other methods. A deployment would have to update each reader’s map on every change, handle lost acknowledgements and reset to a full read if it lost track of changes. CPU, memory and elapsed time remain unmeasured.

**Polling delayed 25 of 38 revocations**, with 76 total steps of delay and a maximum of seven. Summing all obsolete due rows after each step, including resolutions and replacements, gave 117 under irregular polling and zero when polling every step. This measures potential stale display, with no actions taken. Every strategy that waits for the next poll shares this limitation.

For a single known key, a fresh item request at each of the 65 checkpoints cost 15,489 compressed bytes in total. This includes the opening read and then exactly the changed reminder, including explicit absence. It assumes the caller already knows which key to check and provides no full list. The host should verify current eligibility before acting regardless of what a detached view displays.

```sh
cargo run --offline --locked -p compressllm-core --example work_sync -- --bounded | python3 -B -m research.scripts.work_sync --bounded
```
