# Which host facts survive a handoff?

**Keep the exact prerequisite and the resources that can invalidate a reminder.** The Rust kernel already maintains both. Its current `work_items` view exposes the prerequisite and current status. The original `WorkUpdate` also carries the reminder's own `depends_on` list. A consumer that needs to project future status from events needs those dependencies too.

The [partial observation study](partial-effects.md) assumed that a host could identify a one-time effect. The kernel has no such general marker for prose. It does have a narrower, testable contract in [working state](working-state.md). An obligation with no prerequisite is due while current. With `after: Some(key)`, it follows the latest valid verification of that key. It can become due, return to waiting and become due again. Explicit resolution closes it. A due reminder never authorizes execution.

## Two subsequent events

The [offline example](../crates/compressllm-core/examples/obligation_replay.rs) uses real `SessionKernel` ingestion, work annotations, scoped verification, entity invalidation and snapshot restore. The fixture uses three known check keys, each scoped to a different resource. Cross all eight initial pass masks and four triggers, including unconditional. Each of the 32 openings faces all 81 ordered pairs of accepted operations. Each operation reports pass or failure for one check, or changes its resource. The reminder itself has no resource dependencies in this panel.

The consumer sees the opening check mask, the initial due/waiting status and each accepted operation in order. It predicts the reminder after each operation, without reading the later reminder status. The kernel independently supplies the expected status. Each first operation occurs in nine paths. Counts describe this finite workload, not independent samples or a language-model benchmark.

| Handoff | Correct / 5,184 | False due | Missed due | Unresolved | Deferred trigger reads |
| --- | ---: | ---: | ---: | ---: | ---: |
| Copy opening status | 4,320 | 576 | 288 | 0 | 0 |
| Trigger missing | 3,162 | 0 | 0 | 2,022 | 0 |
| Conditional or unconditional | 3,882 | 0 | 0 | 1,302 | 0 |
| Fetch exact trigger on disagreement | 5,184 | 0 | 0 | 0 | 1,311 |
| Carry exact trigger inline | 5,184 | 0 | 0 | 0 | 0 |

Copying the current status missed all 864 decisions where the answer changed. With partial metadata the consumer retains every compatible trigger and answers only when all agree. Deferred reads are cached once per path. They avoided reading the trigger on 1,281 of 2,592 paths compared with fetching it once per path.

For this shared dictionary, two bits suffice to select one of four triggers. Two bits are also necessary in the worst case for a fixed-length selector. When every check passes, all four triggers yield the same opening status. Failing any one check distinguishes its dependent reminder from the other three. With this small dictionary an inline selector is simpler than deferring a lookup.

### Cost of carrying the trigger

The kernel exposes status and trigger together. The example splits them in memory to simulate a partial handoff. Each opening reads the work items and obtains the branch root. Across 2,592 paths we measured the serialized size of positional JSON arrays, charging each path independently. The shared opening includes the identity described below, the check mask and the due bit. The inline version adds the actual check key or null as a fourth field.

| Encoding | Total bytes | Bytes beyond the 705,591-byte shared opening |
| --- | ---: | ---: |
| Inline trigger | 738,639 | 33,048 |
| Deferred reply repeating the opening identity and trigger | 1,047,995 | 342,404 |
| Deferred reply with only a trigger, assuming free binding | 720,910 | 15,319 |

Inline used 29.5% fewer bytes than the self-identifying deferred variant. A transport that already binds each reply to the right opening could change the result. The bare reply saves just 13.5 bytes per lookup before charging for requests. These totals omit request bytes, shared check definitions, event traffic and transport framing. They measure neither tokens nor latency. This is an experimental encoding only.

## Stale metadata can match the opening exactly

For every opening, enumerate all different prior triggers with the same initial status. The host reannotates the **same source turn and key** with the current trigger. This gives 48 ambiguous openings and 7,776 decisions. The source handle, workspace revision and commit head all stay the same across the replacement.

| Trigger available on disagreement | Correct | False due | Missed due | Unresolved |
| --- | ---: | ---: | ---: | ---: |
| Prior matching trigger | 5,136 | 1,320 | 1,320 | 0 |
| Reject mismatched evidence | 3,804 | 0 | 0 | 3,972 |
| Exact current trigger | 7,776 | 0 | 0 | 0 |

Half the 2,640 errors invent a change and half miss a required change. A work-history position separates the two annotations on one linear branch. Restoring the same snapshot twice and continuing differently can reuse that position. The example checks both cases for every ambiguous opening. Both stale variants propose the same old trigger, so their predictions are counted once.

For detached metadata the example matches the host-scoped session, branch, workspace revision, task key, source and canonical branch root at **the opening**. The root includes work annotations. The host must supply both parts from the same trusted snapshot, isolate sessions and honor revocations. A default session tag or a self-reported root is insufficient. A mismatch leaves the compatible set intact. A later event may change the root, so the stored binding describes the opening only. Reacquire current state if the event stream is incomplete or includes unsupported changes.

## A prerequisite and an invalidation are separate facts

A second panel varies the reminder's own dependencies across all eight subsets of resources. After restoring each opening, edit one resource. Of 768 cases, 384 reminders went stale. Projecting only the prerequisite missed all 384, including 192 false due predictions. Retaining the dependencies supplied with `WorkUpdate` matched the kernel on all 768. Only known accepted updates enter the projection. A late verification rejected by the kernel must not change the check mask.

This test covers host-defined reminders with a known check dictionary. Free-form policy duration, unreported writes, merges, arbitrary dependency graphs and missing events remain outside the experiment. When the kernel is available, use its current status directly. The [work refresh study](work-sync.md) compares full replay and fresh reads across compaction, restart, revocation and same-turn replacement. It also shows why a branch root alone cannot detect revoked work.

## Reproduce

```sh
cargo run --offline --locked -p compressllm-core --example obligation_replay
cargo test --offline --locked -p compressllm-core --example obligation_replay
```

The tests also exercise a forced roll with deterministic fallback, serialized restore, branch and session mismatches, stale verification, resolution and redaction. No provider requests or reserved histories are needed.
