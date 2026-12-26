# Recovering an omitted user instruction

A short note can preserve a release schedule while losing a freeze exception. The original turn may still exist, yet a normal search returns the note first. Even a perfect reader cannot act on an exception it never sees.

[Recovery](../crates/compressllm-core/src/kernel/notes/recovery.rs) gives the host an independent way to inspect omissions. The working agent can suggest a query and recommend a candidate. Only the host can commit a repair. An existing note can expand to its own source. A missed turn can become a new link. No model-generated wording is stored by either operation.

## Contract

1. Call `recovery_offer` with a branch, query and separate review budget. The Rust kernel also takes a token estimator. The candidate pool combines partial user notes with user turns from the optional bounded history index. Searching that pool does not depend on whether regular retrieval matched a note. An empty query audits recent candidates without a keyword filter.
2. Send only `text` to the reviewer. It is a JSON array of complete user turns, or an empty string when none fit. Candidates must share a query term unless the query is blank. Rank by newly covered query terms, then total matches, then recency. Up to 64 query terms participate. Recount the entire rendered array after each addition. A page contains at most eight quotes. Compare `matched` with the ticket count to detect omitted candidates. Neither count indicates that every relevant source was found.
3. Keep the tickets on the host. Match a reviewed quote to its ticket at the same array index. Check meaning, later corrections and related instructions. Decline a misleading or incomplete association. For a new link, supply an unused host key. For an existing note, supply its exact original key. Submit the ticket and key to `recover_note`. Do not deserialize a ticket supplied by a model.
4. The kernel checks the branch root, source eligibility and capacity before changing state. A stale offer requires a new read. Each successful write invalidates the other tickets in the same offer. Existing prerequisites stay attached. Dependents pinned to the former quote require review. Old handles remain immutable subject to redaction and retention. No repair creates a pin, verification or tool side effect.

Only ordinary user text at user authority qualifies. The complete turn must fit 1,024 bytes and the configured clearance. An unlinked source must still be in the rolling index, which retains up to 1,024 turns or 1 MiB. A retained partial note can outlive that window. Shared source turns, held notes, stale dependencies, superseded work and revoked sources are excluded. Rules spanning multiple turns, long messages and ambiguous edits may need explicit inspection via the underlying handles. The query matcher cannot resolve arbitrary paraphrases.

The [runtime](../crates/compressllm-runtime/src/session.rs) serializes approval against branch writes and checkpoints it. The [bridge](../crates/compressllm-ffi/src/bridge.rs) provides `recovery_offer` and `recover_note`. The standalone handoff has no access to the archive.

## Ranking after restart

[Try the recovery challenge](../CONTRIBUTING.md#try-a-retrieval-problem) for a small offline test of which instruction a reviewer sees first. This isolates retrieval order. The following study exercises later compaction and the host-approved write.

## Controlled omission study

Run `cargo run --locked -p compressllm-core --features bpe --example recovery`. The [fixture](../crates/compressllm-core/examples/recovery.rs) uses 12 project rules with distinct contact desks. Four lose an exception during initial selection, four receive no link and four keep both sentences. Each project has a later distractor mentioning the same project, release and freeze. Two waves of 48 tool turns force deterministic compaction, one before review and one after it. The example keeps scheduling jobs while deliberately forcing the fallback at each boundary.

The query contains the project, release and freeze, with no desk number or answer ID. The scorer knows the original occurrences. It measures visibility on one fixed damaged checkpoint before simulating a host that always picks the right occurrence when offered. It refreshes offers before each write. All budgets use cl100k. The review cap is per query. It excludes the surrounding model prompt, host metadata and storage.

| Review cap | Correct first /8 | Available /8 | Repaired partial /4 | Repaired missing /4 | Intact /4 | Review tokens for 12 queries + refreshes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 0 | 6 | 3 | 3 | 4 | 378 + 191 |
| 64 | 0 | 8 | 4 | 4 | 4 | 751 + 505 |
| 128 | 0 | 8 | 4 | 4 | 4 | 1,444 + 968 |

Before repair, four of twelve expected exceptions were visible. At 64 review tokens all twelve appeared in source-linked blocks of the focused compiled prompts after the second wave and snapshot restoration. The 512, 1,024 and 2,048 context budgets gave the same counts, with 24, 10 and 4 additional compaction jobs respectively. These are repeated measurements of one fixture. The helper checks one focused prompt per project, each with a host-supplied topic key.

**The top result was wrong for every omission.** All distractors were newer and shared the query terms. Choosing a single lexical winner would have failed. Full recovery here measures what an ideal reviewer could do with the available evidence. It gives no estimate of model accuracy, detection of naturally occurring omissions or long-running agent success.

## Blinded review pilot

The [offline pilot](../crates/compressllm-core/examples/review/main.rs) asks whether a reviewer could tell when a repair would restore a superseded instruction. Consider two Atlas histories. Both retain a freeze route to desk 110. Both offer a complete turn routing freezes to desk 114. If 114 came later, it should be recovered. If 110 came later, the reviewer should decline. Showing both quotes without their relative order gives the reviewer the same input in both cases.

The development fixture has four such pairs plus two missing rules and two intact controls. Six histories need a repair, three by widening an existing selection and three by adding a link. Six need no write. Every history has a separate normal release route that should stay unchanged. The project names and instruction wording change in the reserved synthetic `test` split. The two splits share the same task structure.

### What the offline audit established

| Review input | Maximum correct decisions / 12 | Review content tokens / 12 histories |
| --- | ---: | ---: |
| First candidate with relative order | 9 | 2,192 |
| Both candidates without relative order | 8 | 2,295 |
| Both candidates with relative order | 12 | 2,457 |
| Both candidates with relative order, display reversed | 12 | 2,457 |

These are **upper bounds on this fixture**. The audit groups byte-identical requests and counts the most frequent attainable correct answer in each group. A deterministic reader must return one answer per group. The first-candidate view omits three necessary repairs. The plain view has four conflicting pairs. With relative order, every pair is distinguishable. Whether a model actually uses the distinction remains unmeasured.

The review page has a 64-token cap on the JSON quote array. The 12 full pages used 395 tokens. The table counts both message contents per logical review, before deduplication, using cl100k. It excludes schemas, chat formatting, action questions and completions. Relative order adds 13.5 tokens per review on average. Qwen token counts may differ.

### Reproduce without inference

```sh
mkdir -p test_output
cargo run --locked -p compressllm-core --features bpe --example review -- audit dev
cargo run --locked -p compressllm-core --features bpe --example review -- export dev > test_output/review-dev.jsonl
cargo test --locked -p compressllm-core --features bpe --example review
```

The [fixture](../crates/compressllm-core/examples/review/fixture.rs) uses 512-token sessions and two waves of 12 tool turns with forced fallback compactions. It freezes both eligible quotes before any repair. Each of the three possible choices, including no write, starts from that checkpoint. The host simulates accepting the selected ticket even if the choice is wrong. After further compaction and snapshot restoration it requests all linked keys together and verifies that every linked quote reached the same compiled block. This checks a host-directed read. Automatic topic discovery remains untested.

The [request builder](../crates/compressllm-core/examples/review/reader.rs) emits 87 distinct JSONL requests for local `qwen/qwen4-35b-a3b`. Each row has an `id` derived from the request body and a `body` for a fresh, independent conversation. Only the body belongs in the model request. Never concatenate rows. The reviewer sees quotes, a project name and, where applicable, relative times among visible sources. The same turn has the same time across lists. Candidate positions start at 1 and 0 means abstain. Host keys, tickets, original turn numbers, arm names and scores are withheld.

An independent action question asks for both desk numbers. The direct baseline reads the original user statements. Each continuation uses only verified linked quotes in source order, including the untouched baseline. The scorer picks the continuation corresponding to the reviewer's choice. These are routing questions, with no external tool actions. All possible outcomes are prepared before looking at responses.

### Score saved answers

Store one JSON object per line with the original `id` and the assistant's raw `content` string. Use an empty string for an invalid completion. The scorer rejects unknown, duplicate or missing IDs. It regenerates the requests, so use the same revision for export and scoring.

```sh
cargo run --locked -p compressllm-core --features bpe --example review -- score dev test_output/replies.jsonl
```

A malformed or out-of-range recommendation causes no write and earns no decision credit. A wrong ticket on a needed repair counts as both a miss and a false approval. Control writes count only unnecessary approvals on the six no-repair histories. Order flips compare the original ticket after mapping reversed positions back. Invalid action answers fail both jobs. Regressions count previously correct normal jobs and previously correct control freeze jobs lost after review. Freeze gains count previously wrong freeze answers corrected after review.

Before evaluating another split, compare ordered review against the plain view and direct reading on paired histories. Check both orders, false approvals, gains and regressions. Keep the paired histories together in any uncertainty analysis. An improvement on these short synthetic scenarios alone cannot establish a gain on natural sessions.

## Follow-up retrieval under pressure

A later user message such as “Cancel that change” can reverse a choice without repeating any query terms. Relative order tells the reviewer how to compare visible statements. The reviewer still needs a way to find the later turn.

The Rust kernel exposes `recovery_after(&ticket, max_tokens, estimator)` for this check. It reads up to eight later eligible user sources in chronological order, with the same clearance, redaction, hold and version checks as the original review. The first whole quote that exceeds the remaining budget ends the page. Retry with more space if the first quote cannot fit. Use the last returned ticket to continue. Refresh the original search if the branch has changed.

A page covers only eligible sources. A gap can contain linked, expired, inaccessible or long turns. Inspect the retained notes separately. The host must authorize disclosure of each additional turn, which may concern an unrelated subject. The [offline experiment](../crates/compressllm-core/examples/review/stress.rs) treats additional quotes as context only. The two original choices keep their positions. No follow-up initiates a write.

### Offline results

Run `cargo run --locked -p compressllm-core --features bpe --example review -- stress dev`. This leaves the frozen 87-request pilot unchanged.

First, a compact timeline groups quotes by source turn, oldest first. Each row holds saved text and any candidate with its original one-based position. The experiment checks those quotes, positions and relative times against the 12 ordered development inputs. The user-message JSON shrank from 1,173 to 957 cl100k tokens (18.4%). This comparison excludes the system instruction and schema. The timeline would require its own reader instruction.

Then 24 synthetic pairs vary whether a change is confirmed or cancelled. Half the histories repeat the desk number, while half refer to “that change”. Each uses one of two project and distractor arrangements, zero, three or nine intervening user messages and zero or ten later receipts. Twelve tool turns force compaction before snapshot restoration. The audit checks whether the exact follow-up occurrence fits the rendered timeline. It does not score a model decision or establish that a pronoun has an unambiguous referent.

| Context added to the two choices | Visible /48 at 80 tokens | At 112 | At 160 | Host quote tokens across 48 histories |
| --- | ---: | ---: | ---: | ---: |
| None | 0 | 0 | 0 | 1,152 |
| Most recent eligible page | 24 | 24 | 24 | 3,352 |
| Search again using each choice as the query | 24 | 24 | 24 | 3,624 |
| Read forward after each choice | 16 | 28 | 32 | 4,772 |
| Search again, then read forward | 32 | 38 | 40 | 7,244 |
| Search again, then interleave forward and recent pages | 40 | 40 | 44 | 9,444 |

The caps apply to the entire timeline JSON including the saved rule, project, both choices and context. The original search allows 64 tokens. Each additional host lookup allows one 128-token page. The last column counts the JSON arrays returned to the host, including duplicate quotes before merging. It measures retrieval volume separately from reader input. The last strategy makes six lookups per history and used 6,044 reader payload tokens at the 160 cap.

Searching again found every numbered follow-up and missed every indirect one. The last strategy found 20 of 24 indirect follow-ups. All four remaining misses lay beyond both eight-source windows, with nine intervening messages and ten later receipts. Increasing the reader budget alone cannot expose a turn absent from the retrieved pages. The combined strategy was developed on this fixture. A fresh comparison should measure the cost of paging further against abstaining when coverage is incomplete.

## Adaptive paging and reference retrieval

Run the offline experiment with `cargo run --offline --locked -p compressllm-core --features bpe --example review -- coverage dev`. It requires locally cached dependencies. The command generates 208 synthetic histories, runs seven strategies on each at three budgets, and reports each family and their totals. No inference or network access occurs. The production policy and frozen blinded requests remain unchanged.

**Can a reader see all the evidence needed to reverse an earlier decision?** In 144 histories the scorer checks one particular later user turn. In 64 more it requires two occurrences together, an alias definition and the instruction that uses it. The host records the source handles during ingest. Retrieval and packing have no access to the target labels. The scorer checks individual occurrences, so showing identical words from another turn cannot earn credit.

### Paired results

| Reader cap | Previous strategy /208 | New strategy /208 | Gained | Lost | Complete eligible context, previous → new | Reader tokens, previous → new |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 80 | 100 | 160 | 68 | 8 | 20 → 24 | 15,363 → 15,884 |
| 112 | 144 | 200 | 60 | 4 | 39 → 62 | 21,405 → 21,192 |
| 160 | 164 | 208 | 44 | 0 | 74 → 98 | 28,972 → 27,411 |

Each cap covers the rendered user JSON, including saved quotes, choices, extra evidence and any omission count. All target hits in the table were literal quotes. `visible` also allows exact reconstruction of a repeated field, whereas `literal` requires the original context row. Neither measure establishes a correct model answer. The token counts use cl100k and exclude system instructions, schemas, completions and host metadata.

The previous strategy (`both_ends`) used 1,248 host reads and returned 43,446 quote tokens. The new forward scan used 752 reads and 29,492 quote tokens. These are logical reads and returned data volume. The experiment does not measure latency, CPU, or the cost of repeatedly tokenizing trial payloads.

**The 160-token result still leaves 110 partial views.** Eight histories exhausted the host read allowance. In 102 others the host retrieved all the eligible context but the reader could see only a selection. A complete view here covers eligible sources after the earliest choice. It says nothing about excluded, expired or inaccessible turns or an earlier omitted instruction. The experiment never approves a repair.

### What changed

1. The [scan](../crates/compressllm-core/examples/review/window.rs) starts at the earlier of the two original choices and pages forward once. It uses the first page's count to detect gaps. It stops once all eligible turns are accounted for or the allowance is exhausted. Both strategies have at most six lookups and 704 returned quote tokens including the initial 64-token query. A blocked first quote gets a bounded retry. The scan never jumps over it.
2. The [timeline](../crates/compressllm-core/examples/review/timeline.rs) keeps saved passages and the two selectable quotes in source order. Adjacent context messages that vary by one field can share a prefix and suffix with an ordered list of values. The experiment expands the serialized form and checks equality with the original rows. It uses the smaller representation if the whole retrieved sequence fits.
3. Otherwise, the host alternates two rankings. One prioritizes candidate terms absent from saved notes, then unusual message patterns and proximity to a candidate or the known end. The other favors messages whose words occur in few turns. The `linked` strategy also follows a newly introduced term from a candidate-related message to later uses, one step only. Selection order never changes display chronology or ticket identity. Each tentative addition is counted in the rendered JSON. Partial views carry an `omitted` count that includes host and reader gaps.
4. For diagnosis only, `target_only_fit` checks the payload with just the required context and an omission count. It fit in all 208 histories at 80 tokens. Selection errors can therefore explain misses even at the smallest cap.

### Where the approach fails

The original 48 development histories used repetitive invoice and receipt text. The [additional fixtures](../crates/compressllm-core/examples/review/transfer.rs) vary wording, distractor placement and delay. The shipment, mixed-message and independent-placement groups each have 32 histories. Word rarity alone retrieved 32/32 shipment follow-ups but only 20/32 mixed-message follow-ups at 160 tokens. This motivated combining rankings.

The two 32-history alias groups independently swap which city each nickname means and which nickname the user chooses. The host queries only the project name, `Piper`, to preserve the two-choice setup. The first alias experiment motivated the reference step. The second inserts unrelated uses of both nicknames. At 160 tokens the reference step brought joint coverage from 44/64 to 64/64. At 80 tokens it retained both turns in 24/32 clean cases and **0/32** cases with shared names. At 112 tokens it also lost four previously visible targets in the independent-placement group.

These are correlated development cases used to design the strategies. Treat the aggregate as an engineering regression check. The next independent test should distinguish the right use of a repeated name from unrelated uses, include cases requiring no action, and measure when an incomplete view warrants abstaining.

## Task scope and abstention

Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- scope dev`. This [experiment](../crates/compressllm-core/examples/review/window/scope.rs) scores 208 decisions on 104 **new** synthetic transcripts. The earlier coverage study also has 208 cases, but uses different fixtures and scores source visibility. The two totals are unrelated.

**Which task owns a reply?** Two threads reuse A and B for Oslo and Lima. Each transcript is evaluated twice, once per assignment of the threads to the project. The right answers are opposites. Even an ideal deterministic reader of the unlabelled text can answer at most one member of each pair correctly. The scoped strategies get additional information from the host. They assume trustworthy thread membership, which may be unavailable in a flat chat.

**What survives a gap?** The saved destination is Oslo. Lima means recommend the proposed change and Oslo means keep the saved destination. A second candidate concerns labels. After both choices, a user can replace both alias bindings, select A or B under the current bindings, or issue a numbered receipt. A selection fixes the destination until the next selection. Receipts have no effect. A deterministic reader parses only the rendered context rows under these rules. It starts without a known binding or decision. No repair is executed.

The host records every user source after both candidates in thread order, including irrelevant receipts. When ownership is unknown, both threads get an unresolved slot. The optional Rust method `recovery_after_in` accepts a set of host-held source IDs and applies it before the page and token caps. It shares the eligibility and ticket checks of `recovery_after`. An ID cannot override those checks. The caller must keep the manifest aligned with the branch and revision. The kernel neither creates it nor certifies that it is complete. A missing entry silently dropped by the host could invalidate the result.

### Paired decisions at 80 cl100k tokens

| Strategy | Correct changes | Correct keeps | False approvals | False keeps | Abstentions | Payload tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linked, no thread IDs | 48 | 48 | 48 | 48 | 16 | 15,376 |
| Linked within thread | 72 | 72 | 32 | 32 | 0 | 13,072 |
| Require all eligible thread quotes | 56 | 56 | 24 | 24 | 48 | 13,072 |
| Require every expected thread turn | 24 | 24 | 0 | 0 | 160 | 13,072 |
| Uninterrupted suffix from forward pages | 40 | 40 | 0 | 0 | 128 | 10,576 |
| Uninterrupted suffix from recent IDs | 56 | 56 | 0 | 0 | 96 | 11,792 |

Abstaining earns no decision credit. Each payload includes both choices, the project, saved evidence, context and any omission count. Counts include rendered payloads even when the host declines to pass them to the reader. At 112 tokens the decisions were unchanged. At 160, requiring every expected turn yielded 64 correct, while requiring eligible quotes yielded 128 correct and 48 errors. The recent strategy still answered 112 correctly and abstained on 96.

The two suffix strategies compare the retrieved sequence backwards with the expected source turns and stop at the first mismatch. They render the longest trailing sequence that fits, disclosing omitted slots. The reader needs a fresh map and a subsequent choice within that sequence. An older gap can no longer change the answer under this protocol. The recent strategy restricts the same forward pager to the last 40 known task IDs after the last unknown owner, matching the five available eight-source pages. A token limit can still cut this scan short. In that case a missing final turn forces abstention.

The unscoped, scoped forward and recent scans used 752, 608 and 608 logical reads, returning 20,256, 12,560 and 11,648 quote tokens respectively. All share the six-read and 704-token ceilings. These counts charge each decision for its own scan and exclude host metadata, storage and CPU. The kernel still inspects the candidate index.

### Why 96 decisions remain unresolved

Five families of 16 cases cover short exchanges, a burst on a third thread, revised mappings after receipts, an early unknown owner and receipts after selection. Four more families pair confirmations with reversals, 32 cases each. The experiment checks the full thread interpretation before masking and compares the actual rendered bytes across each pair at every cap.

* In 32 cases a fresh map and choice follow 42 in-thread receipts. The scoped forward views are identical across opposite answers. Selecting recent IDs recovers both updates.
* In 32 cases the new map has unknown ownership. In 32 more the final selection has unknown ownership. In the last 32 the final quote exceeds the 1,024-byte eligibility limit. Each pair still gives the recent reader identical input for opposite decisions. Guessing on those pairs can add at most 48 correct decisions at the cost of 48 errors when forced to answer all of them.

The five-event regression test enumerates 3,125 sequences and all 32 visibility masks per sequence. Every emitted suffix decision agrees with an independent backwards interpretation of the complete events. This result is specific to a closed language. A prose correction can preserve earlier exceptions or refer across tasks. A thread boundary alone cannot justify discarding those dependencies. The next experiment should break the reset assumption with partial amendments and cross-thread references, then measure which extra sources are needed before the reader can decide.

## Partial amendments and cross-task references

Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- amend dev`. The [experiment](../crates/compressllm-core/examples/review/window/amend.rs) asks two questions per history. Should Rook proceed under normal conditions? Should it proceed during a freeze? Changing one rule leaves the other intact. The reader may answer either question independently or abstain. These simulated judgments never update memory or grant permission.

### Why the time of a reference matters

Suppose Pine initially permits a release during a freeze. Rook copies Pine's freeze rule, Pine later suspends releases, and Rook changes only its normal rule. Rook still has the earlier freeze exception. If Rook had instead agreed to follow Pine's rule, the suspension would apply. A copy needs evidence from **before the copy**, even if a more recent matching quote is easier to find.

The host knows the ordered source IDs and task owners. It retrieves the latest relevant assignment to each field, following references back to their source. A copy moves the search cutoff to just before the copy. A live link retains the current cutoff. Revisiting a task at an earlier cutoff is valid. Revisiting the same task and cutoff on the same path indicates a cycle. A cycle, an unread prerequisite or an unclassified turn blocking the search leaves the field unresolved. A later independent assignment can still resolve the other field.

The host tries every union of complete paths for the two fields. It keeps the most answers that fit, breaking ties by rendered cost. The reader receives quoted evidence in source order. It independently replays the wire data forwards, evaluating copies eagerly and live links when read. The scorer checks against fixture outcomes validated on the full transcript. Retrieval never receives those outcomes.

### Development results

The [64 synthetic histories](../crates/compressllm-core/examples/review/window/amend/cases.rs) cross eight scenarios with two initial values per field and a confirmation or reversal. Each session passes through forced compaction and snapshot restoration. The two proposals, project, quotes and any omission count share the cl100k reader cap. The host gets at most six reads and 704 returned quote tokens per history. Totals exclude host metadata, indexing work, system instructions and schemas.

| Strategy | Correct /128 at 80 | Both correct /64 at 80 | Abstain /128 at 80 | Correct at 112 and 160 | Reader tokens at 80 | Host reads | Host quote tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recent task suffix | 56 | 0 | 72 | 64 | 3,272 | 184 | 4,224 |
| Recent global suffix | 88 | 24 | 40 | 104 | 4,296 | 224 | 6,112 |
| Complete paths from the global scan | 96 | 32 | 32 | 104 | 2,832 | 224 | 6,112 |
| Fetch paths on demand | 104 | 40 | 24 | 112 | 2,952 | 256 | 4,920 |
| Add a field index | 112 | 48 | 16 | 120 | 3,008 | 200 | 1,864 |
| Index plus compact JSON | 120 | 56 | 8 | 120 | 2,752 | 200 | 1,864 |

All six strategies made zero false approvals and zero false holds. The gains come from answering more questions. Each step after the global suffix explains eight additional correct decisions at 80 tokens.

1. Selecting complete paths skipped 26 intervening edits to the normal rule while preserving the older exception.
2. Fetching missing sources through `recovery_after_in` recovered a copied rule buried behind 42 turns on another task. This cost more calls than the global scan.
3. The last two strategies also record which field each turn writes at ingest. This lets them skip 42 edits **within the same task**. The extra tag distinguishes normal, freeze and unknown. It carries no decision value, reference type or target. Unknown tags can affect either field.
4. The [compact timeline](../crates/compressllm-core/examples/review/timeline.rs) uses a bare JSON string for each context-only row. It preserves saved text and candidate labels, and verifies exact reconstruction after serialization. This fit both four-task chains at 80 tokens. The other eight cases still lacked a freeze correction over the 1,024-byte eligibility limit. Even there, the later normal rule remained answerable.

### Limits and next test

The reader and indexer share a closed grammar. A regression test compares backward slices with forward replay across 10,000 four-turn sequences and 16 visibility masks each, with and without tags. This checks temporal logic within the grammar. It does not measure model understanding. A wrong field tag can hide a correction. Only trustworthy structured events can justify excluding a source this way. Treat inferred field labels as search hints.

The following experiment tests this failure directly.

## Recovery with unreliable task and field labels

Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- faults dev`. This [development study](../crates/compressllm-core/examples/review/window/amend/faults.rs) asks what happens when **a correction is filed under the wrong task or field**. A perfectly quoted earlier rule can still produce a false approval if the host filters out its replacement.

### Paired results

Each of 96 new synthetic histories has two independent decisions. Six families cover a local update, a live reference, a copy followed by another change to the original, a correction buried under 42 other updates, a crowded history with another 42 conflicting task mentions, and an overlong correction. Each family varies both starting values, which field changes, and whether the later message confirms or reverses the rule. Every history crosses compaction and snapshot restoration.

All arms use the same ordered source occurrences, forward reader and compact timeline. Each row covers **the same 192 decisions**. The independent strategies receive IDs and order only. A host would run one of these strategies instead of trusting the labels. The costs below are for standalone strategies. They do not include a preliminary indexed run.

| Strategy | Correct | False approvals | False holds | Abstentions | Both correct /96 | Host reads | Host quote tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trusted, accurate labels | 176 | 0 | 0 | 16 | 80 | 224 | 2,064 |
| Swapped field on the correction | 144 | 24 | 24 | 0 | 48 | 224 | 2,144 |
| Wrong task on the correction | 144 | 24 | 24 | 0 | 48 | 224 | 2,144 |
| Unknown field treated as possibly affecting both | 176 | 0 | 0 | 16 | 80 | 224 | 2,864 |
| Unassigned task dropped from routing | 144 | 24 | 24 | 0 | 48 | 224 | 2,144 |
| Independent backward scan | 144 | 0 | 0 | 48 | 48 | 320 | 8,640 |
| Scan plus single-term checks | 160 | 0 | 0 | 32 | 64 | 288 | 6,944 |
| Joint counts | 176 | 0 | 0 | 16 | 80 | 288 | 6,960 |
| Joint counts with smaller searches | 176 | 0 | 0 | 16 | 80 | 288 | 5,312 |

An incorrect label hid every targeted reversal. The confirmations explain why the same routing error sometimes yielded the right answer. The unassigned-task row deliberately uses an unmatched owner to simulate dropping a turn. The unknown-field row preserves that occurrence as a possible match.

The reader results were identical at 80, 112 and 160 cl100k tokens. Both joint strategies used 3,472 reader tokens in total. The smaller searches saved 23.7% of host quote tokens over the full joint checks, while still costing 2.57 times the volume of accurate labels. All strategies stayed within six reads and 704 host quote tokens per history. The counts include duplicate returned quotes and exclude host metadata and computation. A small response may still require scanning the entire index.

### How the independent check works

1. Read the newest eight relevant positions first. Derive the owner and field from eligible quotes. Follow copies at the historical cutoff and live links at the time of use. A known gap blocks any path that needs to cross it.
2. If an older occurrence is needed, compare the number of remaining source IDs with the eligible count from `recovery_after_in`. A mismatch rules out using missing search hits to exclude turns. The host can still inspect individual pages.
3. Under the closed grammar, every assignment contains its literal task and field. Search each term independently. If the entire result fits, an unseen eligible occurrence cannot contain that term. When both lists overflow, search for the two terms together. The kernel returns the count matching **either** term before truncation.
4. Compute the count containing both as `count(task) + count(field) − count(either)`. Count distinct retrieved source occurrences containing both literal words. Only equality allows excluding the remaining unseen turns for that pair. The result never supplies a decision value. Every answer still requires a complete path of quoted assignments.

The smaller strategy caps keyword responses at 32 tokens. When the unread set exceeds eight positions, it uses a one-token page budget for the eligibility count. Sixteen decisions still require a correction above the kernel's quote limit. The reader abstains on those decisions and answers the other field in every such history. Separate tests cover an inaccessible correction deep in a long history and a joint result with more matching occurrences than the host can retrieve.

**Limits.** The ordered ID manifest must be complete, the branch fixed, and the host authorized to search all tasks involved. The experiment uses exact words in a controlled protocol. A message like “cancel that” can change a rule without repeating either term. Search counts cannot justify excluding that message. The [implicit correction study](#implicit-corrections-and-atomic-updates) tests that failure directly.

## Implicit corrections and atomic updates

Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- implicit dev`. This [offline experiment](../crates/compressllm-core/examples/review/window/amend/implicit.rs) tests a failure of literal search. If a user changes the freeze rule and then says “Cancel that,” finding every mention of the project and field can still leave the reader with a superseded rule.

### What counts as a correction

The study asks for Rook's normal and freeze decisions. A direct assignment changes one field. “Reverse both” inverts both values in one transaction and “Swap them” exchanges them. Each edit saves the preceding pair. “Cancel that” restores that pair and “Keep that” commits the current values as the new undo point. There is one level of undo. Assignments to other tasks and numbered receipts do nothing to Rook. An unavailable or unrecognized turn makes both pairs unknown. A later explicit assignment can re-establish one field.

These are stipulated semantics. The host and reader share this grammar. The test does not ask a model to infer what “that” means in conversation.

### Results at 80 cl100k tokens

Eleven families cross both initial values, the target field and confirmation versus cancellation. The 176 histories yield 352 decisions after forced compaction and restart. Both decisions must be correct to earn a complete pair. The scorer checks independently specified outcomes against forward replay of the original transcript. The reader then replays the rendered quotes. No decision triggers a write.

| Strategy | Correct | False approvals | False holds | Abstentions | Complete pairs /176 | Reader tokens | Host reads | Host quote tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier literal search | 152 | 36 | 36 | 128 | 44 | 5,568 | 704 | 11,712 |
| Recent uninterrupted suffix | 104 | 0 | 0 | 248 | 32 | 12,176 | 816 | 22,784 |
| Trace edit dependencies | 120 | 0 | 0 | 232 | 48 | 5,392 | 816 | 22,784 |
| Also reuse eligible repeated quotes | 248 | 0 | 0 | 104 | 112 | 6,416 | 576 | 11,048 |
| Also check the source format | 312 | 0 | 0 | 40 | 144 | 6,848 | 512 | 5,768 |
| Also encode repeated blocks | 336 | 0 | 0 | 16 | 160 | 7,176 | 512 | 5,768 |

The first row runs the preceding study's `lean` strategy beyond its stated assumption that every edit names both task and field. Its 72 errors show why that assumption matters. At 112 and 160 tokens the last two strategies both answered 336 correctly. In the remaining 16 cases the implicit reply exceeded the 1,024-byte quote limit. The reader still answered the separately updated rule in each history.

The caps cover the entire reader payload. Each method gets at most six host reads and 704 returned quote tokens per history, including the initial proposal lookup. Counts include repeated quotes returned by separate reads. They exclude host metadata, CPU, system instructions, schemas and completions.

### Which evidence was needed

1. **Undo history.** Work backwards from each requested field through the current and previous pairs. To justify a cancellation, keep the cancelled transaction and the source of the value it replaced. To justify a swap, trace the opposite field. Evaluate the unions of complete paths and maximize supported answers within budget. If a joint edit exposes a historical value for a field whose path was omitted, the payload marks that field unresolved. The result supports the current questions only. It is unsuitable as the sole state for future undo operations.
2. **Repeated messages.** The host groups exact blob IDs and byte ranges on the same immutable branch. Before reusing any quote it checks that every requested occurrence is eligible through `recovery_after_in`. A mismatch disables sharing. A representative supplies text only. Its ticket is never applied to another occurrence. Each occurrence keeps its original position, so identical cancellations can refer to different edits. Repeated distractors dominated four families with 42 later messages.
3. **Distinct messages.** When the distinct quotes exceed the available pages, the host uses one additional bit recorded at ingest. A true bit guarantees that the turn can affect Rook only if it names Rook. The controlled grammar certifies this for complete named assignments and inert receipts. Implicit edits and unknown formats have a false bit. Only a complete search for the owner, after eligibility reconciliation, permits skipping certified nonmatches. This recovered 64 decisions behind distinct task updates or numbered receipts. An incorrect positive bit could suppress a correction. A model's relevance guess would be insufficient.
4. **Repeated blocks.** One family includes ten successive pairs of swaps and reversals. The [timeline encoder](../crates/compressllm-core/examples/review/timeline.rs) tries a block of up to eight consecutive text rows plus its repetition count. It preserves saved rows and candidate positions, checks exact reconstruction from serialized JSON, and uses the encoding only if it saves tokens. This restored 24 decisions at 80 tokens. The synthetic reader expands the block deterministically. Whether an unaided model could interpret the same compact representation remains open.

A regression test enumerates 100,000 five-event sequences including gaps. It compares each backward slice and the union of both slices with forward replay. Another test checks that a fully curated occurrence sharing its bytes with eligible turns stays unavailable. These correlated development cases helped design the algorithm.

## Ambiguous corrections and future decisions

Suppose both shifts start on hold. The user allows normal, allows freeze, then says “Cancel that.” If either edit could be the target, exactly one shift remains allowed. Neither individual shift can be approved. We can still answer **yes** to “Is at least one allowed?” and **no** to “Are both allowed?” Tracking only the two individual answers loses both conclusions.

```sh
cargo run --offline --locked -p compressllm-core --features bpe --example review -- ambiguity dev
cargo test --offline --locked -p compressllm-core --features bpe --example review ambiguity
```

The [offline study](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity.rs) changes the previous undo protocol. A cancellation removes exactly one of the last two Rook edits since the previous confirmation or cancellation. With one candidate it removes that edit. With none it has no effect. Later edits still apply in order. Either reply closes the group. Missing sources and unrecognized syntax invalidate earlier evidence. Other named projects have no effect.

Ten synthetic families cross the target field and all four starting pairs. They include overwrites, duplicate edits, joint changes, repeated ambiguity, later repairs, long sequences that return to an earlier state, unfinished edits and inaccessible replies. Each of 80 histories goes through compaction, restart and the prior guarded retrieval procedure. Four questions per history cover normal, freeze, either and both. A separate scorer enumerates target choices, deletes the selected source occurrences and replays the remaining original edits. An answer counts as unsupported if even one legitimate interpretation contradicts it. The reader receives only the serialized view.

### Development results at 80 cl100k tokens per history

| Reader and evidence | Supported | Unsupported yes | Unsupported no | Abstained on disagreement | Missed despite agreement | Total reader tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Assume latest target, recent suffix | 136 | 44 | 44 | 56 | 40 | 4,368 |
| Independent field possibilities, same suffix | 128 | 0 | 0 | 144 | 48 | 4,368 |
| Joint possibilities, same suffix | 136 | 0 | 0 | 144 | 40 | 4,368 |
| Joint possibilities, remove closed cycles | 144 | 0 | 0 | 144 | 32 | 3,888 |

The shared baseline keeps the longest fitting suffix of relevant accessible quotes, with exact repeated blocks when cheaper. All methods use the same retrieval, capped at six reads and 704 returned quote tokens per history. Reader costs include the JSON envelope and proposals. They exclude host work, the shared transition table and instructions. The independent reader takes the Cartesian product of the two fields after each cancellation. Keeping their correlation recovers eight decisions at 80 tokens. Removing closed cycles recovers another eight, all from one deliberately long family, and reduces total reader tokens by 11.0% relative to the joint suffix.

At 112 and 160 tokens the joint suffix supports 140 and 144 decisions respectively. The shorter evidence supports 144 at every cap. Choosing the latest target makes 144 unsupported decisions at 160 tokens. More context cannot identify an unstated intention.

Of 320 questions, 144 have conflicting answers under the full transcript. Another 32 agree under the full transcript but depend on an inaccessible reply. In eight paired histories the user either confirms or cancels two successive reversals, then overwrites one field. Padding pushes the reply past the quote limit. Each pair gives the reader identical bytes at all three caps and requires opposite answers on two questions. A reader restricted to those bytes must abstain on both questions in both histories to avoid any error. This accounts for every remaining abstention of the strongest strategy.

### What can safely be forgotten

The reference state holds three sets of possible rule pairs. They describe the current rules, the rules without the latest edit and the rules without the preceding edit. When an edit arrives, apply it to the current set, save the original current set as the new first alternative and apply the edit to the old first alternative to form the second. Cancellation takes the union of the available alternatives. This recurrence needs no list of paths because each operation transforms one set or takes a union. An unknown prefix starts with all pairs possible in all three sets.

The [reader compiler](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/machine.rs) groups 315 reachable states by their four answers. There are 12 groups today, 82 when distinguishing all one-edit continuations and 151 when looking two edits ahead. Another refinement leaves the partition unchanged. Every member of a final group agrees on the answers and on the destination group for every edit. By induction this covers every finite continuation. Each split has a distinguishing continuation, so a deterministic reader for this protocol requires at least 151 states. The compiled reader uses a one-byte state ID and a shared table. The ID carries no source provenance and is specific to this question set and grammar.

The host uses a stricter condition to shorten evidence. It may jump between two points only when both have no pending edits and their exact sets of rule pairs coincide. This preserves the original candidate occurrences for retained cancellations. A shortest path with unit cost per quote and zero cost per jump minimizes retained quotes under this restriction. The host measures the actual encoded payload and falls back to the recent suffix when the shorter path exceeds the cap. Only the complete path has the continuation guarantee. The journal remains intact.

Tests compare all 32,768 five-edit strings over eight operations with deletion and replay, verify all 15 nonempty sets of pairs, and exercise 100,000 successive ambiguous cancellations without expanding the paths. These are correlated development fixtures with a deterministic reader. The grammar supplies the complete set of possible targets. An omitted target could make apparent unanimity unsafe. Natural-language accuracy, model costs and production behavior remain unmeasured.

## Incorrect links and missing turns

The [target audit](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/targets.rs) separates uncertainty about which edits a correction refers to from uncertainty about what a missing turn said. Both experiments use the previous two-rule grammar, four questions per history and a deterministic reader.

```sh
cargo run --offline --locked -p compressllm-core --features bpe --example review -- targets dev
cargo test --offline --locked -p compressllm-core --features bpe --example review ambiguity
```

Every history goes through forced compaction and restart. Two reads per history recover the proposals and ordered follow-ups within the existing six-read, 704-quote-token limit. The 80 cl100k token cap counts the entire serialized reader input. All study inputs fit. The reader gets displayed proposals, exact relevant quotes, any missing positions and optional proposed links. It receives no archive handles, hidden text or expected answers. The scorer independently deletes each legitimate target from the full transcript and replays the remaining edits.

### Can real links support a wrong conclusion?

Each starting pair is followed by confirmation, three edits and a cancellation. The 864 histories cover all four initial pairs and every ordered triple of the six possible edits. An unrelated project update interrupts the sequence. Only the final two edits are legitimate targets. Each row below uses the same histories and 3,456 questions. The variants share 1,728 host reads and 37,152 returned quote tokens.

| Reader | Supported | Unsupported yes | Unsupported no | Abstained on disagreement | Missed despite agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trust correct links | 2,064 | 0 | 0 | 1,392 | 0 |
| Omit older target | 2,064 | 696 | 696 | 0 | 0 |
| Omit newer target | 2,064 | 696 | 696 | 0 | 0 |
| Add third most recent edit | 1,580 | 0 | 0 | 1,392 | 484 |
| Substitute first edit for older target | 1,580 | 262 | 262 | 868 | 484 |
| Reconstruct from the quotes, each variant | 2,064 | 0 | 0 | 1,392 | 0 |

The substituted list has the expected length and points to two distinct real occurrences. Validating those properties still leaves 524 unsupported answers. Adding a possibility alone makes the reader more cautious. Removing one can make it confident even when the original interpretations disagree. The audit ignores the proposed list and recomputes the allowed alternatives from the same ordered quotes. It requires no additional reads. This tests bad links with full source coverage and a known referent rule.

### How much does a single missing position tell us?

A second set crosses four initial pairs, four contexts and nine possibilities for one oversize turn. These include six changes, confirmation, cancellation and an unrelated update. The host places JSON `null` at the unavailable position. All nine versions in each group yield byte-identical inputs. Together the 144 histories use 288 host reads, 4,320 returned quote tokens and 6,588 reader tokens per strategy.

| Treatment of the missing turn | Supported | Unsupported yes | Unsupported no | Abstained on disagreement | Missed despite agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| Skip the turn | 405 | 78 | 93 | 0 | 0 |
| Reset all rules and pending edits | 72 | 0 | 0 | 106 | 398 |
| Consider every legal event | 216 | 0 | 0 | 106 | 254 |

Grouping by the exact serialized input gives 16 groups. Only 216 of 576 questions have the same definite answer across all compatible transcripts and cancellation choices. Of the other 360, 106 admit conflicting interpretations of the full transcript. The remaining 254 have a definite answer in their original history that cannot safely be inferred from the visible evidence.

All 144 gains over resetting occur after a confirmation, a single missing turn and “Cancel that.” Any change at that position is undone. A confirmation, cancellation or unrelated turn leaves the closed pair intact. An earlier pending edit breaks this argument. Skipping the missing position produced 88 unsupported answers in the context with a pending reversal alone.

The [compiler](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/machine.rs) merges the possible successor registers for one missing event. When an alternative closes the group, its current pair must remain possible after an immediate cancellation. The extended table has 365 reachable raw states and 162 distinct behaviors, up from 151. A one-byte ID still suffices. A test traverses all 90,418 reachable combinations of the extended reader state and the set of original reader states from explicit branching. It checks all four answers and follows every transition to a fixed point. Two consecutive missing events return every class to the unknown starting class.

These guarantees require a complete ordered manifest, permission to disclose occurrence positions, and exactly one event from this grammar per missing turn. Unrecognized visible syntax still resets the reader. An unknown number of omitted instructions, an open-ended message or a multi-edit turn cannot safely use the single-event rule. The study changes no production recovery or access policy.

## Choosing one source to reopen

Suppose the last four turns are an unread edit, “Keep that,” another unread edit and “Cancel that.” The last cancellation neutralizes any legal event in the second unread position. The first position can still determine both rules. How can a host decide which source to reopen before seeing either quote?

```sh
cargo run --offline --locked -p compressllm-core --features bpe --example review -- lookup dev
cargo test --offline --locked -p compressllm-core --features bpe --example review lookup
```

The [planner](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/lookup.rs) receives visible events, one marker per missing turn and eligibility flags. For each eligible marker it predicts which of the four questions would be answerable after each of nine possible replies. All other missing turns remain uncertain. The planner ranks sources by minimum answer count, then sum across replies, then recency. The sum gives all nine event types equal weight. It skips the read if no possible reply to any eligible source can help.

The **guarded planner** imposes one more condition. To replace newest-first, the alternative must answer every question that the newest source could resolve, for every possible reply to the alternative. This compares the union of answerable questions for newest-first with the intersection for the alternative. The guard always permits the newest eligible source itself. Skipping a useless read preserves the answers already supported. This guarantee assumes the grammar covers every possible reply and that the selected source can be returned in full.

### Exhaustive five-event sweep

For each of four confirmed initial pairs, hide two of the next five events in all ten possible positions. Enumerate the nine event types independently at the three visible positions and the two hidden ones. This yields 29,160 distinct planning inputs, 2,361,960 complete synthetic histories and 9,447,840 questions. The [scorer](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/lookup/validation.rs) independently deletes and replays each legitimate cancellation target, grouping histories by what the reader could observe after opening either source. It checks the compiled answers against those groups. This sweep measures decisions without archive I/O or token limits.

| Strategy | Supported answers | Gained vs newest | Lost vs newest | Inputs skipping the read |
| --- | ---: | ---: | ---: | ---: |
| No lookup | 1,801,440 | | | 29,160 |
| Newest first | 4,757,256 | 0 | 0 | 0 |
| Plan one lookup | 4,848,480 | 113,496 | 22,272 | 1,552 |
| Guard the switch | 4,831,776 | 74,520 | 0 | 1,552 |

A loss is a question newest-first could answer on that particular history for which the alternative abstained. All reported answers agree with the scorer. The unguarded planner chose the older source on 1,260 inputs. Only 140 had a strictly better minimum. The guard changed 592 choices, kept 81.7% of the net gain and improved coverage by 0.79 percentage points over newest-first. The exhaustive cases are correlated and uniformly weighted. Real user edits may have very different frequencies.

### Restarted archive check

Six selected patterns start with normal on hold and freeze allowed. They cover adjacent missing turns, a subsequent cancellation, a confirmation or swap between the missing turns followed by cancellation, confirmation alone and two later assignments. Each crosses all 81 hidden pairs. Every history goes through compaction and snapshot restart. Choices are fixed before reading any deferred quote and checked for invariance across all hidden pairs in a pattern.

| Strategy | Supported / 1,944 | Unsupported | Final reads / 486 | Reader tokens | Host quote tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| No lookup | 324 | 0 | 0 | 21,708 | 13,446 |
| Newest first | 576 | 0 | 486 | 23,058 | 15,876 |
| Plan one lookup | 936 | 0 | 324 | 22,635 | 15,066 |
| Guard the switch | 900 | 0 | 324 | 22,635 | 15,066 |

Each strategy shares four setup reads per history. Two recover the proposals and visible quotes. Two single-source eligibility checks use a one-token budget and return no text. Each strategy can then make at most one additional source request on the same branch revision. The table counts only this last request under final reads. Host tokens include setup. Reader tokens count the final serialized payload, capped at 80 cl100k tokens per history. A separate regression test makes one or both deferred sources ineligible. The guard's entire gain here comes from the confirmation followed by cancellation pattern. The broader sweep gives a better indication of how often switching helps under uniform sampling.

### Checking the selection rule

A forward pass stores the reader state before each event. A backward pass tracks how the remaining events map each of the 162 possible incoming states to a four-bit set of answerable questions. Prepending each possible event until no new map appears gives 4,375 distinct maps. After compilation, selection takes two linear passes and nine table lookups per eligible position. The tables and temporary state consume host memory outside the reader token count.

To compare two candidate positions at arbitrary distances, the checker records all later scores reachable at each combination of forward state and backward map. It propagates scores through every transition until the sets stop changing. Pairing a first lookup with the later scores possible when it remains unread gives 196 ordered score pairs. None has a strictly higher minimum and a strictly lower sum. Thus this grammar permits a choice maximizing both worst-case and uniform mean coverage. The per-history losses in the sweep show why a separate guard is useful. These results apply to the controlled grammar and a single successful lookup. They establish no natural-language or leaderboard result.

## Planning two source reads

A single lookup can be worthless even when a pair is decisive. Consider three unread events A, B and C in the sequence “A, Keep that, B, C, Cancel that.” Opening A leaves the later changes unknown. Opening B or C alone leaves both the confirmed rules and the other change uncertain. In the restarted fixture below, no single lookup resolves any of the four questions. Choosing the second source after seeing the first resolves 1,152 of 2,916 questions.

```sh
cargo run --offline --locked -p compressllm-core --features bpe --example review -- adaptive dev
cargo test --offline --locked -p compressllm-core --features bpe --example review adaptive
```

### Exhaustive comparison

The [sweep](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/lookup/adaptive/sweep.rs) crosses four confirmed starting pairs, ten placements of three missing turns among five events, and nine possibilities for each visible event. The resulting 3,240 inputs each have 729 possible completions. This gives 2,361,960 histories and 9,447,840 questions. The earlier one-read sweep hid two turns, so its scores are on a different task.

The evaluator independently deletes and replays legitimate cancellation targets for every completion. It groups outcomes by which sources were opened and their replies. It checks the reader against that oracle for all 271 possible observations per input, including stopping without a read. Every reported answer was supported. Gains and losses count individual questions that changed between an answer and an abstention on the same history.

| Strategy | Supported answers | Gained vs newest two | Lost vs newest two | Reads | Answers requiring two sources |
| --- | ---: | ---: | ---: | ---: | ---: |
| Newest two | 5,323,536 | 0 | 0 | 4,723,920 | 1,883,520 |
| Repeat one-step planning | 5,474,232 | 211,992 | 61,296 | 4,324,104 | 2,031,192 |
| Choose a fixed set in advance | 5,404,608 | 123,696 | 42,624 | 4,668,516 | 1,961,568 |
| Adaptive two-step planning | 5,512,896 | 236,208 | 46,848 | 4,390,524 | 2,069,856 |
| Guard against losing newest-two answers | 5,477,760 | 154,224 | 0 | 4,388,904 | 2,034,720 |
| Plan jointly only when stalled | 5,512,896 | 236,208 | 46,848 | 4,390,524 | 2,069,856 |

A question requires two sources if no single source would resolve it even with hindsight about the actual replies. This differs from the incremental benefit of planning. Adaptive planning added 108,288 net answers over a fixed set and 38,664 over repeating the one-step rule. All 38,664 came from inputs on which the one-step rule stopped with questions outstanding. They cost 66,420 additional reads.

**The fallback** follows repeated one-step planning whenever the first read can help. Otherwise, if a question remains unresolved, it requests joint planning. This happened on 52 of 3,240 inputs (1.6%). Every one of those inputs had a useful pair. The fallback matched full planning question by question in this sweep. This is an empirical result for these inputs. The comparison harness runs the full planner for the other arms regardless, so the trigger rate measures how often the fallback needs it, without establishing a runtime speedup.

**The guard** protects a different baseline. On each branch, every question the two newest eligible sources could answer under any compatible completion must remain answerable. This recovered 154,224 more answers than newest-first with 7.1% fewer reads. Relative to repeated one-step planning the guard gained 84,840 and lost 81,312. The choice of baseline matters.

### Planning and verification

The [planner](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/lookup/adaptive.rs) sees only displayed events, missing positions, eligibility and the read budget. A plan chooses a first source and, for each of its nine hypothetical replies, a second source or a stop. The fixed strategy commits to its whole selection before reading. For each first source, the weakest branch's best guarantee sets the achievable minimum. Within that constraint each branch maximizes its sum over equally weighted replies, then minimizes reads. A stop gets the same weight as nine identical replies. The planner compares complete trees by minimum coverage, uniform mean, fewer expected reads and recency. Tests independently score all 59,050 trees on each of two fixtures, including stopping immediately.

### Restarted archives

Two diagnostic patterns were selected after the sweep. Both start with normal on hold and freeze allowed. The first is the stalled example above. The second is “A, B, C, Cancel that,” followed by an unrelated turn. Each pattern crosses all 729 hidden triples. The host forces compaction and restarts from a snapshot. The experiment checks that the entire plan for each strategy stays identical across all hidden triples until the first reply selects a branch.

| Strategy | Stalled answers | Second pattern answers | Final reads | Reader tokens | Host quote tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Newest two | 180 | 576 | 2,916 | 78,201 | 57,591 |
| Repeat one-step planning | 0 | 936 | 1,215 | 74,061 | 49,086 |
| Fixed set | 972 | 756 | 2,916 | 78,201 | 57,591 |
| Adaptive or fallback | 1,152 | 936 | 2,511 | 77,481 | 56,766 |
| Guarded | 1,152 | 900 | 2,511 | 77,481 | 56,766 |

Counts combine both patterns except for the answer columns. All methods made zero unsupported decisions. Each history also used three setup reads for proposals, visible quotes and a count-only eligibility check. A mixed eligibility count requires additional probes and can reduce the remaining budget to one read. Tests cover all eight eligibility patterns. Final requests use original source IDs against the same branch revision. The six-read and 704-host-quote-token limits include setup. The 80-token reader cap covers the final serialized view. Host planning work and memory are outside the token totals.

These are synthetic development cases under a closed grammar with a deterministic reader. The guarantees depend on one allowed event per missing occurrence, independently possible completions and complete selected quotes. They do not establish accuracy on open-ended messages or a model benchmark.

## Compound messages and task references

Can a reader act on the right project when one turn contains multiple edits? How much uncertainty remains after reopening every source?

```sh
cargo run --offline --locked -p compressllm-core --features bpe --example review -- semantics dev
cargo test --offline --locked -p compressllm-core --features bpe --example review semantics
```

The [development fixtures](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/cases.rs) contain 13 controlled groups and four prose groups. Each crosses two earlier messages with two later ones, giving 68 histories. Each history starts with two confirmed rules and may end with a short follow-up. The four questions ask whether Rook permits normal, freeze, at least one, or both. The fixtures list acceptable final pairs by hand. A yes or no earns credit only when every compatible pair agrees. An unsupported answer includes a guess on a disputed question even if one reading would justify it.

### What the reader has to preserve

* In the controlled language, “then” separates transactions and “together” makes one. Plain “and” admits both readings. “Cancel that” can remove either of the last two transactions on the active project since its last confirmation or cancellation. Subsequent edits still apply in order. With both fields initially held, cancelling “Allow normal and allow freeze together” restores both holds. Cancelling “Allow normal then allow freeze” leaves exactly one field allowed.
* Naming a project changes the referent of subsequent implicit instructions. “Pick either Rook or Oak” leaves the choice open but stable until the next explicit project selection. Two successive “Reverse both” messages therefore restore Rook's original rules whichever project was chosen.
* The [scoped reader](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics.rs) keeps separate sets of possible Rook states for each active project. It can forget Oak's rule values because the protocol has no cross-project copies. A missing message can change both rules, the undo history and the project. An unrecognized sentence makes the entire message opaque. A later explicit assignment can still establish a decision.

### Do identical inputs support different answers?

Each history goes through forced compaction and snapshot restart. All readers see the same serialized proposals and ordered quotes, including other projects' messages. A missing position appears as `null`. Four setup reads fetch proposals, visible quotes and two count-only eligibility probes. Each comparison reopens zero, one or two eligible quotes against the same revision. The limits are six total reads, 704 host quote tokens and 112 cl100k tokens per serialized reader input.

First group byte-identical inputs within each panel and count unanimous answers across the original histories (`cohort`). Small fixture sets can accidentally make the missing text predictable. To test this, replace the last unseen message with a legal instruction that either holds both Rook rules or allows both, confirms them and switches focus to Oak. Keep the visible suffix unchanged. Run both versions through compaction and restart and require byte-identical reader input. The additional hand-labelled outcomes can remove agreement. They never reach the reader or increase the number of scored questions.

| Quotes reopened | Original agreement | Agreement with replacements | Scoped answers supported | Unsupported | Reader tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neither | 40 | 8 | 8 | 0 | 2,796 |
| Earlier | 152 | 8 | 8 | 0 | 3,204 |
| Later | 110 | 20 | 20 | 0 | 3,138 |
| Both | 241 | 241 | 189 | 0 | 3,478 |

Totals cover 272 questions on 68 histories per row. The expanded agreement count (`ceiling`) is an upper bound under these alternatives. Other valid interpretations could lower it further. Using the original fixtures alone would favor reading the earlier quote. The replacements expose 144 apparent answers in that arm that depend on unseen text. The scoped reader answers 169 more questions with both quotes than with the later quote alone.

### What remains with every quote visible

Of 208 controlled questions, 31 admit conflicting answers even with the complete source. The last column counts abstentions on the 177 determinate questions. Unsupported answers can occur on either kind of question.

| Controlled reader | Supported | Unsupported yes | Unsupported no | Missed determinate |
| --- | ---: | ---: | ---: | ---: |
| Prior single-event reader | 20 | 2 | 10 | 145 |
| Always separate assignments | 166 | 5 | 1 | 9 |
| Choose Rook and group ambiguous assignments | 177 | 10 | 3 | 0 |
| Reconsider uncertain project after every statement | 162 | 0 | 0 | 15 |
| Preserve project and grouping alternatives | 177 | 0 | 0 | 0 |

The 16 prose histories test paraphrases, quoted commands, negation and later recovery. All 64 questions have a stipulated answer. The single-event reader abstained on all 64. Each compound reader recovered 12 and abstained on 52. **All 12 came from later explicit assignments.** The parser understood none of the unfamiliar prose itself. More lookups cannot supply the missing interpretation when the entire source is already visible.

These are author-written diagnostics with related variants, a small vocabulary and deterministic readers. They provide no estimate of model accuracy or performance on independent conversations. The next comparison should hold the verifier fixed and measure which plausible readings a source-linked interpretation omits or adds.

## Blinded annotation and future decisions

Can a compact interpretation pass every question today and still fail after the next edit? The [offline pilot](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning.rs) separates the interpretation of two messages from the computation of their effects. It uses fresh, author-written development examples. No model results are available.

### Reproduce the pilot

```sh
mkdir -p test_output
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev export > test_output/meaning-dev.jsonl
cargo test --offline --locked -p compressllm-core --features bpe --example review meaning
```

The export has 24 isolated requests. Each contains the two exact eligible quotes reopened after forced compaction and snapshot restart. The model input includes the interpretation rules, a shared schema and the chronological source positions `s1` and `s2`. The request ID comes from the body hash. The host withholds the ID, archive handles, labels, downstream questions and future edits. The [fixtures](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/cases.rs) label plausible readings and separately specify expected rule pairs for each project before and after cancellation. Both sets of labels have the same author. They have no independent human adjudication.

One reading binds one operation to each source. For example, “Choose either Rook or Oak and clear its regular run” followed by “Retract that change on the chosen project” admits two readings.

```json
{"readings":[
  {"s1":"rook.allow_normal","s2":"rook.cancel"},
  {"s1":"oak.allow_normal","s2":"oak.cancel"}
]}
```

Both restore the original rules. Combining the labels independently would also allow approving one project's run and cancelling on the other. The scorer measures these invented combinations separately from omitted readings.

To score saved annotations, use the original request ID and raw assistant content string in each JSONL row, as in the [earlier pilot](#score-saved-answers). Run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev score test_output/meaning-replies.jsonl`. None of these commands invokes a model. The export uses the local Qwen4 configuration. Structured generation support remains untested.

Missing, unknown or repeated request IDs invalidate the file. Within a reply, extra keys, positional arrays, unknown codes, duplicate readings, more than eight readings or content over 4,096 bytes invalidate the whole proposal. Both an invalid answer and an explicit empty list withhold all decisions. The scorer reports them separately. A valid source position establishes which quote was labelled. The scorer needs the reference annotations to judge whether the interpretation fits that quote.

### How to test an interpretation

Both projects begin with both rules on hold and no pending edits. The verifier executes each complete reading in order and merges possible states per project. It asks the same four questions as the prior study on each project. An answer requires agreement across all readings and all allowed cancellation targets. The 24 histories give 192 questions at each checkpoint. The reference labels determine 157 answers today and 145 after cancellation.

When an interpretation matches both checkpoints, the [scorer](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/score.rs) searches pairs of reference and proposed states breadth first. It applies the same edit to each member of a pair, stopping at the shortest sequence that changes any answer or when no unvisited pairs remain. This is finite because each state holds three four-bit sets. The two projects have identical operations and cannot affect each other. Any difference on one project survives removal of the other project's edits. This permits a separate search per project.

| Simulated change | Trials | Different now | First detected by cancellation | Other continuation needed | Equivalent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combine source labels independently | 24 | 4 | 1 | 1 | 18 |
| Omit one valid reading | 28 | 12 | 7 | 1 | 8 |
| Add one spurious reading | 2,214 | 1,437 | 229 | 188 | 360 |

Each row partitions the trials. Omissions remove each valid reading in turn from histories with at least two. Additions change one source code of a valid reading to any other code and add the resulting novel reading to the original set. Identical additions count once per history. The trial counts weight histories differently and give no estimate of natural error rates.

* Dropping one reading led to 42 unsupported decisions now and 54 after cancellation. On 16 trials all current answers still matched. Eight of those differences mattered later.
* Adding one reading caused 3,651 missed determinate decisions now and 1,891 after cancellation. Adding alternatives while retaining all valid ones cannot create an unsupported decision under unanimity.
* Independent combinations preserved every individual source label yet introduced 16 spurious joint readings across six histories. They cost 18 answers now and eight after cancellation.

For a concrete delayed failure, consider “Allow normal Oak releases and hold frozen ones.” The two assignments could be atomic or separate. Both interpretations agree on today's decisions. Keeping only the separate reading also passes an immediate cancellation check. Now allow freeze releases and cancel one of the last two transactions. With separate edits the original normal permission is too old to cancel. With an atomic edit it can still be removed. The shortened interpretation would incorrectly certify normal permission.

Equivalence here covers the four single-project questions after any sequence of the pilot's resolved operations. New kinds of questions, cross-project dependencies, unbound pronouns and arbitrary prose fall outside that result. The search compares a proposal with a supplied reference. It cannot detect a missing interpretation from the proposal alone.

## Which interpretations need clarification?

The [clarification experiment](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/clarify.rs) asks which disagreement between two proposals could change a decision. It reuses the 24 development histories and the bounded vocabulary above. The simulation counts binary questions. It makes no model requests, changes no session state and measures neither latency nor accuracy on human conversations.

```sh
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev clarify
cargo test --offline --locked -p compressllm-core --features bpe --example review clarify
```

### Compare two saved proposals

For two sets of replies to the same frozen requests, run `cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev contrast a.jsonl b.jsonl`. Each file uses the pilot's request IDs and raw content format. Order within and between replies is immaterial. The command checks the request IDs and compares only the proposals. It never builds the reference annotations.

* `review` gives a pair of source labels to check together, the affected project, a shortest sequence of future edits, the question and its two answers. An empty sequence means the answers already differ. The focus points to a disputed source, both sources or the link between two individually accepted labels.
* `equivalent_within_bounds` means the covered interpretations agree on every supported continuation. Both proposals could still share an error.
* `unavailable` means at least one completion was empty or invalid. Unknown, repeated or missing IDs invalidate the whole file.

For example, two proposals can agree that Oak received separate instructions to allow normal releases and hold freeze releases. One also admits an atomic interpretation. After allowing a freeze release and cancelling, only the narrower interpretation certifies normal permission. The diagnostic points to the first source and reports the change from yes to undetermined.

### What a check can establish

Assume all readings in the intersection are valid and every valid reading occurs in the union. The true set can be any nonempty set between these bounds. The host compares the intersection against each disputed addition. If no individual addition changes any answer, no combination can change one. For a fixed future sequence, adding readings can only remove unanimity. If the intersection is empty, compare individual readings against one fixed anchor. Identical singleton answers imply identical answers for every nonempty subset.

The planner asks whether a particular joint reading is admissible. It retains unresolved possibilities. A positive answer confirms a reading and a negative one removes it. In the simulation only the reply generator and scorer see the reference. In the table below a history counts as wrong if at least one answer differs now or after **any** supported continuation. Each row compares the same 2,214 histories with an added reading in one proposal and the full reference in the other, with accurate simulated replies.

| Rule for checking a disputed pair | Binary checks | Histories still wrong |
| --- | ---: | ---: |
| Keep the union | 0 | 1,854 |
| Check current answers | 1,437 | 417 |
| Include immediate cancellation | 1,666 | 188 |
| Check all future decisions | 1,854 | 0 |
| Check every discrepancy | 2,214 | 0 |

The future test skipped 360 harmless discrepancies. On the reverse problem, where one proposal lacked a valid reading and the other was complete, the union was already correct in all 28 cases. The host still asked 20 questions because it could not tell which proposal was complete. Six histories with invented combinations required 16 link checks despite agreement on both sources' individual labels.

### When both proposals make the same mistake

Dropping the same valid reading from both proposals concealed 20 consequential errors in 28 trials. Changing only the grouping of paired assignments reduced the errors to ten. Trying the opposite project on either or both messages as well covered all 28 trials. The host treated these variants as hypotheses requiring review. It also questioned all 24 unmodified controls. This overhead limits the value of generating alternatives indiscriminately.

The [planner](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/clarify/plan.rs) can ask whether a source label occurs in **any** valid pairing. A negative answer eliminates several pairs at once. A positive answer confirms a specific link only if one matching pair remains. For two to six disputed pairs, the guarded strategy enumerates at most 64 possible sets. It minimizes total questions across equally weighted sets, breaking ties by fewer joint questions. Each set has its own cost limit from checking consequential pairs directly. Larger disputes fall back to that direct strategy. The cost guarantee assumes coverage and truthful replies.

| Strategy with generated alternatives | Checks on 28 shared omissions | Checks on 24 clean histories |
| --- | ---: | ---: |
| Check every generated pair | 100 | 70 |
| Check consequential pairs | 91 | 68 |
| Prefer source labels first | 96 | 53 |
| Guarded planning | 91 | 67 |

Only one question was saved by guarded planning across these two panels. In 20 further trials that dropped multiple readings together, a single round of alternatives left four consequential errors. Repeating the transformations until no new pairs appeared recovered all four with accurate replies. Direct checks rose from 80 to 111.

### What happens when a reply is wrong?

The [batch comparison](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/clarify/batch.rs) asks all consequential pair questions together. A second check asks if **any** rejected pair could be valid. If yes, restore the rejected group and withhold decisions on which the readings disagree.

On the 28 single omissions with generated alternatives, the initial batches contained 91 pairs. With accurate replies, 28 follow-up checks covered the 71 rejected pairs. Flipping each initial reply separately produced 91 trials. Without a recheck, 20 trials produced an unsupported answer at some point. With an accurate recheck, zero did. Missed determinate answers today rose from 129 to 199 across those trials. Flipping the follow-up alone also yielded no unsupported answers. Repeating the same mistaken rejection in both rounds defeated the safeguard in all 20 such trials. These are controlled error injections. A second model call may repeat the first mistake.

### Entire actions incorrectly marked irrelevant

Replace one source's code with `ignore` in every reading, keeping the other source intact. This changed 43 of 48 histories. The remaining five already ignored that source. The table counts current decisions. There are 274 determinate questions and 70 ambiguous ones. Unsupported answers can occur in either group.

| Intervention | Supported | Unsupported | Missed determinate |
| --- | ---: | ---: | ---: |
| Review alternative owners and grouping | 201 | 87 | 27 |
| Allow every code for ignored sources | 10 | 0 | 264 |
| Supply perfect individual labels for ignored sources | 238 | 0 | 36 |
| Also verify consequential links | 274 | 0 | 0 |

The last row needed 40 binary link checks in 12 histories, on top of obtaining the replacement labels. The label simulation supplies the exact set of actions for each ignored source without revealing which actions go together. Treating every ignored source as unknown also lost 38 supported answers on the 24 clean controls. The evidence supports testing a separate source reader and link verifier. Performance with independently generated labels remains open.

## Two-stage annotation pilot

The [staged pilot](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/stages.rs) separates two tasks. The first reader lists plausible codes for each source. A second reader checks which pairings are plausible when linking could change a current or future decision. Both see the two original quotes. The first stage receives the identical user message as the joint pilot. The second adds a sorted array of candidate pairs. Neither receives the answer key.

```sh
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev stages audit
```

This command simulates both stages with reference replies in memory and verifies reconstruction through the saved-response parser. The reference labels produce 24 first-stage requests. Six histories need a link review, each in one additional request. The full cross product initially recovered 139 of 157 determinate current answers. Reference link replies restored all 157. The corresponding totals after cancellation were 137 and 145. This is a check on the protocol. A real reader can misinterpret a source, repeat a mistake or miss an entire code.

| Input to the reader | Requests | cl100k message tokens |
| --- | ---: | ---: |
| Joint pilot | 24 | 5,452 |
| Individual source labels | 24 | 5,668 |
| Conditional link review with reference source labels | 6 | 1,756 |
| Combined staged pilot | 30 | 7,424 |

The staged pilot used 36.2% more message tokens on this path. Counts include system and user contents only. They exclude chat formatting, schemas and completions. Actual follow-up counts depend on the first replies. This comparison alone gives no reason to switch the default reader.

### Prepare and score saved files

Use the same one-line `id` and raw `content` envelope as the joint pilot. These commands only export or score local files. The last two expect saved responses to the preceding request file.

```sh
mkdir -p test_output
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev stages > test_output/meaning-sources-dev.jsonl
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev stages source-replies.jsonl > test_output/meaning-links-dev.jsonl
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev stages source-replies.jsonl link-replies.jsonl
```

A first-stage completion such as `{"s1":["oak.reverse","rook.reverse"],"s2":["oak.cancel","rook.cancel"]}` generates four candidate pairs. The link reader returns one-based positions, for example `{"pairs":[1,4]}`. Empty source lists withhold every decision. A malformed source proposal also withholds decisions and counts as invalid. Link responses with duplicate or out-of-range positions, missing labels or invalid structure leave the entire cross product in place. When no link requests are generated, use an empty link reply file. A syntactically valid pairing can still be semantically wrong, and no pairing can recover a code missing from the first stage.

## Correlated errors and selective link review

**Agreement can hide a lost interpretation.** On the original 24 histories, deleting a single reading also removes a source label. A link validator can detect that omission if the individual labels are correct. The [paired study](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/stages/paired.rs) adds 42 synthetic histories where each source admits both projects. Six action pairs each appear with all seven ways to link projects while keeping both possible at each source. For example, “use the same project” and “choose either project independently” have identical individual labels.

The study deletes a whole row or column of project choices, deletes one link while preserving all labels, or adds one link. It tests each fault on either reader alone, the same fault on both readers, and every ordered pair of different faults of the same kind. Each distinct changed set counts once per history and reader. A source fault changes the staged reader's first reply. A link fault changes its second reply. Every simulated link passes the same validation as a saved reply.

| Injected fault | Trials | Joint reader alone | Staged reader alone | Joint plus targeted check |
| --- | ---: | ---: | ---: | ---: |
| Different missing links | 72 | 54 | 54 | 0 |
| Same missing link on those same six histories | 24 | 18 | 18 | 18 |
| Same missing link on all eligible histories | 48 | 38 | 38 | 38 |
| Same lost source label | 144 | 132 | 132 | 132 |

Cells count trials with at least one unsupported decision now or after a continuation in the bounded edit language. The 24 matched trials are a subset of the 48. The histories with four links allow four single omissions and twelve ordered pairs of distinct omissions each. Every label-preserving omission yields a link set that would be correct for another history with different wording. Neither label consistency nor counts computed from the same mistaken interpretation can detect that error.

The audit also reports `errors` for any decision difference including abstentions, and `now_*` per current question. Conservative merging can cost coverage. Across 24 trials with different invented links, missed determinate current answers rose from 52 with either reader alone to 72 with the merge. No arm in that comparison produced an unsupported answer.

### What a second reader can verify

The [targeted check](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/stages/targeted.rs) keeps every proposed reading. It considers absent pairs of known codes and asks about a pair only if adding it could change a current or future decision. For any fixed continuation, adding possibilities can only withdraw a unanimous answer. If none of several additions withdraws it alone, they cannot withdraw it together. This lets the host skip harmless pairs even when a different subset is accepted.

With identical judgments on the pairs asked, the result preserves the decisions of merging the proposal with a full review of its own label product (`own_all`). Tests cover all 16 reviewer subsets on each of 42 proposals. A reader may answer differently when shown a shorter list. On clean references, the shorter check reduced prompt content from 21,868 to 16,821 tokens and requests from 84 to 70. The audit also compares asking about every pair or skipping the entire check when the full product changes no decision (`own_select`). The `both_all` and `both_select` variants buy an independent set of source labels before merging.

A missing source label lies outside the joint proposal's product. Trying both owners for each action recovered all 132 consequential source omissions when a fresh reviewer interpreted the quotes perfectly (`owners`). Repeating the source error left all 132 unresolved (`owners_repeat`). This expansion also requested a second read on every original clean history.

### A second reader that sees only the quotes

The [conditional reader](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/stages/conditional.rs) gets the same two quotes regardless of the first reader's proposed actions and links. For each possible first project, it returns the possible second projects. For example, `{"rook":"oak","oak":"either"}` means a first choice of Rook requires Oak next, while a first choice of Oak permits either. Use `neither` for an impossible first project. Two empty rows or an invalid response keep all disputed possibilities.

The host varies the owners of each proposed action pair and checks whether any addition changes a decision. It skips review when none can matter, when the proposal is empty or malformed, or when any reading ignores a quote. A project relation cannot supply a missing action, identify a wrong grouping or express which project requires which action. Applying a project relation to several action pairs can therefore introduce extra possibilities. Separate prompts do not establish independent model errors.

**Two different omissions can still hide the same link.** Suppose one reader lost every interpretation starting with Rook and the other lost every interpretation ending with Rook. Neither can report Rook followed by Rook. A simple union still misses that possibility. The host compares three ways of interpreting the same replies.

- `conditional` keeps the union of reported project pairs.
- `expanded` enumerates all 15 nonempty project relations when the readers disagree. It retains every pair from every relation that could produce both replies if each reader lost at most one link, one row or one column. It keeps the union when no such relation exists.
- `guarded` expands only if each reader supplied something the other lacked. Under the omission assumption, one accurate reader implies that its answer contains the other's. The guard then preserves the accurate relation.

When both readers report the same relation, all three leave it unchanged. Exhaustive tests cover every nonempty project relation and every pair of nonempty observations under this deletion model. For different observations, the expanded set contains the true project relation under those assumptions. That guarantee concerns project pairs only.

| Different source omissions, 384 trials | Trials with unsupported decisions now or later | Unsupported current answers | Missed determinate current answers |
| --- | ---: | ---: | ---: |
| Joint alone | 356 | 1,292 | 0 |
| Conditional union | 156 | 304 | 0 |
| Guarded expansion | 80 | 160 | 152 |
| Expansion on every disagreement | 0 | 0 | 152 |

The last three rows use identical requests. In the 144 trials where **only the first reader** lost a source label, union and guarded expansion recovered all 392 determinate current answers. Expanding on every disagreement withheld 112. All three still left 132/144 trials with an unsupported decision when the same source label was missing on both sides, and 38/48 when both missed the same link. These panels measure sensitivity to specific errors. Their relative frequencies in actual model responses are unknown.

### What two replies can establish

In the 384 different source-loss trials, **800 of 952 determinate current answers is the maximum safe coverage using only the two replies**. The [coverage test](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/stages/paired.rs) groups the trials by the first proposal and the second project relation. A decoder knows the fixed actions and the error regime, but receives no quotes, request IDs or other clues. It can issue a decision only if every history producing those replies supports it. Combining the reference readings in each group yields exactly those decisions. This use of the references is confined to the test.

For example, the first quote clears regular runs and the second clears freeze runs. One history allows all four project pairs. Another forbids only Rook followed by Rook. Remove the first Rook row from one reader and the second Rook column from the other. The resulting two replies are identical across histories. In the second history Rook cannot run both releases. In the first it might. A definitive “no” needs evidence that excludes the missing pair.

The 384 trials produce 288 distinct reply pairs. Of these, 232 admit one decision pattern, 38 admit two and 18 admit three, counting differences under any continuation in this edit language. The expanded merge matches the group's safe decisions on every continuation. For those last 18 pairs even one perfect yes-or-no reply cannot always identify the right pattern. These limits apply to the two replies and this fault panel. Reading the original wording again can supply information the replies lost.

```sh
cargo test --offline --locked -p compressllm-core --features bpe --example review coverage_ceiling_from_identical_replies
```

### Can the host reconstruct links from counts?

The [counted protocol](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/stages/counts.rs) asks how many distinct partners each label admits. Sort the second source's labels by decreasing count. For each first label with count *n*, take the first *n* partners. Accept only if the resulting counts match both sides exactly. In any solution that skips an earlier partner for a later one, some other row uses the earlier partner without the later one. Exchanging those two links gives another solution. Conversely, when all rows use prefixes, the longest row has to use every nonzero column. Removing that row and repeating forces the remaining links. Tests compare reconstruction against exhaustive enumeration of all 511 nonempty three-by-three tables.

Ambiguous or inconsistent counts fall back to ordinary staged review. Malformed counts withhold decisions. Counts alone resolved 30 of the 42 new histories. The 12 remaining histories include both “same” and “other” project rules, which have identical counts. A consistent error in both sets of counts can still force the wrong links.

| Clean reference strategy | Original requests | Original tokens | Paired requests | Paired tokens |
| --- | ---: | ---: | ---: | ---: |
| Joint only | 24 | 6,182 | 42 | 11,903 |
| Staged | 30 | 7,975 | 84 | 23,732 |
| Joint plus targeted check | 30 | 7,774 | 70 | 19,091 |
| Staged with counts | 30 | 8,275 | 54 | 15,575 |
| Joint plus conditional project check | 43 | 8,231 | 70 | 15,093 |

Totals add cl100k system and user content (`tokens`) to compact simulated JSON replies (`reference_reply_tokens`). They exclude schemas, chat formatting and reasoning. Counts saved 34.4% over staged review on the new panel and cost 3.8% more on the original panel, where they skipped no additional calls. The conditional prompt saved 20.9% over targeted review on the paired panel but asked 13 more questions on the original. Joint proposals remain the cheapest reference path. The paired panel specifies the reference links and derives decisions with the same verifier as the reader. These simulations measure consequences and payload sizes under stated assumptions. They provide no estimate of model accuracy, real latency or error frequency.

### Reproduce offline

```sh
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev paired
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev paired stages audit
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev paired counts audit
cargo test --offline --locked -p compressllm-core --features bpe --example review meaning
```

Drop `paired` from the audit commands for the original histories. Both panels also support `export`, `score`, `contrast` and the staged file workflow above. Substitute `counts` for `stages` to use first replies such as `{"s1":[{"code":"oak.reverse","n":1}],"s2":[{"code":"oak.cancel","n":1}]}`.

```sh
mkdir -p test_output
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev paired export > test_output/meaning-paired-dev.jsonl
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev paired targeted joint-replies.jsonl > test_output/checks.jsonl
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev paired targeted joint-replies.jsonl check-replies.jsonl
```

The last two commands require saved replies in the same ID and content format as the staged pilot. To compare all three conditional strategies, replace `targeted` with `conditional` in both commands and save the conditional replies separately. A targeted check returns the one-based positions of impossible pairs, for example `{"exclude":[1,3]}`. An empty list retains every candidate. Duplicate or invalid positions and malformed checks retain all candidates and increment `invalid_checks`. Empty or malformed joint proposals withhold decisions. No command sends requests.

## Reopening a clause or asking a multiple-choice question

The [follow-up experiment](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/stages/paired/resolve.rs) starts with two simulated replies on the 42 paired histories. It assumes the first reader got the two actions right and that their meanings are independent of who owns them. Either reader may lose one project, omit one link, invent one link or be correct. The first two replies can agree on a mistake. This broader error model makes more histories worth checking than the earlier omission-only comparison.

Given only the actions and the two reported relations, enumerate the compatible nonempty project relations. If no new answer can affect a decision, skip review. Otherwise compare three requests.

- `clause` shows the first sentence of each recovered message and requests both rows of the project relation. The templates place all linking language in these sentences.
- `menu` shows the same sentences and asks which of a listed subset of project pairs are possible. The host tests all 16 subsets, minimizing the number of pairs shown and then the number of choices. A projection must preserve the decisions available from the full answer on every continuation.
- `full_menu` uses the same multiple-choice question with both complete messages.

The guarded variants allow a follow-up to repeat either earlier interpretation regardless of the truth. An answer matching either report on the displayed pairs then supplies no new evidence. The host keeps every compatible interpretation. A fresh answer that yields the same decisions as keeping every possibility can share that response. This lets the planner skip checks that could never change a decision. Tests independently enumerate the answers and verify minimality within this question format. The result makes no claim about minimizing arbitrary text prompts.

| Different source losses, 384 trials | Follow-ups | Extra tokens with accurate replies | Current answers recovered out of 952 | Trials with unsupported decisions if the first reply repeats |
| --- | ---: | ---: | ---: | ---: |
| Keep all compatible interpretations | 0 | 0 | 800 | 0 |
| Complete messages with menu | 252 | 29,436 | 952 | 194 |
| Clauses with menu | 252 | 26,632 | 952 | 194 |
| Clauses with both project rows | 252 | 25,956 | 952 | 88 |
| Guarded menu | 156 | 17,692 | 952 | 0 |
| Guarded project rows | 156 | 15,876 | 952 | 0 |

The last column is a separate simulation. A repeated full relation can contradict the initial evidence even when its partial answer fits one menu option. When the guard saw a repeated reply it retained 800 current answers on this panel. In 48 shared link omissions the guard recovered all 100 determinate current answers with accurate replies and kept 80 on repetition. An unrelated new mistake can still pass the guard.

**The guard costs coverage when an earlier reader was right.** Even with an accurate follow-up it withheld 112 of 392 determinate answers when only one reader lost a source label. It withheld 56 of 126 on the clean controls. A genuine confirmation is indistinguishable from a repeated mistake under this assumption. These experiments leave the default reader unchanged.

Token totals charge each scheduled follow-up for cl100k system and user content plus the compact reference reply. They exclude the two initial reads, chat formatting, schemas and reasoning. The comparison assumes both initial replies are already available on every trial. It does not model wall time or natural error rates.

```sh
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev paired resolve
mkdir -p test_output
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev paired resolve export > test_output/meaning-resolve-dev.jsonl
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev paired resolve score replies.jsonl
```

The last command expects local replies for all 735 distinct follow-up prompts. The file format matches the earlier staged pilot. The first two replies remain synthetic even in saved scoring. Each distinct request receives one response across all panels. The two-row format matches the conditional reader above. Menus use one-based `{"pick":1}` or `{"pick":0}` to abstain. Invalid, declined and incompatible replies increment `unusable` and retain all compatible possibilities. No command performs inference.

## When the action depends on the project pair

Consider four equally possible project pairs. One instruction says to allow normal releases when the project stays the same and hold them when it changes. Another reverses those assignments. Both name each project equally often, report every project pair once and give each project one allow and one hold on each side. Even the exact counts for **every pair of variables** lose which action belongs to which ordered pair. The missing fact is the association among all three.

The [binding experiment](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/stages/paired/binding.rs) enumerates the 16 supported first actions, 120 unordered pairs of different second actions and 16 binary assignments of those actions to four project pairs. It assumes the action vocabulary and all pairwise counts are accurate. It lists every assignment that fits the counts. If two assignments can produce different decisions, the host recovers the quoted table through the archive and checks one row on which the assignments differ. Each table contains one explicit row per project pair in a controlled format. Unknown, missing or duplicated rows cannot choose an assignment.

| Second actions | Histories | Ambiguous from counts | Source checks | Histories with a decision difference after checking |
| --- | ---: | ---: | ---: | ---: |
| Same assignments, different transaction grouping | 1,024 | 128 | 34 | 0 |
| Other action pairs | 29,696 | 3,712 | 1,910 | 0 |
| Total | 30,720 | 3,840 | 1,944 | 0 |

The 30,720 entries are parameter combinations. Constant tables can repeat across choices of unused action. Among the 3,840 ambiguous entries, 1,896 needed no lookup because both interpretations produce identical decisions under every allowed continuation. For the other 1,944 entries, **one verified branch was sufficient**. Always keeping both interpretations would have changed decisions on 1,086 histories and withheld 408 current answers. Guessing the opposite binding produced an unsupported decision on 1,086 histories. All 34 consequential grouping cases agreed on the current questions. Cancellation exposed 28, and six required another continuation.

A row check reads the complete eligible second message after archive recovery. The second quotes totaled 75,312 cl100k tokens across those 1,944 checks. This excludes the first message and archive overhead. The result depends on accurate counts and literal table rows. Free-form prose, corrupted counts and larger action spaces remain open.

```sh
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev paired binding
cargo test --offline --locked -p compressllm-core --features bpe --example review stages::paired
```

## Minimum evidence for a decision

The [repair experiment](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/stages/paired/binding/repair.rs) asks how little source text a reader needs to reproduce the decisions supported by all eligible evidence. The host can inspect eligible messages locally. The reader gets a new JSON packet and treats every omitted clause as unknown. No summary counts, trial labels or decisions go into that packet.

```sh
cargo run --offline --locked -p compressllm-core --features bpe --example review -- meaning dev paired repair
cargo test --offline --locked -p compressllm-core --features bpe --example review binding::repair
```

### Revisions and missing evidence

Each original note gives four conditional rules, one for each ordered project pair. Its last sentence names the rule that the next message replaces. That message begins “Leave the schedule as written.” A later exception gives the actual replacement. The new instruction can agree with the previous one or reverse it. Both variants run through archive recovery after a snapshot restart.

The visible panel includes both messages. In the hidden panel padding puts the replacement outside the eligibility limit. The harness checks that opposite replacements yield identical recovered evidence. The reader keeps both possibilities for that rule. Restoring the superseded rule would make 320 unsupported current decisions in this panel.

Each panel has 4,096 combinations of 16 first actions, two kinds of second action, 16 original tables, four replacement scopes and two replacement values. The two kinds are allowing or holding a regular release, and approving both releases together or separately. The study assumes a known action vocabulary, a trusted first action, explicit replacement scope and a closed sentence grammar.

### What to retain

The host enumerates the 16 possible active tables and checks decision equivalence under all allowed future edits. One approach separates the actual table from every table with different decisions. A smaller packet can suffice. Suppose the complete evidence leaves a question open. An alternative that would answer it definitively can remain possible, since the original interpretation still keeps the question open. The only alternatives the packet must rule out are those that would withdraw an answer supported by the actual evidence.

The [selector](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/stages/paired/binding/repair/plan.rs) finds the cheapest subset of active clauses that excludes every such alternative. An alternative is excluded if at least one shown clause contradicts it. This works because each decision requires unanimity and applying an edit distributes over the union of readings. The test independently rebuilds each possible subset, including when a rule is inaccessible, and checks minimum cost. Cost here is the sum of cl100k token counts for complete selected sentences, with ties broken by fewer sentences. This optimum applies to the four candidate clauses and that cost function.

| Recovered evidence | Full JSON tokens | Selected JSON tokens | Reduction | Supported current answers in both | Unsupported in either |
| --- | ---: | ---: | ---: | ---: | ---: |
| Both messages | 478,208 | 167,296 | 65.0% | 6,592 | 0 |
| Replacement inaccessible | 369,664 | 152,480 | 58.8% | 5,952 | 0 |

A [separate decoder](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/stages/paired/binding/repair/packet.rs) reads both serialized forms. Full packets include the first action, allowed alternatives and two ordered messages, using null for an inaccessible message. Selected packets include the same action metadata, the replacement scope and verbatim sentences with their source positions. The decoder reconstructs all assignments consistent with those sentences. It has no access to the selector. The audit checks that its resulting states match the intended reconstruction and that every current and future decision matches full eligible review. Both views withheld the same 640 determinate current answers when the replacement was inaccessible.

The JSON figures include packet structure and metadata. They exclude the shared grammar, chat formatting, host lookups and inference. The host still recovers the eligible quotes. These figures measure reader payload size on synthetic histories. The minimum applies to sentence content, and serialized size is measured afterward. Local source positions are meaningful only within the recovered pair.

### What to trust in a summary

The audit also simulates readers that must choose clauses before seeing the text. It perturbs the original counts before applying the replacement. Each panel includes eight single count substitutions per history, four single branch flips before counting, and six double flips. These are repeated interventions on the same histories.

| Policy | Visible clean clause tokens | Unsupported trials after one branch flip /16,384 | Unsupported trials after two flips /24,576 |
| --- | ---: | ---: | ---: |
| Trust internally consistent counts | 55,296 | 1,828 | 4,720 |
| Assume at most one fault, fixed set | 84,544 | 0 | 384 |
| Assume at most one fault, adaptive reads | 72,616 | 0 | 1,468 |
| Use counts only to prioritize reads | 74,384 | 0 | 0 |
| Ignore counts, adaptive reads | 76,544 | 0 | 0 |
| Host selects clauses after full eligible recovery | 35,328 | 0 | 0 |

Unsupported trials count any unsupported current or future answer. A single wrong scalar contradicts the totals, so the trust policy falls back to the full view. A wrong branch can produce internally consistent counts. Even in the clean panel, trusting the counts withheld 104 current answers because some links were unresolved.

The fixed set minimizes total clause tokens under equal weight per compatible observable table. The adaptive tree selects the next clause after each answer and may stop when all remaining tables support equivalent decisions. It stays within the fixed set's cost for every table in its assumed domain. The one-fault policies allow either one incorrect count or one incorrect branch. Two flips can violate that assumption without a visible contradiction. The hint policy prioritizes likely tables while retaining every table for correctness. Ignoring counts entirely cost only 2,160 more tokens across the visible clean panel and was cheaper than using hints after two flips.

The output separates sentence content (`tokens`) from serialized packets (`packets`). Reads count clauses for selective strategies and one complete view for full review. The `stale` control reuses the old table without a new read. In hidden panels `errors` includes necessary abstentions relative to the inaccessible truth. The appropriate reference for preservation is the full eligible view. These results leave production compaction unchanged.

## Recovering correction scope from the source

The [reference study](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/stages/paired/binding/repair/references.rs) drops the trusted correction index. The [audit](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/stages/paired/binding/repair/references/audit.rs) asks three different questions. Can the reader still decide what to do? Can it handle a correction to the original interpretation? Can it say which instruction applies to a particular ordered pair of projects?

```sh
cargo run --release --offline --locked -p compressllm-core --features bpe --example review -- meaning dev paired references
cargo test --offline --locked -p compressllm-core --features bpe --example review references
cargo test --release --offline --locked -p compressllm-core --features bpe --example review every_serialized_subset -- --ignored
```

### What the reader knows

The first quote contains four rules followed by a sentence such as “Consider Rook followed by Rook first and Rook followed by Oak second.” The next quote refers to the former case, the latter case or “that one”. A final sentence applies the exception, withdraws it or marks it as an example. A distractor mentions an unrelated project pair after the two candidates. The grammar restricts “that one” to the two candidates and leaves both possible.

The JSON contains the first action, two possible second actions and two ordered arrays of verbatim sentences. It carries no inferred target, source ID, answer, summary or selection mask. The reader rejects unknown clauses, duplicates, wrong turns and reversed sentence order. Missing evidence leaves all compatible readings open. In particular, omitting the sentence that names the candidates admits all four project pairs. Omitting the final sentence permits both application and withdrawal.

Each visible condition covers 16 first actions, two action vocabularies, 16 original tables, all 12 ordered choices of two distinct candidates and two replacement values. Six conditions give 73,728 histories. Another 24,576 histories put the second quote outside the archive's recovery limit. Both target positions and both replacement values yield byte-identical recovered quotes after restart. The full eligible reader withheld 6,592 current answers in that panel. It matched the union of all four compatible histories.

### Which decisions survive

All comparisons include the verifier's allowed future edits. The study separately simulates three instructions that reinterpret the original pair *before* those edits. Apply the exception to the former case, apply it to the latter case, or withdraw it. These are independent interventions on each history. The reader does not have to parse a new user message.

| Packet | Total cl100k tokens across 98,304 histories | Reduction | Histories losing a decision under at least one reinterpretation |
| --- | ---: | ---: | ---: |
| Full eligible sentences | 10,266,624 | — | 0 |
| Snapshot | 3,104,792 | 69.8% | 25,768 |
| Reusable for decisions | 3,705,952 | 63.9% | 0 |
| Preserve all possible actions | 9,853,440 | 4.0% | 0 |

Both decision selectors retained all 149,968 supported current answers. The snapshot lost decisions on 44,800 of 294,912 reinterpretations, including 42,186 missed current answers. It never invented an answer. The reusable packet cost an additional 6.12 tokens per history on average.

On the 73,728 visible histories, assigning the exception to the last mentioned project pair yielded unsupported decisions in 5,664 histories. Omitting the candidate sentence and keeping every possible target instead lost 7,184 current answers. Omitting the directive lost 11,536 and omitting the final sentence lost 4,800. Each omission was tested independently. The reported sentence counts describe the cheapest snapshot. A sentence can reduce total packet size by making several other clauses unnecessary.

### What decision preservation misses

In 96,864 histories, the reusable packet admitted an extra action for at least one project pair in the original or a revised reading. For example, suppose every original instruction says hold and a withdrawn exception says clear. If the exception returns, knowing which pair it affects can protect the other project. The affected project's decision may already be uncertain even with full evidence. The selector can then omit the word “clear” while preserving all tested decisions.

To measure that loss, ask which action applies to each ordered project pair under the original reading. Across 393,216 questions, the full reader could settle 331,776. The reusable decision packet could settle only 58,656 of those (17.7%). The remaining 61,440 questions that full evidence left open reflect genuine ambiguity or ineligible evidence.

When the host knows the requested pair, it can require the exact action set for that pair under every reinterpretation alongside the reusable decision constraints. This recovered all 331,776 determinate answers and kept all 61,440 open questions unresolved. Across four separate requests per history, the new packets used 23,750,216 tokens, 42.2% fewer than sending the full packet for every request. The average was 60.4 tokens per request. That figure charges a fresh packet each time. It assumes access to the eligible quotes at selection time and excludes the query itself. A single reusable full packet may be cheaper across multiple questions in one context.

### How the minimum is checked

There are eight possible readings per interpretation, one for each ordered project pair and second action. The selector tests which additional readings would withdraw a supported decision under any allowed future edit. It can check additions individually because the verifier requires unanimity and edits distribute over the union of readings. To retain an exact action set, it also forbids every additional reading for the requested pair or pairs.

The selector tries at most eight subsets of the candidate sentence, directive and final sentence. For each subset, it initially hides all four original rules. If this allows a forbidden reading, only the original rule for that pair can exclude it. The selector adds all such rules, discards candidates that still fail and prices the surviving JSON packets with cl100k. Ties favor fewer sentences and then the lower selection mask. The unrelated example can never remove a forbidden reading in this grammar.

The [exhaustive test](../crates/compressllm-core/examples/review/window/amend/implicit/ambiguity/semantics/meaning/stages/paired/binding/repair/references/audit/tests.rs) independently decodes every distinct packet and checks 11,796,480 subsets across the histories. It verifies that adding a sentence never lowers the measured token count here and that the selector finds a minimum for all seven objectives, including the four individual pair queries. The test is opt-in because it tokenizes the complete search space. The command above runs it in release mode.

The minimum applies to these verbatim sentences, JSON format, grammar and tokenizer. The host has the eligible text and a trusted first action and action vocabulary. The packet assumes the same grammar at the reader. Counts exclude archive reads, the shared grammar, chat formatting and inference. Exact action sets preserve each interpretation separately. They do not reconstruct wording or correlations across multiple revisions. These controlled development results leave production behavior unchanged.
