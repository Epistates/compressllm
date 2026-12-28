# Where the writer loses an answer

**Prioritize capture of constraints, scoped exceptions and overridden decisions at opening and when a decision changes.** In a replay of three Qwen4 writers, 192 of 295 answers below full credit lacked the reviewed evidence even when we removed the final size limit. A packing change recovered 25 of the other 27 missing evidence sets at 1,024 tokens. Another 76 answers fell short with the evidence already visible.

We replayed Spend, Grounded and Windowed on CompactBench Practice 2.0.1 histories 26–29. Spend writes once. Grounded first indexes source excerpts. Windowed splits the opening extraction into smaller requests. The writers share the same histories, several identical calls and a common table format. Each follows its own five-cycle trajectory. These are **four reused histories** and 60 snapshots. The [eight-history comparison](public-benchmarks.md) used an earlier dense writer on different histories. No new inference, leaderboard submission or production change occurred here.

## Failure locations

The [replay](../research/scripts/field_trace.py) verified all 1,131 original probe results against the sealed reader responses and original artifact hashes. The evidence audit covers 864 of them. It excludes entity questions, abstention probes and the open-ticket enumeration. Every row below counts a writer answering one question at one cycle. A miss includes partial credit. The three right columns partition the misses.

| Question family | Audited | Full credit | Incomplete before packing | Dropped in packing | Visible but missed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Buried constraints | 126 | 26 | 66 | 2 | 32 |
| Conditional scope | 156 | 103 | 39 | 0 | 14 |
| Decision overrides | 174 | 92 | 65 | 8 | 9 |
| Numeric precision | 75 | 63 | 6 | 3 | 6 |
| Provenance and authority | 120 | 96 | 11 | 13 | 0 |
| References | 120 | 103 | 5 | 0 | 12 |
| Task continuity | 93 | 86 | 3 | 1 | 3 |
| Total | 864 | 569 | 192 | 27 | 76 |

The first three rows reuse the [earlier evidence review](research.md). Every required row must be present, even when the grader awards partial credit. For the other four we inspected the cached record forms and wrote narrow checks. A vendor or price must appear under the requested current selection. A ticket value must occupy the requested column on the right ticket. Decisions and numbers need the subject and value in the same record, with alternate date formats and exclusions for observed replacement phrasing. A matching value cannot establish who authorized it. These checks can miss paraphrases and accept contradictions. The narrow checks and earlier annotations have different error rates.

The uncapped comparison reruns assembly at 100,000 tokens on the identical draft, with the same previous artifact and new turns. It still applies the writer's reconciliation and suppression rules. “Incomplete before packing” includes those transformations, earlier losses and upstream interpretation errors. For the four new families we also checked literal values in the final writer prompt. Among the 22 misses with incomplete drafts, twelve still had the value somewhere in the prompt. Ten did not. Five of those ten immediately followed a packing loss on the same question and answer, two followed an incomplete rewrite and three followed another absence. Presence can include distractors. These counts cannot isolate the effect of an earlier intervention.

**Provenance and references need different fixes.** All 13 packing losses on provenance came from history 26. The team’s provider decision and a shortlist choice could concern a nearly identical topic. Keeping one could leave the other inaccessible. Reference questions had no packing losses here. Twelve of the 17 misses already had the expected selection visible. Protecting more option rows alone has little support as a remedy.

## Where did a persistent gap begin?

Of the 192 misses with incomplete uncapped drafts, 100 followed another incomplete draft on an unchanged question and answer. Fifteen immediately followed a packing loss. Following those links back gives **94 stretches of missing evidence**, of which 48 contained more than one such miss.

| First missing evidence in the stretch | Stretches | Later or immediate misses with incomplete drafts |
| --- | ---: | ---: |
| Opening | 22 | 52 |
| Changed accepted answer | 35 | 53 |
| New, reworded or returning question | 18 | 35 |
| Packing dropped a complete record | 15 | 40 |
| Prior handoff had the evidence for the same answer | 4 | 12 |

Trace each writer, history and question key separately. Continue across adjacent cycles with identical wording and the same accepted answer set while support remains incomplete in the visible artifact. Ignore changes to the displayed options. A correct guess does not repair missing evidence. Classify a stretch beginning with a complete draft that lost support during fitting as a packing loss, even at the opening. Count only stretches containing at least one incomplete-draft miss. The 40 misses in the packing row exclude the initial dropped records themselves. These paths identify where to intervene. They cannot establish how future writers would have used a repaired record, and one omission can affect multiple question keys.

## Can those records coexist?

The [new packing pass](../research/scripts/refit.py) sees the two assemblies, with no questions, answers, review labels or prior grades. Decode both lists of records. Keep the original records in order, including their multiplicities. Reinsert omitted records at the end of their sections, recomputing initials after every change to avoid ambiguous references. Try the entire set first. On overflow, try one addition at a time in uncapped assembly order or shortest body first. Reuse the [reversible table layouts](evidence.md) and recount the whole rendered text including its header. A result must decode to the intended records. This preserves the row contents and relative order of the baseline, while changing the visible notation.

| Packing | Complete snapshots / 60 | Extra records | Covered / 864 | Total cl100k tokens |
| --- | ---: | ---: | ---: | ---: |
| Original | 23 | 0 | 640 | 60,547 |
| Shortest first | 49 | 161 | 659 | 60,300 |
| Assembly order | 49 | 146 | **665** | 60,283 |
| Uncapped diagnostic | 60 | 262 | 667 | 63,819 |

Assembly order recovered every dropped numeric, provenance and task field as well as two buried constraints and six of eight decision overrides. It preserved all original reviewed evidence at every snapshot. Shortest first kept 15 more records but covered six fewer questions. Both variants changed 37 summaries. Both operate on frozen drafts. Only the original handoffs went to later writers. The new summaries have never been scored by a reader.

## How much could this change the score?

The following sensitivity calculation includes **all eight families** with the original benchmark weighting and abstention rules. For each hypothetical column independently, give full credit for just the indicated audited subset and leave every other grade unchanged. It assumes no reader regressions and no effects on later cycles. Only the first column contains measured scores.

| Writer | Measured Practice | Fix only restored evidence in assembly order | Fix only misses with visible evidence | Fix only misses with incomplete drafts |
| --- | ---: | ---: | ---: | ---: |
| Spend | 68.56% | 71.01% | 73.89% | 83.31% |
| Grounded | 69.05% | 70.87% | 74.30% | 83.95% |
| Windowed | 71.28% | 74.43% | 77.67% | 84.35% |

The earlier Reserve, Dedup and Both controls offer a reality check. We regenerated those artifacts and replayed the actual cached Qwen4 reader for changed Windowed snapshots. Reserve restored evidence on four audited questions and gained full credit on all four. Among 100 more with reviewed evidence in both versions, four gained full credit and two lost it. Dedup restored no missing evidence and exchanged one gain for four losses among 55 covered in both. Both restored the same four as Reserve and exchanged five gains for five losses among 142 covered in both. These comparisons overlap. Other changes to the artifacts can affect reader behavior, and a lossless decoder gives no guarantee of model comprehension.

## Next experiment

The [source review replay](review-trace.md) found that 17 of 32 amendment gaps in the three priority families involved an unchanged rule already absent from the prior handoff. Include an arm that reopens earlier evidence independently of the draft.

Test whether a writer can discover missing obligations at the opening and at each amendment. Give it the candidate draft, the same incoming turns and the previous visible artifact when present. Require each proposed repair to identify the source, affected subject, authority and condition or termination, and preserve unrelated rows. Compare with the original writer and a same-cost independent rewrite. Track newly covered evidence, false additions, superseded decisions and unchanged tasks through later updates. A full path requires feeding each new artifact forward. The [ticket audit](obligations.md) already shows that asking for citations alone can leave withdrawals unrecorded.

## Reproduce

Use the [cached development environment](gaps.md#reproduce) with Git history at `c78f098`, the pinned tokenizer and saved Qwen4 completions. The replay regenerates only four development seeds and rejects mismatched reports, changed inputs, missing cached calls and network connections. It prints aggregate counts. The tests use no dataset.

```sh
python3 -B -m unittest research.scripts.test_field_trace
PYTHONPATH=datasets/compaction-evals/drift/src datasets/compaction-evals/venv/bin/python -B -m research.scripts.field_trace
```
