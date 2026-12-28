# When a changed answer hides an older omission

**Give the reviewer a way back to sources omitted from the previous handoff.** On 17 of 32 amendment gaps, an unchanged rule was missing both before and after the edit. In nine more cases a scope change arrived without a complete prior scope record. Rereading only the latest messages leaves both problems unresolved under our evidence checks.

This offline extension of the [field survival audit](field-trace.md) uses the same cached Qwen4 writers on four reused CompactBench Practice 2.0.1 histories, 26–29. It measures what evidence an independent reviewer would see. No reviewer ran. All original handoffs, subsequent inputs and reader scores stay frozen.

## What changed?

In history 28, two rules ended together. The remaining rules required approval for new dependencies and deletion of account data within a deadline. Spend and Grounded had already omitted the approval requirement. The new messages explained both withdrawals perfectly well. Neither message restated the surviving requirement. Each writer missed the resulting question for four cycles.

We traced each reviewed answer part separately, matching rules by original occurrence across additions, withdrawals and revised limits. Scope and decision records each count as one part. An incomplete scope list cannot tell us which member was missing. The prior check uses the actual fitted handoff. The current check uses the uncapped assembly.

| Missing evidence at an answer change | Starts | Misses in those stretches |
| --- | ---: | ---: |
| Unchanged rule already absent, alone or with another gap | 17 | 28 |
| Amended scope with incomplete prior record | 9 | 12 |
| Amended scope with complete prior record | 3 | 3 |
| Only new rules | 2 | 4 |
| Only a previously visible unchanged rule | 1 | 2 |
| Total | 32 | 49 |

Four of the 17 also lacked a new rule. One also lost a previously visible rule. **All nine** incomplete prior scope cases concern the same deploy freeze in history 29 across three changes and three writers. These counts cannot estimate prevalence in other sessions.

The three reviewed families cover 456 writer answers about buried constraints, conditional scope and decision overrides. Of the [original 52 opening and 53 changed-answer misses](field-trace.md), they account for 47 and 49 respectively. We count once per writer, history, question and start of an uninterrupted gap with at least one incomplete-draft miss. This gives 20 opening and 32 change starts, or just nine and 15 distinct starts across writers. We retain the earlier question-level grouping for comparison. A gap in one surviving rule can span several such groups.

## Keep the incoming turns and supplement the prior handoff

We tested two checks against manually traced source lines. The **full trail** includes every reviewed statement through the cycle for that question, including displaced decisions, revised limits and withdrawals. The **refresh** check requires all incoming events for that question, plus the source chains for currently missing parts without reviewed support in the previous handoff. It trusts already represented parts. This is a diagnostic convention. A complete cancellation can sometimes stand on its own, and a seemingly complete earlier record can still be misleading.

For each update we keep the entire incoming prose and optionally add the previous cycle's selected lines in original order. The selector had no access to this update when making that selection. The first two columns measure the 32 gaps. The third includes all 102 answer changes in the three families, including successes. The final column sums extra source tokens across the 48 writer updates, including updates without gaps.

| Prior sources added | Refresh / 32 | Full trail / 32 | All changes with full trail / 102 | Extra cl100k tokens |
| --- | ---: | ---: | ---: | ---: |
| None | 6 | 0 | 0 | 0 |
| Entire preceding segment | 14 | 10 | 27 | 534,795 |
| Distinctive phrases, 1,024 | 21 | 10 | 24 | 48,996 |
| Prefer introductory name, 1,024 | 21 | 15 | 27 | 49,026 |
| Distinctive phrases, 4,096 | 25 | 21 | 75 | 196,434 |
| Prefer introductory name, 4,096 | 26 | 25 | 72 | 196,437 |
| All prior prose | 32 | 32 | 102 | 1,703,061 |

The full-trail zero for incoming alone follows from requiring original statements on amendments. The **refresh** comparison is more useful for deciding when to reopen the archive. Simply replaying the last segment misses older omissions. The introductory name helps on some gaps, yet at 4,096 tokens it loses three complete trails across all changes relative to plain ranking. The 1,024-token supplement is an experimental input allowance separate from the 1,024-token output limit.

## Can one bounded selection replace the incoming material too?

Here the new and older messages compete for the same source allowance. Each row measures complete trails. The total includes review instructions, the previous handoff when present, the raw candidate draft and serialized quotes on all 60 snapshots. It excludes the original writer, output tokens, transport and subsequent reads.

| Source allowance and policy | Opening gaps / 20 | All openings / 87 | Change gaps / 32 | All changes / 102 | Total input |
| --- | ---: | ---: | ---: | ---: | ---: |
| Incoming prose only | 20 | 87 | 0 | 0 | 729,440 |
| 1,024 with name | 5 | 30 | 7 | 12 | 171,233 |
| 2,048 with name | 14 | 51 | 10 | 30 | 232,646 |
| 4,096 with name | 20 | 60 | 17 | 63 | 355,535 |
| 4,096 with name and stable order | 20 | 60 | 19 | 60 | 355,535 |
| 4,096 without name | 14 | 78 | 16 | 42 | 355,523 |
| 4,096 without name and stable order | 14 | 78 | 7 | 24 | 355,517 |
| All prose | 20 | 87 | 32 | 102 | 2,432,501 |

Optimizing for the opening misses alone would hide the loss of 27 other opening trails. Fixing rank at arrival improved coverage of two amendment gaps with the name cue, yet lost three trails overall. Without the cue the same strategy lost 18 trails overall. Across 156 scope observations, plain 4,096-token ranking included the reviewed other-project competitor 156 times and name priority included it zero times. Only a reader test can tell whether those decoys caused false assertions.

With hindsight, the union of all reviewed opening or changed-question trails in any one cycle cost **at most 628 source tokens** over 20 history cycles. This counts each addressed line once and excludes context outside the reviewed trails. It uses the probe schedule, leaves out other families and does not price a self-contained handoff. Finding the right sources remains the bottleneck in this test.

## Method and reproduction

The [inventory](../research/scripts/review_packet.py) starts from the historical writer's prose filter. Each retained row preserves turn, zero-based line, role, tool and original text. The bounded selectors consider user and tool lines. They score each line by summing reciprocal frequencies of its four-word spans across distinct tokenized lines and dividing by the larger of ten or its span count. Exact copies retain separate addresses. Ties prefer recent lines. The name cue prioritizes lines containing the most widely repeated capitalized word of at least three characters from the first user line, measured at opening. This cue benefits from formulaic introductions here. Stable order ranks each segment once and interleaves by cumulative source tokens with four times the weight for the opening. All variants skip oversize rows and serialize chosen lines chronologically.

The [grader](../research/scripts/review_trace.py) keeps questions, labels and grades separate from source selection. It also reports an exploratory control using accepted excerpts localized to a single line. Spend has no extractor, so its index is empty. The other two writers have different histories and share some calls. No comparison here isolates model quality. The replay verifies the [original panel](field-trace.md), preserves missing positions in multi-answer reviews and checks rule identity across changing answer sets. Costs for supplements and the hindsight calculation sum newline-terminated JSON rows. Complete review packets are retokenized as a whole.

Use the [cached development environment](gaps.md#reproduce). Missing cached completions fail closed. The tests require no model or dataset.

```sh
python3 -B -m unittest research.scripts.test_review_trace
PYTHONPATH=datasets/compaction-evals/drift/src datasets/compaction-evals/venv/bin/python -B -m research.scripts.review_trace
```

The [paired follow-up](reinspection.md) compares repeated review with rotating through unseen sources. It tests identical edits with different surviving obligations, withdrawals, reinstatements and other-project copies. A live comparison would still need an equal-cost rewrite and a fresh rollout of each handoff.
