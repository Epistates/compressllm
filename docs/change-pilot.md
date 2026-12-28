# Can a second read prevent an incorrect withdrawal?

**Prepared offline. No model has answered these requests.** The [pilot](../research/scripts/change_pilot.py) compares five ways to interpret a change and independently tests the [reversible table layout](rewrite.md). It uses cached Qwen4 artifacts from CompactBench Practice 26–29. The 392 rule requests and 44 table requests are frozen and scored separately.

The most useful candidate to test is a joint read followed by a draft-only check **whenever the first response proposes a full withdrawal**. Checking only when deleting a row misses a distinct error. A reader can assert that a rule ended even when the draft says nothing about it.

## What the simulations establish

The simulation starts with the reviewed answers and injects one error while keeping other changes in the same handoff correct. These are adversarial counts, with no estimated probabilities. The cost columns use perfect replies. They count unique requests and cl100k tokens in their system and user messages, excluding schema, transport and output.

| Strategy | Requests | Input tokens | Unrelated rows removed in 318 wrong-row tests | False endings accepted in 56 wrong-effect tests |
| --- | ---: | ---: | ---: | ---: |
| Joint read | 104 | 61,690 | 302 | 56 |
| Repeat joint read with reversed row order | 208 | 123,380 | 0 | 0 |
| Separate prior and draft reads | 184 | 75,997 | 302 | 0 |
| Joint, check proposed row deletions | 117 | 66,685 | 0 | 24 |
| Joint, check every proposed full withdrawal | 152 | 79,918 | 0 | 0 |

- **Wrong row.** For each of 36 historical withdrawal observations substitute every other draft row ID, including absence when the correct row is present. Apply the resulting changes with the same collision and 1,024-token checks as the original experiment. One draft read in the split strategy leaves its row choice unchecked. Repeating the joint read or checking every proposed ending detects all 318 isolated mistakes, but withholding the edit still leaves 78 stale assertions across the trials. Detection does not recover the right edit.
- **Wrong effect.** For all 56 cases whose correct effect differs from a full withdrawal, force the first interpretation to say the rule ended, retaining the correct row choices. Count accepted proposals before fitting. In 24 cases there is no matching draft row to delete.
- **Shared errors.** When every consulted response repeats the same mistake, every strategy accepts all 56 false endings and removes an unrelated row in 302 of 318 wrong-row tests. Agreement checks offer no protection in this scenario. With a perfect oracle all five strategies reproduce 26/26 reviewed handoffs.

The conditional strategies were added after examining the isolated errors. The simulations test the scorer and expose failure modes. Actual error correlation and how often verification would run remain unknown.

The [evidence experiment](evidence.md) removes the proposed edit from the rendering path. All 28 historical snapshots retained every reviewed ticket and draft row, including nine stale assertions. The harder problem was recovering the previous rule after a reversal.

## Rule protocol

The six full withdrawals and two partial releases in the [ticket audit](obligations.md) provide eight distinct sources. For each writer the panel includes all eight changes at arrival and twelve later observations of the full withdrawals. The prior block always comes from immediately before the original change. The draft block comes from the evaluated cycle. These are the RULE sections of two historical handoffs, with no access to reader answers. Source selection is supplied by the review. The pilot does not measure discovery of a missing source.

The 16 arrival observations each have four synthetic controls. One owner rejects the ticket as a quotation. Two controls present the same pair of decisions in opposite chronological order, restoring prior coverage or reapplying the ticket. In the last control the change depends on a vote whose result is missing. The exercise treats a ticket as operative unless countermanded. That convention belongs only to the fixture. The lists stay fixed across these controls and may be stale. Repeated observations are correlated.

Every rule request asks for a disposition, the member name for a partial release and an ID for the rule in each supplied list. IDs are assigned independently of the answer. Zero means absent and −1 indicates uncertainty about the match. A rule can have the same subject and a different scope. Invalid answers, an ambiguous row or disagreement on any shared field withhold the edit. Joint reads see both lists. Split reads each see the same ordered events and one list. Conditional checks reuse the draft-only request. The reversed joint control reverses list display order while retaining IDs and event chronology.

Score exact answers by variant, both members of each order pair, false endings, wrong deletions and missed withdrawals. Score the historical handoffs separately. Only accepted full withdrawals alter a snapshot in the simulation. A correct partial release requires the right member and row identities for semantic credit. No partial rewrite is executed. The 26-handoff measure checks final withdrawal addresses and edited draft rows. A wrong prior-row prediction can therefore fail semantic scoring even if the final handoff happens to be correct.

## Table protocol

For each of the 22 snapshots requiring a layout change, apply only the selected column defaults to the original unmodified handoff. Expansion must recover its exact bytes and both versions must fit 1,024 tokens. The reader transcribes column two of PEOPLE and WORK in order. Input costs are 23,621 tokens with explicit fields and 22,651 with defaults across all pairs.

Track correct-to-wrong and wrong-to-correct changes separately on 342 inherited cells, 66 explicit exceptions and 180 cells in unaffected tables. Incorrect array length invalidates that table's cells because positions cannot be aligned reliably. The other table can still receive cell credit. Also report whole-snapshot accuracy. Perfect simulated replies recover all 588 cells. This is a transcription test with an explicit hint to honor defaults. It cannot establish general task accuracy.

## Reproduce offline

Use the [local cache and historical writer revision](gaps.md). These commands do not call a model. The script verifies a fingerprint including hidden labels and the request schedule before exporting or scoring.

```sh
python3 -B -m unittest discover -s scripts
export PYTHONPATH=datasets/compaction-evals/drift/src
datasets/compaction-evals/venv/bin/python -B -m research.scripts.change_pilot rules --simulate
datasets/compaction-evals/venv/bin/python -B -m research.scripts.change_pilot tables --simulate
datasets/compaction-evals/venv/bin/python -B -m research.scripts.change_pilot rules --export | shasum -a 256
datasets/compaction-evals/venv/bin/python -B -m research.scripts.change_pilot tables --export | shasum -a 256
```

The rule export hashes to `dce870b751a82fcc6bdf897e6dc70e6c9c20b70ce4a7bdefb5a6bc7a3e09f169`. The table export hashes to `eb985ee17dca50cffd44f906a8396f359c32d3b72743a60a32c17df07cd21219`. Keep both local. Each JSONL record contains an opaque ID, messages and a response schema. The schema necessarily reveals which lists are available. Writer, grouping, condition labels and answer keys stay private.

Inference remains paused. After explicit authorization, use an isolated conversation per unique request and retain the raw replies. Each panel's `--score replies.jsonl` requires one record per exported ID with fields `id` and `response`. Use the parsed model object as the response, or null for an unusable reply. Missing, duplicate and unknown IDs stop scoring. Invalid responses count against the method. Repeated requests share a reply. Strategy costs depend on the replies and exclude prompts a strategy never consulted.
