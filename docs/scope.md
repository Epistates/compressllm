# When a reader adds the wrong components

**All 24 extra selections from summaries with an exact target list appeared on another rule's active list.** The pattern extends beyond the [original seven errors](gaps.md). One component accounts for 17 extras and option D accounts for 17. These overlap. We cannot tell whether changing the representation would help from the saved replies alone.

## Evidence and answers

We replayed all 52 conditional scope questions from CompactBench Practice 2.0.1 histories 26–29. Opening, Schema, Grouped, Template, Grounded, Windowed and Spend used the same local Qwen4 model and 1,024-token artifact budget. There were 140 artifacts across five cycles, 128 distinct texts. We checked each artifact hash and the upstream score record for every cached reader answer. We collapsed identical summaries for the same history, cycle and question across writers, requiring identical answers. That left 328 of 364 observations. All had valid replies.

| Question | Evidence in summary | Full credit |
| --- | --- | ---: |
| Membership | Exact target list | 118/143 |
| Membership | Missing, different or multiple lists | 0/43 |
| Withdrawal | Explicit termination | 21/26 |
| Withdrawal | Silent | 5/40 |
| Withdrawal | Still listed | 0/4 |
| End date | Date in active target line | 60/63 |
| End date | Date missing | 0/9 |

Across all 186 membership answers the reader added 91 components and omitted 88. With an exact list, that fell to 24 extras and six omissions across 25 wrong answers. Extra selections and missed members can coexist. Of 68 failed membership answers, **43 already lacked a single exact list**. Preserving the list and recording withdrawals explicitly remain the first priorities.

The [audit](../research/scripts/scope.py) classifies all artifacts before reading selections. We reviewed the wording used by these writers and encoded a small set of literal patterns for six rules. The 18 component names come from the union of membership options. Exact means one positive target list matching the accepted member set with no conflicting exclusions or unqualified termination. An active list is one presented as active in the summary. It may itself be stale. Date presence checks the requested literal in common formats and does not establish uniqueness.

The audit reproduced 196 prior positive-support judgments before counting answers. These cover all 52 questions for three writers and ten gap occurrences for four others. They check whether the required evidence was present. No independent annotation validates the roles of incorrect options.

These rules use benchmark knowledge for diagnosis only. The initial history 29 finding was already known. Paraphrases, qualifiers and lines containing several rules could be misclassified. The counts measure full credit on a reused development panel with correlated observations. They cannot establish a public score or a causal effect.

## What else could explain the extras?

For the 143 exact lists we labeled every incorrect option once, checking explicit target evidence first. The denominator counts all opportunities to select each type of distractor.

| Where the option appeared | Selected / available |
| --- | ---: |
| Explicit target exclusion | 0/6 |
| Another active list | 24/292 |
| Retired or excluded elsewhere only | 0/11 |
| Mention outside those lists | 0/244 |
| Absent | 0/79 |

Keeping each reply's extra count fixed and spreading it uniformly across its incorrect options gives an expectation of 14.3 selections from other active lists. This reference ignores position and component preferences. It is a descriptive comparison.

- **Repetition and amendments.** Eight of 18 membership versions had extras. There were three extras in 26 first or returning observations, nine in 46 with a changed answer set and 12 in 71 with the same consecutive answer set. Only four of the 292 other-list options had appeared in an earlier accepted answer to the target question in that history. None of those four was selected. This checks earlier probed answers only.
- **History.** Outside history 29 there were 17 extras in 113 answers with exact lists. History 26 supplied 14, history 27 zero and history 28 three. History 29 supplied seven in 30 answers.
- **Position.** The extra selections were B once, C five times, D 17 times and E once. The benchmark's example reply uses A and D for multi-select questions among the first three slots. When D was wrong, readers chose it 1/37 times with that example for their question, 9/55 with it elsewhere in the batch and 7/39 without it. The example cannot account for every D error. The batches differ on other dimensions.
- **Same component and position.** Hold history, cycle, question, option position and name fixed. Across distinct artifacts with an exact list, 14 distractors in ten questions switched between another active list and a plain mention. Averaging each distractor's two selection rates with equal weight gave 14.3% versus 0%. Only four comparisons had different rates. Including absent options yields 17 comparisons and 11.8% versus 0%. Requiring the same normalized target wording as well as a plain mention leaves just one comparison, with no selections on either side.

## A blinded comparison ready for later

**No inference has run on this comparison.** The [pilot](../research/scripts/scope_pilot.py) isolates a single question in the benchmark reader prompt. It takes two incorrect options appearing exactly once each, one on another active list and one in ordinary text. Swap the names in the summary and independently swap the two option positions. Every group has four requests. All preserve the target line, correct choices, name frequencies and cl100k token counts for both artifact and user prompt. Each must pass the evidence classifier again with exactly the intended role change.

The primary panel takes the earliest eligible cycle per answer version, breaking ties by original request hash and option indices. Eleven of 18 versions qualify across four histories. This gives 44 requests. After freezing that comparison we checked coverage against the cached answers. Its versions contain 21 of the 24 extras, but only four match the specific active name and version being tested.

A separate exploratory panel covers every remaining eligible active name once per version with the same selection rule. This adds four comparisons, all from history 26. Combined coverage rises to 14 of 24 by name and version. One original control is shared, giving **59 unique requests**. Coverage does not imply the same artifact or the same prediction. The added panel was motivated by observed errors and must be reported separately.

For each group compare how often the reader picks the two distractors. The primary prediction is more picks for the name on the unrelated active list. Also tally preference for the original active name and its original letter regardless of role. The scorer reports first, second or tie per group along each axis. Picking both or neither contributes zero difference. Check accuracy, omissions and unrelated extras alongside these contrasts. A fixed name or fixed letter alone cancels out in the role comparison. A tie with few selections is inconclusive. Changing the text also changes local proximity and may change plausibility. Isolating a question changes its reader batch. Even a clear preference would warrant a separate test of a writer change.

## Reproduce offline

Use the same local cache, evaluator and historical writer revision as the [gap replay](gaps.md). These commands never submit requests. Missing inputs, changed summaries, score mismatches and pilot fingerprint changes stop the relevant checks.

```sh
python3 -B -m unittest research.scripts.test_continuity research.scripts.test_gaps research.scripts.test_scope
export PYTHONPATH=datasets/compaction-evals/drift/src
datasets/compaction-evals/venv/bin/python -B -m research.scripts.scope
datasets/compaction-evals/venv/bin/python -B -m research.scripts.scope_pilot --coverage
datasets/compaction-evals/venv/bin/python -B -m research.scripts.scope_pilot --export | shasum -a 256
```

The JSONL export hashes to `13bd3a25db55455ff60053feb346c2dd00fd1f4db990a35010d5f095275aeb71`. Each request contains only an opaque content ID, messages and response schema. Keep it local. The default command checks the two frozen panels without opening reader replies. The optional `--score replies.jsonl` expects one row per unique ID in any order, shaped like `{"id":"<id>","response":{"Q1":["B","C"]}}`. Missing, duplicate, unknown and out-of-range answers fail validation. Keep inference paused until explicitly authorized.
