# Can a warning replace blind retries?

**Keep a blind retry control.** On the original-versus-rejected pairs, splitting review into two packets let a fixed half reserve recover 71 of 80 checks after a silent first miss. A timely warning raised targeted retries to 77. Without that warning, targeted retries recovered zero. The archived Qwen4 citations gave little reason to expect reliable warnings about omissions shared by both writers.

This is an offline [reinspection](reinspection.md) experiment on CompactBench Practice 26–29 and edited copies. We used existing writer records and simulated reading errors. No reader scored a revised handoff. There is no new public benchmark score.

## What could the reviewer know?

At the opening, Grounded and Windowed had the same history and no earlier handoff. We counted only accepted excerpts that could be localized to a unique line within the cited turn. Grounded linked zero lines on each history. Windowed linked 44, 71, 48 and 76. So the set of lines where the extractors disagreed at opening was exactly the Windowed set.

| Support in the two uncapped drafts | Audited answer parts | Parts with any source in the disagreement set |
| --- | ---: | ---: |
| Missing from both | 4 | 1 |
| Missing from one | 7 | 7 |
| Present in both | 36 | 32 |

A link to **any** line in a part's trail counts here. Citation disagreement usually accompanied information already preserved in both drafts. Four joint misses are too few to estimate sensitivity. The citations came from the original extraction steps. Neither writer was asked to flag its own errors.

## Equal budget, earlier second chance

The [scheduler](../research/scripts/retry_review.py) gets two sequential packets before each update. Each has half the prior-source allowance. Earlier work used one packet, so even a perfect retry had to wait until the next update. Here a warning from packet one can affect packet two. Later warnings carry forward. A row gets at most two reads in its lifetime.

| Policy | How each packet spends its retry allowance |
| --- | --- |
| Rotate | Only unseen rows |
| Quarter or half | Up to a quarter or half on once-read rows, regardless of warnings |
| Target | Up to half on flagged rows only |
| Mixed | Up to half on flagged rows, filling any shortfall below a quarter with unflagged retries |

All remaining space goes to unread rows. Both queues use distinctive phrases, optionally prioritizing mentions of the introductory name. A row must fit its allocation. We price JSON source rows including address, role, tool, text and newline in cl100k. Adaptive policies also pay one modeled output token per first read, including negative verdicts. This is an allowance for a positional flag, excluding prompts, actual inference costs, generating the two cached indexes and the incoming source material common to all policies.

## How well would timely warnings work?

The [paired simulation](reinspection.md#same-edits-different-surviving-obligations) requires both subjects correct in both worlds at each of four updates, across 20 pairs drawn from 11 opening rules. The model of the reviewer supplies perfect interpretations on delivery, except for the injected miss. In the three fault columns, the first read of the missing rule fails on both sides. A timely warning identifies that line only after delivery. The scheduler never sees the answer or future edit. The project swap substitutes a different project name at equal token cost.

| Ranking and policy at 4,096 | Original clean / 80 | Original silent / 80 | Original warned / 80 | Project swap warned / 80 |
| --- | ---: | ---: | ---: | ---: |
| Name, rotate | 80 | 0 | 0 | 0 |
| Name, quarter | 80 | 60 | 60 | 0 |
| Name, half | 80 | 71 | 71 | 11 |
| Name, target | 80 | 0 | 77 | 48 |
| Name, mixed | 80 | 60 | 77 | 36 |
| Plain, rotate | 77 | 0 | 0 | 0 |
| Plain, quarter | 74 | 46 | 46 | 46 |
| Plain, half | 66 | 60 | 60 | 60 |
| Plain, target | 76 | 0 | 68 | 68 |
| Plain, mixed | 74 | 46 | 65 | 65 |

With name priority, half passed 11/20 first deadlines after the miss. Warned target and mixed passed 17/20. All three passed the remaining 60 checks. At 1,024, even clean name priority passed zero project swaps across all policies. Changing the name can hide the source before it ever gets a warning. A separate matched-label control checks that both sides get identical schedules and costs. A separate silent miss of the first incoming withdrawal left 40 incorrect revivals across 40 paths for each name policy at 4,096. Retrying prior sources cannot fix an edit that has just arrived.

### How reliable would warnings need to be?

Add unrelated alarms on a fixed subset of other addresses (CRC32 of the address modulo eight equals zero). Let each side independently signal its first miss with probability p. We enumerated neither side, each side alone and both sides signaling, always with the same unrelated alarm rule. If their paired counts are A, B, C and D respectively, the expected count is

```
A (1-p)^2 + (B+C) p (1-p) + D p^2
```

The JSON fields are `distracted.paired`, `one_side.paired` (the sum B+C over 160 checks) and `noisy.paired`. For original versus rejected with name priority and 4,096 tokens, half stays at 71. Mixed has counts 54, 131 and 77, giving **54 + 23p**. Target has 0, 0 and 77, giving **77p²**. They tie half at 73.9% and 96.0% sensitivity respectively. Perfectly correlated warnings change target's tie to 92.2%. With plain ranking and independent warnings, the ties are 85.3% and 93.9% against 60. These are conditional comparisons assuming a first miss, one fixed pattern of distractions and successful second readings. Real retries may repeat the same mistake.

## What does a retry displace?

On the unedited histories, simulate feedback with the cumulative accepted citations available **before** the update, intersected with first reads. Disagreement uses the symmetric difference. Uncited uses the complement of the union, added after seeing the opening result. After opening, the writers have different prior artifacts. Grading uses all three archived writers, counting 102 changed questions including 32 amendment gaps. Those gaps represent only 15 distinct changes and nine involve one freeze.

| Ranking and policy at 4,096 | Complete trails / 102 | Complete gap trails / 32 | Refresh twice / 32 | Peak retained quote tokens |
| --- | ---: | ---: | ---: | ---: |
| Name, rotate | 93 | 32 | 6 | 16,379 |
| Name, quarter | 90 | 29 | 22 | 12,829 |
| Name, half | 78 | 25 | 26 | 9,253 |
| Name, target disagreement | 90 | 29 | 17 | 14,413 |
| Name, mixed disagreement | 90 | 29 | 23 | 12,330 |
| Name, target uncited | 84 | 29 | 15 | 10,022 |
| Plain, rotate | 99 | 32 | 6 | 16,374 |
| Plain, quarter | 90 | 23 | 19 | 12,826 |
| Plain, half | 81 | 20 | 25 | 9,262 |
| Plain, target disagreement | 90 | 24 | 16 | 14,401 |
| Plain, mixed disagreement | 87 | 21 | 22 | 12,338 |
| Plain, target uncited | 81 | 20 | 12 | 10,178 |

Full trails count each source seen at least once by the deadline, including superseded statements. Refresh twice requires two reads of every prior source needed to repair fields unsupported by the earlier handoff or draft. Six gaps need no prior source and pass automatically. All incoming material stays available. Spending more on retries reduces the number of distinct lines reached.

The last column prices one copy of every distinct selected quote retained within the largest history. Coverage assumes earlier reads remain usable. The four scheduler states fit in two bits per eligible row, peaking at 399 bytes for 1,595 rows given the host's ordered inventory. The paired simulation separately needs up to two subject dispositions. A count byte and two records of four 16-bit coordinates (subject and latest source) plus one disposition byte each would take 19 bytes on these fixtures. These payload sizes exclude the original archive, index, interpretation of real prose and Python object overhead.

The [live Qwen4 follow-up](second-read.md) tested whether a second interpretation corrects silent errors on the same ticket bullets. Both second readings missed the same two omitted lines. The experiment also tested project attribution separately from interpreting the action.

## Reproduce

Use the [cached development environment](gaps.md#reproduce). The replay blocks network connections. The unit tests need no datasets.

```sh
python3 -B -m unittest research.scripts.test_retry_review
export PYTHONPATH=datasets/compaction-evals/drift/src
datasets/compaction-evals/venv/bin/python -B -m research.scripts.retry_review
```
