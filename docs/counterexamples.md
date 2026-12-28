# Can two examples prevent a repeated mistake?

**Use a counterexample to select a decision for review.** In this replay an independently verified pair recovered two distinct Qwen errors without introducing a new one. An unverified pair made new errors. When a reliable check was available, checking the current decision worked at least as well as checking the remembered example.

This is an offline replay of the [four development amendments](mechanisms.md#can-a-host-catch-a-mistake-that-survives-three-readings). Run `python3 -B -m research.scripts.counterexamples` and `python3 -B -m unittest research.scripts.test_counterexamples`. Use `python3 -B -m research.scripts.amendments --verify-local` to verify the saved answers against local reports. No inference, reserved cases or changes to the runtime.

## What to remember

Neptune Memory records opposing positions and rebuttals. Here the rejected position is a proposed extension of a change to additional jobs. We test an executable representation using the same [single conditional overwrite](mechanisms.md#inferring-where-a-change-cannot-apply) assumption as the previous audit. The condition is a conjunction of required or forbidden flags. All matching jobs get one constant answer.

For example, the following two observations constrain a merge exception.

| Earlier job | Before | After |
| --- | --- | --- |
| Signature alone | Block | Allow |
| Signature and review, no tests | Block | Block |

The first job changed, so the new rule matched it. The second job received the opposite answer, so the new rule cannot have matched it. Only review differs. On a new job with review, **retain that job's own prior answer**. A reviewed patch with passing tests might already have been allowed. Copying the second job's block would revoke that permission.

When multiple flags differ, at least one of them matters. The exclusion transfers only when the target agrees with the second job on **all** differing flags. The reader never learns which individual flags are necessary. A different edit form, an incorrect example or a changed revision can invalidate this deduction.

## Bounded replay

The [streaming selector](../research/scripts/counterexamples.py) retains at most two example records per policy. Each holds a job mask, earlier and later answers, and an optional correction flag. After each observation it keeps the contrasting pair with the fewest differing flags among the surviving records and the new one. Ties follow retained order. Until a pair exists it keeps the latest distinct transition types. A discarded example cannot be recovered by this selector. The archive controls can reread earlier observations.

The scorer enumerates all 24 orders of four jobs for each of 12 starting rules. This produces 1,152 repeated decisions from **48 distinct queries**. Each job is scored before its outcomes become available to the selector. A veto preserves the previous Qwen answer for that job. The ordinary fallback is the saved amended source answer. Feedback always describes the original saved run, so these comparisons cannot measure how a changed answer would affect later model behavior.

| Evidence or control | Correct | False approvals | Misses | Fixed vs source | Regressed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous Qwen conclusion | 816 | 72 | 264 | 120 | 288 |
| Qwen reading the amended source | 984 | 168 | 0 | 0 | 0 |
| Hand-supplied conditions | 1,104 | 48 | 0 | 120 | 0 |
| Nearest contrast from cached Qwen answers | 996 | 151 | 5 | 17 | 5 |
| Two most recent verified examples | 996 | 156 | 0 | 12 | 0 |
| Verified contrast requiring a corrected mistake | 1,000 | 152 | 0 | 16 | 0 |
| Nearest verified contrast | 1,002 | 150 | 0 | 18 | 0 |
| All verified observations | 1,002 | 150 | 0 | 18 | 0 |
| Copy the nearest verified counterexample's action | 971 | 158 | 23 | 18 | 31 |

Verified outcomes are simulated with the scorer on earlier jobs. The human-assigned conditions come from the previous study. Both add information. The two-record limit applies to evidence retained across jobs, excluding the common prior and current Qwen answers and the shared schema. We measured record counts only. A three-flag domain is small enough to encode a complete binary table in eight bits.

The 18 fixes concentrate on two distinct merge mistakes. Two follow-ups test whether the tie with full history survives.

- **Transfer.** Read examples from one starting rule and apply the exact same amendment to another starting rule in the same scenario. The target job is unseen in the donor prefix. Across 2,304 decisions, the streaming pair fixed 40, selecting the nearest pair from the archive fixed 42 and using every observation fixed 42. This requires identical update semantics across the two contexts.
- **More prior jobs.** Permute all six available jobs, score only the original four, and allow the two supplemental jobs as earlier evidence. Across 34,560 repeated decisions, the same methods fixed 474, 486 and 576 respectively. None introduced regressions. The larger counts still concern only two distinct mistakes.

## What is one check worth?

Suppose the host receives a correction to the first wrong amended answer in a sequence. The simulation supplies only that answer. Other readings, including its prior, remain unverified. The first time a pair using this correction would override Qwen, spend at most one extra check per sequence. Either verify that the earlier change really happened, or independently verify the current job at that same point. In the latter control the scorer simply counts incorrect targets at the trigger. No target label enters the memory.

| Replay | Unchecked fixes / regressions | Extra checks | Historical fixes / regressions | Current fixes / regressions | First flip fixes / checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original four jobs | 16 / 8 | 24 | 16 / 0 | 16 / 0 | 32 / 72 |
| Same amendment, different starting rule | 36 / 16 | 50 | 30 / 0 | 34 / 0 | 66 / 176 |
| Six jobs, four scored | 420 / 390 | 720 | 390 / 0 | 420 / 0 | 1,200 / 3,120 |

The last control checks the first proposed change after the same correction. It catches more errors and uses more checks. On four jobs the pair selected 16 errors in 24 checks, compared with 32 in 72 for the simpler trigger. The comparison assumes a perfect checker. A historical check must establish a transition, while a current check needs only the final answer. Their actual costs and availability can differ.

## When to reopen

The separate revision sweep starts with all jobs blocked, grants a conditional exception and then removes one requirement. It enumerates every three-flag conjunction, each removable requirement, each earlier contrasting pair and every other target. Of 840 exclusions valid before widening, **168 became invalid**. A wider grant still covers the original positive example. Rechecking only the negative example across 552 pair and revision combinations preserved 456 exclusions with zero invalid ones. This discards some still-valid exclusions. Arbitrary rewrites do not have this monotonicity guarantee.

**Decision.** Keep the selector experimental. For a real tool integration, establish whether the host can verify the pending decision independently and whether the evidence names the exact rule revision. Avoid turning repeated model answers or a remembered rejection into authority. The replay cannot establish a natural-language memory improvement or a benchmark ranking.

## Does the contrast improve check selection?

**No consistent advantage.** On four jobs the contrast chose exactly the same target as a simpler timing rule whenever both spent a check. All 24 contrast checks concerned the merge amendment. Changes in error structure reversed the ranking in a separate synthetic sweep.

Run `python3 -B -m research.scripts.verification` and `python3 -B -m unittest research.scripts.test_verification`. The [selector](../research/scripts/verification.py) only learns a correction after deciding whether to check the current job. Each policy gets one check per sequence at most. A check finds an error if the saved decision was wrong. The replay assumes a perfect check and never feeds the result back to the selector.

- **Flip** checks the first proposed change after a correction.
- **Neighbor** waits for a proposed change one flag away from the corrected job.
- **Ready** waits until the two-record memory has a contrasting pair, then checks the next proposed change without comparing its flags.
- **Contrast** also requires the pair to suggest that the current job is outside the change boundary.

### Same number of checks

The table gives expected errors found after uniformly subsampling each policy's triggered checks to the smallest count in that row. The expectation is computed exactly before rounding. This retrospective comparison equalizes total checks across sequences. It does not require the online policy to predict how many future checks it will trigger.

| Saved replay | Checks | Flip | Neighbor | Ready | Contrast |
| --- | ---: | ---: | ---: | ---: | ---: |
| Four original jobs | 24 | 10.67 | 15.00 | 16.00 | 16.00 |
| Same amendment on a different starting rule | 50 | 18.75 | 28.03 | 35.87 | 34.00 |
| Six jobs, four scored | 720 | 276.92 | 203.48 | 342.86 | 420.00 |

The policies can spend their checks on different sequences. To isolate the choice of target, compare Ready and Contrast only on sequences where both fired. They selected the same target on 24/24 original, 42/50 transfer and 690/720 supplemental sequences. On the eight transfer disagreements, Contrast alone found an error once and Ready alone three times. Contrast won all 30 supplemental disagreements. These counts reuse the same 48 queries.

### Change the error pattern

Start with eight blocked jobs covering all three-flag combinations. Propose approval for all eight and assign errors to exactly four. Report just the first or just the second mistake. Every method sees the same report. All 70 assignments fall into six classes under reordering flags and reversing their values. These operations preserve the checks. The audit enumerates 40,320 orders per representative and weights results by class size. Each timing represents 2,822,400 sequences. This is a stress test with equal weight per assignment, not a model of error frequencies in real tasks.

| Fraction of checks finding errors | Flip | Neighbor | Ready | Contrast |
| --- | ---: | ---: | ---: | ---: |
| All assignments, first report | 50.0% | 49.9% | 50.0% | 49.8% |
| All assignments, second report | 50.0% | 48.6% | 50.0% | 48.0% |
| One required flag omitted, first report | 50.0% | 73.3% | 50.0% | 69.9% |
| Odd parity wrong, first report | 50.0% | 0.0% | 50.0% | 32.3% |

Keep these results as a stopping criterion. Without evidence about the structure of errors, spending a check based on flag similarity or a remembered counterexample has no general advantage here. The next useful measurement is whether an actual host observation can verify a decision at its current revision.
