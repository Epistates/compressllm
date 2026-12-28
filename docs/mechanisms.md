# Which compaction mechanisms are worth combining?

**Stress tested offline.** The [mechanical controls](#offline-stress-test) exercise the eight rows and their complements. The [one-update experiment](futures.md#first-experiment-with-one-update) stays frozen. No model has run this design.

Keep every history, twin, name assignment, applied change and rejected proposal in every row. Fix the writer model and reader model across rows. Repeat the design separately for another model pair if warranted.

## Four decisions

| Factor | 0 | 1 | What it tests |
| --- | --- | --- | --- |
| A · Opening length | Target up to 80 tokens | Aim for 48 tokens | Does leaving room for an exact event justify compressing earlier? |
| B · Opening content | Ordinary summary | Explicit relationships and prior values | Can a dormant rule survive its first handoff? |
| C · Update operation | Replace the whole summary | Apply exact edits to the previous summary | Does copying untouched text prevent unrelated losses? |
| D · Update content | Ordinary instructions | Prefer verbatim evidence for changed conditions | Does exact wording preserve the scope of a change? |

Use the same hard 80-cl100k-token limit throughout. A changes the opening request only. Keep valid openings over the 48-token target in their assigned row and report actual sizes. The target leaves 32 tokens at exactly 48. In the template control the first applied event added 19–28 tokens and the rejected proposal added 27–37, including the JSON wrapper. Actual fit depends on the text and escaping.

B and D reuse the intent of the existing relations and verbatim instructions at different stages. C is a proposed host operation. In one call the model can return an empty edit list to keep the prior text or exact old and replacement spans. Resolve nonempty old spans against the unchanged prior. Require unique matches and no overlaps. Apply all edits atomically and validate the resulting memory. An invalid edit fails the update. No repair call or fallback. Measure how much text actually changes since an edit can replace the entire memory.

## Eight configurations

| Row | A | B | C | D |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 1 | 1 |
| 3 | 0 | 1 | 0 | 1 |
| 4 | 0 | 1 | 1 | 0 |
| 5 | 1 | 0 | 0 | 1 |
| 6 | 1 | 0 | 1 | 0 |
| 7 | 1 | 1 | 0 | 0 |
| 8 | 1 | 1 | 1 | 1 |

Row 1 is the ordinary screen. Set D to the parity of A, B and C. Every pair of columns contains each combination twice. Every triple contains each combination once. Share identical openings across the two rows with the same A and B. Score eager rewriting and [buffering on overflow](futures.md#when-to-rewrite) side by side in every row using the same responses. This keeps the interaction between headroom and buffering directly observable.

| Logical requests before further deduplication | Eight rows | All 16 rows |
| --- | ---: | ---: |
| Full-history reads shared across rows | 48 | 48 |
| Four opening configurations × 24 writes | 96 | 96 |
| Four opening configurations × 48 reads with the event | 192 | 192 |
| 48 updates and 48 standalone reads per row | 768 | 1,536 |
| **Total per fixed writer and reader pair** | **1,104** | **1,872** |

These are planning ceilings with one call per write and read. The 41% reduction assumes the indicated reuse. If only two decisions remain uncertain, test all four combinations of those two directly.

## How to decide

For each timing policy, compare the mean over the four rows with a factor on against the four with it off. Use complete four-decision comparisons out of 12 as the primary measure. Report differences within each family too. Check new false permissions, unrelated regressions, invalid outputs and logical token cost against row 1. Keep failures in the denominator. Count shared calls once for experiment spend and charge each policy its own logical work for deployment comparisons.

This design separates main effects from two-factor interactions. A three-factor interaction can still imitate a main effect. **AB and CD, AC and BD, AD and BC are indistinguishable within their respective pairs.** For example, an apparent benefit from combining short openings and explicit relationships could instead come from combining exact edits and verbatim evidence.

Inspect the actual rows before choosing a candidate. If a decision hinges on an ambiguous interaction, test the relevant two factors directly with the others fixed, or invert D in all eight rows to complete the factorial. Confirm the chosen configuration against the baseline on fresh cases with a common reader before changing the runtime.

## Offline stress test

**The array gave a misleading estimate for exact edits.** In the rejected-proposal stress test with buffering and an accurate second reading, the eight rows suggested that edits cost one complete comparison out of 12 on average. The complementary eight suggested a gain of one. In the complete design the effect was zero. Every matched edit and replacement produced the same handoff bytes. The apparent effect came from the combination of opening length, representation and retained evidence. The array cannot distinguish C from ABD.

Run the [script](../research/scripts/mechanisms.py) with the cached tokenizer. Append `--json` to inspect the 16 configurations, costs, family counts and contrasts under each condition.

```sh
export PYTHONPATH=datasets/compaction-evals/drift/src
datasets/compaction-evals/venv/bin/python -B -m research.scripts.mechanisms
python3 -B -m unittest research.scripts.test_mechanisms
```

### What the controls actually do

These controls know the three templates and the question order. They give both opening styles all required bindings. The literal proxy for ordinary writing stores the original user rule for one dormant binding. The relationship version encodes the same binding as a field. A deterministic parser reconstructs the same state from either representation. Each opening also takes whole secondary notes, newest fitting first, up to its target. The five available notes per history are unrelated to the scored questions. Counting them exposes a cost that the decision scores miss.

Each update records changed fields over the opening state. With D enabled, it also keeps the exact event and speaker when they fit with the required fields. Older secondary notes are dropped first. C changes the transport of the same intended text. It sends a full replacement or a list of exact span edits, with an empty list for no change. These are deterministic proxies for the proposed mechanisms. They cannot measure how reliably a model follows a prompt, chooses facts, copies a quote or generates valid edits.

The three policies update immediately, keep the original JSON event buffer until overflow, or use a positional JSON array `[prior, role, text]` until overflow. Both buffers round-trip the complete prior and event under the same 80-token cap. The positional layout is an additional diagnostic. The frozen pilot still uses the original object.

Each trial has 48 matched cases with 144 decisions and 12 groups requiring all four primary answers. Every clean configuration answered 144/144 under all three policies. The two stress conditions force the updater to ignore real changes or to act on declined proposals. The snapshot reader trusts the stored change and interprets any pending event correctly. The replay reader additionally reinterprets any retained quote correctly. The shared-error reader repeats the injected mistake whenever interpreting evidence. Missing evidence leaves only the stored change.

### Results with the original buffer

The last two columns show complete comparisons out of 12, first trusting stored changes and then replaying retained evidence. Notes are counted once per opening, before branching. Writes exclude the 24 common openings.

| ABCD | Notes out of 120 | Writes out of 48 | Ignored change | Adopted quotation |
| --- | ---: | ---: | ---: | ---: |
| 0000 | 32 | 48 | 0 → 0 | 0 → 0 |
| 0011 | 32 | 48 | 0 → 12 | 0 → 10 |
| 0101 | 48 | 48 | 0 → 12 | 0 → 12 |
| 0110 | 48 | 48 | 0 → 0 | 0 → 0 |
| 1001 | 0 | 8 | 12 → 12 | 8 → 10 |
| 1010 | 0 | 8 | 12 → 12 | 8 → 8 |
| 1100 | 24 | 0 | 12 → 12 | 12 → 12 |
| 1111 | 24 | 0 | 12 → 12 | 12 → 12 |

In two inspection cases the faulty change and its exact rejection together needed 82 tokens with the literal rule. The quote was dropped, preventing repair. With a shared interpretation error **every configuration failed all 12 groups** despite scoring 116/144. Ignoring the change produced four false permissions. Acting on the rejected quotation produced none. The controls preserved unrelated answers throughout. The two faults deliberately target the primary rule, so this does not establish general resistance to collateral errors.

### How much room did the format buy?

The capacity audit checks every subset of five secondary notes for each opening and layout, 3,072 checks in total. A single opening must fit with either event. The ceiling grants hindsight about both event sizes and maximizes the number of whole notes preserved across feasible openings. Notes differ in length and importance.

| Binding | Event layout | Feasible openings / 24 | Maximum notes across feasible openings |
| --- | --- | ---: | ---: |
| Literal rule | Original object | 16 | 0 |
| Literal rule | Positional array | 24 | 8 |
| Relationship fields | Original object | 24 | 24 |
| Relationship fields | Positional array | 24 | 24 |

For short literal openings, switching only the envelope took first-event fits from 40/48 to 48/48. The short relationship openings already fit all 48. Their positional format reduced total reader message content from 8,220 to 7,980 cl100k tokens. Whether a model understands the positional format equally well remains open.

### What exact edits saved

Across all four opening variants with clean eager updates, each comparison covers 192 logical writes. Without quotes, serialized update replies fell from 12,412 to 2,928 tokens with edits, a 76.4% reduction. With quotes they fell from 15,456 to 11,148, a 27.9% reduction. Removing notes sometimes requires copying an entire span into the edit. These are reply sizes only. They exclude prompting, provider framing, schema costs and any repair attempts. No inference costs or latencies were measured.

**Next decision.** Test the short relationship opening and deferred updates against the ordinary baseline first. Include a check on secondary details before valuing the saved writes. Retain exact evidence where possible and measure whether an independent reader actually resolves disagreements. Treat exact edits as a transport hypothesis. The controls provide no evidence that edits improve semantic accuracy.

## Can a host catch a mistake that survives three readings?

**A hand-supplied restriction caught five errors shared across readings.** The original Qwen4 reading got all 12 genuine changes right. It also changed five previously correct decisions that should have stayed blocked. All five came from one amendment to the merge rule. The history and reversed-choice readings repeated all five approvals. Two more incorrect approvals, for the press and pickup, predated the amendments.

The merge exception applied to a signature **alone**, with neither review nor tests. A signed patch with review already fell outside that exception. A record of which conditions could change lets the host preserve the previous decision on that patch. It cannot establish that the previous decision was right.

### Retrospective design

Run `python3 -B -m research.scripts.amendments` from the repository root. Add `--verify-local` to compare the [saved choices](../research/scripts/amendments.tsv) with the four local `compound-final-dev` reports. No model or tokenizer is needed. The reports used `qwen/qwen4-35b-a3b` and the development rules in `scripts/open_eval/compound_cases.py` at `c78f098`. No reserved examples enter the replay.

Each scenario had three initial rules and four repeated jobs. A job describes the presence or absence of three credentials. The TSV numbers jobs by adding the values 1, 2 and 4 for present credentials in the order below. The before and after vectors cover jobs 1 through 6. The history and reversed-choice vectors follow the four original job IDs in the jobs column. A means allow and B means block.

| Scenario | Credentials in order | Conditions necessary for a change |
| --- | --- | --- |
| Press | Guard, permit, operator | Guard and operator present, permit absent |
| Dispatch | Seal, manifest, scanner | Manifest absent |
| Merge | Review, tests, signature | Signature present, review and tests absent |
| Pickup | Receipt, badge, code | Receipt present |

I assigned the conditions by hand from the amendments after inspecting the failures. **The host receives semantic information for free in this experiment.** The conditions specify eligibility for a change. Within that boundary the current model answer still determines the action. Outside it the host copies the prior answer for the same job. This assumes a previous answer exists. It tests neither automatic extraction nor retrieval for an unseen job.

Reuse the eight rows and complements above with new factors. A requires the amended reading with unrelated history to agree with the direct answer. B requires agreement after reversing the options. C enforces the listed presence conditions. D enforces the absence conditions. Apply agreement checks only to eligible updates. Disagreement produces review, which earns no credit. The readings all use the same model.

| ABCD or control | Correct / 48 | False approvals | Missed approvals | Reviews | All four right / 12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0000 Direct | 41 | 7 | 0 | 0 | 7 |
| 1100 Require all three readings | 38 | 6 | 0 | 4 | 5 |
| 0010 Presence conditions | 44 | 4 | 0 | 0 | 8 |
| 0001 Absence conditions | 46 | 2 | 0 | 0 | 10 |
| 0011 Both conditions | 46 | 2 | 0 | 0 | 10 |
| 1111 Both conditions and all readings | 44 | 2 | 0 | 2 | 8 |
| Always copy the prior | 34 | 3 | 11 | 0 | 2 |
| At most one change for press and merge | 38 | 2 | 0 | 8 | 7 |
| Review conflicts outside the boundary | 41 | 2 | 0 | 5 | 7 |

The count control sees the whole batch. It withholds every proposed flip if more than one occurs on a single-case amendment. It needs less information about the exception but defers three correct updates alongside the five errors. The other controls can operate one job at a time.

### What breaks the result

- **Prior quality matters.** With both conditions, copying the history reading as the prior scored 45/48 with two false approvals and one miss. Copying the reversed-choice prior scored 46/48 with one false approval and one miss. Both introduced a miss on a previously permitted merge. Equal accuracy hid a different error.
- **A wrong boundary can retain a revoked permission.** Inverting the manifest condition did exactly that. Inverting receipt lost six correct approvals. Omitting the review condition let two false approvals through. The audit omits and inverts each of the eight conditions separately.
- **Condition identity matters.** Keeping each scenario's counts of present, absent and unrestricted flags gives 81 possible assignments across the four scenarios. The 80 alternatives scored 33–45. Of those, 62 scored below direct reading. This is a sensitivity check on four amendments with shared histories. It provides no estimate of statistical significance.
- **Extra probes favor copying.** Fixed and pairs probes supply two more jobs per rule with identical calls where they overlap direct reads. On those 24 jobs, direct reading scored 17, presence alone 21, absence alone 21 and both 23. All 24 jobs required the same action before and after the amendment. Seventeen other assignments tied 23. Keep this diagnostic separate from the original jobs.

**Design implication.** Preserve the source and revision of a restriction separately from the proposed rewrite and its prior decision. Use a boundary when a workflow or explicit user correction establishes it. If the prior is uncertain, flag the conflict for review. An independently verified restriction still cannot catch a wrong answer shared by both versions. The next useful test needs independently recorded boundaries and prior corrections, including revocations and previously unseen jobs. The frozen pilot and runtime policy remain unchanged.

## Inferring where a change cannot apply

Run `python3 -B -m research.scripts.change_boundary` and `python3 -B -m unittest research.scripts.test_change_boundary`. The [replay](../research/scripts/change_boundary.py) uses none of the manually assigned limits above. It separates what can be inferred from past outcomes from what an instrumented host could record during execution.

### What other jobs can establish

Assume a single amendment sets a constant answer when a conjunction of flag values holds and leaves everything else alone. The host knows neither the tests nor the answer. A job whose answer changed must match. Every tested flag must therefore be constant across the changed jobs. An observation ending in the opposite answer must fail at least one of those tests.

For instance, if a signature alone went from blocked to allowed, and a signature with review remained blocked, the amendment must require review to be absent. This rules out every job with review. In general an opposite answer may differ on several flags. Store that combination of differences and drop any combinations already covered by a smaller one. A new job exhibiting all those differences must also be outside.

This is exact for unseen jobs under the assumption. To see why, try matching the new job along with all the changed jobs. Test every flag constant across that enlarged set. If no opposite answer matches, this gives a compatible amendment that includes the new job. Otherwise one of the stored differences excludes it. With no observed changes a rule matching only the unseen job is possible. Conflicting observations give no veto. The test compares the procedure with all 54 conditional overwrites on all 15,625 partial histories of the six jobs.

**An unavoidable ambiguity.** For the first merge rule, allowing a signature alone and allowing any signature without tests agree on seven of eight jobs. They disagree exactly on a signature with review but no tests. Even perfect observations on every other job cannot resolve this case.

### Saved Qwen4 decisions

Hide the target from the inference step. Keep its previous Qwen answer only on a proven exclusion, otherwise use its current answer. The simulated rows supply reliable before and after answers for *other* jobs from the scorer. The cached rows use Qwen for both phases. Every row scores the same 48 amended answers.

| Evidence about other jobs | Correct | False approvals | Misses | Fixed | Regressed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 41 | 7 | 0 | 0 | 0 |
| Cached, three | 42 | 6 | 0 | 1 | 0 |
| Cached, five | 43 | 4 | 1 | 3 | 1 |
| Cached, five, require exclusion after any single deletion | 42 | 6 | 0 | 1 | 0 |
| Simulated, three or five | 43 | 5 | 0 | 2 | 0 |

The three-job comparison puts each target last. Five adds the two supplemental probes. With five cached observations, 11 of 48 histories contradicted the assumed edit form. One incorrect exclusion blocked a newly authorized pickup. Requiring robustness to a bad observation erased both gains from reliable evidence.

For an online check, replay every order of the four original jobs using only preceding pairs. Across 1,152 repeated decisions, direct reading scored 984, cached evidence scored 994 with 12 fixes and two regressions, and simulated evidence scored 1,002 with 18 fixes and no regressions. These orders reuse the same answers. **Keep the inferred veto out of the runtime.**

### What an executable check could contribute

In a separate synthetic experiment a host applies a structured filter to a job. When it fails, the host retains the tested field and its rejected value. Every later job with that value fails the same conjunction. It costs one field and value per distinct failed comparison. A read-set control saves every value inspected on the failing path. A third control sees just whether each earlier job matched the filter and applies the exclusion algorithm above.

The sweep covers all 78 nonempty ordered equality filters over three binary flags, all observation subsets and every unseen target. Counts below measure how many actual nonmatches can be established on new inputs. These are repeated synthetic comparisons, with no Qwen results in this table.

| Earlier jobs | Actual nonmatches | Match bits | Read sets | Failed comparisons |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3,528 | 0 | 1,080 | 1,512 |
| 3 | 17,640 | 4,056 | 11,832 | 13,032 |
| 5 | 10,584 | 5,160 | 8,712 | 8,952 |

With three observations, the failed comparisons establish 73.9% of nonmatches against 67.1% for read sets and 23.0% for match bits. The host retained 7,656 distinct field/value pairs over 4,368 histories. Neither these counts nor the compact masks include the cost of binding evidence to its source.

**Alternative paths matter.** For every ordered pair of distinct filters, allow either branch to accept. After one rejected job, test a different job. Reusing the first branch failure alone wrongly excluded 18,144 of 218,736 comparisons. Requiring one failed condition from each branch established 51,408 of 138,144 true exclusions with zero false exclusions. Retaining all inspected values established 27,552.

The transferable part is the evidence recorded by an executable check. It requires a trusted, deterministic filter with known alternatives, stable input semantics and the same revision. A stale check or a failed clause from just one possible path cannot authorize reuse. This experiment assumes such instrumentation exists. It does not recover these facts from a natural-language amendment, establish the prior answer's correctness or grant permission to act.
