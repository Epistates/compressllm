# Which decisions survive the whole session?

**I would give the model two separate jobs.** Interpret a source in its original context, then decide which interpretation applies to a later request. Keep the first judgment available, together with the exact words and any disputed relationships. When the second judgment needs a distinction the first one omitted, reopen the evidence. Test this separation before changing the kernel.

A question about a release can move from “Who owns it?” to “Can we ship?” to “Who approved that exception?” Each may need a different view of the same events. Conversely, adding “Set aside the migration” to the first question should rarely require reinterpreting what the user originally said about the release. In the nickname experiment, the reader sometimes changed its answer when we added a similar aside.

This is a design hypothesis and two new offline analyses. All scores are local. No comparison here establishes a public rank.

## Which earlier attempts deserve another run?

Historical report names below refer to `docs/` at `c78f098`. For example, run `git show c78f098:docs/record-fitting.md`. Comparisons apply within rows. The datasets, readers, budgets and scoring rules differ.

| Mechanism | Best reason to keep it | Failure that shapes the design |
| --- | --- | --- |
| Graph packing and literal indexes (`open-evals.md`) | At 1,024 tokens on Compact-Bench E2, the graph recovered 30.16% of recurring details against 6.04% for the suffix. | A pattern index recovered 39.77%. Neither measures success resuming a repair. Keep exact handles and identifiers cheap. |
| Dense records (`record-fitting.md`, `authority.md`) | The strongest evidence of transfer against a published method. On eight previously unused Practice histories 30–37, Qwen scored 64.89% versus 56.34% for the template. | Fictional examples appeared in 26/40 memories. Trap answers rose from 21 to 36. The comparison with the register failed its acceptance criteria. Use field descriptions and audit invented content. |
| Full rewrites, planned changes and grouped edits (`subject-groups.md`) | Planned updates got 55/77 changed answers. Grouped edits got 156/216 stable answers. | Grouped got just 39/77 changed. Freezing a row is harmful when the writer overlooked the amendment. |
| Ordered alternatives and windowed extraction (`choice-views.md`, `exact-values.md`, `quote-ops.md`) | With fixed drafts, separating current choices from alternatives improved references from 23/40 to 35/40. On reused Practice 26–29, Names scored 71.96%, Opening 71.68% and Windowed 71.28%. | Names discarded details and missed changes. Opening selected 21 stale answers versus 13 for Windowed. The 73.12% Reserve and 72.16% Verified results reused earlier trajectories. Neither was an independent five-cycle rollout. |
| Archive lookup and [recovery](recovery.md) | On Practice 14–17 an evidence-only view scored 74.33% versus 58.53% for full-history BM25 (`archive-evaluation.md`, earlier Swift Qwen). Independent coverage reaches unlinked turns. | Four histories, interval for the difference crossed zero, final question known, bounded archive. A complete list of available turns still says nothing about what they mean. |
| Unfolding and shared reads (`selective-unfolding.md`, `shared-reads.md`) | Qwen got 23/24 with both user turns versus 12/24 with adaptive line selection. Sharing a role read saved 74.9% of input and reached 129/144 versus 116. | Qwen never requested expansion. Sharing also tripled unsupported contacts from one to three. The host needs an independent route to amendments. |
| Compiled conditions and roles (`write-time-plans.md`, `role-operations.md`, `relation-chains.md`) | Precompilation got both outcomes right on 122/144 rules. Factoring an edit got 28/30 short changes right. A correct supplied roster yielded 192/192 reads. | Once every dependency came from the model, the factored writer got 44/192 against 77 for history. Preserve the disputed first link so one mistake can be repaired across dependents. |
| Direct clauses, second opinions and [joint alternatives](recovery.md#ambiguous-corrections-and-future-decisions) | Direct reading got 135/144 on compound rules against 121 for adaptive probes (`compound-rules.md`). Joint alternatives preserve the consequences of an ambiguous undo in controlled examples. | Four of five false permissions came from one amendment. Reversing choices caught none. Even exhaustive reasoning over proposed alternatives misses an omitted alternative. |
| [Revision grants](working-state.md#quoting-an-authorized-document-revision), [passage pairs](paired-reads.md) and [frozen models](semantic-pilot.md) | Exact revision checkout and joint packing protect evidence. Two citations reached 855/948 supported groups against 843. | At previous actual spend the gain vanished. Another 648 groups lacked support. On the earlier shortlist, frozen features lost 18 groups and gained ten. Relevance is a weak proxy for preserving an exception. |
| [Verification](working-state.md#replay-of-verification-evidence), [feedback](feedback.md) and search (`autoresearch.md`) | Revision checks removed 10 obsolete results across 48 views. Executable checks can settle narrow factual disputes. | Broken checks reversed the benefit of targeted reads. The policy search winner lost 29/48 to 30/48 on validation. Avoid optimizing a correlated score before its failure modes are known. |

## New replay 1. Consistency across five compactions

The [previous audit](research.md) counted individual full-credit answers. Here a key passes only if **every one of its five answers is right**, including after the correct answer changes. We took the 65 of 75 history–question keys present and answerable in all five cycles in the [saved panel](../research/scripts/continuity.tsv). We excluded the ten shorter paths and all abstention probes. These are recurring benchmark keys, not guaranteed one-to-one matches to real commitments.

| Selection rule over six Qwen rollouts | All 65 | 40 with an observed answer change |
| --- | ---: | ---: |
| Best single method for that column | 31 | 18 |
| Pick by question family using the other three histories | 28.08 | 12.80 |
| Hypothetically know the first correct methods, pick uniformly and keep one | 37.17 | 19.97 |
| Hindsight, one method per history and family | 49 | 29 |
| Hindsight, one method per history and key | **55** | **32** |
| Hindsight, choose again on every question | 56 | 33 |

Spend and Grouped tied at 31. Windowed led on individual full-credit answers with 233/352 but passed 28 complete paths. The change column requires at least one adjacent repeat with the same wording and a different accepted answer set. Restricting to 61 keys with fixed wording throughout still gave 51 versus 52 for the last two rows. Methods here have **their own evolving histories**. Keeping a method does not mean keeping a previous answer. Ties in transfer split evenly. The family and first-answer controls receive information unavailable to a real compactor.

As a diagnostic, independently shuffle the identities of the successful methods within each cycle and key while keeping the number of successes fixed. The expected number of keys with a common winner falls from 55 to 35.41. The [script](../research/scripts/robustness.py) evaluates this exactly by inclusion-exclusion over subsets of the six methods. This destroys serial dependence and differences between methods. It is a reference point, not a statistical significance test. Four different fits of the *same* Windowed drafts offered only 31 complete paths even with free switching.

**The opportunity is persistent but hard to identify.** Nine keys have a cycle with no successful method. Only one more requires switching methods to succeed. Selecting by family transfers poorly. Nothing in this analysis identifies the good representation in advance or shows that complementary parts can fit together. I would invest in discovering what a given instruction depends on, before training a writer router.

## New replay 2. What changed between 332 and 282 correct?

We paired the exact saved [Qwen4 reader requests](inventory-checkpoint.md) for two-byte weighted retrieval and the supplied-phrase control. The latter delivered exactly the required occurrences on this fixture. Both arms answered all 552 questions per placement. The table accounts for every difference, with gains and losses measured moving **from supplied to weighted**.

| Difference in delivered quotes | Early cases | Gains | Losses | Late cases | Gains | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Same input | 201 | 0 | 0 | 166 | 0 | 0 |
| Missing required evidence | 6 | 0 | 4 | 6 | 0 | 4 |
| All required evidence plus one quote | 300 | 9 | 39 | 334 | 16 | 48 |
| Quotes returned for an absent name | 45 | 0 | 16 | 46 | 0 | 17 |
| Total | 552 | 9 | 59 | 552 | 16 | 69 |

So 46 of the 50 net lost answers early and 49 of 53 late came from cases with **no missing required quote**. The extra quote helped in some cases. This comparison gives us no rule for which quote to drop. The supplied control itself missed 220 answers, 214 of them simple declarations. Even perfect filtering to that control would leave most errors.

The labels deserve scrutiny. “Our team calls this ‘quiet hours’” attests to a name while leaving “this” unresolved. The grader rewards recognizing the name. A harness asked to act on it would still need its referent. The 126/126 reassignment score is also confounded with seeing two quotes. Neither result measures actual project routing.

A different comparison keeps the supplied quotes fixed and adds a sentence setting aside a competing topic. On 126 paired declarations Qwen was right on 19 before and 19 after. **Only eight were right both times.** Eleven gains exactly concealed eleven losses. A further flip exchanged two wrong statuses.

Cross both changes on denials where weighted search added exactly one quote. We checked identical occurrence IDs, quoted text and order across the two question wordings. On 40 early pairs the original and both single changes were correct. Applying both changes together broke six. Late, seven of 40 broke. These are the `1110` cells in the replay, with bits for original, extra quote only, competing topic only and both. Totals include repeated names, substitutions and shared cached calls. Quote content, length and position vary together. These results describe this fixture and reader, without identifying a general cognitive mechanism.

## What the math collection adds

I revisited [context separation in family 129](https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/preprints/An-exponential-two-way-deterministic-state-lower-bound-for-one-way-liveness-September-25-2026/build/sections/separation.tex) and [block sensitivity in family 132](https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/lean/docs/132.md), already considered in `continuation-equivalence.md`. Test an update between different prior states and future requests. Test combinations of disturbances even when each disturbance alone looks harmless. The denial result gives a concrete reason to do both.

[Family 140 on posterior replicas](https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/preprints/Posterior-replicas-and-conditional-information-in-Gaussian-regression-September-27-2026/build/sections/02-replicas.tex) suggests a complementary experiment. Hold fixed what the learner observed, then examine different underlying worlds compatible with it. Preserve the relationship between each world and the observation. Simply shuffling unrelated histories can manufacture impossible examples. Our finite tests can enumerate compatible worlds directly. No Gaussian bound or independence assumption transfers to these histories.

For each stage, look for both kinds of failure.

* **Different required actions, identical visible inputs.** A reader limited to those inputs cannot always succeed. Find the first stage that erased the distinction. Supply a discriminating source, preserve uncertainty or ask for the missing fact.
* **Same required action, changed irrelevant context.** Check that each response is correct, not just consistent. If complete evidence was delivered, test the interpretation and the display before expanding retrieval.

## What I would build

Consider “Send Friday reports to whoever covers billing, except during a freeze.” Jo covers billing. A second history says “Send Friday reports to Jo, who covers billing, except during a freeze.” Both resolve to Jo today. When Lin takes billing, only the first should change. If the task is frozen, neither should send. A history that says only “send to Jo” cannot reconstruct the difference.

1. **Keep one ordered source history.** Host records identify occurrences, speaker, branch, authority, access, order and tool launch revision. Preserve a way to inspect eligible turns independently of any model-generated link. Keep missed, revoked and uninspected sources distinct. A search miss cannot establish withdrawal.
2. **Interpret a small set of related events together, before exposing the downstream question.** The model proposes the subject, relationship, exception, effect of an amendment and exact supporting occurrences. In the example preserve the distinction between following a role and naming a person. Carry unresolved alternatives together with their evidence. Leave unfamiliar claims in quoted prose. The working summary can explain intent and rationale. It must never become the sole record of its own omissions.
3. **Resolve the request separately.** Give the model candidate subjects from the eligible archive and let it identify which relationship the request needs. Keep broad retrieval independent of its suggestions. Join only on checked source identity and scope. Never collapse two projects because their names match. If the request supplies missing context or changes a rule, ingest that evidence and revisit the affected interpretation. If the alternatives lead to different actions, reopen the binding and applicable amendments together. Ask for clarification when the difference cannot be resolved.
4. **Reuse an interpretation only over its stated scope.** Store which distinctions it covers and which source revisions it used. A new potentially relevant correction can invalidate a conclusion even if no known dependency changed. Check newly eligible occurrences since the last review. Unchecked gaps limit reuse. Render the current decision and blocking conditions together, separate superseded alternatives, and keep exact evidence available. The host enforces permissions and freshness. Model interpretation alone never authorizes action.

The new bet is **separating the context needed to interpret an event from the context needed to apply it**. Earlier shared reads reused a set of answers. Earlier compiled plans assumed known subjects and links. Here the test is whether one interpretation survives different phrasings, unseen changes and ambiguous bindings when the system has to find those links itself. Reopening a source remains possible. Persisting an incorrect interpretation could amplify errors, as happened in the role chains.

For example, suppose the two kinds of appointment are still plausible. Preserve the pair of possibilities “Jo personally” and “current billing lead.” A Friday freeze blocks both. A handover to Lin changes only the second. On the next unfrozen Friday, seek the original assignment before picking a recipient. A question about the freeze alone should incur no recipient lookup. This is how the same memory can support one decision while leaving another unresolved. Agreement among the recorded possibilities is useful only to the extent that the relevant possibilities were captured.

## The experiment worth running next

The [interpretation pilot](interpretation.md) now implements the first comparison. The offline audit found 128 transfer decisions that needed both the recipient relationship and the stop condition even with correct staffing supplied. In the [first Qwen4 screen](interpretation.md#qwen4-transfer-checkpoint), 11/64 opening records passed citation checks with every field correct. The [scoped reader follow-up](scoped-dispatch.md) reached 119/128 with a separate rule check. All nine remaining errors involved recipient identity.

Start small, using new fictional projects. Keep the original reader prompt as a control. Freeze the comparisons before inference.

1. **Isolate reading.** Supply matched quotes without search. Cross assertion, confirmation, rejection, quotation of a rejected proposal, reassignment and a correction with no accessible original. Balance quote count, position and lengths. Vary the project independently of the label. Include a declaration without an explicit referent so that recognizing a name and resolving its owner are separate questions.
2. **Compare direct reading, direct rereading and one reusable interpretation.** The last arm sees the original source context once before any questions. Ask it for the occurrence, precise supporting words, relationship and unresolved parts. Freeze the result. Present later questions independently. Compare with and without seeing the question at interpretation time. Include a human-specified relationship control to separate interpretation errors from errors applying a correct record. Keep an unmodified direct joint read available as a fallback and charge it.
3. **Require transfer.** On the same opening, introduce a genuine handover, a rejected handover, a freeze, a reversal and a different project. Ask about current action, earlier authority and an untouched obligation. Hold out entire wording and scenario families. Once this works with supplied evidence, substitute weighted retrieval and require the system to find its own amendments. Count the first failing stage and every downstream consequence.
4. **Decide on joint outcomes.** Score complete groups, required changes, unrelated regressions, unsupported actions, unnecessary holds, calls, tokens, storage and latency. Compare at matched total cost for one request and repeated requests separately. Reject a candidate if its gains depend on extra reads, extra false permissions, losing unchanged decisions or using answers from future probes. If the supplied relationship fails, fix the reader first. If only the model relationship fails, target that specific distinction for training.

Keep the standalone track separate. A 1,024-token handoff must carry its own conditions and essential source wording before any future questions arrive. Test real five-cycle rollouts against Opening, Windowed and the published template with one common reader. An archive-assisted result cannot qualify a standalone candidate. Preserve the reserved histories until the mechanism and decision criteria are fixed.

## Reproduce offline

The first command needs only the checked-in panel. The remaining commands require the [local checkpoint prerequisites](inventory-checkpoint.md#replay), historical Git objects and the sealed development responses. No new inference is enabled.

```sh
python3 -B -m research.scripts.robustness
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
datasets/compaction-evals/venv/bin/python -B -m research.scripts.continuity --verify-local
datasets/compaction-evals/venv/bin/python -B -m research.scripts.robustness --runner target/debug/examples/turn_inventory
python3 -B -m unittest research.scripts.test_robustness
```
