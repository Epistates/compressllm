# Which interpretations can a later observation settle?

**Continuing a session and reapplying an old instruction require different evidence.** In a closed two-field simulation, observing a literal write that changed the value settled every subsequent literal replacement. A repeated value left 80 of 416 next answers uncertain. Reapplying an instruction to another starting state can still require knowing which field it originally assigned.

The [previous study](occurrence.md) found that Qwen4 could miss the correct interpretation in both option orders. This [experiment](../research/scripts/occurrence_trace.py) compares keeping complete readings, keeping all legal programs, and reopening the source. An execution record is **privileged synthetic data** from a fixture, independent of the model. No real execution logs, reserved histories or production behavior are involved.

## Reapply the same instruction

Reuse the Sumi and Jay development panel. Each of 72 instructions has three scored starts. Generate a separate record from the fourth start, Sumi under the either-check policy. Record the resulting pair, then the pair after explicitly assigning Jay. The fixture computes these observations separately from the candidate interpreter. No scored start is used in the record. All three questions share one record. The 12 missing or circular controls have no valid execution. The intact reader produced zero programs on these. Record-based methods and direct reading exclude them, so these results do not test whether a host can recognize missing authority.

* **Intact** keeps complete mappings from either option order if both adoption readings agree. Never combine fragments. Return each initial or later pair only when all surviving programs agree on that pair. This recovers 12 later answers beyond the earlier requirement for a unique program.
* **Filter** drops programs contradicting the record. No surviving programs means abstain. Of four instructions whose true interpretation was absent, filtering exposed three contradictions and silently retained one error.
* **Adaptive** begins with the eight binary conditional programs and rejection. Use the record first. If interpretations still differ, read the decision passage in both option orders. If they agree, constrain adoption and timing. If ambiguity remains, read both proposal clauses together to choose the assigned field. These model decisions can be wrong. The method uses 108 decision calls and 12 direction calls on this panel.
* **Generated** replaces the independent record with a direct Qwen4 prediction at the fourth start. Only 30 of 72 records matched the fixture exactly. Treat this as a negative control.
* **Reopen** asks Qwen4 for both pairs from the source at each scored start. The matched comparison adds the same record to each request. Direct reading must choose a pair. The [layout follow-up](../research/scripts/occurrence_order.py) moves that record to the beginning of the JSON object, keeping the same fields, instructions and schema.

| Method | Later correct / 216 | Wrong | Unresolved | False permissions | Complete pairs / 36 | Calls | Model tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reopen | 130 | 86 | 0 | 24 | 0 | 216 | 42,871 |
| Reopen with record | 24 | 192 | 0 | 25 | 0 | 216 | 62,010 |
| Reopen with record first | 60 | 156 | 0 | 20 | 0 | 216 | 62,054 |
| Intact | 198 | 6 | 12 | 2 | 28 | 504 | 61,872 |
| Intact filtered by record | 205 | 2 | 9 | 0 | 32 | 504 | 61,872 |
| Record alone, nine programs | 120 | 0 | 96 | 0 | 9 | 0 | 0 |
| Record and decision | 192 | 0 | 24 | 0 | 30 | 144 | 13,056 |
| Adaptive | 214 | 2 | 0 | 0 | 35 | 120 | 10,996 |
| Generated | 151 | 47 | 18 | 12 | 7 | 193 | 25,468 |

A complete pair requires all initial and later pairs in both sentence orders. A false permission predicts the weaker both-checks policy where either check should block delivery. Adaptive fixed all 86 old later mistakes but broke two correct answers. The observations do not establish authorization to act.

Each host method using a record consumes 72 records, one per instruction. These cost 2,796 cl100k tokens as standalone canonical JSON in total. The two direct record variants consume the equivalent of 216 records in their prompts, already charged above. Generating a proxy is charged as a separate call per instruction. Model tokens count system and user text plus canonical JSON answers, excluding provider framing and schemas, before request deduplication. Acquiring authoritative records has unknown operational cost. Five distinct records and six decision requests recur across templates. This is a development comparison, with no claim about latency or public benchmark standing.

### Why adding context hurt

In the first layout, 166 incorrect final pairs matched the separate record's final pair. Moving the record first reduced that count to 96. Violations of the query's explicit replacement fell from 127 to 55. Forcing just that replacement in the host yielded 72 and 76 correct later pairs respectively. The other field still mattered. Matching the record is consistent with confusing executions, though it does not establish the model's reasoning.

### What remains ambiguous

With adoption values alone the adaptive reader scored 213 with one false permission. Observing a later rule replacement instead of a recipient replacement also scored 214 with zero false permissions. The record alone identified 120 answers with the recipient replacement and 66 with the rule replacement. The scored questions are asymmetric across fields.

An exploratory replay on the three earlier panels varied the last direction read. Each panel has 216 later answers. Checking the reversed proposal uses an extra direction call only when needed. Disagreement leaves both interpretations in play.

| Panel | Adaptive correct / wrong | Reversed check correct / unresolved | Allow literals too, correct / wrong / unresolved |
| --- | ---: | ---: | ---: |
| Vera and Hugo | 216 / 0 | 216 / 0 | 178 / 0 / 38 |
| Omar and Leah | 212 / 4 | 208 / 8 | 176 / 2 / 38 |
| Sumi and Jay | 214 / 2 | 212 / 4 | 178 / 1 / 37 |

The reversed check yielded 636 correct, 12 unresolved and zero wrong across these repeated templates. It lost six correct answers alongside the six errors. Two of those errors were false permissions. In each panel all 12 direction requests followed a one-time write leaving both values unchanged. Substituting the true assigned field in hindsight solved all of them. Always knowing an approved mapping is a bijection is a strong assumption. Adding four legal constant assignments exposes how much it buys, even though none was actually used.

## Continue the same session

A separate exhaustive check uses all 13 programs, all four starting pairs and all four literal writes. Given the trusted adoption pair, keep every compatible [current pair and live target](lifetime.md#how-small-can-the-state-be-after-adoption). Advance each state through a known write, filter by the observed result if available and merge identical states. Score every possible **next** literal write against a reference retaining the full program. There are 104 histories in each row, including repeated states. This check makes no model calls.

| First write | States uniquely resolved / 104 | Next correct / 416 | Unresolved | Snapshot alone correct / 416 |
| --- | ---: | ---: | ---: | ---: |
| Changed, observed | 104 | 416 | 0 | 400 |
| Same value, observed | 24 | 336 | 80 | 400 |
| Changed, result missing | 24 | 336 | 80 | — |
| Same value, result missing | 24 | 336 | 80 | — |

None of the sets lost the actual state. A snapshot alone guesses that no live rule remains and makes four false permissions in each observed row. Keeping uncertainty sacrifices coverage on repeated writes.

An explicit write cancels any dependency targeting the written field. The only possible surviving dependency targets the other field. In this binary grammar it must flip that field exactly when its input changes. Given an actual input change, observing whether the other field flipped therefore identifies the remaining live target. A repeat cannot reveal that distinction. Two one-time edits leading to the same current values have identical futures under literal replacements, even if they would disagree on a new start.

This argument fails for a many-to-one dependency, a hidden concurrent edit or an unobserved side effect. The [partial observation study](partial-effects.md) tests larger domains, non-injective rules and missing result fields on the same branch. Preserve scope, revision and write identity even for unchanged values. Keep the source for provenance, undo and reapplication. Do not grant model-generated observations the authority of a host receipt.

## Reproduction

The two local Qwen4 runs used temperature zero and reasoning off. The 288-request comparison and 216-request layout follow-up used 144,168 provider input and 16,695 output tokens together. Plan prefixes are `59aca91e7cc64539` and `6388a46a8977610b`. Sealed report prefixes are `84acc6c93751` and `56295b05c629`. The offline cross-panel audit has digest prefix `95297bed9b22`.

Tests, plans and continuation need no data. Other commands use local [occurrence receipts](occurrence.md#reproduction-and-next-experiment) and the pinned tokenizer. Only explicit `--run` on the two study modules can fill missing local Qwen4 calls. The parent-only replay uses the transfer receipts. The audit additionally needs the earlier link and direction receipts.

```sh
python3 -B -m unittest research.scripts.test_occurrence_trace
python3 -B -m research.scripts.occurrence_trace --continuation
python3 -B -m research.scripts.occurrence_trace --plan
python3 -B -m research.scripts.occurrence_order --plan
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
py=datasets/compaction-evals/venv/bin/python
"$py" -B -m research.scripts.occurrence_trace --offline
"$py" -B -m research.scripts.occurrence_trace
"$py" -B -m research.scripts.occurrence_order
"$py" -B -m research.scripts.occurrence_trace --audit
```
