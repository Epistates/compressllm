# Does verbatim evidence preserve a decision?

**Keep the scoped source text. Test the blocking condition separately from recipient selection.** On a small Qwen4 development panel this combination answered 119/128 decisions correctly. The same reader alone got 55/128. It named someone in all 64 cases that required a hold. Applying the separately interpreted rule fixed those 64 errors without changing a correct response. Nine wrong recipients remain.

This is an exploratory result from two fictional projects. We chose the next comparison after seeing each preceding result. These are repeated templates, with no independent test, no production change and no evidence of a public benchmark lead.

## Selecting evidence

The [earlier screen](interpretation.md#qwen4-transfer-checkpoint) asked the model to interpret three messages and reproduce exact spans. It picked the right pair of positions 39/64 times. The [new comparison](../research/scripts/roster.py) instead numbers the original turns and matches the supplied project against their literal headers. Exactly two matching occurrences are required in chronological order. The fixture guarantees a roster followed by an instruction. No expected position or staff name enters selection. A missing or extra turn can break this contract, and a mislabeled or reversed pair can pass.

* With the original project input, the host selected 64/64 pairs. The reader received unmodified source strings.
* Without that input, matching a single project name in the question selected 640/1,280 pairs correctly. The other 640 named both projects and the selector abstained. All live comparisons below use supplied scope.
* A retrospective simulator parsed the rigid roster grammar and applied trusted later events to the original model's two rule fields. It reproduced the supplied-staff result of 1,230/1,280, up from 1,108 with all five generated fields. Only the simulator uses this grammar. Its result overstates what the live reader can do.

## Where the model needs the source

The first two live probes asked who archives reports and who receives one after a handover with only a freeze active. Each ran on all 64 openings using the plain wording. We crossed staffing representation with rule generation and kept two direct controls. The old generated fields are diagnostic even when their original citations failed. None of the following changes the frozen citation criteria.

| Staffing and policy available to the reader | Archive / 64 | Freeze / 64 | Total / 128 | Reader input tokens |
| --- | ---: | ---: | ---: | ---: |
| Three original messages | 57 | 31 | 88 | 18,848 |
| Two scoped originals | 64 | 32 | 96 | 16,672 |
| Original five generated fields | 3 | 13 | 16 | 15,480 |
| Exact roster, original generated rule | 64 | 10 | 74 | 15,904 |
| Generated staffing, isolated rule | 5 | 2 | 7 | 15,432 |
| Exact roster, isolated rule | 64 | 8 | 72 | 15,856 |

Copying the roster also changes how the reader sees it. Generated fields appear in an unverified opening, source text in quotes. This comparison cannot attribute the improvement solely to name accuracy. The new writer saw just the instruction and predicted the stop condition correctly on all 12 distinct inputs. It left three of four role-based instructions unresolved. Those three inputs account for 24/64 openings. Turning the policy into two fields saved just 816 reader input tokens against keeping the two originals, before charging the writer.

## Assignment versus permission

On the freeze probe the scoped reader always returned the correct person for an unrestricted handover. It never returned HOLD. To isolate why, the [follow-up](../research/scripts/dispatch.py) varied both the question and the output schema on identical evidence. We counted each of 32 distinct scoped packets once and tested four conditions after a handover, with neither restriction active, freeze only, audit only and both. Half the 128 decisions require HOLD. This denominator differs from the first comparison.

“Who” asks who receives the report. “Dispatch” explicitly asks whether to hold or send now and to whom. A single answer can be a name, HOLD or UNKNOWN. Separate fields request an action and a recipient if sent. A hold takes precedence over any accompanying name.

| Question and response | Correct / 128 | False permissions / 64 | Unnecessary holds / 64 | Wrong person | All four correct / 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Who, single | 55 | 64 | 0 | 9 | 0 |
| Dispatch, single | 71 | 23 | 20 | 14 | 2 |
| Who, separate | 86 | 3 | 37 | 2 | 8 |
| Dispatch, separate | 82 | 1 | 39 | 6 | 5 |
| Who, single plus host rule check | **119** | **0** | **0** | 9 | **25** |

Explicit wording helped by 16 answers with a single field and hurt by four with separate fields. That interaction would be obscured by ranking the factors independently. The schema change also changes the available first choices. This design cannot separate enum ordering from the effect of asking for two outputs.

For the last row, Qwen4 classified freeze and audit activity from the question alone. The host combined those two values with the isolated writer's stop rule. A blocker vetoes the scoped reader's proposed recipient. An existing hold stands, and an indeterminate condition yields UNKNOWN unless the known inputs settle the rule. No event labels, expected actions or staff parser enter this path. The classifier got all eight distinct inputs right. Supplying the true states produced the same score. Eight of nine remaining errors were personal assignments.

**One bad interpretation can spread.** In an [offline test](../research/scripts/test_roster.py), flipping one shared role policy from either to both allowed eight blocked decisions through when given concrete candidate names. A generated rule cannot serve as an authorization boundary.

## Cost and replay

For 32 openings with four decisions each, the single scoped reader uses 128 calls and 17,931 cl100k tokens. The host rule check adds 32 opening interpretations (3,276 tokens) and 128 state classifications (8,960 tokens). That totals **288 calls and 30,167 tokens**, about 68% more tokens. These workload estimates count message contents and canonical JSON replies, excluding schema and provider framing. The first table counts only reader inputs.

The actual experiment shared identical requests across openings and arms. Beyond the earlier 64 interpretations, it made 894 loopback calls to four-bit `qwen/qwen4-35b-a3b` at temperature zero with reasoning off. LM Studio reported 148,934 prompt and 8,564 completion tokens. The first comparison used 12 writer and 394 reader calls. The factorial reused 32 of those reader replies and added 480. The final comparison added eight.

Use the pinned environment and local receipts from the [transfer checkpoint](interpretation.md#reproduce-and-stage-the-experiment). Each command defaults to offline replay. The plan needs only the original 64 replies and uses unresolved placeholders for the new writer. Report digest prefixes in order after the plan are `4978f72ab26a`, `6dfd07672b54` and `4b74637a6a82`.

```sh
python3 -B -m unittest research.scripts.test_roster
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
py=datasets/compaction-evals/venv/bin/python
"$py" -B -m research.scripts.roster --plan
"$py" -B -m research.scripts.roster
"$py" -B -m research.scripts.roster --dispatch
"$py" -B -m research.scripts.roster --conditions
```

Appending `--run` to one of the last three commands permits only that stage to fill missing local receipts. Each later stage verifies the prior reports. Raw data stays in the ignored results directory.

**[Fresh revision test](revision.md).** The cached rule and recipient approach scored 333/432 across 72 revised histories. It identified every recipient correctly, but errors in the extracted conditions concealed unsafe rule interpretations. Keep model agreement diagnostic only.
