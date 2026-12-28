# Can one interpretation serve several requests?

**Keep the eight combinations of three mechanisms.** The [earlier eight-row screen](mechanisms.md) used four factors and confused a main effect with an interaction. Here eight rows cover the entire design. The third choice reuses direct answers already in the experiment. We can measure all interactions without spending a call on an extra configuration of that choice.

We built the [proposed comparison](decision-reliability.md#the-experiment-worth-running-next) with fictional projects and supplied evidence. **The first 64 transfer interpretations have now run on local Qwen4.** A separate [scoped reader comparison](scoped-dispatch.md) has also run. The nickname panel, guided interpretations and full factorial remain unrun.

## Qwen4 transfer checkpoint

**Stop before the full comparison.** Only 11/64 openings had both valid citations and five correct fields. The model received three quotes, a project and a topic before seeing questions or later events. LM Studio ran `qwen/qwen4-35b-a3b` at four bits, temperature zero with reasoning off. The 64 calls used 15,360 input and 3,712 output tokens. All returned five concrete values.

| Frozen citation check | Five fields correct | At least one wrong | Total |
| --- | ---: | ---: | ---: |
| Passed | 11 | 10 | 21 |
| Failed | 14 | 29 | 43 |
| Total | 25 | 39 | 64 |

The correct pair of occurrence numbers appeared in 39 replies. Three of the 21 accepted replies pointed at the wrong pair. Across all 64, 28 replies included a span shorter than two words, 22 had a span that failed exact matching and seven failed ordering. These defects overlap. A real quotation did not guarantee an accurate statement about its contents.

The frozen compact-only arm could deliver **420/1,280** later requests. The other 860 would need fallback or count as misses. The 420 produced 400 distinct prompts with no contradictory answer labels. This is a ceiling. The later reader study uses only two probes per opening in its first comparison.

### What the saved replies reveal

The [post-hoc audit](../research/scripts/transfer_audit.py) also inspected the five raw fields before citation validation. The stop condition was correct on 64/64, the original lead on 58, the approver on 54, the personal versus role assignment on 51 and the archivist on 39. All 25 wrong archivist predictions were Lee. The fixtures use few names and two projects. We cannot infer whether names, order or the other project's roster caused this pattern.

* Moving the same competing message from first to last changed at least one field in 21/32 pairs. Only five pairs had every field correct in both positions.
* Changing only the stop condition produced the correct condition in both members of all 32 pairs but changed another field in 20.
* Changing only personal versus role delivery got that relationship right on both sides in 19/32 pairs. Six pairs yielded identical records even though a handover would require different recipients.

### What if a host applied those fields literally?

This simulation knows the type of every later event and the active restrictions. It reads incoming names from the corresponding update. It applies the proposed opening to ten probes in two wordings per history. It makes no model calls. Only the first row enforces the original citation check. All other rows are retrospective interventions.

| Opening used by the simulator | Correct / 1,280 | Wrong | Unavailable | All 20 correct / 64 |
| --- | ---: | ---: | ---: | ---: |
| Accepted records only | 380 | 40 | 860 | 11 |
| All raw field predictions | 1,108 | 172 | 0 | 25 |
| Supply correct recipient relationship and stop condition | 1,150 | 130 | 0 | 35 |
| Supply correct lead, approver and archivist | 1,230 | 50 | 0 | 51 |
| Supply all five correct fields | 1,280 | 0 | 0 | 64 |

Replacing the staffing fields fixed 122 decisions on net against 42 for the rule fields. The effects overlap. Correcting staffing also **lowered** the number of unambiguous prompts from 1,188 to 1,150. A spurious difference between incorrect records can distinguish two inputs by accident. Keep the collision measure as a diagnostic alongside explicit correctness.

**[Follow-up results](scoped-dispatch.md).** Keeping both scoped messages intact beat generating a new policy record. Checking the stop rule separately fixed 64 false permissions on 128 development decisions at higher cost. The frozen experiment and citation requirements stay unchanged.

## What the offline audit found

For every subset of record fields, replace the omitted values with `unresolved`. Construct the exact reader request, including later evidence and the question. Group requests by identical bytes. A reader that gives one answer per input can at best get the most common label in each group. A reader required to avoid every error on this panel can answer only the groups with unanimous labels. Both counts use hindsight. They are limits for a finite panel, not general guarantees.

With the original billing lead, approver and archivist supplied, two fields determine how a report should be routed. The recipient either follows the role or stays with the original person. The instruction blocks sending when either restriction is active or only when both are active.

| Additional information retained | Best possible correct / 1,280 | Unambiguous decisions / 1,280 |
| --- | ---: | ---: |
| Neither field | 1,088 | 896 |
| Recipient relationship | 1,152 | 1,024 |
| Stop condition | 1,152 | 1,024 |
| Both fields | 1,280 | 1,280 |

Each field alone adds 128 unambiguous decisions. Together they add 384. **The additional 128 require the combination.** For example, after a handover during a freeze, knowing that the recipient follows the role still leaves open whether sending is permitted. Knowing that sending is permitted still leaves two possible recipients. A selector that sums the value of isolated facts undervalues this pair.

The direction reverses for nicknames. With the earlier binding retained, adding the later effect alone yields 240 unambiguous decisions out of 256 and adding the destination alone yields 224, up from 32. Both together reach 256. Much of the information overlaps because a destination implies a move in this grammar. The [audit](../research/scripts/interpret.py) checks all eight nickname subsets and all 32 transfer subsets, including each pair's interaction with every other field present.

**Check for shortcuts before inference.** A first draft let project identity predict staffing. A second let a single staff name imply all three. The final [fixtures](../research/scripts/interpret_cases.py) vary each independently from a reference roster. A mention without a correction also prevents the prior binding and destination alone from implying the later effect. Every field now distinguishes at least one pair of otherwise identical requests. Yet with every field erased, hindsight can still answer 960/1,280 transfer requests correctly. A score of 75% alone is weak evidence of memory here. Only 384 of those 1,280 requests are unambiguous without the fields.

## Frozen comparisons

Each panel has 64 openings with three chronological user messages. Two concern the requested project. The other appears first or last. Each probe is asked plainly and with an instruction setting the other project aside. Every variant runs on every mechanism combination. The host supplies the project and topic for interpretation. Retrieval, inferred project scope and write-time discovery remain separate experiments.

* **Nickname** has 256 decisions. The opening covers assertion, implicit referent, confirmation, mention, denial, rejected quotation, reassignment or correction without an accessible original. The status control uses the [previous reader](inventory-checkpoint.md) unchanged. A separate question asks which rule the name designates. A name can exist with no known referent. Conversely a correction can state the current rule without establishing the earlier binding needed to call it a reassignment.
* **Transfer** has 1,280 decisions. The same opening branches into initial delivery, handover, rejected handover, freeze, audit, both restrictions, reversal and a change at the other project. Two more questions ask about the original approver and the continuing archive duty. A handover distinguishes personal from role appointments. Freeze and audit are crossed with that distinction. Later events are available to the applying reader only.

| Factor | 0 | 1 |
| --- | --- | --- |
| A | Interpret before seeing a question | Interpret with the question visible |
| B | Apply the record alone | Apply the record with all opening quotes and prefer original evidence |
| C | Accept the result, counting invalid responses as misses | Fall back to the direct reader on an invalid response or an unknown answer |

The interpreter proposes typed fields, two ordered occurrence numbers and verbatim spans. The host checks order, range and unique occurrences of at least two whitespace-separated words in each cited message. That checks provenance only. A citation to the competing project can still pass validation. We measure the selected pair separately. The applying reader sees expanded field names and any subsequent events. It never sees private answer labels or the interpreter's cited spans. Invalid records skip application. Unknown answers include legitimate uncertainty, so fallback can introduce errors. A confident wrong decision never triggers this fallback.

Three controls accompany the factorial. Direct reads the original quotes. Reread receives those quotes and the previous answer for reconsideration. Supplied uses the same compact renderer with the fixture's correct relationship. It diagnoses problems with the reader and has no deployable writer cost. The repeated workload reuses a blind interpretation per opening and a guided interpretation per identical opening and question. The cold workload charges a fresh interpretation on each request. Neither policy shares its reader calls across requests for cost accounting. The harness itself deduplicates exact requests across all arms.

### How to judge a result

Compare all rows within each panel. The primary measure is complete openings across all their probes. Also require agreement with the answer key on both wordings and both distractor positions, giving 64 nickname and 320 transfer quartets. Check both sides of required changes, regressions on unchanged decisions, unsupported recipients, false permissions, false bindings, unnecessary holds and malformed outputs. Retain losses against direct reading even when gains offset them. Report each factorial contrast as the mean at positive sign minus the mean at negative sign, multiplying the signs of included factors for interactions. The field interaction above uses a difference of differences in counts, a separate calculation.

Reject claims of improvement from a higher average that costs more at the same workload or introduces new false permissions. With two projects and repeated templates, these are paired diagnostics. A candidate still needs fresh scenarios and wording, unassisted linkage and a common independent reader before changing production. The offline comparison does not estimate latency or cross-model transfer.

### Cost before any model replies

The three quotes together occupy exactly 43 cl100k tokens on every nickname opening and 63 on every transfer opening, including JSON. The raw reference fields occupy 13–14 and 22–23 respectively. The actual request costs below include system messages, rendered field names, questions and updates. They exclude responses, schema and provider framing. The compact arm assumes the interpreter returns the reference fields.

| Workload | Direct input | Blind interpretation | Compact application | Combined input |
| --- | ---: | ---: | ---: | ---: |
| Four nickname reads per opening | 36,160 | 12,896 | 31,808 | 44,704 |
| Twenty transfer reads per opening | 195,776 | 13,376 | 162,176 | 175,552 |

Short workloads already favor direct reading on input cost. Transfer saves 20,224 input tokens across 64 openings under these assumptions. The model must also generate the record and citations. The scorer charges serialized replies and reports physical provider usage separately. Neither total represents an end-to-end speed measurement.

## Reproduce and stage the experiment

Use the pinned local Python environment with cached cl100k vocabulary. The first command runs tests without a dataset. The remaining commands compute the field comparisons and inspect local checkpoints. All commands below are offline.

```sh
python3 -B -m unittest research.scripts.test_interpret
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
py=datasets/compaction-evals/venv/bin/python
"$py" -B -m research.scripts.interpret
"$py" -B -m research.scripts.futures_local --interpret alias
"$py" -B -m research.scripts.futures_local --interpret transfer
"$py" -B -m research.scripts.transfer_audit
```

The last command requires the original 64 responses. The preceding replay checks raw receipts against the provider requests. The interpretation checkpoint starts with `05ff903e63d5`. The post-hoc audit pins the parsed response digest independently. The local receipts remain in the ignored results directory.

The [local driver](../research/scripts/futures_local.py) defaults to Qwen4. Only an explicit `--run blind` permits the first 64 loopback requests for the selected panel. It stops after recording interpretations and checking the reader ceiling. An invalid opening contributes no reachable answers in that screen. For example, in a synthetic test that kept every citation correct but turned every role assignment into a personal appointment, only 1,024 of 1,280 transfer decisions remained unambiguous. If a distinction is lost here, the compact-only reader cannot reliably recover it. First inspect those collisions before spending more.

A separate `--run all` resumes the same panel from saved receipts. Upper bounds including the initial 64 are 1,928 distinct calls for nickname and 9,152 for transfer. These assume no reuse among candidate application requests. Exact matches and invalid records reduce the total. The [offline CLI](../research/scripts/interpret.py) can instead export each successive wave with `--export` and take complete JSONL response files in order. The frozen fingerprint covers the fixtures, answer keys, prompt templates and comparison rows. No CompactBench histories are generated.
