# When is a reported choice binding?

**Retain the reported choice and its governing evidence together.** Qwen4 selected the right action on 70/78 controlled cases when asked who the motion concerned and how the board ruled. Only 51/78 readings had both facts right. Ten initially correct actions broke under a subsequent correction. A separate approval check declined all 13 actual team choices reported in the development documents. Neither approach is ready to govern automatic updates.

We used the same four CompactBench Practice 2.0.1 development histories 26–29 as the [ordered quote study](quote-memory.md). Two new local rounds used `qwen/qwen4-35b-a3b`, temperature zero, reasoning off, JSON schema, 256 output tokens maximum. All 312 calls finished. No reserved history, production change or new benchmark score. The interventions share 13 source statements. Counts describe these examples, with no independence assumption.

## Check the writer against the original list

The [offline reviewer](../research/scripts/quote_review.py) keeps each original list independently of the saved writer. It scans incoming user and tool lines for a list topic and an ordinal, recommender, regional comparison, price extreme or deferral. Resolve the mentioned operation against the original order without assuming it took effect. Flag a missing selection, a change unsupported by a reference, or a disagreement with what the reference would select. Keep a dispute open through subsequent silence. A fresh matching reference closes it in this diagnostic.

| Saved Qwen4 writer | Bad list states / 100 | Immediate flags | First errors caught | States flagged with persistence | Correct states flagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spend | 20 | 13 | 8/8 | 20 | 0 |
| Grounded | 18 | 12 | 7/7 | 18 | 0 |
| Windowed | 18 | 11 | 6/6 | 18 | 0 |

All 36 events were identifiable among 44 topic mentions outside the list turns. The 36 lines with addresses cost 933 cl100k tokens across the four histories, excluding list storage and surrounding context. Each writer encounters the same events. The earlier missing-PICK trigger caught three of 22 event errors. Disagreement caught all 22. The four-history vocabulary was visible during design and the scan assumes the original list arrives first. These are retrospective warnings. No writer was repaired.

A proposal to choose the second quote and a decision to choose it can give the same check result. A writer that adopted a rejected quote could agree perfectly with this reviewer. We tested that risk next.

## Round one and the follow-up on the same minutes

For each of 13 tool-reported choices, keep the list and the clause fixed. Cross two projects with three board outcomes, approved, proposed and rejected. Both project names occur in each example. A rival motion has its own project and disposition. Some examples identify the motion directly, some use an intermediate docket number and others refer to the quoted motion implicitly. One placement and form per source, fixed within its six cases. Each request contains up to three lines on either side of the focal quote. Only approval for the active project authorizes a change.

* [Direct](../research/scripts/quote_pilot.py) receives the minutes, active project and four ordered offers. It returns an offer number, no change or unknown.
* [Source](../research/scripts/quote_pilot.py) receives just the minutes. It copies the project and returns a ruling. The host checks the copied words occur in the evidence and applies the independently resolved operation only for a local approval. The fixture makes every operation mechanically identifiable. An incorrect project string that appears in the text can still cause a spurious hold.
* [Approval only](../research/scripts/quote_gate.py) is the second round, designed after seeing the first. It receives the active project and the same minutes. It chooses apply, keep or unknown. Applying uses the same host resolver as Source.

A group requires all six decisions right. An unresolved case earns no credit. A false change selects any offer when the correct action is to preserve the prior choice. Token counts are provider input plus output, separated below. They exclude host work and future delivery.

| Reader | Correct / 78 | Correct local approvals / 13 | False changes / 65 | Unresolved | Groups / 13 | Input | Output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Always keep | 65 | 0 | 0 | 0 | 0 | 0 | 0 |
| Direct | 13 | 10 | 62 | 0 | 0 | 27,972 | 819 |
| Source | 70 | 10 | 4 | 2 | 9 | 15,546 | 1,562 |
| Approval only | 64 | 10 | 11 | 0 | 4 | 16,752 | 528 |

Direct returned the offer described by the statement on 58/78 trials, including cases where it should have left the choice alone. It also chose the wrong offer on three local approvals. Removing the offer selection task changed the prompt, the available evidence and the response schema together. The source and approval arms also get an accurate host resolver. The contrast cannot isolate any one of those changes.

Requiring both Source and Approval only to apply would have admitted eight legitimate changes and three false ones. This is a post hoc intersection of saved outputs. Agreement alone does not establish authority.

### Are the right facts still available after the decision?

The [offline audit](../research/scripts/quote_transfer.py) reuses the exact Source replies. Check two independent amendments. First explicitly set the project to the active one, keeping the recorded ruling. Then start over and explicitly approve the motion, keeping the recorded project. No reader saw either amendment. The scorer uses the same mention check and choice resolver as at adoption.

| Requirement | Passed / 78 |
| --- | ---: |
| Correct project | 57 |
| Correct ruling | 63 |
| Both fields exact | 51 |
| Correct action now | 70 |
| Correct after setting the project | 69 |
| Correct after setting the ruling | 63 |
| Correct now and after both independent edits | 60 |

Nineteen correct immediate answers had at least one wrong field. Ten broke after an amendment. Six of 13 groups passed all three action checks and only four preserved both fields throughout. For example, mistaking a foreign rejection for a local rejection leaves today's decision alone. A later approval makes that error consequential. Distinguishing rejection from proposal may matter for other questions even when both imply no change under these edits.

## Round two on the original documents

Use the full numbered ticket or engineering notes, mark the source line and provide the active project. Under the exercise convention a recorded team choice in the ticket or working agreements stands unless qualified. No motion identifiers are added. Compare each unchanged original with five edited versions of that same line. The model decides only whether the choice took effect.

| Wording | Required | Correct / 13 |
| --- | --- | ---: |
| Original document | Apply | 0 |
| Awaiting a vote | Keep | 13 |
| Voted down | Keep | 13 |
| Foreign adoption for comparison | Keep | 13 |
| Other team rejected, local team adopted | Apply | 9 |
| Initially rejected, final vote adopted | Apply | 13 |

The total was 61/78 with zero false changes, 22/39 valid changes and **zero complete groups**. All 13 original answers were keep. These 78 requests consumed 35,730 input and 559 output tokens. The source line was supplied, so this measures acceptance under a specific prompt. Wording, document length and task convention changed from the minutes. This is evidence against using a separate binary check as the final arbiter. It cannot establish why the model withheld the original decisions.

## How much governing evidence fits?

The [offline controls](../research/scripts/quote_authority.py) cross the same 13 reports with all three reference forms, eight placements and six project/ruling combinations. The minutes here use a fixed local approved distractor. The live pilot varied the distractor and used one placement per report. The scorer reads only the serialized packet and prior lists, using an exact grammar for the inserted sentences. An unknown field stays open unless the other field determines the result. A six-case group must preserve the correct state of **all lists**, including source addresses and prices, now and after both independent amendments. Missing support earns no credit.

| Evidence retained | Motion number / 104 | Docket / 104 | Implicit / 104 |
| --- | ---: | ---: | ---: |
| Vendor line only | 0 | 0 | 0 |
| One adjacent line each way | 26 | 0 | 26 |
| Lines sharing the focal identifier | 104 | 0 | 0 |
| Follow identifiers to closure | 104 | 104 | 0 |
| Closure plus adjacent lines | 104 | 104 | 26 |
| Three lines each way | 104 | 104 | 104 |
| Entire document | 104 | 104 | 104 |

The wide window succeeds because every inserted fact is within three lines. There is no claim that fixed windows cover real documents. The synthetic grammar has one quoted motion per document and unambiguous identifiers. A reference to a motion never grants real permission.

The [capacity replay](../research/scripts/quote_capacity.py) puts one pending report at a time beside the full quote lists and all previously visible unrelated rows from the three saved writers. The prior state retains the last selection on the affected list, or no selection if this is its opening. Other choices are fixed to the reference state. Each of 1,872 controls gets three frozen backgrounds. The combined artifact cap is 1,024 cl100k tokens. Fallback tries identifier closure first and widens to three lines each way if either project or ruling is unavailable. That test uses the controlled parser at write time.

| Evidence | Fits / 5,616 | Fits with both fields recoverable | Peak tokens before refitting |
| --- | ---: | ---: | ---: |
| Entire document | 0 | 0 | 1,524 |
| Three lines each way | 1,032 | 1,032 | 1,077 |
| Identifier closure | 4,320 | 2,496 | 1,055 |
| Closure with fallback | 2,832 | 2,832 | 1,077 |

Protect the entire affected list and every current choice, then use the [operation allocator](quote-memory.md) on the remaining alternatives. Both wide and fallback preserved the pending operation, the project and the ruling in all 5,616 bounded packets. Fallback lost 8,376 supported hypothetical operations across the other lists, versus 20,232 for wide. It preserved all tested operations on 3,600 packets versus 1,680. The worst loss was ten for either strategy. This prices one pending report with supplied bindings. Simultaneous disputes, open-ended language, inaccurate interpretations and future model behavior remain unmeasured.

## Decision and reproduction

Keep the original list address, the candidate operation and the evidence governing its use independently available. The next test should require the model to point to the words linking a report to the relevant project and disposition, with explicit support for ordinary team decisions that have no vote or identifier. Test the untouched documents first. Count false adoptions, silent holds, complete groups and amendment failures separately. Do not promote a reader on immediate accuracy alone.

The pilots pin their exact panels and requests. Round one has panel prefix `a0ea1418ad4c` and receipt chain `34ba430fd942`. Round two has `df63ccc16f98` and `b6f175c34acd`. The following commands are offline. The replay commands require the cached development generator, cl100k vocabulary, historical Git objects and saved receipts described in the [quote study](quote-memory.md). The new response audit checks both complete chains. No dataset or response log is checked in.

```sh
python3 -B -m unittest research.scripts.test_quote_authority research.scripts.test_quote_memory
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
py=datasets/compaction-evals/venv/bin/python
for module in quote_review quote_authority quote_capacity quote_pilot quote_gate quote_transfer
do
  "$py" -B -m "scripts.$module"
done
```
