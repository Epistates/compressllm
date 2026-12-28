# What happens when an old rule comes back?

**Keep the source position of a withdrawal even when its positive rule disappears from the summary.** Late review can recover a surviving obligation. It can also bring back a requirement that ended yesterday. For a complete assignment to a known subject, retain the latest applicable source and its disposition, including an explicit ending. Use the order in the original history to reconcile late readings.

Two offline experiments extend the [source review audit](review-trace.md) on CompactBench Practice 2.0.1 histories 26–29. The first measures when the sources behind real cached Qwen4 failures would have been available. The second changes the histories and simulates a reviewer with known subject bindings. Neither experiment measures new reader accuracy. Inference stayed paused.

## Repeated review of the original four histories

Before each of four updates, spend a fixed allowance revisiting **prior** sources. Always retain the incoming material. The [scheduler](../research/scripts/reinspection.py) sees the prior user and tool lines in source order, their costs and how often it selected each occurrence. It sees no draft, question, grade or upcoming turn.

- **Top** repeats the prior study's ranking by distinctive phrases. Name priority moves mentions of the introductory name ahead of other lines.
- **Rotate** prioritizes lines with fewer visits, breaking ties by the same ranking.
- **Half** reserves up to half of each allowance for lines seen exactly once and rotates through the remaining candidates. The first batch has no retries. The replay also reports a quarter reserve and rotation after two passes. We added the reserves after observing that pure rotation never revisited a line here.

The first four counts below use the same 32 amendment gaps as before. The refresh check requires incoming changes plus earlier evidence for missing fields that lack support in the prior handoff. The full trail includes original statements and superseded changes for the entire question. The last coverage column includes successful cases too. Each gap counts once at its start. These are 15 distinct changes repeated across three writers. Nine gaps involve one freeze on history 29.

| Prior tokens per update | Policy | Refresh with latest batch / 32 | Last two / 32 | All batches so far / 32 | Full trails so far / 32 | All changed questions with full trails / 102 | Peak accumulated tokens |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | Name, top | 21 | 22 | 22 | 16 | 33 | 1,501 |
| 1,024 | Name, rotate | 17 | 24 | 25 | 19 | 57 | 4,087 |
| 1,024 | Name, half | 22 | 23 | 23 | 20 | 57 | 2,587 |
| 4,096 | Name, top | 26 | 26 | 26 | 25 | 72 | 5,716 |
| 4,096 | Name, rotate | 14 | 21 | 32 | 32 | 93 | 16,382 |
| 4,096 | Name, half | 22 | 28 | 29 | 29 | 90 | 10,243 |
| 4,096 | Plain, top | 25 | 25 | 25 | 21 | 78 | 5,858 |
| 4,096 | Plain, rotate | 17 | 25 | 32 | 32 | 99 | 16,377 |
| 4,096 | Plain, half | 21 | 25 | 25 | 22 | 84 | 10,257 |

**The 32/32 result requires memory between reviews.** With name priority, 1,516 of the top policy's 2,361 selected occurrences were repeats at 4,096 tokens. Rotation exposed 2,313 distinct occurrences, with no repeats. Restricting the reviewer to the latest batch reversed the comparison. The half reserve helped with a two-batch window but still missed some full trails.

The accumulated columns give credit if the needed sources appeared by that update, even in different batches. This assumes earlier information can be used perfectly. Peak cost counts all distinct selected JSON rows retained in the largest single history, with addresses, roles, tool names and newlines in cl100k. It excludes the incoming material, instructions, any model output and storage index. The host could retain references instead, but reopening those rows would spend additional input. No 1,024-token standalone artifact was produced.

## Same edits, different surviving obligations

The [paired experiment](../research/scripts/survivors.py) starts from eleven reviewed opening rules with no subsequent amendment in the original panel. It takes every ordered pair within a history, giving 20 pairs. In both worlds the initial handoff knows the second rule and omits the first. The first rule applies in one world and a rejected proposal replaces it in the other. Everything after the opening is identical. We keep the original updates and append one user message at the end of each.

1. Withdraw the second rule.
2. Describe its reinstatement on another project only.
3. Reinstate it here.
4. Withdraw it here again.

For example, an earlier obligation to get approval for new dependencies can be binding or a rejected idea. Subsequent changes to a deadline for deleting account data leave that distinction intact.

The simulator supplies exact interpretations for the two subjects only on delivery of a selected quote or a fresh edit. A missing quote leaves the first subject unknown. A negative verdict requires evidence as well. The two latest dispositions and their source positions carry forward. A paired check requires both subjects correct in both worlds at the same update. Whole paths must pass all four checks. No answers or labels enter scheduling.

Two additional controls change the opening. **Matched labels** prefix both sides with approved or rejected proposal language. The replay verifies identical selected addresses and costs throughout both paths. **Project swap** changes only the project name on the original line, keeping the serialized token count equal. In the second world the statement belongs elsewhere. The simulator requires explicit identification of that fact. A system that simply omits the other project's rule could still behave correctly on a narrower task.

| Tokens | Policy | Original vs rejected / 80 | Whole paths / 20 | Matched labels / 80 | Project swap / 80 | Original after first review misses / 80 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,024 | Name, top | 47 | 11 | 80 | 0 | 33 |
| 1,024 | Name, rotate | 64 | 11 | 80 | 0 | 0 |
| 1,024 | Name, half | 60 | 11 | 80 | 0 | 37 |
| 1,024 | Plain, rotate | 50 | 11 | 80 | 50 | 0 |
| 4,096 | Name, top | 80 | 20 | 80 | 8 | 60 |
| 4,096 | Name, rotate | 80 | 20 | 80 | 59 | 0 |
| 4,096 | Name, half | 80 | 20 | 80 | 47 | 57 |
| 4,096 | Plain, top | 68 | 17 | 80 | 68 | 51 |
| 4,096 | Plain, rotate | 77 | 17 | 80 | 77 | 0 |
| 4,096 | Plain, half | 70 | 17 | 80 | 70 | 45 |

Adding explicit disposition labels made every survivor easy to retrieve. Changing only the project made name priority brittle. In the last column we silently drop the first reinspection of the overlooked statement in each world. A perfect repeat can recover it from the next update onward, so at most 60 checks can pass. Pure rotation failed every one. These are injected failures with no estimated frequency.

## Order and omission are separate risks

Use the original-versus-rejected panel with name priority and rotation at 4,096. There are 40 paths and three updates per path where the second rule must be inactive.

| Intervention | Incorrect revivals / 120 |
| --- | ---: |
| Apply late readings in completion order after fresh edits | 80 |
| Keep source order but delete the position when a rule ends | 80 |
| Keep the latest position and disposition for each subject | 0 |
| Same, but overlook the first withdrawal on arrival | 40 |
| Same, but misattribute the other project's reinstatement | 40 |

Processing old quotes first also had zero revivals in this configuration. It failed twice with plain ranking and a half reserve at 1,024, when an older positive statement resurfaced during an update that left the local rule alone. Retaining the ending protects that case. The simulation assumes a single stable history, unambiguous subjects and complete assignments. Relative edits, authority disputes, changed permissions and competing branches need additional checks. Source order cannot correct an invented binding.

The [follow-up experiment](retry-review.md) splits each allowance into two packets so a second reading can happen before the first deadline. With name priority at 4,096, the half reserve recovered 71/80 original-versus-rejected checks after a silent miss. Targeted retries reached 77 with reliable warnings and zero in silence.

## Reproduction

Use the [cached development environment](gaps.md#reproduce). The historical audit verifies the original panel and checks the top policy against the prior supplement results. The paired simulation uses edited copies of the four pinned histories. Both commands block network connections. Tests need no datasets.

```sh
python3 -B -m unittest research.scripts.test_reinspection
export PYTHONPATH=datasets/compaction-evals/drift/src
datasets/compaction-evals/venv/bin/python -B -m research.scripts.reinspection
datasets/compaction-evals/venv/bin/python -B -m research.scripts.survivors
```
