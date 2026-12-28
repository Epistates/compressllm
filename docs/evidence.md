# Can we preserve evidence when two readers agree on a bad edit?

**Every historical draft and every reviewed change fit together at 1,024 tokens. Nine stale assertions survived too.** Preserving evidence protects against destructive edits. A reader still has to resolve the conflict. Expanding the experiment to all reviewed obligations exposed a separate limit. Even with perfect knowledge of which lines were missing and of future budgets, the best retention schedule lost ten of 95 source occurrences.

The [experiment](../research/scripts/evidence.py) uses cached Qwen4 handoffs from Practice 26–29. It introduces no new model responses. The two writers share four histories. The controls are synthetic and the layouts were developed on these data. Results measure storage, exact recovery and order. They say nothing about whether a model will take the correct action.

## Keep the draft and expose the disagreement

In the [earlier simulation](change-pilot.md), repeating a wrong current-row choice removed unrelated material in 302 of 318 trials. Repeating a false withdrawal passed every check in 56 of 56 trials.

This experiment gives the renderer the reviewed ticket addresses, the unmodified draft and the ordered events for each ticket. It never receives the proposed disposition or current-row ID. It appends the complete ticket bullets with turn and line numbers under a neutral Tickets heading. Each owner statement stays with its ticket, in order. The view contains no new assertion about which rule holds. Every successful decode must reproduce the draft, addresses, ticket lines and owner statements exactly. If the whole bundle cannot fit, the renderer returns no candidate. A caller can retain the old draft but must record that the evidence is incomplete.

The [earlier table defaults](rewrite.md) supply up to four layouts. Two optional transformations give at most 16 layouts per draft.

- If every WORK row starts with an uppercase project code, hyphen and digits, declare the most frequent repeated prefix once. Only bare numeric IDs in column one inherit it. Leading zeros, explicit exceptions and dependency columns survive.
- Try dot separators in PEOPLE, WORK and ORIGINAL ORDER when unambiguous. Require a local token saving including the marker. Skip blocks with literal periods or a following line that would appear to continue the table.

For example, the following row expands to `OPS-007|Open|Lee|OPS-4`.

```text
WORK [blank column 2 = Open] [prefix bare IDs with OPS-] [dot-separated]
007..Lee.OPS-4
```

Retokenize each complete candidate with cl100k. Prefer fewer tables with changed separators, then fewer shortened IDs and fewer inherited fields. The mechanism assumes the historical table grammar and single-line records. A reader could misread a shortened ID or a dot. The frozen table pilot tests only column defaults. These new transformations have no reader evaluation.

## Hold simultaneous changes fixed

Each historical snapshot includes every full withdrawal so far and any partial releases on arrival. Each synthetic snapshot changes the owner events for one arrival and keeps the other tickets intact. Counts below are cumulative as each formatting choice becomes available.

| Evidence to include | Plain | Column defaults | Also ID prefixes | Also dot separators |
| --- | ---: | ---: | ---: | ---: |
| Historical | 4/28 | 25/28 | 28/28 | 28/28 |
| Rejected quotation | 1/16 | 5/16 | 15/16 | 16/16 |
| Restored | 1/16 | 4/16 | 11/16 | 16/16 |
| Reapplied | 1/16 | 4/16 | 11/16 | 16/16 |
| Vote unresolved | 1/16 | 4/16 | 14/16 | 16/16 |

All 40 historical ticket occurrences survived. Each of the 16 restoration and reapplication pairs produced two different recoverable views. The views retain the same source and both decisions in opposite order. The earlier review supplied the source identity. This does not test automatic discovery, missing owner messages or incorrect provenance.

### A restoration needs something to restore

An owner can request a return to the previous rule without repeating it. We checked whether its exact wording from the pre-ticket draft was recoverable. This is weaker than recovering the authoritative source or proving that the old rule still applies.

- In 14 of 16 restoration cases the reviewed row existed in the earlier draft. Two current drafts already contained the same wording.
- Pool the distinct prior RULE lines absent from the current rules. Add them under an Earlier rules heading in increasing token length, breaking ties by text and trying the layouts again. This brought the total to **5/16**. Allowing an oracle to nominate the correct line first reached **12/16**. Two prior drafts lacked the row and two more bundles could not fit it.
- Try every incorrect prior ID, including absence, in the 14 cases with a known row. Give that suggestion first priority, then resume shortest first. Three of 158 substitutions displaced a line that shortest first preserved. Only three cases retained the right wording under every substitution. The suggestion cannot delete a draft row or remove a ticket.
- On historical snapshots shortest first exposed 25 of 40 prior wordings, including three already present. Eight had no reviewed prior row. All required wordings were available together in 14 of 28 snapshots, rising to 20 with the oracle.

## Carry every release forward

The single-snapshot test understates pressure. Start at the first change and carry the decoded evidence into every subsequent snapshot, now including partial releases indefinitely. Each step uses the original cached draft. Only the ticket bundle flows between steps. In each synthetic run, intervene once and score from that intervention onward. Count a run as complete only if every step fits. Supplementary earlier rows are excluded here.

| Condition | Uninterrupted snapshots | Complete runs | Largest minimum tokens across layouts |
| --- | ---: | ---: | ---: |
| Historical | 30/30 | 8/8 | 1,015 |
| Rejected quotation | 44/52 | 12/16 | 1,031 |
| Restored | 44/52 | 12/16 | 1,038 |
| Reapplied | 44/52 | 12/16 | 1,038 |
| Vote unresolved | 44/52 | 12/16 | 1,034 |

All four failed restoration runs were on history 26. The overflows were 11–14 tokens. At 992 tokens, 25 of 30 historical and 18 of 52 restoration snapshots fit independently. Repeating controls across cycles does not increase the number of independent sources.

## How much can better eviction recover?

Broaden admission to the [26 reviewed obligations](obligations.md) across two writers. One deliberately favorable control admits only the 27 occurrences judged missing, stale or incomplete at arrival. This uses hindsight. An obligation can later become redundant or change. Keeping every original line is a stress test.

| Admission | Fit at arrival | Fit with indefinite carry | Unbroken runs | Largest minimum with carry |
| --- | ---: | ---: | ---: | ---: |
| Every obligation | 28/30 | 11/38 | 0/8 | 1,130 |
| Only gaps | 20/20 | 29/37 | 4/8 | 1,056 |

The fit columns count nonempty snapshots. With indefinite carry they allow a fresh attempt after an earlier failure. For all obligations only ten of the eleven fitting snapshots were reachable without interruption.

For the gaps, require every newly admitted line to fit at arrival. At each subsequent cycle enumerate every subset of previously retained lines. Add all arrivals and keep only bundles that fit. For identical surviving bundles keep the path with the most retained line occurrences so far. Future feasibility depends only on that bundle and the next fixed draft. Dropped lines cannot return. Maximize total occurrences, breaking ties by the number of lines still present at the end.

| Eviction | Retained source occurrences | Lines left at the end |
| --- | ---: | ---: |
| Drop oldest until the bundle fits | 84/95 | 20/27 |
| Best schedule with hindsight | 85/95 | 21/27 |

This ceiling applies only to these layouts, indivisible bullets, fixed drafts and mandatory arrivals. It values each occurrence equally. A single lost restriction could matter more than many retained facts. The next useful comparison should change what must stay in the standalone handoff. Measure which earlier statements a reader needs to apply a reversal, how often those statements are already recoverable elsewhere, and what a mandatory archive read would cost when they are absent. Keep the standalone and archive-assisted scores separate.

## Reproduce offline

Use the [pinned local replay](gaps.md). The driver verifies both the frozen rule schedule and the 40 historical drafts before reporting counts. No model service is required.

```sh
python3 -B -m unittest discover -s scripts
export PYTHONPATH=datasets/compaction-evals/drift/src
datasets/compaction-evals/venv/bin/python -B -m research.scripts.evidence
```
