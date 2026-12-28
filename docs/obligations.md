# What survives a ticket update?

**The writers often recognized a withdrawal and then lost it while writing.** Six ticket withdrawals reached two writers. On ten of the twelve occasions the tentative index linked an excerpt from the correct line and described the ending. Neither writer explicitly recorded any of the twelve endings in its draft. Four drafts still asserted the old rule. Eight went silent.

This is a diagnostic of cached `qwen/qwen4-35b-a3b` runs on the four previously used CompactBench Practice histories 26–29. The same six events appear twice. The counts measure source support, with no new inference or reader scoring.

## All ticket bullets at arrival

We reviewed all 619 bullets in 101 tickets. The [annotations](../research/scripts/obligations.tsv) identify 26 main-project instructions about behavior, numeric limits, scope and withdrawals. The other 593 include ordinary project work, assignments, vendor choices, version pins, identifiers, dates, estimates and comparisons with other projects. Some matter for other tasks. Every ticket happens to contain one line outside ten recurring kinds of routine status updates. We did not use that regularity for selection.

Grounded extracts from the full filtered input. Windowed splits the opening into smaller requests. Both then rewrite the memory from the prior handoff, numbered turns and any accepted index. We replayed the historical writers and verified that every bullet reached both extraction and writing. An index link requires an accepted verbatim excerpt within one unique bullet of the resolved turn. It does not certify the interpretation. Eighteen Windowed control bullets fell in a malformed extraction window.

| Kind | Distinct sources | Grounded linked | Grounded complete after fitting | Windowed linked | Windowed complete after fitting |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standing rule | 9 | 1 | 3 | 5 | 4 |
| Numeric limit | 4 | 3 | 3 | 4 | 3 |
| Scope or duration | 7 | 4 | 6 | 6 | 6 |
| Full withdrawal | 6 | 5 | 0 | 5 | 0 |
| Total | 26 | 13 | 12 | 20 | 13 |

Across both writers, 26 of 52 updates were complete in the draft and 25 after fitting. One payload cap was lost while fitting. Of the remaining 26 incomplete drafts, 19 were silent, three weakened the rule and four kept a stale requirement. Of the 27 incomplete handoffs, 13 had an index link and 14 did not. Five complete handoffs lacked an index link. The writer could still use the original input.

The review requires the operative condition, including the affected scope. A new positive list can express a partial release through its remaining members. A full withdrawal requires explicit evidence to tell it apart from omission. An on-call cutoff alone fails to convey the restriction on risky deployments. Preserving only the number of languages loses the localization obligation. Restricting customer email review to announcements narrows its scope. These are single-reviewer judgments with previous gap findings known. No independent annotator adjudicated paraphrases.

## Why a deletion check misses stale rules

Of the twelve withdrawals, ten had an active assertion in the prior summary. Six of those disappeared. Four remained active. The other two had already been absent. No later reinstatement was found on this panel.

A perfect detector of disappearing assertions would find six withdrawals and **miss all four stale assertions**. Checking only the ten linked withdrawals would also miss two of the four stale assertions. The old outbound timeout survived another cycle in both writers. A retired logging restriction survived another three cycles in Windowed. These five stale occurrences among 24 later opportunities are repeated observations.

Two other cached writers provide a useful control. Grouped and Template each stated five of six endings at arrival. Grouped missed the logging change and Template missed the timeout. Their explicit statements persisted on 14/18 and 16/18 observations respectively, including arrival. These are positive mentions only. For example, an explicit cloud-cap withdrawal can coexist with an older infrastructure budget, and a rollout ending can coexist with its previous expiry date. The reader may still misinterpret the result.

## How much review would it take?

The [offline audit](../research/scripts/obligations.py) prices a second pass over a proposed fitted handoff and selected source bullets. The selector sees the original bullets, source positions and linked model effects. It never sees the annotations, questions or grades. Token counts include review instructions, the entire fitted handoff and selected bullets with addresses, serialized once per nonempty cycle. They exclude transport, generated replies, follow-up reads and the original extraction and rewrite costs. The packet is suitable for flagging candidates only. It lacks the full context for checking authority.

| Candidate queue | Grounded flags | Incomplete handoffs reached / 14 | Extra input tokens | Windowed flags | Incomplete handoffs reached / 13 | Extra input tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All bullets | 619 | 14 | 33,746 | 619 | 13 | 33,844 |
| Linked bullets | 23 | 5 | 13,722 | 50 | 8 | 20,017 |
| Unlinked bullets | 596 | 9 | 33,111 | 569 | 5 | 32,431 |
| Ending words in source | 63 | 6 | 19,903 | 63 | 6 | 20,018 |
| Ending words in linked effect | 6 | 5 | 5,579 | 5 | 5 | 5,577 |
| Ending words in both | 5 | 5 | 4,439 | 5 | 5 | 5,577 |

An incomplete handoff reached means a flagged bullet whose obligation was missing, weakened or stale. No reviewer has repaired these cases. We reused the [scope diagnostic's](scope.md) literal ending expressions unchanged. Source matching flagged all six withdrawals and 57 of the 613 other bullets (9.3% false positives). Certificate expiries and ownership transfers account for the distractions. Effect matching flagged a partial release as a full withdrawal once for Grounded. Requiring a hit on both sides gave no false positives here but missed one withdrawal per writer, each still asserted. Agreement also fails on a synthetic rejected quotation repeated by an extractor. The tests demonstrate that a genuine cancellation phrased differently can evade both checks. **No keyword policy is recommended.**

## Can the fix fit at the end?

We tested a generous accounting exercise on all 13 affected cycles per writer. The oracle knows exactly which rules ended and which lines still assert them. It removes only those stale lines and preserves all other bytes. It appends an ended-rules heading and one addressed entry per withdrawal through the final cycle, including concurrent endings. We retokenize the entire handoff against the original 1,024-token cap.

| Entry | Grounded cycles fitting / 13 | Windowed cycles fitting / 13 | Worst excess in tokens |
| --- | ---: | ---: | ---: |
| Source address alone | 10 | 9 | 11 |
| Original ticket bullet with address | 3 | 1 | 74 |
| Best fitting combination of Grouped and Template lines with addresses | 4 | 3 | 44 |

The last row tries all available combinations of reviewed lines from the same cycle. It gives the oracle access to additional writers for free. A bare address needs an archive and still does not identify the ended rule for a standalone reader. These counts apply to a fixed append format. They do not bound what a joint rewrite could achieve.

The [follow-up experiment](rewrite.md) made room for the full withdrawal bullets in all 26 affected summaries by factoring repeated table fields. It required reviewed source and target identities. Automatic row matching removed unrelated assertions and failed the rejection and reinstatement controls.

## Reproduction

Use the local inputs from the [gap study](gaps.md). The replay checks the original artifact hashes, source placements, accepted index, draft and visible citations, later active lines and a fingerprint of the reviewed content. It never requests a reader completion. `--review` prints the development text locally.

```sh
python3 -B -m unittest discover -s scripts
export PYTHONPATH=datasets/compaction-evals/drift/src
datasets/compaction-evals/venv/bin/python -B -m research.scripts.obligations
```

Each annotation uses a turn and one-based source line. Writer cells give draft/visible line numbers, with zero for lost text, a dash for absence, a question mark for incomplete support and an exclamation mark for stale content. A plus joins required parts. For withdrawals the sequence after the colon gives active-rule line numbers from the previous cycle through the last, with zero for absence. The alternative ending citations in `END_LINES` start at arrival and count only explicit endings.
