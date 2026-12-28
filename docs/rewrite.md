# Making room for an explicit withdrawal

**With reviewed source and row identities, all 26 affected handoffs could carry the full withdrawal bullets at 1,024 tokens.** A direct append fit four. Automatic selection still failed. The best automatic comparison left 9 of 26 handoffs incomplete or inconsistent, and one variant deleted four unrelated rules.

This is a follow-up to the [ticket study](obligations.md). It reuses cached local Qwen4 drafts from CompactBench Practice 26–29, with two writers, six distinct withdrawals and repeated observations across cycles. The experiments operate on each original snapshot. No modified handoff was fed to a later writer or reader. These figures measure capacity and agreement with the source review. They give no estimate of new model accuracy.

## A reversible layout

The [layout experiment](../research/scripts/rewrite.py) starts with the same favorable assumptions as the earlier append test. An oracle identifies the exact obsolete rows in the current snapshot. We remove only those rows and append the original ticket bullets with source addresses under an ended-rules heading. Every ending is carried forward from arrival. The host knows there are no reinstatements in this particular panel.

Two existing pipe-delimited tables often repeat an organization or work status. A table can declare its most common second field once. For example, the following two forms decode to the same rows.

```text
WORK
A-11|In progress|Lena
A-12|Done|Ari
A-13|In progress|Quinn

WORK [blank column 2 = In progress]
A-11||Lena
A-12|Done|Ari
A-13||Quinn
```

The renderer tries the original layout and up to three alternatives using the PEOPLE table, WORK table or both. It skips ambiguous tables and fields that already contain blanks. It retokenizes each complete candidate with cl100k, verifies byte-for-byte expansion against the augmented handoff and chooses the fewest substitutions that fit. A tie favors fewer tokens. On overflow it returns no candidate. The replay then retains the original handoff.

| Maximum tokens | Grounded fitting / 13 | Windowed fitting / 13 |
| --- | ---: | ---: |
| 1,024 with original layout | 3 | 1 |
| 1,024 with at most one table changed | 9 | 9 |
| 1,024 with both tables available | 13 | 13 |
| 992 with both available | 4 | 2 |
| 960 with both available | 3 | 1 |

At 1,024 the oracle removed nine stale row occurrences, preserved all 36 ending occurrences and displaced zero unrelated rows. The largest emitted handoff used 1,023 tokens. Across the 26 handoffs, 342 cells now depend on reading a header. No default changed across 19 subsequent uses of the same table within a history and writer. Pinning the first default throughout each run also fit all 26.

This is a narrow result. The format was developed on these snapshots. It relies on repetitive tables and a decoder that knows their grammar. A human or model could still mistake a blank for an unknown value. A missing table, irregular records or smaller budget can remove most of the benefit.

## Finding the right source and row

The [binding experiment](../research/scripts/binding.py) holds the renderer fixed. It proposes changes from incoming bullets and existing model notes before scoring against the annotations. No benchmark questions or answer keys enter selection. Each writer sees 619 ticket bullets. The other writers' summaries are additional cached inputs, so using them online would incur extra cost.

1. **Find candidates.** Reuse the earlier ending expressions on a linked extraction note, or on a line naming the exact ticket ID in a Grouped or Template summary. For ticket-level citations require that the ID is unique among the incoming tickets. Except for the effect-only control, also require ending language in the source bullet.
2. **Choose a bullet.** A ticket can describe both an expired certificate and a policy change. For each cited note, give the link only to the unique bullet sharing the most adjacent word pairs, with at least one pair required. Direct extraction links already point to a single bullet.
3. **Locate stale text.** The simple control chooses the current rule sharing the most adjacent word pairs with the source and its notes. The two-snapshot variant requires a term from a note to identify one previous and one current rule uniquely. All such matches must agree on the same pair. The keep-all control never removes a row.
4. **Carry and score.** Keep the original proposal and pre-change snapshot across cycles. If two proposals target the same row or the result overflows, retain the entire unmodified snapshot. Exact requires the right source addresses and matching stale row for every ending, including a zero target when the rule was already absent. A stale row still visible alongside an ending counts as a failure.

| Proposal and row strategy | True arrivals / 12 | False arrivals | Exact handoffs / 26 | Stale rows left / 9 | Unrelated rows removed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Effect only, word pairs | 10 | 1 | 12 | 9 | 9 |
| Linked effect and source, word pairs | 10 | 0 | 12 | 9 | 5 |
| Alternative ticket citation, word pairs | 10 | 8 | 0 | 9 | 3 |
| Both channels combined at ticket level, word pairs | 12 | 8 | 0 | 9 | 3 |
| Combined with bullet matching, word pairs | 12 | 0 | 13 | 8 | 5 |
| Combined with bullet matching, two snapshots | 12 | 0 | 17 | 5 | 4 |
| Combined with bullet matching, keep all rows | 12 | 0 | 17 | 9 | 0 |

Arrivals are counted before fitting. Exact handoffs count only affected snapshots. The other error columns also include the earlier cycles. Four distinct false ticket matches were repeated across writers. One linked effect described a partial release as lifted for a particular component. Treating that as a full withdrawal was wrong. The two real partial releases provided four opportunities for this error. Bullet matching was developed after seeing the ticket-level failures, so its perfect arrival count is exploratory.

**A valid citation cannot authorize an edit.** An outbound API timeout and an API rate limit shared language in one draft. A logging change used a different description from the old production log level. Unique words can also belong to an unrelated rule. Two-snapshot matching removed four stale rows but also four unrelated rows. Its exact count tied the keep-all control.

In two stress tests we held the historical model notes fixed and changed only the incoming bullet. We wrapped it as a rejected quotation or appended an explicit correction reinstating the rule for every original member. All 12 proposals per variant still passed the bullet matcher. These are simulated stale notes, not fresh predictions. A revision check can invalidate an old review. It cannot establish that a new interpretation is correct.

## Decision

Keep the reversible layout as an experimental capacity control. Reject automatic removal by either lexical strategy. The [blinded semantic pilot](change-pilot.md) now compares five ways to review ordered changes and the affected rules. A separate panel measures whether a reader can use the column defaults. Both are prepared offline.

## Reproduce offline

Use the [pinned cache and historical writer revision](gaps.md). No new inference or reserved histories are needed.

```sh
python3 -B -m unittest discover -s scripts
export PYTHONPATH=datasets/compaction-evals/drift/src
datasets/compaction-evals/venv/bin/python -B -m research.scripts.obligations
datasets/compaction-evals/venv/bin/python -B -m research.scripts.rewrite
datasets/compaction-evals/venv/bin/python -B -m research.scripts.binding
```
