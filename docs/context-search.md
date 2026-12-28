# Can a broader search preserve earlier successes?

**Keep the guarded shortlist as a development control.** It recovered the nine lost groups from the [plain-choice experiment](read-context.md) while retaining all 38 gains on Practice 26–29. We derived the guard after inspecting those losses. The free-form controls below show why this result does not justify deploying it.

## Method

The [replay](../research/scripts/search_pilot.py) keeps the reviewed drafts, authorizations, historical editions, citation prices, 512-byte windows, independent blocks and per-view caps fixed. It passes the question and the visible choice texts to the selector at read time. No labels enter ranking. Repeated requests with the same visible context receive the same plan. As before, the 948 groups with complete reviewed support come from four reused histories and three writers. Another 648 groups lack complete support.

The joint reference maximizes question coverage and resolves ties by retention across both sources. The old shortlist includes this reference and up to four plans anchored to the highest scoring question lines. The [guard](../research/scripts/context_search.py) imposes three conditions on a replacement.

1. Retain every adjacent word pair from the question that appeared in the reference primary. Matches count within a single source line.
2. Keep each previously visible requested-source line that the reference retained. It can remain in the primary or move to the supplementary quote.
3. Retain the reference's independent source blocks on their original source.

This allows a generic question word to disappear. It also allows a phrase to survive on another line with a different meaning. A qualifier without a lexical match can still disappear.

The expanded search considers **every eligible primary**. For each, the [completion routine](../research/scripts/revision_quotes.py) chooses a single plan under the original joint retention objective. It tests all independent block subsets. Supplementary quotes covering identical subsets of prior lines are interchangeable for that objective, so the search keeps the cheapest representative and resolves remaining ties in source order. This pruning applies only to supplementary quotes. The search ranks the resulting plans by coverage of the complete request, then the original retention and cost criteria.

## Development results

The replay enumerated 841,872 priced primary windows across 1,646 question-only requests. The old lists contained 4,817 distinct plans summed across those requests. Including the plain choices distinguished 1,690 inputs. Repeated windows count again under different requests.

| Selector | Clean / 948 | Intact / 948 | Gains / losses | Clean losses | Displaced | Literal / 806 | Guard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Joint reference | 819 | 799 | — | — | 31 | 203 | 760,962 |
| Plain shortlist | 851 | 828 | 38 / 9 | 7 | 32 | 208 | 752,298 |
| Guarded shortlist | 858 | **837** | **38 / 0** | 0 | 28 | **213** | 751,028 |
| All primaries | 826 | 780 | 59 / 78 | 60 | 63 | 142 | 754,867 |
| Preserve prior evidence only | 830 | 810 | 58 / 47 | 47 | 25 | 162 | 754,017 |
| Also preserve all matched question terms | 822 | 802 | 11 / 8 | 8 | 31 | 174 | 753,879 |
| Preserve prior evidence and question word pairs | 867 | 847 | 58 / 10 | 10 | 25 | 163 | 748,355 |
| Expand with protected matching lines | **874** | **853** | 59 / 5 | 5 | 25 | 167 | 748,889 |

Gains and losses compare complete groups with the joint reference. [Metric definitions](read-context.md#measurement) require both ingestion orders and every applicable edition. Guard costs exclude the common user turn. No selector exposed annotated conflicts. Only the changed panel has conflict labels.

The nine earlier regressions involved two kinds of question, about an identity-provider decision or a mandatory pairing rule. Seven lost primary evidence and two displaced secondary evidence. The guarded shortlist kept all 828 previously intact groups and recovered those nine. Its 837 matches the [previously measured shortlist ceiling](read-context.md#where-the-remaining-errors-come-from). This is a development result on the data used to design the guard.

The final expansion starts from that guarded plan. It requires a strict coverage improvement, preserves that plan's previously visible evidence and keeps each of its primary lines matching a word pair from the question or an individual choice. It recovered the same nine but lost ten other groups relative to the plain shortlist. The literal reader matches complete option text in the primary and can be misled by additional options. Its decline from 213 to 167 is a reason to test answer quality before considering a wider search. No generative reader was run.

## Free-form stress test

The [handwritten panel](../research/scripts/freeform_reads.py) has eight scenarios outside the benchmark. Each asks the same question about two different subjects, with both rule and condition required. Each document also has a distractor about a meeting calendar. Reverse the order of the two rule blocks and repeat at two budgets. The tighter budget fits the more expensive complete rule. The second adds an independent receipt and exactly its cost. The grader verifies that every individual view has a feasible intact plan and checks the selected quotes against the source bytes.

A pair passes only if the selector preserves the right rule and condition, excludes the other rule, and keeps any independent receipt for **both subjects in both orders**. There are 16 such pairs and 64 views per treatment. The question-only control has identical inputs for opposite obligations, so it cannot pass a pair. This is a synthetic diagnostic. We inspected initial results on these fixtures before adding the phrase guard.

| Selector | Named subject | Paraphrase | Named subject plus unrelated detail | Named subject plus obsolete subject |
| --- | ---: | ---: | ---: | ---: |
| Question only | 0 | 0 | 0 | 0 |
| Plain shortlist | 14 | 0 | 2 | 0 |
| Guarded shortlist | 14 | 0 | 10 | 0 |
| All primaries, unguarded | 14 | 0 | 0 | 0 |
| All primaries, protect all matched question words and pairs plus prior evidence | 14 | 0 | 14 | 0 |
| Expanded with protected matching lines | 14 | 0 | 10 | 0 |

The guarded shortlist preserved 56/64 individual views with explicit subjects, 29/64 with paraphrases, 40/64 with unrelated detail and 28/64 with the obsolete subject. With both names present, word overlap often supports both passages. A useful next comparison would hold the document and request fixed while varying an independently supplied current subject and measuring the effect of stale or mistaken assignments. Test that signal before training a model to infer it.

## Reproduce

The free-form test needs only the native guard estimator. Run from the repository root.

```sh
cargo build --offline --locked -p compressllm-core --example guard_cost --target-dir target
python3 -B -m research.scripts.search_pilot --runner target/debug/examples/guard_cost
```

For both panels use the [cached version replay prerequisites](working-state.md#routing-current-and-historical-requests). The lexical study needs no model files.

```sh
PYTHONPATH=datasets/compaction-evals/drift/src datasets/compaction-evals/venv/bin/python -B -m research.scripts.search_pilot \
  --runner target/debug/examples/guard_cost --library target/debug/libcompressllm_ffi.dylib
```
