# When is reopening worth the tokens?

A correct interpretation stored at intake beat every retrieval policy at the tightest budget. A wrong interpretation persisted even when a later amendment was read perfectly. **Keep the original evidence address and review the decisions that can still change the requested answer.** Reviewing only the amended sentence can leave a wrong predecessor untouched.

This is an [offline simulation](../research/scripts/quote_reopen.py) on the four [quote histories](quote-chains.md), CompactBench Practice 2.0.1 seeds 26–29. It uses the same 13 tool choices, seven pasted meeting choices and ordinary records from three archived writers. No new model calls or held-out scores.

## What was compared

At each checkpoint, ask about one topic that has received a tool choice. Score the exact source line, list, position, vendor and price, including the possibility of no selection. Test both unconditional replacement and replacement requiring the named predecessor. Use each original document plus six rotations of local or foreign scope crossed with approval, proposal or rejection. The synthetic variants append the governing sentences and a decoy approval while keeping the address and choice line unchanged. For each occurrence independently set its project to local or ruling to approved, and also test the untouched state.

Each input includes the same ordinary records and reversible quote chains. Charge the address and every word carried or reopened under one cl100k cap. No partial pages. Count the shared prefix and evidence once per independent question. The host supplies the query, rule and amendment separately. This prices reader context, excluding archive storage, building the index, model instructions and provider costs.

- **Carry** keeps as many complete excerpts as fit, shortest first, before knowing the topic. An evicted excerpt stays lost through subsequent compactions.
- **Reopen** starts with no excerpts. It reads only the requested chain, oldest first for a required predecessor and newest first otherwise. Stop when the answer is settled. **Whole** uses the same policy with entire documents.
- **Facts** interprets new documents once and serializes the two fields using the existing space in each clause. **Fault** flips the first tool report's project on each topic at intake. **Recheck** starts with that same fault and reopens only the amended occurrence. If it cannot fit, its original fields remain unresolved for that query.

The index extracts all lines referring to the focal line number. For an unqualified team choice it returns the title and applicable section heading. The reader knows the grammar and the Practice convention. Authentic sources with unnamed qualifications, incomplete indexes or a different meaning of approval may violate these assumptions.

## Results

Each row has 5,544 correlated checks, including 3,864 amendments. Exact columns give counts at three budgets. Wrong means the truth was excluded. All other failures are unresolved.

| Method | Exact at 1,024 | Wrong at 1,024 | Open at 1,024 | Exact at 1,088 | Exact at 1,152 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Carry | 2,228 | 0 | 3,316 | 5,184 | 5,544 |
| Reopen | 4,646 | 0 | 898 | 5,544 | 5,544 |
| Whole | 507 | 0 | 5,037 | 840 | 3,795 |
| Facts | 5,544 | 0 | 0 | 5,544 | 5,544 |
| Fault | 3,444 | 2,100 | 0 | 3,444 | 3,444 |
| Recheck | 4,519 | 705 | 320 | 4,839 | 4,839 |

At 1,024 tokens, reopening used 101,729 evidence tokens across the panel against 173,396 for carrying. On the original-document subset, reopening settled 661/792 checks versus 415/792 for carrying. Among amended checks, reopening settled 3,208/3,864 versus 1,524/3,864. Some questions were already settled by later direct choices.

At 1,088, rechecking the amended report still missed 114 of 3,864 amended answers. The earlier mistaken binding can survive a correct amendment elsewhere. The fault rate was injected deliberately. It does not estimate a model's natural error rate. Giving a host an archive also changes the task relative to a text-only benchmark.

The remaining uncertainty is whether a real index finds **all** the governing words. Test absent or stale index entries against full documents and require an explicit measure of false confidence before adopting this approach.

## Reproduce

Use the local caches and Git history described in the [quote study](quote-memory.md). The unit tests run without them.

```sh
python3 -B -m unittest research.scripts.test_quote_reopen
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
datasets/compaction-evals/venv/bin/python -B -m research.scripts.quote_reopen
```
