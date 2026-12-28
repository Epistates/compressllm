# Which choices survive a correction?

**Audit every active decision, including the ones the benchmark did not sample.** In three saved Qwen4 runs the handoffs held the right vendor and annual price in 115/120 sampled active list states and 69/120 other active states in the very same conversations. We could fit all complete lists beside every previously visible unrelated record. The larger problem was identifying what the source instructed the writer to do.

This is an offline development diagnostic on four reused CompactBench Practice 2.0.1 histories, 26–29. No new inference, held-out cases, production change or leaderboard score. The storage experiment uses supplied interpretations. No model has read these new handoffs.

## What the standard sample missed

We regenerated those four seeds with and without the generator's 20-probe subsampling. All turns in all 20 cycles matched exactly. For scoring, the full generator supplies a vendor and price for every active list and a no-selection check for each parked list. We checked the complete source interpreter against all 180 of these answers. The packer receives neither questions nor answers.

The [replay](../research/scripts/quote_replay.py) verifies the original artifact hashes and decodes the actual stored lists. A hit requires the exact original ordered offers, the right topic and the right selected position or an explicit deferral. A question about either price or vendor puts that active list in the sampled column. On these seeds the two sampled topics per history stay fixed across five cycles.

| Saved writer | Sampled active / 40 | Other active / 40 | Parked / 20 | Whole five-cycle paths / 20 |
| --- | ---: | ---: | ---: | ---: |
| Spend | 38 | 22 | 20 | 12 |
| Grounded | 40 | 22 | 20 | 13 |
| Windowed | 37 | 25 | 20 | 14 |
| Total | 115 | 69 | 60 | 39 |

The apparent 95.8% sampled accuracy falls to **76.7% across all active states**. The other half scored 57.5%. These are stored selections. The [earlier reader audit](field-trace.md) got 103/120 sampled answers fully correct. No reader answers exist for the additional topics. Subsampling happened to favor easier topics on this tiny panel. Shared histories, shared calls and repeated questions preclude treating these as independent observations. This result does not estimate bias across the benchmark.

### Follow the first error

Of 21 failed paths, nine first failed at opening, seven at a replacement and five without a new instruction for that topic. Across 300 list states, 15 had no matching list, 14 had an incorrect concrete pick and the rest of the 56 misses lacked a definite pick. A single absence can persist across cycles.

For each opening and replacement, we checked the literal decision sentence in the last writer prompt, its list in the writer's index and the corresponding PICK line in the raw draft. We count all 36 events per writer, including four deferrals and later events on already damaged paths.

| Decision source | Sentence visible | Right state | Wrong proposed position | NONE or UNKNOWN | No PICK for indexed list | List absent from index |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| User | 69/69 | 65 | 1 | 0 | 0 | 3 |
| Document or ticket returned by a tool | 39/39 | 21 | 9 | 6 | 3 | 0 |

Removing the 12 parked user decisions leaves 53/57 correct active user events. All three missing-index events occurred after an earlier list loss. A cheap review trigger flags a missing PICK on any opening list or when a later user or tool turn mentions its indexed topic literally. It flagged five occurrences and caught only three of the 22 event misses. Counting the wrong explicit picks is essential. Document placement, wording, topic and difficulty vary together. This comparison cannot attribute the gap to authority alone. Treating tool text as approval would be unsafe. The fixture supplies the distinction between documents reporting decisions and unrelated proposals.

## A budget for future changes

The [experimental allocator](../research/scripts/quote_memory.py) tests what can be kept once a source is understood. The [study](../research/scripts/quote_study.py) uses a narrow grammar for these development messages. It supplies scope, event identity, source role, authorized changes, original order and exact integer USD/year amounts. Each reference selects once. A replacement supersedes the old pick even when the new referent is unresolved. The phrase naming the dropped vendor is descriptive here. It is never used to recover missing data. A synthetic branch also permits standing minimum-price instructions and absolute corrections by original position.

Serialize the project and units once. Each list stores its subject, list source, decision source, lifetime, selected original position and ordered slots. A retained corrected amount includes the correction source. A slot can contain a vendor and price with either, both or neither of region and recommender. Additional options are an empty slot and, in some arms, a price without a vendor. All methods protect the current selected vendor and price. Only decoded text survives to the next update. No original list, lookup, previous plan or outcome label is available to recover erased fields.

A price without a name is useful evidence. Suppose B costs 10 and an unnamed rival costs 30. Raising B to 20 still leaves B cheapest. Raising it to 35 makes the answer unresolved if that rival wins. An unknown region must compete in every region it could belong to. A tie, a missing required amount or a missing winning identity prevents a commitment. Recommenders are unique within each complete list, checked at entry. These guarantees depend on the supplied grammar.

| Policy | What can earn space after protecting the current state |
| --- | --- |
| Current | No optional fields |
| Whole | All remaining details of a list as a unit |
| Fields | Maximize retained fields, breaking ties by executable operations |
| Answers | Maximize executable operations, breaking ties by retained fields. No anonymous prices |
| Proof | Same objective as Answers, also allowing anonymous prices |

Count supported ordinal selections, unique recommender selections, global minimum and maximum, and the cheapest offer per region. For a live rule also test each slot becoming strictly cheapest or strictly most expensive. A proposal earns credit only when it can resolve the new winner. Each operation counts once. This is a design prior, not a learned distribution. The actual later edits never enter it.

Enumerate legal projections of each four-slot list. Keep only improving scores at increasing costs. A multiple-choice knapsack then maximizes the summed lexicographic objective across lists, preferring lower cost on ties. With additive line costs, a dominated prefix cannot improve any suffix. Recount the entire serialization, validate retained fields against their inputs and reject a changed current answer or an overflow. Complexity is exponential in slots per list. This is a small reference implementation. Optimality applies only to this one-step objective and representation.

### Repeated changes and controls

For three subjects, rotate the affected subject, exchange two competing prices and correct each of four original slots. Pair a fixed second choice with a standing cheapest rule having the same initial winner. The other two subjects remain live. After opening, lower one quote, inject a production-only choice into staging, inject an unapproved proposal, raise the second price, explicitly restore the first corrected slot's original price, select the original second slot and correct that price. Restoration supplies the amount. There is no general undo operation.

A pair passes only if both histories are right at all eight checkpoints. The outcome includes position, vendor, amount and source identifiers. All 24 fixed paths passed at every tested limit. The two distractions had to leave the serialized text identical. No method committed a wrong known answer or lost an unrelated current decision. Failures were abstentions.

| Policy | Pairs at 80 tokens / 24 | Pairs at 96 | Pairs at 112 | Individual outcomes at 96 / 384 | Total tokens at 96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current | 0 | 0 | 0 | 216 | 22,410 |
| Whole | 0 | 8 | 4 | 304 | 33,926 |
| Fields | 2 | 6 | 24 | 345 | 36,738 |
| Answers | 8 | 8 | 24 | 336 | 36,583 |
| Proof | 3 | 20 | 24 | 377 | 36,717 |

At 80 tokens Proof improved individual outcomes from 280 to 299 over Answers but **lost five complete pairs**. Whole also regressed when the cap increased. A higher-scoring immediate allocation can discard a different list after prices change. The policy does not optimize whole trajectories. The codec and budgets were explored on this panel. Changing separators changed which budgets favored anonymous prices.

### Does it fit alongside the rest of the handoff?

Use the three saved writers' ordinary rows as frozen backgrounds. Replace only the options section. Reversibly encode all previously visible ordinary rows using the [existing table transforms](evidence.md). In a second pass try reinserting additional rows from the uncapped draft in assembly order while reserving a fixed allowance for choices. Give the quote section all remaining space each cycle. Recount the combined text at 1,024 cl100k tokens including headers, scope, units and source addresses. Only the quote state rolls forward. The other drafts are historical snapshots, so this cannot measure feedback into later model writes.

| Allocation | Extra ordinary rows / 262 | Correct list states / 300 | Changes / 48 | All original details intact / 60 | Total tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole, original ordinary rows | 0 | 300 | 48 | 60 | 57,170 |
| Whole, reserve 312 | 119 | 300 | 48 | 60 | 58,488 |
| Whole, reserve 256 | 175 | 273 | 27 | 10 | 55,901 |
| Fields, reserve 256 | 175 | 300 | 48 | 10 | 57,100 |
| Answers, reserve 256 | 175 | 300 | 48 | 10 | 57,125 |
| Proof, reserve 256 | 175 | 300 | 48 | 10 | 57,125 |
| Fields, reserve 224 | 206 | 279 | 35 | 10 | 56,102 |
| Answers, reserve 224 | 206 | 295 | 43 | 10 | 56,101 |
| Proof, reserve 224 | 206 | 283 | 40 | 10 | 56,101 |

Each history's changes repeat against three backgrounds. The 256-token result also held in a separate fixed 256-token quote section on all four histories. **Fields tied Answers there.** Most of the gain over Whole came from allowing partial lists. All complete details required up to 311 tokens in isolation. The 256-token plan can therefore pass every observed edit while losing support for other possible edits. Extra rows may contain errors or duplicate statements. No improvement in reader accuracy or other families follows from a row count.

## Decision

Keep the full ordered source list whenever it fits. Use the selective experiment as a capacity control under pressure. The largest measured gap was in interpreting a visible instruction, especially a decision reported in a document. Next, pair each reported decision with a proposal, rejection and foreign-project version that differ only in the governing clause. Require the reader to identify the operative source and the reference operation separately. Verify the resulting choice against the ordered evidence, and audit every topic including unchanged and parked lists. Preserve an independent record that a list exists even when its selection is unknown. Do not promote a new writer on the sampled questions alone.

## Reproduce offline

The tests use standard Python. Both studies require the pinned local Practice generator and cl100k vocabulary. Replay also needs Git revision `c78f098` and the sealed development caches from the [field audit](field-trace.md). The scripts reject network connections. The timing lines include Python enumeration, tokenization and cached plan reuse. On this checkout Proof took about 3.8 seconds across the synthetic sweep and 0.8 seconds across the isolated development sweep. These are local experimental runtimes. There were zero new model calls.

```sh
python3 -B -m unittest research.scripts.test_quote_memory
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
py=datasets/compaction-evals/venv/bin/python
"$py" -B -m research.scripts.quote_study
"$py" -B -m research.scripts.quote_replay
```
