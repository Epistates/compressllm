# How much context belongs to a ticket verdict?

**Keep the quote separate from the verdict.** The same unchanged source can receive different classifications depending on surrounding tickets. A source address remains useful when the classifications conflict. A cached decision needs its request context and the host's current project binding.

Two offline studies use CompactBench Practice 26–29. The first replays the [local Qwen4 ticket experiment](second-read.md). The second measures the input affected by synthetic corrections. Neither ran inference, changed a production policy or scored a downstream reader.

## 1. What changed when other tickets changed?

In the earlier project swap, explicit mentions of the active project in ticket bullets became Juniper. The active workspace stayed fixed. For this [paired audit](../research/scripts/ticket_context.py), exclude the **entire ticket** if any of its bullets changed. Also exclude packets with no edit. That leaves 42 of 101 tickets in 16 cycles, with 254 unchanged bullets and seven annotated rules. Their text, order and integer IDs stayed fixed. The surrounding tokens and potentially their offsets changed.

| Matched comparison | Different verdict / 254 | Different verdict on a rule / 7 | Newly correct kinds | Previously correct kinds lost |
| --- | ---: | ---: | ---: | ---: |
| Direct vs identical repeat | 1 | 1 | 0 | 0 |
| Direct vs alternative wording | 9 | 2 | 0 | 1 |
| Direct before and after changing neighbors | 8 | 3 | 2 | 0 |
| Alternative before and after changing neighbors | 13 | 3 | 2 | 0 |

A verdict includes silence. Even the identical repeat varied at temperature zero. These comparisons establish observed disagreement. They cannot isolate a causal effect of names, position, prompt length or sampling noise.

### Recover addresses first

The original direct pass nominated 57 lines, including 24 of the 26 target rules and 33 controls. Keep every original nomination. For the matched tickets only, identify previously absent addresses. In the last policy, check a packet under the alternative wording only when changing its neighbors produced a new nomination. Require both readings to nominate the same address. Leave its action unresolved when the kinds differ.

| Additional review | New target addresses | New controls | Right kind | Wrong kind | Unresolved | Extra calls | Extra provider tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Identical repeat | 0 | 0 | 0 | 0 | 0 | 16 | 14,982 |
| Alternative wording | 0 | 3 | 0 | 0 | 0 | 16 | 15,318 |
| Changed neighbors, direct | 2 | 2 | 1 | 1 | 0 | 16 | 14,925 |
| Changed neighbors, alternative | 2 | 7 | 2 | 0 | 0 | 16 | 15,364 |
| Changed neighbors, confirm new addresses | 2 | 0 | 1 | 0 | 1 | 19 | 16,524 |

The two readings agreed on the read-only extension in history 27. They both nominated the auth gateway exemption in history 28, but one ended the entire rule. On the original panel, confirmation therefore yields **26/26 target addresses among 59 candidates**, with 20 correct kinds, five existing wrong kinds, one conflict and the original 33 controls. Two missed lines motivated this retrospective test. The same model read both variations, so their agreement provides no independent validation.

Costs include the whole input and output of every selected saved request. The original direct pass used 16,419 provider tokens. Confirmation adds 16 changed packets and three follow-ups, roughly doubling that cost. Retaining the two new source quotes costs only 45 additional cl100k tokens. Across the four histories the candidate payload rises from 1,772 to 1,817 tokens, peaking at 574 for one history. All 619 bullets would take 15,022 tokens in this format. Each JSON line stores workspace, turn and one-based line address, and verbatim bullet within its history. These prices exclude other handoff content, prompts, titles, verdicts, and archive storage.

## 2. How much work does a correction invalidate?

Every ticket title names the active project here, including all eight target rules without an explicit project name in their bullet. The title is absent from the original model request. Its component can be misleading. For instance, the invoice generator ticket in history 28 exempts the auth gateway. A system that inherits the project needs an independent reason to trust that association. The title alone conveys no authority.

The [correction simulation](../research/scripts/ticket_refresh.py) distinguishes two dependencies. A response was generated from an ordered packet of addressed lines under fixed instructions, schema, model and active workspace. Applying an individual result may also depend on the ticket's current project. We simulated a project change, a correction to the first line, and both together for each ticket independently. We conservatively check the project for every line. These are dependency checks, with no assumption that corrected text always changes the answer.

- With one packet per cycle, changing a line invalidated 6,049 row results summed over 101 independent trials. Checking just the edited row would have reused 5,948 results from changed packets. This includes negative decisions.
- Changing just the project left the prompt unchanged in all 101 trials. A prompt-only check would have missed the changed project binding for all 619 affected rows. The old response can remain historical evidence.
- Changing both left 5,430 results on other tickets in the changed packet. Checking each row and its own project still misses those dependencies.

### Spend a little more at ingestion to limit recomputation

Keep tickets whole and in order. Partition each cycle independently with no later arrivals or labels. Price the system and user message contents with cl100k, renumbering local IDs within each new request. The initial cost excludes provider framing, schema, generation and caching. For a single uniformly chosen ticket correction, measure how many **old input tokens** belong to the invalidated packet. Actual replacement requests may differ in size.

| Policy | Calls | Initial input | Mean invalidated per edit | Largest packet |
| --- | ---: | ---: | ---: | ---: |
| One packet per cycle | 19 | 14,382 | 1,280.2 | 2,135 |
| Split once at midpoint if within 10% | 23 | 14,927 | 788.8 | 1,216 |
| Optimal under 10% extra per cycle | 23 | 14,927 | 788.1 | 1,153 |
| Optimal under 25% | 35 | 16,559 | 501.6 | 695 |
| Optimal under 50% | 63 | 20,373 | 342.5 | 430 |
| One packet per ticket | 101 | 25,543 | 252.9 | 296 |

The optimizer enumerates contiguous segments. A packet covering m tickets at cost c adds c to initial spend and m × c to summed invalidation cost. At each boundary discard a prefix if a cheaper or equally priced prefix already achieves at least as low an invalidation cost. Every suffix available to one is available to the other. The tests compare this frontier against exhaustive cuts on small cases.

**Use the midpoint split as the next control.** It spent 3.8% more up front and reduced mean invalidated input by 38.4%, within one token per edit of the optimum under the same cap. On this panel the extra 545 initial tokens would be offset after about 1.1 uniformly distributed corrections if replacement sizes equal the originals. This is a cost model. Splitting packets changes what the model sees and could reduce recall. The old responses cannot score the split. Before adoption compare original and split packets with ticket content held fixed and track scope errors, silent omissions, controls and unearned withdrawals.

## Reproduction

Use the [pinned local environment](gaps.md#reproduce). Both commands block network connections. The first requires the exact 93 saved first-study receipts and checkpoint `bb5878325c2b`. The second needs only the development generator and cached tokenizer. Unit tests need no receipts or datasets.

```sh
python3 -B -m unittest research.scripts.test_ticket_context
export PYTHONPATH=datasets/compaction-evals/drift/src
datasets/compaction-evals/venv/bin/python -B -m research.scripts.ticket_context
datasets/compaction-evals/venv/bin/python -B -m research.scripts.ticket_refresh
```
