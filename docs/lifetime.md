# When should a decision change?

## Protocol fixed before inference

The [transition study](transitions.md) assumed that every conditional remained live. Here the user can also make a one-time decision. A standing assignment reads the current input. A one-time assignment remembers the result at adoption. Either can be replaced explicitly. The host knows the starting pair and later replacement. Interpretation of the intervening message is the only unknown.

The [frozen panel and scorer](../research/scripts/lifetime.py) use digest `3ca2c1e488f4fea477fe6c8887c6f4d4da0019afcf03bd9b15ca452631c1be35`. Cross two new name pairs and two wording styles with all 13 behaviors. Each block includes four literal assignments, a rejection, and four conditional mappings each expressed as a standing rule and a one-time choice. The resulting 16 pairs of conditional instructions have identical immediate answers for every possible starting state.

Each instruction faces three independent tests. Each observes the initial result and the result of a subsequent explicit assignment to one field. The [minimal distinguishing triple](transitions.md#what-todays-answers-cannot-identify) is reflected across fields and values to balance the four blocks. All three tests together distinguish the 13 behaviors. On 24 one-time and 24 live cases the later assignment changes the input to a conditional, which is where timing matters.

* **Direct** asks for both pairs from the whole history in one request per test.
* **Joint** selects one of 13 descriptions from the source instruction alone. Two layouts put the two timings side by side, forward and reversed. Two group by timing, forward and reversed.
* **Split** selects one of nine immediate effects and one of two timings in the same request. Cross both effect orders with both timing orders. Ignore timing for literals and rejections.

Each menu selection stays associated with its original source and is applied by the host to all three tests. No later edit or starting state enters either menu. Position and letter change together. The four layouts are separate comparisons, with no vote or selection after scoring.

Prefer split over joint if it increases both complete instructions and complete matched pairs across all four layouts, with no increase in the worst layout's false permissions. An instruction is complete only if all six pairs are correct. A false permission predicts a recipient under the both-required policy when either check must block delivery after the replacement. Count invalid responses as misses. For a gain over direct reading require more complete instructions and pairs across layouts, no more false permissions in any layout and lower cost for three uses. Separately charge one use on the first test per instruction. This synthetic panel tests interpretation under known field names, candidate values and structured replacements.

## Results

**Neither menu passed.** Direct reading got six instructions entirely right. Joint got 11 right in every layout and split got 14. All three scored **zero of 16 matched pairs** under that criterion. Changing the layout changed the stored behavior on 41/52 joint instructions and 38/52 split instructions. The worst split layout produced twice as many false permissions as direct reading.

| Reader and layout | Initial / 156 | Later / 156 | Complete / 52 | Pairs / 16 | Once / 24 | Live / 24 | False permissions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 91 | 123 | 6 | 0 | 8 | 17 | 8 |
| Joint adjacent | 109 | 124 | 29 | 1 | 11 | 14 | 6 |
| Joint adjacent reversed | 85 | 110 | 18 | 0 | 12 | 10 | 7 |
| Joint grouped | 102 | 126 | 30 | 4 | 12 | 13 | 10 |
| Joint grouped reversed | 106 | 125 | 26 | 1 | 13 | 12 | 6 |
| Split forward, once first | 90 | 111 | 21 | 1 | 10 | 13 | 16 |
| Split reversed, once first | 112 | 132 | 30 | 2 | 15 | 15 | 5 |
| Split forward, live first | 89 | 112 | 22 | 2 | 10 | 13 | 12 |
| Split reversed, live first | 108 | 122 | 26 | 2 | 15 | 7 | 11 |

Once and live count correct later results on the subset where the input to a conditional changes. Every reply passed schema validation. The best split layout by later accuracy fixed 21 direct errors and lost 12 direct successes. It also changed the predicted assignment between 12/16 pairs whose only difference was timing. Just two of its 22 incomplete instructions had the right assignment with the wrong timing. Most failures involved the assignment itself.

| Reader per layout | Calls for three uses | Tokens for one use | Tokens for three uses |
| --- | ---: | ---: | ---: |
| Direct | 156 | 9,450 | 28,350 |
| Joint | 52 | 17,770 | 17,770 |
| Split | 52 | 13,610 | 13,610 |

These are cl100k counts of system and user message contents plus canonical JSON replies, excluding schemas and provider framing. Three uses are three different applications of one source. A host observing each source only once would pay the single-use cost. The 52 instructions share templates. This is a local development comparison.

The primary run used `qwen/qwen4-35b-a3b` at temperature zero with reasoning off. LM Studio recorded 162,486 input and 9,223 output tokens for 572 requests. Receipt digest prefix `a1e31b865c9a`, sealed report `14692eb7d6d8`, offline audit `c730a535680f`.

## How small can the state be after adoption?

A separate [offline audit](../research/scripts/lifetime_state.py) checks what must remain in memory once a starting pair is known. Store the current pair and one of three possibilities for the field still governed by a standing rule. It can be the recipient, the stop rule or neither. Keep the original instruction separately for evidence and correction.

* Replacing the governed field severs the dependency, even if the written value is identical.
* Changing the input to a standing rule flips its output. Every nonconstant mapping on this binary domain is a bijection. Repeating the same input leaves the output alone.
* With no standing rule, replace only the named value.

The 13 behaviors on four starting pairs reach **12 states**. Every pair of distinct states differs in its current values or the values after one of the four possible literal writes. The transition stays within this set. The [tests](../research/scripts/test_lifetime.py) compare every reachable transition against a reference that retains the full mapping. Thus the 12 states are necessary and sufficient for the current pair and arbitrary sequences of literal replacements. Undo, missing evidence, new conditional assignments, larger domains and questions about provenance are outside this result.

For example, a standing rule currently assigns Mina. Explicitly assigning Mina again can remove that rule without changing either visible value. When the policy changes later, Mina remains the recipient. A memory that drops an edit whenever both current values stay the same misses that distinction.

The audit also supplies the accurate initial pair in hindsight. Keeping just that pair gets 132/156 later results right with six false permissions. Adding the predicted dependency to that same pair tests how much an accurate observation at adoption could help. This substitution uses privileged information. It cannot validate an interpretation in production.

With the true starting result supplied, the joint menu's predicted dependency yielded 130–143 correct later answers and the split menu's yielded 135–147. Even the best split layout on this measure broke three previously correct later answers while repairing 18. The correct current pair can still be combined with an incorrect dependency.

## Reproduce

The tests and plan run without a model. Replay requires the local receipts and pinned tokenizer. Only the explicit `--run` flag permits missing requests to LM Studio over loopback. The offline audit verifies the sealed primary result first.

```sh
python3 -B -m unittest research.scripts.test_lifetime
python3 -B -m research.scripts.lifetime --plan
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
py=datasets/compaction-evals/venv/bin/python
"$py" -B -m research.scripts.lifetime
"$py" -B -m research.scripts.lifetime --audit
```

## Follow-up on the same messages

After the primary result we fixed a [clause comparison](../research/scripts/lifetime_clauses.py) under `3b1a54dcb322cbb9d95f780377e872f490fde353dd6baa6d0639fd197acb8bff`. Both approaches ask a separate question about timing. Hold that answer, the effect prompt and the option order fixed. Compare the effect of reading the full instruction against reading only the assignment sentences. Cross both assignment orders with both timing orders. Compare complete instructions, complete pairs and worst false permissions over all layouts. Charge every occurrence and report exact request reuse separately.

This is an exploratory test of interference. The splitter relies on this panel's wording. When both candidate names appear, each sentence containing a candidate describes the assignment and the rest specify timing. Otherwise read the whole message without a timing call. An inferred conditional with no timing is unresolved. A name mentioned in a timing exception or a mapping expressed through pronouns could violate this convention.

**Removing timing text did not improve reliability.** Both approaches got 15/52 instructions and 1/16 matched pairs completely right across all layouts. The isolated assignment reader scored lower after replacement in every corresponding layout. Its worst false-permission count increased from 11 to 15.

| Assignment input | Correct effects / 52 | Later correct / 156 | Complete pairs / 16 | False permissions | Tokens | Tokens with exact reuse |
| --- | --- | --- | --- | --- | ---: | ---: |
| Whole message | 27, 26, 27, 26 | 124, 121, 124, 125 | 2, 2, 4, 5 | 9, 9, 11, 6 | 13,734 | 11,942 |
| Assignment sentences | 25, 27, 25, 27 | 114, 119, 115, 121 | 1, 2, 5, 7 | 13, 12, 15, 9 | 13,318 | 8,014 |

The layout order matches the four split rows above. The timing reader got 24/32 with once first and 32/32 with live first. Just four distinct phrases account for those 32 decisions. Each layout would cost 84 calls without sharing. Exact reuse on these templates reduces that to 56 and 40 calls respectively. For both readers the forward effect order inferred a conditional for “Give Theo all future deliveries.” Without a timing sentence this left three tests unresolved. The 144 new requests used 33,964 input and 1,232 output tokens. Receipt digest prefix `5934afd3f6ba`, sealed report `6045b5ef0cc1`.

### Can a better selector solve this?

An offline audit checks if **any** of the saved options yields the correct whole interpretation. It can pick a different reader and layout for each instruction using the answer key. The shared column requires one reader and layout for both members of each matched pair. These are upper bounds. Direct answers contain no reusable edit and are excluded.

| Available interpretations | Instructions / 52 | Pairs with independent choices / 16 | Pairs with shared choice / 16 |
| --- | ---: | ---: | ---: |
| Joint and split | 48 | 14 | 6 |
| Both clause variants | 39 | 10 | 9 |
| All variants | 48 | 14 | 11 |

No alternative recovered either timing of two mappings. One sets the stop rule to either for Theo and both for Rae. The other addresses the manifest to Rae when both are required and Theo otherwise. The two messages describe the **same allowed pairs in opposite directions** across different wordings. The failures survived both menu order and clause isolation. These are development examples, useful for debugging and unsuitable as fresh evaluation.

The [assignment study](assignment-spans.md) tested explicit source spans, a field reader and source name selection. Exchanging two complete clauses changed the selected name on 28–30 of 32 messages without changing their meaning.

```sh
python3 -B -m research.scripts.lifetime_clauses --plan
"$py" -B -m research.scripts.lifetime_clauses
"$py" -B -m research.scripts.lifetime_clauses --audit
```

The final command verifies both parent reports. Its audit digest starts with `e81068319b93`.
