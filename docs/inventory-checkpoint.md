# Qwen4 after compaction

This development checkpoint tests two decisions separately. Can a model identify the phrase to retrieve from the current question alone? Given up to two recovered user messages, can it distinguish an established nickname, a reassignment, an explicit denial and insufficient evidence?

## Experiment

We used the [independent turn inventory](turn-inventory.md) with the same controlled insertions in CompactBench Practice 26–29. Each placement has 252 base questions, 252 with a preceding competing topic and 48 absent controls. Of these, 252 refer to established nicknames, 126 to reassignments, 126 to denials and 48 to absent names. A reassignment needs both the original turn and the correction. Repeating twelve names across variants, histories and placements gives correlated observations. This is a development diagnostic with synthetic labels. It does not score the original CompactBench tasks or measure whole-session quality.

The [driver](../research/scripts/inventory_local.py) used local LM Studio with `qwen/qwen4-35b-a3b` (4-bit MLX), temperature 0, reasoning disabled, a strict JSON schema and a 256-token output cap. Up to four calls ran concurrently. We reused an answer wherever the full request matched, including across placements. All systems use the same Qwen4 reader. The reader sees the question and chronologically ordered text of returned user quotes, with no policy name, supplied phrase, slot numbers or labels. It still answers when no quotes arrive. A wrong answer on a missing source counts against end-to-end accuracy.

## Selecting a phrase

The selector received the question alone. We accepted a nonempty response only when its case-folded words occurred together exactly once. Empty or invalid selections produced no reads in the two model-directed methods. An empty answer is appropriate on the implicit and ambiguous probes. The last four rows are extra question-only checks with no downstream history.

| Question | Cases | Exact target | Empty | Invalid |
| --- | ---: | ---: | ---: | ---: |
| Base | 252 | 16 | 177 | 0 |
| Competing topic | 252 | 30 | 155 | 0 |
| Absent | 48 | 11 | 17 | 3 |
| User corrects the requested name | 12 | 1 | 9 | 0 |
| Topic set aside after the question | 12 | 1 | 11 | 0 |
| Implicit reference | 12 | 12 | 12 | 0 |
| Ambiguous choice | 12 | 9 | 9 | 1 |

Even among the 96 base and competing-topic questions with intact names, only 10 selections were exact and 59 were empty. With one substituted word, 36 of 408 were exact. For example, Qwen4 returned an empty string for “For ember, review the release check again?” A valid shorter span can still retrieve the right turn.

## Retrieving and reading

The native host compacted and restored each history. Each method could request two occurrences with a 64 cl100k token cap per quote. An unavailable quote consumed a request. Weighted search considers all spans in the question clause. Both Qwen4 methods and the supplied control use two bytes per word. Expansion searches within one word of each selected endpoint with weighting. The supplied control uses the known fixture boundaries. It measures reader behavior with targeted retrieval and is unavailable in deployment.

Pairs show early / late placement. Complete evidence requires delivery of every source on the 378 positive questions. Correct status includes denials and absent controls. False bindings count `named` or `changed` predictions on the 174 denials and absent controls. Quote costs charge each logical retrieval in cl100k tokens, independently of model usage.

| Retrieval with the same Qwen4 reader | Complete evidence / 378 | Correct status / 552 | False bindings / 174 | Quote tokens |
| --- | ---: | ---: | ---: | ---: |
| Weighted clause, one byte | 360 / 360 | 248 / 284 | 10 / 10 | 17,646 / 17,805 |
| Weighted clause, two bytes | 372 / 372 | 282 / 279 | 9 / 10 | 18,473 / 18,799 |
| Qwen4 phrase | 58 / 58 | 101 / 101 | 0 / 0 | 5,370 / 5,370 |
| Expanded Qwen4 phrase | 70 / 70 | 106 / 108 | 2 / 2 | 6,465 / 6,463 |
| Supplied phrase | 378 / 378 | 332 / 332 | 0 / 0 | 10,902 / 10,902 |

**Keep weighted retrieval independent of model selection.** At matched width the model-directed search lost 314 complete evidence sets on net. The two-byte weighted control also produced a false binding on 9 or 10 of the 48 absent questions. It left uninspected candidates on every question. An empty selection, a missing quote or a negative search result cannot certify absence.

**Reading a positive statement is the largest remaining failure with targeted evidence.** The supplied control delivered exactly the intended quotes. Both placements produced identical prompts and reused responses.

| Expected | Named | Changed | Denied | Unknown |
| --- | ---: | ---: | ---: | ---: |
| Named | 38 | 1 | 0 | 213 |
| Changed | 0 | 126 | 0 | 0 |
| Denied | 0 | 0 | 120 | 6 |
| Unknown | 0 | 0 | 0 | 48 |

A follow-up count of these same responses found 34/126 correct on “Nickname” declarations and 4/126 on “Our team calls this …” wording. Even with intact names those counts were 3/24 and 1/24. This is one prompt and one local model configuration. Every reassignment has two quotes and every simple declaration only one. Quote count, wording and status are confounded. A reader could exploit that pattern without understanding a change.

**Next test.** Hold the requested phrase, quote count and distractor positions fixed. Vary whether the second message confirms, rejects or changes the name. Include a correction without a prior declaration. Compare direct classification against asking for a supporting occurrence and its meaning before deciding status. Keep selection out of this reader test.

The [paired replay](decision-reliability.md) separates lost evidence from extra context in these saved requests. It also tests whether a competing topic and an additional quote together break answers that survived either change alone.

## Checkpoint cost

The selector used 600 requests (79,257 input and 5,084 output tokens). The reader used 2,339 distinct requests (437,822 input and 20,997 output tokens) for 5,520 logical decisions. LM Studio reported no reasoning tokens. These are total development costs after deduplication across methods. All reader outputs conformed to the schema. The canonical aggregate report digest was `e23ccb0167b5ddeacbb64fea32473f6b723d5497a67025ac7082bd09a7b003cd`.

## Replay

Use the local development suite described in [the inventory setup](turn-inventory.md#reproduce-offline). The checkpoint directory is `datasets/compaction-evals/results/inventory/69472d36d3d78f1b`. The manifests, raw responses and aggregate report stay in the ignored local results tree.

```sh
cargo build --locked --offline -p compressllm-core --features bpe --example turn_inventory --target-dir target
python3 -B -m unittest research.scripts.test_inventory_local research.scripts.test_turn_inventory
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
datasets/compaction-evals/venv/bin/python -B -m research.scripts.inventory_local --runner target/debug/examples/turn_inventory
```

The default command blocks network access in Python, rebuilds the retrieval plans, verifies the two sets of request and response digests and compares the aggregate report. On a machine without these responses, append `--run` to permit inference at 127.0.0.1 port 1234. Interrupted stages can resume. Completed stages refuse missing or altered responses. A new run can differ even at temperature zero.
