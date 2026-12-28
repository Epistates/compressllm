# Reading the rule attached to a source occurrence

**Recommendation.** Keep proposal interpretation separate from adoption. Read the policy at the named occurrence and the direction across both branches. On a synthetic transfer panel this got 141–210 of 216 later decisions right against 130 for direct reading. The wide range is due to option order. Only 8/24 accepted pairs passed across both orders. Keep this in research.

## Protocol fixed before inference

[Exchanging two clauses](assignment-spans.md#source-order-control) changed the name Qwen4 selected on 28–30 of 32 otherwise identical instructions. This [experiment](../research/scripts/occurrence.py) fixes requests and scoring under `480f15ef86d332e069d5cd2bf8b0ede15d39e5ce3505a1aa0898b2a611051ac0`. The host locates each supplied candidate's single occurrence and enclosing sentence by character offsets. It has no threshold phrase dictionary. Names in the same sentence and ambiguous occurrences are outside the supported structure.

Each message proposes a two-way mapping between recipients and stop thresholds. The proposal can assign the recipient from the threshold or the threshold from the recipient. The user can approve a one-time choice, approve a standing rule, or reject the proposal. Each version appears in both sentence orders. In 12 pairs both sentences give an explicit threshold. In 24 pairs one sentence points to the opposite of the other person's threshold. Across those pairs vary which person supplies the explicit value. Four extra messages have two mutually relative branches with no anchor.

* **Direct** reads the whole history and reports the initial pair and the pair after a literal replacement. Run three distinguishing tests per determinate instruction. The direct reader cannot abstain and is excluded from the four unanchored controls.
* **Joint** reads the message once. It classifies the decision, target and timing, and labels the two thresholds in mention order. The host attaches each answer to its occurrence.
* **Focused** keeps that decision, target and timing. It asks about one named person at a time with the entire message.
* **Local** uses the same questions and shared decision but shows only the sentence with that name. Reordering the sentences cannot change this local input. The shared decision can still change.

A relative label needs an absolute counterpart. A missing, unknown, contradictory or circular interpretation yields no mapping. A rejection keeps the prior values regardless of the proposed thresholds. Score the proposal association separately from whether it took effect. For the four cycles count any concrete program, including an inferred rejection, as unsupported.

A matched pair passes only when both presentations get all three initial and three later answers right. There are eight explicit and sixteen relative accepted pairs plus twelve rejected pairs. Prefer local if it improves accepted pairs over both joint and focused, without fewer correct rejected pairs or more unsupported answers or false permissions. A false permission predicts a concrete recipient under the weaker both-required rule when one restriction must stop delivery. Require a matched-pair gain over direct reading without more false permissions and a lower three-use cost before claiming savings. Report costs per occurrence and with exact request reuse separately. These examples share templates and are a synthetic development screen.

### What failed

The local reader got all eight distinct explicit clauses right but returned unknown on all four relative clauses. It recovered all eight accepted explicit mappings across both presentations against four for the joint reader. Once we required the decision, direction and timing to be right too, only two explicit pairs passed. All structured approaches used the same joint decision. It rejected 11/24 approved one-time instructions, 17/24 approved standing instructions and all four unanchored cycles. Every remaining approved instruction was interpreted as assigning a recipient.

| Method | Later / 216 | Accepted pairs / 24 | Rejected pairs / 12 | False permissions | Unsupported / 4 | Tokens | With exact reuse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 161 | 0 | 0 | 17 | — | 43,920 | 43,920 |
| Joint | 172 | 3 | 12 | 11 | 4 | 14,304 | 14,304 |
| Focused | 157 | 1 | 12 | 10 | 4 | 33,984 | 33,984 |
| Local | 157 | 2 | 12 | 10 | 4 | 29,808 | 15,596 |

Local failed the primary comparison. The repeated rejection guess made all three structured methods look reliable on rejections alone. The missing anchor in a cycle tells us nothing about whether the proposal was rejected.

## Separate decision and branch readings

The [follow-up](../research/scripts/occurrence_links.py) fixes requests and scoring under `836069e22421b5597a0dcbbc5d5371306a80ac32e61144d1890dce638b99f0ee` after the primary result. The host asks for the target and a policy description for each branch. A relative policy is a link to the other branch. The host resolves it only against a concrete threshold. The two target predictions must agree. A separate call classifies the remaining decision text. Rejection supersedes branch readings. Other missing or inconsistent evidence is unresolved. Both lists of descriptions run in forward and reverse order. These are independent comparisons without voting.

Use exact name occurrences as before. When both names are in one sentence, also allow a single comma between them with one name on each side. Keep the original text and offsets. This assumes that the two bounded clauses contain the complete proposal, with the decision separately stated. It cannot recover arbitrary exceptions or other clauses embedded in a branch.

* Repeat the 72 development instructions and four cycles.
* Test 72 new instructions with Omar and Leah, new thresholds and decisions, and the decision before the branches. Compare against direct reading again. Eight new controls have one missing threshold. Any concrete program on these controls is unsupported.
* Measure interpretation on 32 earlier assignment messages, 32 lifetime conditionals and 16 transition conditionals. The transition messages have no explicit timing and are scored on the proposal alone. These are reused examples, including both previously uncovered lifetime pairs.

Require both presentations and both option orders for a complete pair. Compare accepted pairs, rejected pairs, later decisions and worst false permissions against direct on fresh wording. Require no concrete decisions on unsupported controls and lower uncached three-use cost for a compaction win. Charge the three requests separately even when identical inputs share replies. Repeated templates make the cached figures optimistic.

### The decision improved independently

On both panels, both option orders correctly classified all 72 decisions. Only three distinct decision sentences occur in each panel. No unsupported program was produced on the four cycles or the eight missing-policy controls. But neither panel had a single accepted pair right in both option orders. The forward order got zero complete proposed edits right on each panel. For example, it labeled the two thresholds correctly in “Address the parcel to Vera when a freeze by itself can block delivery” and “Address the parcel to Hugo when stopping takes a freeze and an audit together” but returned unknown for the first target and recipient for the second.

## Direction from both branches

An [exploratory follow-up](../research/scripts/occurrence_direction.py) uses the sealed policy and decision replies. The new request shows the two proposal clauses together in original order. It asks only which field is assigned. The conditional structure is supplied and the answer is forced to be recipient or rule. The host replaces both local target predictions with this shared direction. The other predictions, including unresolved policy answers, are unchanged. Charge all four calls even if a decision alone could settle a rejection. The mapping diagnostic supplies the annotated direction in hindsight to isolate whether the two thresholds were understood.

The plan digest is `e160bc83a024558f8772cc30b33f6085534f67187ae2f4e907e874a682636dc3`. All these messages have now been used for development. Reapply the same correctness, safety and cost checks before considering a new transfer study.

### Reading scope matters

The following results charge all calls for the 72 determinate instructions. Paired numbers show forward and reverse option orders. Accepted pairs require both sentence orders, all test states and both option orders. Each method with a separate decision reader got all 12 rejected pairs right and produced zero unsupported programs. The Omar and Leah direct reader passed one rejected pair.

| Panel and reader | Later / 216 | Accepted pairs / 24 | False permissions | Tokens |
| --- | ---: | ---: | ---: | ---: |
| Vera and Hugo, local targets | 72, 98 | 0 | 0, 2 | 27,264 |
| Vera and Hugo, shared direction | 213, 183 | 16 | 1, 1 | 34,920 |
| Omar and Leah, direct | 151 | 0 | 10 | 42,696 |
| Omar and Leah, local targets | 72, 90 | 0 | 0, 2 | 26,880 |
| Omar and Leah, shared direction | 162, 186 | 12 | 2, 2 | 34,032 |

On the three earlier studies all 80 messages yielded source spans. The shared reader got 16/32 complete lifetime instructions, 16/32 complete assignment instructions and 12/16 transition mappings right in both orders. The local targets got 0, 12 and 2 respectively. Locating the text does not establish its meaning. The original lifetime misses at indices 29, 30, 39 and 40 correspond to conditional indices 18, 19, 24 and 25. The shared reader recovered the last three across both orders.

## Transfer criteria

The [transfer panel](../research/scripts/occurrence_direction.py) freezes the same source partition, four calls, prompts and resolver under `c6b03a983ceb93bf7e10f71c0abb70befe770537fe2c1b644dd78bcf4f875cf0`. Sumi and Jay replace the earlier names. The decision now appears between the two proposal clauses. All branch and decision phrasings are new. The primary comparison requires more complete accepted pairs across both option orders than direct, no fewer complete rejected pairs, more correct later decisions in each order, no more false permissions, zero concrete programs on four cycles and eight missing-threshold controls and lower uncached three-use cost. Report the same local-target baseline and the two orders separately. Tests on these messages are development experiments with repeated structures.

### Transfer results

**Shared direction passed the stated transfer checks, with substantial sensitivity to layout.** The 72 instructions use just 12 distinct policy sentences, three decision texts and 24 distinct direction requests. Reversing the option lists changed five of the 12 policy readings. The directions and decisions were identical. The five changes propagated to 69 lost later answers in aggregate.

| Reader | Later / 216 | Wrong concrete | Unresolved later | False permissions | Complete messages / 72 | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 130 | 86 | 0 | 24 | 2 | 42,871 |
| Local targets, forward | 102 | 6 | 108 | 2 | 32 | 27,144 |
| Local targets, reversed | 96 | 0 | 120 | 0 | 32 | 27,144 |
| Shared direction, forward | 210 | 6 | 0 | 2 | 68 | 34,728 |
| Shared direction, reversed | 141 | 15 | 60 | 5 | 42 | 34,728 |

The forward order fixed 84 direct misses and lost four direct successes. The reverse order fixed 54 and lost 43. Across orders the shared method passed 0/8 explicit pairs, 8/16 relative pairs and 12/12 rejections. The local targets passed 0, 2 and 12. Direct passed zero pairs. Both structured methods withheld judgment on all twelve unanchored controls in each order. Direct was excluded from those controls.

Each shared run costs 288 requests before reuse against 216 direct. The shared method saved 19.0% in cl100k tokens over three applications. For a single application direct reading cost 14,296 tokens compared with 34,728 for the shared method. Reusing identical requests across templates reduces the shared run to 39 calls and 4,518 tokens. That workload is unusually repetitive. All costs count system and user text plus canonical JSON replies, excluding schemas, provider framing, control cases, storage and retrieval. No latency advantage is established.

## Policy labels and identity

The [policy comparison](../research/scripts/occurrence_policy.py) uses `997b3343fac4decef845030a320d66dd74b5a5d045ae4ba65c6f5b3dffcbf017`. It follows the transfer run and reuses the exact decisions and shared directions from the sealed replies. Only the policy request changes. Ask for a semantic label directly, dropping both the letter codes and the redundant local target prediction. Run both orders of definitions and schema options. Compare the original name to a single neutral placeholder at its verified occurrence. Keep the original mapping to the name outside the model. All these comparisons are exploratory. Assess both orders and report coverage losses as well as false permissions and unsupported programs.


Semantic labels did not improve generalization. On transfer the named variant got 117 and 129 later answers right. The masked variant got 117 and 141. Each got 38/72 complete instructions across orders, including 6/8 explicit pairs, 0/16 relative pairs and all rejections. Neither variant passed a relative pair across orders on any of the three panels. Neither introduced a concrete answer on the unanchored controls. The prompt also changed, so differences from the earlier letter menu cannot be attributed to the output format alone.

### Preserve a complete interpretation

An offline audit combines the two earlier letter-menu readings. Require agreement on the decision and use one shared direction. Retain every **complete** mapping supported by either order. Return a mapping only if the set contains exactly one. Compare this with forming every cross-product of branch labels first.

On transfer the intact method got 186/216 later decisions right, 28/36 pairs complete, two false permissions and no unsupported programs. Recombination got 174/216, 26/36, two false permissions and **two unsupported programs**. Both methods cost 61,872 tokens before reuse. The extra calls exceed the direct cost.

Both unsupported answers came from a circular proposal. One layout returned (opposite, opposite), the other (unknown, either). Neither resolved. Combining the first label of one reading with the second of the other produced (opposite, either), inventing a determinate relationship. Preserve which observations belong together when compacting alternatives. Agreement among surviving readings still cannot establish that the reader found every plausible interpretation.

## Reproduction and next experiment

These are synthetic development results from local `qwen/qwen4-35b-a3b` with temperature zero and reasoning off. The five sealed runs contain 1,698 requests, 291,474 provider input tokens and 37,784 output tokens. No reserved histories or production defaults changed. The fixed names, sentence boundaries, binary bijections, repeated templates and explicit decision passages limit generalization. This is not a public benchmark score.

| Command module | Requests | Sealed report prefix |
| --- | ---: | --- |
| occurrence | 456 | `236c8a9460dd` |
| occurrence_links | 488 | `be6e39507af4` |
| occurrence_direction | 108 | `9de3b56e096e` |
| occurrence_direction --transfer | 286 | `f402546a0957` |
| occurrence_policy | 360 | `bb222567f351` |

The tests and plans need no dataset. Scoring requires local receipts and the pinned tokenizer. Only an explicit `--run` permits missing loopback calls. Run stages in table order. Direction uses the sealed link results. Policy uses the link, direction and transfer receipts. Its audit compares the parent letter menus.

```sh
python3 -B -m unittest research.scripts.test_occurrence
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
py=datasets/compaction-evals/venv/bin/python
for study in occurrence occurrence_links occurrence_direction occurrence_policy; do
  python3 -B -m "scripts.$study" --plan
  "$py" -B -m "scripts.$study"
done
python3 -B -m research.scripts.occurrence_direction --transfer --plan
"$py" -B -m research.scripts.occurrence_direction --transfer
"$py" -B -m research.scripts.occurrence --audit
"$py" -B -m research.scripts.occurrence_direction --transfer --audit
"$py" -B -m research.scripts.occurrence_policy --audit
```

The [execution study](execution-traces.md) compares whole interpretations, reopening the source and filtering by a separate execution. It also tests whether ambiguity matters when continuing the same session.
