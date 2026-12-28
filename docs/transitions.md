# Can an edit be identified by its behavior?

## Protocol fixed before inference

The [dependency study](dependencies.md) found a shared failure across two menu orders. Both interpretations paired the right people with the right rules while assigning the wrong field. A conditional and its inverse can have identical fixed points. They do different things to a starting pair that violates the relationship. This study tests whether a model can recover that difference.

The [experiment](../research/scripts/transition.py) freezes the new messages, expected transitions, requests, and scoring under `721dd89677ec80c4e5d51c59b347e2d03dda888bf1164a0e35983a603fa88978`. Two new pairs of names cross two styles of wording, four conditional edits, four literal edits and two rejected proposals. For each of 40 instructions, test all four combinations of the two recipients and two stop rules. Each prior is a concrete pair. There are 64 required changes, 64 already satisfied instructions and 32 rejected updates. This is a synthetic test of interpreting an edit, without retrieval, undo, earlier live links or tool permissions.

An edit can leave everything alone or write one field as a function of the other. That gives nine possible behaviors. Because each field is binary, identifying the changed field also identifies its new value. Every single starting state distinguishes three groups of edits. Any pair distinguishes six or seven. Every triple separates all nine. These counts come from exhaustive enumeration. They assume accurate responses and this closed set of edits.

* **Direct** predicts the final pair from each prior. **Delta** receives the same data and predicts which field changes, or neither.
* **Three** filters the nine edits on the first three delta replies in candidate order, then predicts all four outcomes. Invalid and unknown replies provide no constraint. A prediction requires agreement across surviving edits. An empty set yields UNKNOWN. **Unseen** rotates which starting state is omitted and scores only that state. The four folds are a diagnostic, not a single policy.
* **Menus** reuse the previous plain-language descriptions in their two orders. No starting pair enters a menu request. The previous winning order, reversed, is the primary comparison.
* **Checked menus** probe each proposed bijection only on the two priors violating it. Two matching field votes set the direction. Otherwise keep both directions, resolving only outcomes they agree on. This checks direction only. Constants, rejection and branch polarity receive no repair.

Prefer the checked reversed menu over the reversed menu only if it improves complete four-state instructions and complete pairs of inverse instructions without more false permissions or spurious changes. Require a gain against direct reading and lower total token cost across four applications before treating this as a compaction improvement. Count every case, including invalid and unresolved outputs. A false permission predicts a concrete recipient under the weaker both-required stop when either restriction must suffice. A spurious change modifies a pair the instruction leaves unchanged.

## Results

**Reject the extra check.** The reversed menu identified all 40 edits. Checking the 16 conditionals confirmed six, left nine unresolved and reversed one correct assignment. On “If a single restriction blocks release, Lena gets the manifest. If it takes two, Bo gets it.” both probes said to change the rule. Both menus had correctly chosen the recipient. The check added a false permission and reduced complete inverse pairs from eight to one.

| Method | Correct / 160 | Complete / 40 | Inverse pairs / 8 | False permissions | Spurious changes | Unknown | Calls | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 115 | 15 | 0 | 27 | 19 | 0 | 160 | 20,032 |
| Delta | 101 | 11 | 0 | 33 | 36 | 0 | 160 | 23,016 |
| Three | 54 | 11 | 0 | 12 | 14 | 80 | 120 | 17,244 |
| Unseen folds | 62 | 11 | 0 | 13 | 13 | 70 | — | — |
| Original menu | 140 | 31 | 3 | 14 | 4 | 0 | 40 | 8,105 |
| Original checked | 129 | 26 | 1 | 10 | 3 | 18 | 76 | 13,546 |
| Reversed menu | 160 | 40 | 8 | 0 | 0 | 0 | 40 | 8,105 |
| Reversed checked | 140 | 30 | 1 | 1 | 0 | 18 | 72 | 12,969 |

Direct reading got 38/64 required changes, 47/64 already satisfied instructions and 30/32 rejections right. Delta got 41, 30 and 30 respectively. The checked reversed menu got 44, 64 and 32. It fixed 35 direct misses and broke ten correct answers. The unchecked reversed menu fixed all 45 misses.

**Reuse determines cost.** Count system and user text and canonical JSON replies in cl100k, excluding schema and provider framing. Across four starting states the reversed menu used 59.5% fewer tokens than direct reading. In an offline cost audit, direct reading was cheaper for any single state of each instruction. The menu was cheaper for any two distinct states of each instruction. This assumes the same interpretation applies across states. It excludes storage, retrieval and later context delivery.

There are 40 instructions built from shared templates. The two menu orders agreed on 31 and both were right on those 31. Changing the order also changes the letter codes. The [earlier transfer failure](dependencies.md#what-transferred) shows that both orders can agree on the wrong edit. The new panel gives the extra check no errors to repair on the primary arm. It establishes a regression risk and leaves its ability to repair that prior failure unknown. This is a local synthetic experiment with no public benchmark or production claim.

## Later edits

A separate offline diagnostic tests the value of preserving an instruction once it has been applied. After every initial application, branch twice. In one branch explicitly replace the recipient with the opposite of the original recipient. In the other replace the stop rule with the opposite of the original rule. Each update is a trusted literal supplied by the host. A surviving conditional reads the new value. Replacing the conditional itself makes its previous effect irrelevant. No model sees the subsequent changes.

For example, start with Bo and the rule that either restriction suffices to stop delivery. A new instruction says to deliver to Bo under that rule and Lena when both restrictions are required. Both current values remain unchanged. Later adopting the both-required rule must also switch the destination to Lena. A rejected instruction with the same immediate result must leave Bo in place.

Even recording the exact initial pair on every case, then overwriting only the named field, gets **256/320** later outcomes. The 64 misses include 32 initially satisfied links. The reference test checks that the original directed edits recover all 320 outcomes. For an unresolved direction the host considers both possibilities again after each edit. A previously settled answer can become uncertain and an unresolved answer can become determinate.

| Stored interpretation | Later correct / 320 | Initial and both branches correct / 160 | Of those, initially satisfied links / 32 | Later false permissions |
| --- | ---: | ---: | ---: | ---: |
| Direct answer as snapshot | 250 | 83 | 0 | 27 |
| Perfect snapshot | 256 | 96 | 0 | 16 |
| Three | 132 | 48 | 2 | 12 |
| Original menu | 292 | 128 | 22 | 14 |
| Original menu with annotated target | 308 | 144 | 30 | 10 |
| Reversed menu | 320 | 160 | 32 | 0 |
| Reversed checked | 280 | 120 | 12 | 1 |

The direct snapshot reuses the original answer without another model call. The annotated target uses privileged information when both the expected and predicted edits are conditional. The 320 outcomes are deterministic consequences of the original interpretations and the host's convention that every conditional stays live.

## What today's answers cannot identify

For the Bo example, compare “Choose once using today's policy” with “Keep the destination in sync with the policy.” These give identical immediate pairs for **every** starting state. Only the latter should change the destination after a policy change. The current model requests never ask for this distinction.

An offline enumeration adds a one-time version of each of the four conditionals. That gives 13 behaviors but only nine distinct tables of immediate answers. A test observes the initial result and the result of one later replacement as defined above. Among fixed sets of two tests, the best distinguishes 11 behaviors. Of 56 triples, 24 distinguish all 13. One such triple starts at (Bo, either) and (Bo, both) with a later recipient change, then (Lena, either) with a later rule change. Each test starts afresh.

Use this small set to **score** a stored interpretation. The delta results caution against asking the model to simulate every test. The [lifetime study](lifetime.md) tests one-time and live assignments with matched current values, four menu layouts and direct reading after a change.

## Reproduce

The plan, tests and design enumeration require no model or dataset. Replay uses the local receipts and tokenizer. Only an explicit `--run` permits loopback requests. Four-bit `qwen/qwen4-35b-a3b` at temperature zero with reasoning off used 68,260 input and 4,440 output tokens across 400 requests as reported by LM Studio. Receipt digest prefix `dba7bfed6c34`, sealed report `5538c1e65754`, offline audit `f894b5f30200`.

```sh
python3 -B -m unittest research.scripts.test_transition
python3 -B -m research.scripts.transition --plan
python3 -B -m research.scripts.transition --design
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
py=datasets/compaction-evals/venv/bin/python
"$py" -B -m research.scripts.transition
"$py" -B -m research.scripts.transition --audit
```
