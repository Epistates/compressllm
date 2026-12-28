# Which side of a conditional does the user assign?

## Protocol fixed before inference

In the [lifetime study](lifetime.md), every saved menu missed the same two mappings under both timings. They paired the same names and rules in opposite directions. The [new comparison](../research/scripts/assignment_spans.py) freezes requests and scoring under `a62420a63d8bc5fbdd47c45fb8c6721bc11aae4d2e023db16873aefee053b32f`.

The 32 new instructions cross two sets of names, two wordings, both permutations of the names, both directions of assignment, and one-time versus standing instructions. The first wording puts the condition before the assignment. The second reverses that order and changes how timing and rules are expressed. The name set also determines branch order. Each instruction gets three independent starting pairs and later replacements using the [distinguishing triples](transitions.md#what-todays-answers-cannot-identify).

* **Direct** reads each whole history and reports both the initial and later pair.
* **Menu** uses the earlier nine effects and two timing options, once forward and once with both lists reversed.
* **Field** reads the unmarked message and names the field being assigned and the timing. The second order reverses the response enums.
* **Spans** reads the same source with two lettered value phrases per branch. Choose the phrase that supplies the assigned value in each branch, and give the timing. The second order swaps the letters within both branches and reverses the timing enum. A disagreement about which field is assigned leaves the whole instruction unresolved.

The last two methods share a host recognizer. It keeps character offsets of the two known names and four explicit threshold phrases. Each branch must supply one name and one threshold, with both values of each field covered across the two sentences. The host knows the allowed pairs but receives no direction or timing label. It can reconstruct the mapping for either direction. The two methods also know that each source is a conditional. This narrows the task relative to the earlier menu. Neither method has to discover arbitrary fields or interpret an unrecognized paraphrase.

Score each order separately. Complete instructions get all three initial and all three later pairs right in every tested order. Check both members of each change in timing, direction, or name assignment. A group of four requires both directions and both timings for the same relationship. Count unresolved answers as misses. A false permission predicts a named recipient under a both-required stop when either restriction should suffice after replacement.

Prefer a method over the previous menu only if it improves complete instructions and groups of four across both orders without increasing worst-order false permissions. Apply the same rule against the field reader to justify explicit phrase selection. Require the same gains against direct reading and fewer tokens over three uses for a compaction gain. Report one-use cost separately. A single favorable layout cannot establish a gain.

## Primary results

**No primary reader passed.** The field reader improved complete instructions from 5 to 19 compared with the menu. No reader got all four variants of a relationship right under both orders. The field reader got the direction right in 29 and 30 cases but misclassified 10 and 9 one-time decisions as standing rules. Asking for source letters lost direction accuracy and left five and four instructions unresolved.

| Reader | Initial / 96 | Later / 96 | False permissions | Complete across orders / 32 | Timing pairs / 16 | Inverse pairs / 16 | Name swaps / 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 51 | 70 | 6 | 0 | 0 | 0 | 0 |
| Menu | 46, 44 | 62, 65 | 8, 5 | 5 | 2 | 0 | 0 |
| Field | 91, 93 | 78, 80 | 7, 7 | 19 | 5 | 6 | 9 |
| Spans | 65, 78 | 62, 73 | 4, 3 | 11 | 3 | 3 | 4 |

Comma-separated counts give the original and reversed orders. All pair columns require both members to be complete across orders. Direct reading uses one layout. It sees the later replacement when producing both pairs, so initial correctness here is a retrospective judgment. Swapping response choices changed the stored interpretation on 19 menu, four field and 15 span instructions.

| Reader | Tokens for first use | Tokens for three uses |
| --- | ---: | ---: |
| Direct | 6,527 | 19,595 |
| Menu | 9,096 | 9,096 |
| Field | 5,656 | 5,656 |
| Spans | 6,536 | 6,536 |
| Field plus menu timing, exploratory | 14,752 | 14,752 |

Costs are per order. Charge system and user content plus canonical JSON replies in cl100k, excluding schemas and provider framing. The first use is the first test per instruction. Three uses apply the same source to three different starting pairs. There is no estimate of storage or retrieval costs.

## Can we remove the threshold dictionary?

Before inspecting primary scores, the plan check showed that the recognizer accepts 32/32 current messages, 0/32 earlier lifetime conditionals and 0/16 earlier transition conditionals. The stricter syntax excludes different word choices, implicit alternatives and multiple branches in a sentence. This limits the applicability of both field and span readers even if they are accurate on this panel.

The [name experiment](../research/scripts/assignment_names.py) fixes a second design under `e6a735affe482956457ed3db91c5f5b5050ddbb57f27a3536d8b11c14929a29c`. Use the same unmarked instruction as field. Ask for the target, the name associated with a single restriction sufficing to stop release, and the timing. Both names must occur exactly once in the source. The host can locate the cited name and derive its counterpart because all mappings in this test are binary bijections. It no longer recognizes threshold phrases. It still assumes the two candidates are known and the message is a conditional.

Run both response enum orders on all 32 current instructions and the 32 previously studied lifetime conditionals. The transition cases lack explicit timing and only enter the coverage check. Require gains over the previous menu on complete instructions and groups without increased worst false permissions on the new panel. Report retention against field on the same panel and test the four prior misses separately as development diagnostics. No reader sees annotations, starting pairs or later updates.

**Recognizing a source name was insufficient.** In each order and on each panel, the model selected the first name in the message 31/32 times. That name was correct 16 times. The reader got the mapping right on only one of the 16 messages requiring the second name. Reversing response enums leaves the message itself unchanged. The data show a strong association with mention order. The [source order control](#source-order-control) below changes which person appears first while preserving the assignment.

| Panel | Mapping / 32 | Direction / 32 | Timing / 32 | Later / 96 | False permissions | Complete across orders / 32 | Groups / 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| New | 17, 17 | 22, 25 | 26, 23 | 64, 72 | 6, 5 | 9 | 1 |
| Earlier lifetime conditionals | 17, 17 | 24, 19 | 23, 23 | 60, 57 | 7, 8 | 5 | 0 |

On the new panel this met the narrow comparison against the menu but lost ten complete instructions relative to field. Costs were 6,711 and 6,240 tokens per order on the new and earlier panels respectively. Of the four earlier misses only instruction 30 was recovered, in one order. Neither missing pair was recovered intact.

## Combining the two readings

After inspecting primary results, take the target from field and the raw timing letter from menu. Interpret the timing even when the menu's assignment was wrong. Require both replies to be valid and bill both in full. The method still needs the host to identify both pairs in the source. This combination is exploratory on the original panel.

On the original panel the combination got **29/32 instructions and 5/8 groups** right across both orders. It fixed 25 direct errors in each order and broke four and two direct successes, reaching 91 and 93 correct later pairs out of 96. False permissions fell from six to two and one. This works here because the menu's timing letter was correct on all 32 messages in both orders, even though its assignment was often wrong. Those 32 decisions reuse four distinct timing phrases.

The [transfer panel](../research/scripts/assignment_spans.py) freezes the same prompts, decoder and combination under `1f1c797c520a1b96ed8fac7932ee951a5087158e6d84536db484b05c41b3a5ed`. Test 16 new messages using Inez and Arlo. Each message puts the assignment first in one branch and last in the other. The timing statements are also new. No changes to recognized phrases. Require more complete instructions and groups than direct reading and menu across both orders, no increase in worst false permissions, and lower three-use token cost than direct. Compare against field alone as well to decide whether the second call earns its cost. The transfer panel is a small test of wording within the same known vocabulary.

**The combination beat direct reading and the menu on transfer. The field reader alone matched it at 37% of its cost.** Both readers got all 16 timings correct in both orders. Every error in the combination came from choosing the wrong direction. In the first order it fixed 15 direct errors and lost two direct successes. In the reversed order it fixed 14 and lost five. The second timing call helped on development but added no correct answers on transfer.

| Transfer reader | Later / 48 | False permissions | Complete across orders / 16 | Groups / 4 | One-use tokens | Three-use tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 33 | 4 | 1 | 0 | 3,176 | 9,528 |
| Menu | 36, 32 | 3, 3 | 5 | 0 | 4,576 | 4,576 |
| Field | 46, 42 | 0, 2 | 12 | 2 | 2,736 | 2,736 |
| Spans | 40, 30 | 1, 0 | 8 | 2 | 3,180 | 3,180 |
| Field plus menu timing | 46, 42 | 0, 2 | 12 | 2 | 7,312 | 7,312 |

## Source order control

The [branch exchange](../research/scripts/assignment_names.py) uses `c05d198202fdec39302478877050e65c349eb6dfab0d3719a7bbc1a346f43db9`. On the 32 new messages exchange the entire two assignment sentences. Keep the timing sentence, candidate order, answer enums, prompts and scoring unchanged. Check whether the name selected for the single-restriction policy changes, how often the model picks the first person in both presentations and how often the mapping is right in both. This follow-up was designed after seeing the first-name preference.

**The chosen name followed the first position.** Exchanging the branches changed the selected name in 30/32 and 28/32 messages respectively. In every switch the model picked the first name in both presentations. The mapping was correct in both presentations on only 2/32 and 4/32 messages. The predicted direction also changed on nine and ten messages respectively. These are repeated readings of the same underlying relationships.

## Decision

Keep the one-call field reader as the cheap control when a host already knows the allowed pairs. Retain the source evidence. A name that really occurs in the source can still be assigned to the wrong branch. Explicit phrase selection and a second timing call both lack consistent benefits here. The recognizer covers none of the earlier wording, so this does not support a production change or a public benchmark claim.

The [occurrence study](occurrence.md) tested each branch separately, including relative references, rejections and circular proposals. Reading the direction across both branches helped on transfer, but changing the order of policy choices had a large effect.

## Reproduce

The plan commands and tests run without data or a model. The other commands verify local receipts and require the pinned tokenizer. Only `--run` permits filling missing replies over loopback. A swap run also requires the original name report. Keep the reserved benchmark histories separate.

```sh
python3 -B -m unittest research.scripts.test_assignment_spans
python3 -B -m research.scripts.assignment_spans --plan
python3 -B -m research.scripts.assignment_spans --transfer --plan
python3 -B -m research.scripts.assignment_names --plan
python3 -B -m research.scripts.assignment_names --swap --plan
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
py=datasets/compaction-evals/venv/bin/python
for study in assignment_spans assignment_names; do
  "$py" -B -m "scripts.$study"
  "$py" -B -m "scripts.$study" --audit
done
"$py" -B -m research.scripts.assignment_spans --transfer
"$py" -B -m research.scripts.assignment_spans --transfer --audit
"$py" -B -m research.scripts.assignment_names --swap
"$py" -B -m research.scripts.assignment_names --swap --audit
```

LM Studio served `qwen/qwen4-35b-a3b` at temperature zero with reasoning off. The 624 saved responses account for 142,048 provider input and 13,153 output tokens. During transfer the server returned HTTP 400 and 500 on two attempts. The run resumed from validated receipts under the same request manifest after the model reloaded. Failed attempts are excluded from usage. All four sealed reports replayed byte for byte.

| Study | Responses | Report prefix | Audit prefix |
| --- | ---: | --- | --- |
| Primary | 288 | `8ab72ba2f8f3` | `2e0147c5d4f3` |
| Names | 128 | `5ed104bce04e` | `0fc33343fd7a` |
| Transfer | 144 | `eeb7142be73b` | `feede9e43b58` |
| Clause swap | 64 | `312f0a36192a` | `7935faa4301f` |
