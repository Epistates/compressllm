# Do stop rules transfer across revisions?

## Frozen development protocol

The [previous study](scoped-dispatch.md) corrected 64 false permissions after we had already seen those mistakes. This follow-up tests whether separate rule application helps on new assignments and amendments. The [fixture generator](../research/scripts/revision_cases.py), requests, scoring functions and reference answers were frozen before inference under `9ec9459d1362adeb2487314c1c55b3f8fe785d793dd10d69bfc3abe85bac40b8`.

The unit of evaluation is one project history with six subsequent questions. Cross two projects with three assignments (two people unrelated to either lead and the role itself), two starting rules and six endings. Those endings are a handover alone, an amendment, a rejected amendment, an amendment followed by undo, a release-specific exemption and a new personal recipient. Each includes an unrelated project turn. The six questions vary only restriction status, including two with missing information. The answer key specifies 180 holds, 180 named recipients and 72 indeterminate outcomes. The two projects have distinct wording and exemptions. These factors are confounded.

Compare these approaches using the same chronologically ordered source text for the requested project.

* **Direct** asks only for the answer.
* **Joint** requests the recipient, rule, current conditions and answer in one response. **Applied** evaluates the other fields of that exact response on the host. This pair holds the entire inference budget fixed.
* **Cached** interprets the recipient and rule once per history without seeing a question. **Table** independently asks for four hypothetical answers on the same history. Both use a question-only classifier for current conditions. **Checked** requires complete agreement across all four possibilities before using either. Disagreement returns UNKNOWN. All interpretations use the same model in separate requests. Their errors can correlate.

Every selected turn enters both interpretation requests, including later amendments. Changed histories require fresh requests. Unknown conditions admit both values. Return a decision only when all compatible possibilities agree. This is a closed set of four blocking rules. No model output authorizes an operation.

**Decision criterion.** Require more histories with all six answers correct and more correct decisions on determinate cases, without increasing false permissions or named recipients on indeterminate cases. Compare applied with joint, and each reusable approach with direct. Require lower total token cost for a compaction gain at six reads. Track wrong recipients, name changes, false holds, invalid responses and abstentions separately. Scope checks on ambiguous, missing and explicitly excluded projects are outside the accuracy denominator. Keep the earlier frozen panels and reserved histories out of this experiment.

## Results on local Qwen4

**Retain question-blind interpretation as a research candidate.** At six questions per history the cached approach improved 168 direct answers, lost 27 and used 37.4% fewer tokens. It also made 72 extra calls. Only 13/72 histories were entirely correct. The prior 119/128 result does not establish reliability on new scenarios.

| Approach | Correct / 432 | Determinate / 360 | All six / 72 | False permissions / 180 | Unsupported sends / 72 | UNKNOWN | Calls | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 192 | 132 | 0 | 3 | 2 | 262 | 432 | 73,604 |
| Joint | 209 | 170 | 2 | 0 | 1 | 170 | 432 | 103,025 |
| Applied | 242 | 187 | 0 | 8 | 5 | 191 | 432 | 103,025 |
| Cached | **333** | **269** | 13 | 2 | 1 | 145 | 504 | **46,082** |
| Table | 247 | 211 | **15** | 3 | 2 | 110 | 504 | 47,958 |
| Checked | 185 | 114 | 13 | 0 | 0 | 315 | 576 | 59,552 |

False permissions give a name when delivery must stop. Unsupported sends give a name when the evidence cannot settle the decision. UNKNOWN includes correct abstentions. Token counts include message contents and canonical JSON responses using cl100k, excluding provider framing and schemas. Each history pays for its own interpretation and all six questions. The physical experiment shares identical requests across histories and approaches.

* **Equal cost.** Applying the joint fields fixed 65 answers and lost 32 against the same reply's final decision. It introduced eight false permissions and lost both complete histories. It failed the frozen criterion.
* **Reuse.** Cached and Table passed the comparison against Direct. Cached made zero wrong-person decisions and eight unnecessary holds. Table made 72 unnecessary holds. Neither changed the named person within a history. A fixed but incorrect choice can also be stable.
* **Agreement.** Both blind interpretations agreed completely on 26 histories. One agreement was wrong. Requiring agreement everywhere lost too many determinate answers.
* **Scope.** Matching one project name selected the correct turns on all 72 histories. The selector abstained for every missing or ambiguous project and also for every explicit instruction to set one project aside. The latter is 0/72 useful selections. Those controls share wording, and none enters the 432 decisions.

### Error analysis

The cached model identified the intended recipient in 72/72 histories and the blocking rule in 59/72. In 5/24 matched pairs, changing just the personal assignee changed the predicted rule. The three incorrectly classified questions among twelve distinct state inputs repeated across 108 decisions. They concerned neither restriction applying, an audit alone and a freeze during an active audit. The model marked at least one specified condition unknown in each.

| Retrospective substitution | Correct / 432 | False permissions | Unsupported sends |
| --- | ---: | ---: | ---: |
| Original cache | 333 | 2 | 1 |
| Supply true recipient | 333 | 2 | 1 |
| Supply true rule | 360 | 0 | 0 |
| Supply true conditions | 402 | 6 | 1 |
| Supply both rule and conditions | 432 | 0 | 0 |

Better condition recognition can expose previously hidden errors in the rule. The final row checks the evaluator using the known answers. It is not a learned result.

### Exploratory follow-up

After inspecting the errors, we ran [60 more requests](../research/scripts/revision_controls.py). In one control, replace the six known person names with reversible IDs in order of appearance. Translate the resulting recipient ID back within that history only. Separately, ask for one of nine paired condition values. These were tests on the same examples.

| Approach | Correct / 432 | All six / 72 | False permissions | Unsupported sends | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| IDs alone | 329 | 11 | 3 | 1 | 46,230 |
| Paired condition label | 236 | 0 | 6 | 29 | 40,466 |
| Both changes | 231 | 0 | 6 | 32 | 40,614 |
| Check only proposed sends against Table | 258 | 13 | 0 | 0 | 59,552 |
| Check only proposed sends against IDs | 318 | 13 | 0 | 0 | 57,824 |

Checking proposed sends means returning UNKNOWN if the other interpretation fails to name the same recipient under the same observed conditions. With supplied true conditions, the ID check scored 385/432 but still allowed two blocked deliveries. The table check scored 304/432 with zero false permissions. All of these alternatives reuse the same model family, so agreement offers limited protection.

**[Follow-up on versioned evidence](revision-views.md).** Keeping policy passages separate removed all name-driven rule flips. Selecting the policy version and reading conditions alone got 372/432 decisions correct under both wordings. Explicit dependencies between names and policies remain a major failure mode.

## Replay

The main run used 1,020 loopback requests to four-bit `qwen/qwen4-35b-a3b`, temperature zero, reasoning off. LM Studio counted 219,742 prompt and 16,771 completion tokens. The controls added 9,862 prompt and 776 completion tokens. All scored cases are synthetic development data. No public score or independent replication follows from this result.

The plans and tests need no receipts. Offline replay checks the local provider manifests, responses and sealed reports. Their digest prefixes are `d0f243b651b3` and `6e2175ea5436`. Only an explicit `--run` permits the corresponding stage to contact LM Studio. Controls require the completed main stage.

```sh
python3 -B -m unittest research.scripts.test_revision
python3 -B -m research.scripts.revision --plan
python3 -B -m research.scripts.revision_controls --plan
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
py=datasets/compaction-evals/venv/bin/python
"$py" -B -m research.scripts.revision
"$py" -B -m research.scripts.revision --audit
"$py" -B -m research.scripts.revision_controls
"$py" -B -m research.scripts.revision_controls --audit
```
