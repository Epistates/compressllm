# Can an assignment edit leave the policy alone?

## Design

This follow-up reuses the [72 development histories](revision.md), the original question-only condition replies and the same scoring keys. Before inference we fixed the [field requests and scoring](../research/scripts/revision_views.py) under `9ab03f7cae6379d6a65caecc9f0cc710c930d9307afc8cf74ab814ca5b28a690`.

1. Ask for recipient and rule separately. For each field show either all scoped evidence or its own passages. Cross these choices to isolate the effect of evidence selection from changing the output schema. Use the prior joint binding as an extra baseline.
2. Require stability across 24 pairs differing only in a name. Check both sides of 24 real rule changes and 12 recipient changes against their original histories. Count changes in the unrelated field, including after rejected proposals and reversals.
3. Compare complete histories and determinate decisions, charging each interpretation once per history and state extraction once per question. Require no increase in false permissions or unsupported sends against the original cached approach. Repeat with supplied conditions to expose latent rule errors.
4. Test two-way dependencies separately. In eight new histories a name determines the rule or a rule determines the name. Both readers must see the full history. Four independent controls should separate. Score both fields together.

The selector is a controlled vocabulary experiment. It matches explicit project headers, keeps chronological character ranges in the original turns and recognizes one mixed form with a destination sentence followed by a blocking clause. Rejections and undo messages remain intact. A mixed or unrecognized subject reopens the whole scoped history for both fields. Every revision recomputes passages before looking up identical model requests. A request may match even when the new offsets differ. This does not establish that a cue-based filter detects every dependency in natural language.

## Field separation

**Keep occurrence-backed versions for further testing.** Splitting fields alone failed the decision criterion. Supplying the same filtered policy text across name changes makes stability structural. The more informative test is whether the model still responds to genuine edits.

| Evidence for the two separate readers | Rule correct / 72 | Name-driven rule changes / 24 | Both sides of real rule edits correct / 24 | Decisions / 432 | Complete / 72 | False permissions | Tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier joint cache | 59 | 5 | 12 | 333 | 13 | 2 | 46,082 |
| Both see full history | 43 | 3 | 2 | 299 | 7 | 7 | 53,438 |
| Filter recipient only | 43 | 3 | 2 | 301 | 7 | 7 | 51,140 |
| Filter rule only | 54 | 0 | 24 | 329 | 8 | 6 | 51,296 |
| Filter both | 54 | 0 | 24 | 333 | 9 | 6 | 48,998 |

The split requests collapsed to 12 distinct recipient inputs and 20 policy inputs. The split reader identified all 72 recipients, including both sides of all 12 personal redirects. It still changed the rule in 18 of 36 pairs where the effective rule should have remained unchanged. All 18 misses came from rejections and reversals. Supplying correct current conditions increased false permissions from six to twelve.

**The main limitation is dependency.** The host correctly kept the full evidence in all eight deliberately coupled controls. Qwen4 identified both fields in just 1/8, including 0/4 where the recipient determined the rule. It got both fields in 2/4 new independent controls. These controls use different wording. They are outside the 432 decisions. The host's cue list, known names and special split for a mixed turn are fixture assumptions. Unknown implicit references can still disappear.

## Which version remains in force?

The [version selector](../research/scripts/revision_versions.py) receives only ordered policy passages. With multiple messages, it chooses a prefix ending at the currently effective version or returns zero for uncertainty. The host uses the saved interpretation of that exact prefix. It cannot select an occurrence outside the history. In these fixtures every needed prefix already appeared in the field comparison. The cost estimate charges for interpreting the selected prefix, even on a cache hit. Earlier versions can still be wrong.

* The selector picked the intended version in 42/48 histories requiring a choice. It got every amendment, exception and rejection right and 6/12 undos. Ten distinct model requests cover those 48 choices.
* Six incorrect selections left three incorrect rules. On a separate set of 12 three-message histories about suspending printing or exports, it chose the intended prefix 10 times. Both misses involved leaving the second version in force after a proposal was declined.
* Using the original question classifier, the result was **354/432** with 15 complete histories, 69 correct rules and zero false permissions or unsupported sends. Supplying true conditions gave 423/432 with 69 complete histories. The latter is a diagnostic using reference inputs.

## Wording stability

After observing those failures, we [varied the text sent to the condition classifier](../research/scripts/revision_signals.py). The project header is available for evidence selection first. Each new phrase describes the same restriction state in the same history. The second set has twelve fresh phrasings. Each set repeats its twelve inputs across 72 histories. The pairs measure consistency on this panel only.

| Condition input | Original / 432 | Fresh / 432 | Both correct / 432 | Changed answer / 432 | All twelve answers correct / 72 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full question | 354 | 333 | 264 | 159 | 15 |
| Remove project header | 408 | 351 | 336 | 87 | 21 |
| Remove delivery request | 372 | 372 | 321 | 102 | 21 |
| Condition evidence alone | 387 | 408 | **372** | **51** | **33** |

The strongest original variant lost 57 correct answers on fresh wording. **Prefer the condition text alone for the next experiment.** This version got 318/360 determinate decisions right on the original wording, up from 269 with the earlier joint cache. It returned UNKNOWN 108 times on original wording and 87 on fresh wording. No variant with version selection named a recipient on blocked or indeterminate cases in these two sets. A separate twelve-phrase classifier check scored 10/12. One failure inverted both signals in “The freeze has ended while the audit continues.” Agreement on familiar questions provides no authorization guarantee.

### Cost and limitations

Condition text alone took 47,030 cl100k tokens on original wording and 46,994 on fresh wording. At six questions per history the workload uses 624 calls against 504 for the earlier cache, with about 2% more tokens on original wording. Each input and canonical JSON reply is charged. Provider framing and schemas are excluded. An isolated question retains the cost of its share of history interpretation. The physical experiment reused identical prompts and added **326 local requests** across three stages, 42,121 provider input tokens and 3,389 output tokens on four-bit Qwen4.

These are adaptive development comparisons. Only the field screen preceded all three stages. The version selector, presentation variants and second set of phrasings followed earlier results. The same original histories recur throughout. This is insufficient evidence for deployment or a public benchmark comparison.

**[Follow-up on cross-field dependencies](dependencies.md).** The strongest development menu fell from 224/224 to 92/112 with new names and wording. The mistake preserved the allowed pairs but reversed which field the conditional updates. Keep the direction of an edit explicit and test it against multiple prior states.

## Offline replay

Use the pinned environment and receipts described in the [revision study](revision.md#replay). The plans and tests require no model. Each later replay verifies its predecessors. Report digest prefixes are `217a82056a63`, `1543467bb060` and `8e3eaf043c4c`.

```sh
python3 -B -m unittest research.scripts.test_revision_views
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
py=datasets/compaction-evals/venv/bin/python
for stage in revision_views revision_versions revision_signals; do
  "$py" -B -m "scripts.$stage" --plan
  "$py" -B -m "scripts.$stage"
  "$py" -B -m "scripts.$stage" --audit
done
```

Only `--run` permits missing requests for the selected stage on loopback LM Studio. The first two audits substitute correct conditions. The last reconstructs paired outcomes and checks each marginal score against its sealed report.
