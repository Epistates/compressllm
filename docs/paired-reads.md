# Can two passages recover the missing evidence?

**A second passage recovered 12 additional groups out of 948 when we credited evidence across both citations.** All 12 required multiple rows. The primary-only result stayed at 837. The extra coverage cost 6.0% more guard units after a post-hoc check for changes in verbatim choice mentions. With each request held to its previous actual spend, we found no additional successes.

The [previous audit](record-replay.md) found a joint ceiling of 938 with two citations. The best observed joint result here is 855. The other experiment below tests a specific failure that additional passages alone cannot resolve, namely how to find a rule when the request uses different words.

Both experiments use four reused CompactBench development histories from Practice 26–29. They measure cited evidence availability. We ran no model, used no held-out split and made no runtime change.

## Choosing two passages

The [selector](../research/scripts/paired_reads.py) receives the current question, visible choice texts, authorized priced windows, original budget and previous guarded plan. It receives no answer key, question family, reviewed rows or writer identity. The [replay](../research/scripts/paired_replay.py) makes one selection for each of 1,690 distinct inputs. A group passes only across every applicable edition and ingestion order.

- Keep independent source blocks unchanged and retain every previously kept prior line on its original source. Each window must come from the same authorized revision and fit the original 512-byte limit. Both citations and independent blocks count toward the cap.
- Match words and adjacent pairs within each input field and each source line. Weight each feature by inverse row frequency, with double weight for pairs. A replacement must keep every previously covered feature and add at least one. A second occurrence of an existing match adds no credit.
- Represent covered features and retained original rows as separate bit sets. For each combination keep the cheapest eligible window, with ties settled in source order. Search combinations of up to two representatives, preferring greater additional coverage, then primary coverage, retained original rows and lower spend. A fixed-primary control keeps its exact original quote.
- The full retention variant keeps every old primary row in the primary and all old requested rows somewhere in the pair. The matched variant keeps the primary rows matching any question or choice feature, plus at least one original primary row. It may drop unmatched qualifiers. A strict budget variant caps each request at the guarded selection's actual cost.

The literal reader matches whole option strings within each passage separately. Its joint result uses the union of matches. Seeing an extra option can invalidate an otherwise correct extraction. After observing regressions, we tested rejecting changes to either the primary or joint set of verbatim options. This guarantees the same literal result by construction. It tells us nothing about whether a generative reader would make the same decisions.

| Policy | Primary / 948 | Joint / 948 | Multi-row joint / 178 | Literal primary / 806 | Literal joint / 806 | Guard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Guarded control | 837 | 843 | 98 | 213 | 212 | 751,028 |
| Fixed primary | 837 | 853 | 108 | 213 | 204 | 826,569 |
| Full retention | 837 | 853 | 108 | 213 | 204 | 826,569 |
| Matched | 837 | 855 | 110 | 196 | 190 | 829,011 |
| Matched at previous spend | 837 | 843 | 98 | 206 | 203 | 743,536 |
| Matched with option check | 837 | 855 | 110 | 213 | 212 | 796,265 |
| Matched with option check at previous spend | 837 | 843 | 98 | 213 | 212 | 745,694 |
| Spend extra only for a new pair of adjacent words | 837 | 849 | 104 | 213 | 212 | 755,525 |

The final row starts with the option-checked matched choice. Without a new adjacent word pair it uses the option-checked variant capped at previous spend. Both controls were developed on these histories. Total guard excludes the common user turn. None of the joint gains displaced an earlier intact group. Only the changed-revision subset has conflict labels. The full retention variant at previous spend never changed the control.

The primary-only and joint metrics answer different questions. The six-group difference between 837 and 843 occurs on identical control text. The 12 additional joint successes from 843 to 855 reflect changed selections. These gains alone do not support deploying a larger search. The matched policy changes 763 inputs and loses 22 joint literal successes before the option check.

## Identifying rules from unfamiliar wording

The [rule study](../research/scripts/rule_resolution.py) uses the 52 scope and expiry requests and the independently annotated original source trails from the [turn audit](record-replay.md#original-instructions-and-amendments). Its catalog holds five canonical names and the five descriptions from that earlier study. Each name gets two new handwritten variants, one close and one indirect. We also place an explicitly obsolete competing rule before or after the close question, or strip the name entirely. The same variants repeat across cycles. The 52 views are not independent language samples.

A label gets one vote for a matching word unique to that catalog entry and two for a unique adjacent pair. Ties or zero votes produce abstention. Raw voting credited common words such as “a” for the canary rule and “on” for the freeze. It appeared to resolve 37 indirect requests correctly but got ten wrong. We therefore removed a short list of function words and pairs containing them. The focus control uses the single question clause when punctuation identifies one. The expanded control adds vocabulary from visible source lines mentioning each canonical name before counting distinctiveness.

| Wording | Content votes C / W / A | Question clause C / W / A | Clause plus source vocabulary C / W / A |
| --- | ---: | ---: | ---: |
| Original | 52 / 0 / 0 | 52 / 0 / 0 | 52 / 0 / 0 |
| Close | 32 / 0 / 20 | 32 / 0 / 20 | 37 / 9 / 6 |
| Indirect | 0 / 0 / 52 | 0 / 0 / 52 | 9 / 33 / 10 |
| Obsolete rule first | 17 / 35 / 0 | 32 / 0 / 20 | 37 / 9 / 6 |
| Obsolete rule last | 17 / 35 / 0 | 32 / 0 / 20 | 37 / 9 / 6 |
| Name absent | 0 / 0 / 52 | 0 / 0 / 52 | 6 / 23 / 23 |

C, W and A count correct assignments, wrong assignments and abstentions. The obsolete-name test uses separate declarative sentences. Its result does not establish that punctuation can resolve a correction within a question. On unspecified requests even a correct guess may be accidental.

### Can a resolved name recover the trail?

Once a name is selected, retrieve only lines containing that literal name in the current history prefix, newest first. The query and the catalog contain no answer choices. Each citation retains the original occurrence and native price. We also measure the previous post-hoc disclaimer check on the first ten offers. The benchmark's competing project consistently uses the same wording, so the filtered results depend on an unusually easy exclusion.

At 256 guard units the original lexical control found 37 complete trails and seven without the competing project. Using the correct canonical name found 46 complete but only **one** without the competing project. Retrieving by name alone makes it especially easy to mix projects. After the disclaimer check, the lexical control had 38 isolated trails, and correct-name retrieval had 48 at 6,753 total guard units against 12,984. The latter score is an intervention for the paraphrased questions. It supplies the correct name, never a source ID.

For close paraphrases, the question-clause resolver plus disclaimer check reached 29 isolated trails at 256 against zero for lexical retrieval. On indirect wording both reached zero. With the correct name and disclaimer check, 26, 48 and 52 trails survived at 128, 256 and 512 respectively.

**Next experiment.** Evaluate joint project and rule resolution on new mixed-project requests without the repeated disclaimer, including identical rule names, corrections inside questions and genuinely underspecified references. Test whether a resolver can identify a source or abstain before using it to change a compaction. Keep the two-passage selector as an offline comparison.

## Reproduce

Use the [cached version replay prerequisites](working-state.md#routing-current-and-historical-requests) and run from the repository root.

```sh
cargo build --offline --locked -p compressllm-ffi --target-dir target
cargo build --offline --locked -p compressllm-core --example guard_cost --target-dir target
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
datasets/compaction-evals/venv/bin/python -B -m research.scripts.paired_replay \
  --runner target/debug/examples/guard_cost --library target/debug/libcompressllm_ffi.dylib
datasets/compaction-evals/venv/bin/python -B -m research.scripts.rule_resolution \
  --runner target/debug/examples/guard_cost
python3 -B -m unittest research.scripts.test_paired_reads
```
