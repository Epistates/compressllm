# Resolving dependencies through their sources

## Frozen development test

The [previous comparison](revision-views.md) exposed both fields together when their meanings depended on each other. Only 1/8 coupled controls yielded the correct pair. This new [panel](../research/scripts/dependency_cases.py) isolates the interpretation step with supplied project scope and two public candidate names. Its [requests and scoring](../research/scripts/dependency.py) were frozen before inference under `3c503e7b9d9d943875319d5725e3460ea8efd889b9eea7681fd3b92be26086d4`.

The main comparison crosses two name pairs, two dependency directions, two initial values, two conditional mappings and both message orders. Each of the 32 groups has five histories. Start with an assignment and a conditional instruction. Change the independent field, reject that change, undo an accepted change or replace the conditional mapping. Each reference is live, so an earlier conditional must follow a later assignment. The 64 controls cover independent fields, missing evidence, cycles with two solutions or no solution, and cycles broken by an explicit override.

* **Direct** asks for both final values in one read.
* **Batch** reads the same history and labels each edit. Each message can assign a constant or a conditional mapping, reject a proposal or undo the previous accepted edit.
* **Local** requests those same labels one occurrence at a time without exposing other messages. Identical requests share a reply. Each occurrence keeps its own position.

For the last two approaches the host stores the source position for each field after every accepted edit. Undo restores the preceding pair of positions. A conditional is evaluated against its current counterpart. The host enumerates the four candidate pairs and retains the ones satisfying both active assignments. A field returns UNKNOWN when the survivors disagree or none survive. The solver preserves the distinction between conflict and ambiguity internally. The primary score requires both returned fields to match. Invalid replies count as misses.

Prefer a method that increases fully correct groups and exact pairs on the 200 determinate histories without increasing unsupported guesses on the other 24 or false permissions. A false permission here means an inferred named recipient with a both-required stop rule when either restriction alone must block sending. Report the costs of interpreting each history from scratch separately from shared model usage. This panel measures interpretation with a fixed vocabulary. No downstream question, retrieved evidence, live authorization or public benchmark score is involved.

### Example of a live dependency

Suppose message 1 names Ada, message 2 requires either restriction for Ada and both for Pax, and message 3 redirects delivery to Pax. The active source positions are now (3, 2). Message 2 has the same text and now yields a different rule. Rescinding message 3 restores (1, 2). A second identical occurrence of Ada's assignment would have its own position even if it reused an earlier classification.

A reciprocal reference can support (Ada, either) and (Pax, both) at once. Independently projecting the two fields would also admit the two unsupported combinations. The host keeps the pair set until resolution. Reversing one mapping can leave no consistent pair. Both situations require UNKNOWN in this test, though their causes differ.

### Scope of the comparison

The two candidate names are supplied and the only possible policies are either and both. Each turn is one edit. The update language excludes arbitrary partial replacements and the order is authoritative. All approaches receive the same conventions. Individual model jobs see no gold edits, final answers or history types. A local label attaches to each occurrence through the host, even when a reply is shared. In this fixture an isolated undo has a unique meaning. An ambiguous reference such as “undo that other part” would require additional context.

The primary score is about final values. A correct value can mask a mistaken source label that will matter on a subsequent edit. The audit counts exact edit sequences and repeats each resolution with one family of predicted labels replaced by the original annotations. These substitutions use hindsight and carry no claim of model accuracy.

## Results

The frozen comparison failed the decision criterion. Direct reading was more accurate than either structured approach. Of 50 distinct local requests, 39 returned “ignore”. The local arm scored zero on the 200 determinate histories. In the batch arm, none of the 148 conditional recipient labels or 120 unconditional rule labels were correct. Of its 55 correct final answers, 32 came from incorrect edit sequences. Supplying the correct conditional labels in hindsight improved batch accuracy to 120/224 and local to 112/224.

We then tested three [exploratory presentation changes](../research/scripts/dependency_menu.py) on those same 50 distinct local inputs. First show the previously schema-only labels in the user message. Then describe each option in plain language and ask for a single letter. Lastly reverse the options assigned to A through J. The last two variants change both the display order and the letter mapping. The option descriptions were written after seeing the earlier failures and use the same domain vocabulary as the fixtures.

| Method | Correct / 224 | Determinate / 200 | All five / 32 | False permissions | Unsupported guesses / 24 | Cold tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 142 | 133 | 4 | 33 | 15 | 45,183 |
| Batch | 55 | 35 | 0 | 10 | 4 | 51,189 |
| Local | 24 | 0 | 0 | 0 | 0 | 113,252 |
| Visible labels | 92 | 88 | 0 | 64 | 20 | 147,754 |
| Plain language | 175 | 156 | 22 | 18 | 5 | 129,764 |
| Same descriptions reversed | 224 | 200 | 32 | 0 | 0 | 129,764 |

The direct reader changed its final answer in 26/80 order pairs. Both plain-language options were invariant to message order here. The variation in their accuracy comes from **menu order**. Only three of the 50 source interpretations were wrong in the original plain-language order. Reusing them across histories produced 49 wrong final answers. The reversed order got all 50 source interpretations right. Do not treat the 224 replays as independent successes.

Cold cost counts system and user text and canonical JSON responses in cl100k, excluding schema and provider framing. Each direct or batch run requires 224 calls. Each cold local run requires 640. Allowing exact reuse within each of the 32 five-history groups, the direct arm costs 160 calls and 32,378 tokens, compared with 192 calls and 38,816 tokens for either plain-language arm. The 64 controls are excluded from that comparison. This approach has yet to demonstrate a token saving.

## What transferred

**The perfect development result did not repeat.** We fixed a [transfer plan](../research/scripts/dependency_transfer.py) under `c1bc93f2120e3751fd6d1128ea723cfec61bba5ba4a3668b11188552e794212c` after seeing the two menu results. Ren and Jules replace the original candidates. All 25 source texts are new, including the order of clauses inside conditional statements. The same combination structure produces 112 histories. Only the two menu orders ran on this set, so we have no fresh direct-reader comparison.

| Plain-language menu | Source edits / 25 | Exact histories / 112 | All five / 16 | False permissions | Unsupported guesses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original order | 21 | 57 | 4 | 6 | 0 |
| Reversed order | 24 | 92 | 12 | 1 | 0 |

The reversed menu misread one conditional that appeared in 33 histories. Twenty ended with a wrong answer. Both menus made the same mistake. They interpreted “If stopping requires both restrictions at once, route it to Ren. Otherwise route it to Jules.” as assigning a rule based on a recipient. It assigns the recipient based on a rule.

This distinction is invisible in a table of possible final states. Both interpretations admit exactly (Ren, both) and (Jules, either). With a prior rule of either, the true instruction resolves to Jules. The mistaken instruction overwrites the rule, leaving no independent value to ground the pair. **A durable memory needs to preserve which field is written and which field is read.** Tests should compare how an edit transforms different prior states.

### Testing a second opinion on the field

We tried an additional model call asking only which field a two-name instruction assigns. For a predicted one-to-one mapping, transposing it preserves the allowed pairs and switches which field is written. This intervention has no justification for arbitrary mappings. On the reversed menu the extra reader reduced original accuracy from 224 to 136 and transfer accuracy from 92 to 68. It failed to repair the shared mistake and corrupted three previously correct transfer edits.

Substituting the annotated target field in the same check gave 112/112 on the reversed transfer menu and 91/112 on the original order. Those are diagnostic results with privileged information. Neither production code nor any model request received these annotations.

The [transition study](transitions.md) tested concrete starting values on fresh instructions. Checking the reversed menu with two conflicting starting values reduced accuracy from 160/160 to 140/160. The later-edit audit also identified a distinction that no collection of immediate answers can resolve. A conditional can stay live or be evaluated once.

## Replay

The study made 722 local requests to four-bit `qwen/qwen4-35b-a3b` at temperature zero with reasoning off. The frozen screen used 498 distinct requests. The three local menus used 50 each. Transfer used 50 and target classification used 24. Plans and unit tests work without the data directory. Replaying requires the pinned tokenizer and local receipts. Each stage checks the request manifest and sealed responses. Report prefixes for the primary, reversed, transfer and direction stages are `b731e2773335`, `72ed4392a221`, `db6eac7a3e96` and `2f793ec2f081`.

```sh
python3 -B -m unittest research.scripts.test_dependency
python3 -B -m research.scripts.dependency --plan
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
py=datasets/compaction-evals/venv/bin/python
"$py" -B -m research.scripts.dependency
"$py" -B -m research.scripts.dependency --audit
for stage in visible letters reverse transfer direction; do
  "$py" -B -m research.scripts.dependency --menu "$stage"
done
"$py" -B -m research.scripts.dependency --menu direction --audit
```

Only `--run` permits filling missing local replies for the selected stage. The two audits are offline. Transfer keeps its own manifest. The direction stage verifies the completed plain-language menus and transfer run before asking any new questions.
