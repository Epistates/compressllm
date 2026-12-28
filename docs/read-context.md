# Which context helps a passage selector?

**The choice text helped. The generic opening hurt.** With a fixed shortlist, lexical coverage of the full request preserved 824 of 948 groups, up from 799 for the question stem. An exploratory check using the stem and plain choice text reached 828. Seven formerly clean groups lost primary support in each comparison. Keep both results experimental.

This development experiment asks whether the selector can use the user's complete request to recover evidence from an existing draft. [ACARe, Table 5](https://arxiv.org/pdf/2610.35840#page=9) motivated the comparison with fixed weights. The task here is reading a versioned draft under a prompt budget. The paper studies iterative search with a different model and agent. Its results are not a benchmark for this experiment.

## Design

The [pilot](../research/scripts/context_pilot.py) starts with the [same candidate windows, permissions and citation costs](semantic-pilot.md) as the previous study. The native replay sees the question stem alone. **Only the read-time selector sees the extra context.** The draft writers never see future questions, options or answers. This is an offline diagnostic with simulated host grants, outside the official benchmark protocol.

For each observable request the original joint selector proposes one plan. Up to four more plans require the primary passage to contain one of the four highest scoring lexical lines. Plans with identical prompt blocks count once. No added context can change these candidates, grant access, alter a price or relax the cap. The lexical control scores the primary by weighted coverage of the input text. The frozen Ettin 32M ARM64 int8 reranker scores the same primary text paired with the same input. Both use the joint plan first for ties.

| Input | What the selector receives |
| --- | --- |
| Question | The original question stem |
| Full request | The benchmark's public rendering of that question, including response format and all choices, with a constant question ID |
| Opening | The full request plus the first user turn identifying the project and asking the assistant to keep track |
| State | Opening and full request plus up to three previously visible lines from the authorized edition, taken in lexical order |
| Swapped | The state input with choices from another same-format question in that cycle. Prefer identical wording, then the closest choice count. Questions without choices stay unchanged |

The opening is generic across these histories. The state sample comes from the existing archive view. Neither provides a detailed account of the user's current goal. The swapped input is a negative control only. Grading always uses the real choices. Historical questions use the earlier cycle's own rendering and answer set. Across the three cached writers, 48 of 342 paired question occurrences had different option sets across editions despite retaining the same wording.

## Measurement

The four reused Practice histories (26–29) supply 948 groups with reviewed support and 2,668 views. The other 648 groups lack complete reviewed support and remain outside this conditional test. Every order and applicable edition must pass. The groups share writers, prompts, histories and budgets. Their counts do not represent independent trials.

- **Clean** requires all primary evidence and no annotated conflict. Only changed revisions have opposing-line labels.
- **Displaced** counts groups losing any measured secondary evidence on its own source, including groups with a primary failure.
- **Intact** requires a clean primary and no displacement. A group's failure on one view is enough to lose credit.
- **Literal** uses a deterministic reader on choice questions. It returns every option whose words occur contiguously in the primary passage after case folding and punctuation normalization. It must reproduce the exact answer set in every view. It cannot infer paraphrases, negation or scope. Generative reader accuracy remains unmeasured.
- **Guard** sums the priced passage plans across supported views, excluding the common latest turn. Reranker input is measured separately. These guard units use the native heuristic.

## Results

| Selector | Input | Clean / 948 | Displaced / 948 | Intact / 948 | Literal / 806 | Guard |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Lexical | Question (joint control) | 819 | 31 | 799 | 203 | 760,962 |
| Lexical | Full request | 851 | 36 | **824** | **208** | 752,456 |
| Lexical | Opening | 774 | 31 | 752 | 193 | 759,917 |
| Lexical | State | 771 | 33 | 748 | 184 | 734,694 |
| Lexical | Swapped | 736 | 31 | 716 | 171 | 735,183 |
| Ettin | Question | 675 | 49 | 649 | 152 | 769,199 |
| Ettin | Full request | 777 | 46 | 747 | 191 | 757,773 |
| Ettin | Opening | 709 | 45 | 682 | 188 | 765,210 |
| Ettin | State | 709 | 43 | 683 | 170 | 761,734 |
| Ettin | Swapped | 681 | 41 | 657 | 167 | 759,262 |

All rows had zero annotated conflicts. Adding the full request helped Ettin on 114 groups and hurt on 16 relative to its question-only scores. Adding the opening then helped on 28 and hurt on 93. Compared with swapped choices, real choices in the state condition gained 51 and lost 25 for Ettin, and gained 33 and lost one for lexical coverage. The full lexical request gained 38 intact groups and lost 13 against the joint baseline. It increased the number of groups with displacement from 31 to 36.

**Cost and sensitivity.** Across all five modes, one pass scored 8,081 distinct input pairs totaling 1,985,801 unpadded tokens. Mean input length rose from 139.5 tokens for the question to 207.0 for the full request. The single-pair runs took about 350 seconds summed across scoring jobs on ARM64 CPU with four threads per job. Some jobs ran concurrently with other work. This excludes native replay, initialization and grading. These timings cannot predict Metal latency.

Scoring in batches of 12 gave Ettin 639, 738, 663, 670 and 643 intact groups respectively. The earlier [model pilot](semantic-pilot.md) measured 643 on the question alone using different batch neighbors. For 1,541 identical question-passage pairs shared by those two batched runs, the mean absolute logit difference was 0.1085. Single-pair results are the primary comparison here. Both runs agreed exactly on the lexical counts and ceilings.

## Which part of the request mattered?

After seeing the main comparison we reran lexical scoring without the opening or state. These controls reuse the development data. Gains and losses compare intact groups with the question stem.

| Input | Clean | Displaced | Intact | Gains / losses | Literal | Guard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stem plus format instructions, no choices | 828 | 35 | 804 | 11 / 6 | 201 | 753,400 |
| Full request with swapped choices | 728 | 44 | 702 | 20 / 117 | 175 | 760,471 |
| Stem plus plain choices | 851 | 32 | **828** | 38 / 9 | 208 | 752,298 |
| Stem plus plain choices in reverse order | 851 | 32 | **828** | 38 / 9 | 208 | 752,298 |

Plain choices omit the response instructions, question ID and letter labels. They add only the visible option texts separated by newlines. Reversing their order left the aggregate counts unchanged. This is a useful control for multiple-choice tasks. Generalization to free-form agent requests remains unknown. The next test should use fresh histories where the same brief request depends on different visible constraints and include irrelevant or stale constraints as controls.

## Where the remaining errors come from

Adding the full request distinguished 1,690 observable inputs, up from 1,646. In 52 groups at least one view shared a question-only request with another group whose full rendering differed. Lexical selection kept 20 of these groups intact, up from 14. Most of the net gain came from elsewhere.

The grader finds the maximum number of groups that could pass if it knew the required evidence but still had to use the same plan for identical inputs. With every eligible primary and supplement available, supplying the full request raised this ceiling from 900 to 912. With the fixed shortlist, both ceilings were **837**. The same 837 remained feasible while preserving the original 799 intact groups and all 819 clean groups. The lexical selector therefore improved how it used the available candidates. The shortlist leaves only 13 possible net gains over the full request and at most nine over plain choices.

The opening and state treatments prepend or append extra text. A loss could reflect dilution of the request or irrelevant terms. These results say little about richer, task-specific goals. The swapped treatment deliberately corrupts choices only at ranking time. Its literal reader still sees the original choices.

## Reproduce

Use the [native replay prerequisites and isolated scoring environment](semantic-pilot.md#reproduction-on-apple-silicon). Only the Ettin files are needed. Run from the repository root with the same `replay` and `envdir` variables.

```sh
TOKENIZERS_PARALLELISM=false PYTHONPATH="datasets/compaction-evals/drift/src:$envdir/pilot/lib/python3.13/site-packages" \
  "$replay" -B -m research.scripts.context_pilot --models /path/to/models \
  --library target/debug/libcompressllm_ffi.dylib --runner target/debug/examples/guard_cost
```

The command emits aggregate JSON. It skips model calls for single-plan requests, deduplicates identical input pairs and reuses scores across modes. Default batch size is one because the quantized export can change scores when adjacent batch examples change. Use `--batch-size 12` for the sensitivity check.
