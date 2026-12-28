# Where should the system recover evidence?

**Keep a route back to the original turns.** On 52 scope and expiry questions from Practice 26–29, 43 of 156 writer-question pairs lacked reviewed support in the cached drafts. The original turns contained the corresponding instructions in all 43 cases. At a 256-unit guard cap, individually cited lines could carry the whole instruction history in 37 of those 43 cases. Whole turns could carry it in zero under the same per-quote byte limit.

This follows the [synthetic grouping study](record-pilot.md). We ran two offline diagnostics. The first uses new manual annotations of the original benchmark turns. The second uses earlier annotations of writer drafts, where the writers were explicitly asked for one record per line. Those annotations alone cannot tell us whether the original conversation has reliable boundaries. Both diagnostics reuse four generated development histories. No model was run, and neither diagnostic measures answer accuracy.

## Original instructions and amendments

The [turn audit](../research/scripts/turn_evidence.py) pins the development transcripts, questions and answers by digest. We identified 12 rules across four projects and marked the initial instruction, subsequent edits and one competing rule per topic from another project by turn ID and line number. Only events up through the current cycle count. A **complete** trail includes every marked event so far, even superseded dates, removals and cancellations. This can require more evidence than answering a question about the current state. An **isolated** trail also excludes the marked competing rule. That rule may explicitly identify itself as irrelevant. Its presence measures exposure, not a demonstrated reader error.

Of the 52 requests, 32 had amendments. Across repeated requests, 54 of the 99 required line occurrences came after the first line of a turn. For example, a deploy freeze appeared in the working agreements section of a tool result alongside implementation notes. A later removal appeared in a different tool result. Preserving a single line per request would miss the change.

Each arm ranks all nonempty lines of the visible history by inverse-frequency weighted question terms and adjacent word pairs. More recent occurrences break ties. We greedily accept affordable offers and deduplicate shared citations. Each quote is limited to 512 UTF-8 source bytes. The native guard charges the body and a label with the turn ID, role, optional tool name and exact byte range. The common question is excluded. The raw source trial assumes the transcript is available for this offline read. It does not measure journal residency, permissions, inference cost or full prompt size.

| Unit at 256 guard units | Complete trail fits / 52 | Lexical complete | Lexical isolated | Fits among 43 draft omissions |
| --- | ---: | ---: | ---: | ---: |
| Whole turn | 17 | 15 | 9 | 0 |
| Line plus first nonempty line of its turn | 48 | 35 | 15 | 32 |
| Individual line | 50 | 37 | 7 | 37 |

In 33 requests at least one required turn exceeded 512 bytes. Even at 512 guard units only 19 whole-turn trails fit. All 52 line trails fit there. Turn context sometimes helps attribution, but the headed control changes the budget and which distractors fit. This experiment cannot separate those effects for a reader.

### What needs intelligence?

| Line strategy at 256 | Complete / 52 | Isolated / 52 | Isolated among 43 draft omissions |
| --- | ---: | ---: | ---: |
| Lexical | 37 | 7 | 3 |
| Prioritize newest matches for the rarest repeated question word pair | 38 | 3 | 0 |
| Lexical with perfect competing-project veto on top 1 | 37 | 7 | 3 |
| Same veto on top 3 | 38 | 36 | 25 |
| Same veto on top 10 | 38 | 38 | 25 |
| Post-hoc wording check on top 10 | 38 | 38 | 25 |
| Lexical with paraphrased rule names | 0 | 0 | 0 |

The veto is a grader intervention that rejects only offers containing the known competing occurrence. It examines distinct offers before packing. The wording check rejects offers containing “not ours”. We chose it after reading these examples. It matches the top-ten intervention here because the benchmark repeatedly uses that wording. It could reject valid material in other transcripts. The result gives little reason to train a classifier on these exclusions.

The alias stress test replaces the rule name in each question with one of five handwritten paraphrases while preserving the project and the rest of the question. The ranker sees no choices, answers, generation tags, annotation keys or alias mapping. Lexical selection recovered 0/52 complete at 256 and 3/52 at 512, against 37 and 49 with the original names. These edits intentionally remove distinctive words. They provide a target for a semantic resolver, with no estimate of how often real users phrase requests this way.

The 43 omissions are writer-question pairs from the earlier review of three Qwen4 drafts per request. The raw selection is run once per question and credited separately to each missing draft. The scores are conditional evidence availability. Combining a draft and raw quotes under one shared cap would require a new test.

## What the existing draft reader misses

The [draft replay](../research/scripts/record_replay.py) keeps the [guarded shortlist](context-search.md), approved revisions, native prices, secondary evidence obligations and both ingestion orders fixed. The 948 supported groups exclude another 648 groups without complete draft support. The 1,690 distinct visible inputs include the question and visible options. The grader checks that repeated inputs agree on the required evidence. A group needs success on every applicable edition and order.

The guarded selector reproduced **837/948** at 751,028 guard units. We classified the 111 misses by asking which alternatives could preserve all reviewed evidence without exposing an annotated conflict.

| First obstacle | Single-row groups | Multi-row groups | Total |
| --- | ---: | ---: | ---: |
| Another existing plan would work | 24 | 50 | 74 |
| Need a different refill for the same candidate space | 1 | 0 | 1 |
| No eligible primary spans every required line | 0 | 28 | 28 |
| A primary exists but the other obligations cannot all fit with it | 0 | 8 | 8 |

A group is multi-row if any of its views requires several primary rows. The single-row control includes 770 groups and the multi-row control includes 178. The first row tests all generated plans with the ordinary refill policy, including passages outside the shortlist. It does not mean a reranker operating on the original shortlist alone could recover those cases.

### What if two citations can support one answer?

| Evidence rule | Single / 770 | Multi / 178 | All / 948 |
| --- | ---: | ---: | ---: |
| Guarded selection, primary alone | 745 | 92 | 837 |
| Same selected text, credit both citations | 745 | 98 | 843 |
| Best generated plan, credit both citations | 769 | 152 | 921 |
| Best primary with optimal ordinary refill | 770 | 142 | 912 |
| Independently cite each required row, then refill | 762 | 172 | 934 |
| Best two citations sharing all obligations | 770 | 168 | 938 |
| Best unrestricted number under the same budget | 770 | 173 | 943 |

Only the first two rows use actual blind selections. The six extra groups in the second row reflect a change in grading on identical text. The remaining rows are **grader upper bounds**. They answer whether the source and budget permit a solution. They supply no evidence that a model could find or understand it.

For joint credit, both windows must cite the authorized revision. Previously visible evidence on another source must still be retained on that source. The grader charges the cheapest eligible independent blocks, then searches over unions of covered required lines. For each number of citations it retains the cheapest cost per union. It rejects conflicting quotes and never combines windows across revisions. Each window retains its original 512-byte limit and citation cost. Forcing every primary row into a separate quote gains 30 groups but loses eight compared with optimal ordinary refill. Adjacent rows can share citation overhead.

**Next step.** Test a blind selector that proposes two complementary passages alongside the original guarded plan. Keep the original primary-only metric and report joint credit separately. For the original-turn experiment, test resolving paraphrases into candidate rule names on fresh wording and mixed projects before paying to train a model. The existing data do not justify trusting an entire turn as one record or deploying the wording filter.

## Reproduce

Use the [cached development replay prerequisites](working-state.md#routing-current-and-historical-requests). Both commands install the offline audit hook. The first reads original Practice turns and frozen writer reviews. The second also replays the native journal and compiler.

```sh
cargo build --offline --locked -p compressllm-ffi --target-dir target
cargo build --offline --locked -p compressllm-core --example guard_cost --target-dir target
export PYTHONPATH="$PWD:$PWD/datasets/compaction-evals/drift/src"
datasets/compaction-evals/venv/bin/python -B -m research.scripts.turn_evidence \
  --runner target/debug/examples/guard_cost
datasets/compaction-evals/venv/bin/python -B -m research.scripts.record_replay \
  --runner target/debug/examples/guard_cost --library target/debug/libcompressllm_ffi.dylib
python3 -B -m unittest research.scripts.test_record_replay
```
