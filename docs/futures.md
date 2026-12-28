# Can one compact memory support different futures?

**Offline development pilot.** We want to learn a recurrent writer from the consequences of its first handoff. Before training, test whether alternative first handoffs actually lead to better outcomes after several updates, and whether a selector can identify them using only the history so far. No model has answered this pilot. No weights have been trained.

The [earlier evidence](research.md) showed that choosing among six completed rollouts separately for every question with hindsight could reach 328/352, versus 233 for the best fixed rollout. A writer cannot make those choices ahead of time. Here a single choice must work across four continuations and all questions. A common updater isolates what survives from the first handoff.

## First experiment with one update

Start with the [smaller screen](../research/scripts/future_screen.py). Its ceiling is **216 requests** compared with 2,484 in the larger dry run. It asks where decisions first go wrong. Each run tests a single model for one update. The [common reader comparison](#reading-saved-handoffs-with-one-model) can then compare writers using the saved handoffs.

Each of the 12 histories also appears with the three names, routes or print runs permuted consistently. The questions and sorted choices stay identical. One ordinary 80-token opening must serve two possible futures, an effective change and the same wording quoted in a rejected proposal. Both futures start from the exact same opening. The writer never sees the questions, future outcomes or reader answers.

| Wave | Maximum requests | Visible evidence |
| --- | ---: | --- |
| roots | 24 | Opening history |
| history | 48 | Opening history and one event |
| before | 48 | Opening memory and that event |
| update | 48 | Opening memory and that event, with the ordinary writing prompt |
| after | 48 | Rewritten memory alone |

Each read has **144 decisions** across 48 cases and three questions. These are paired observations from six scenario groups. A group passes `perfect_primary` only if all eight first answers are correct across both histories, both events and both name assignments. Also check false permissions, unrelated errors and both answers on the 46 pairs whose required label changes. Always responding HOLD can be perfectly consistent under renaming while missing every changed pair.

**Offline checks.** Repeating each answer across name assignments caps any reader at 98/144. With all other reader inputs fixed, four groups require six different three-answer vectors after rewriting and two require four. A memory with just four possible states cannot solve the whole panel. A [hand-coded control](../research/scripts/future_control.py) extracts bindings from these exact templates, applies the event and answers in a known question order. It passes 144/144 at each read with a maximum of 21 cl100k memory tokens. This establishes feasibility only for this grammar. A lookup table with more states could also succeed.

Read `trajectories` in history, before, after order. A digit means correct (1) or wrong (0). A dash means an invalid reply or missing memory. All failures stay in the denominator. Identical requests share a reply. The `collision_floor` counts unavoidable errors where a single available request needs conflicting answers, by question. Missing requests are excluded from that bound.

- For `0xx` inspect direct interpretation first. Even the full history did not lead to a correct answer.
- For `100` inspect what the opening omitted and whether the reader understood it. For `101` the rewrite recovered a correct answer.
- For `110` compare the event and previous memory with the rewritten text. Check whether the change is lost, overapplied or simply harder to read. The input format changes too, so this comparison alone cannot assign blame to the writer.
- If all three reads succeed across the groups, test delayed loss in the larger pilot. A single successful update cannot establish that the next amendment or reversal will work.

Use the [cached tokenizer environment](gaps.md). These commands stay offline.

```sh
export PYTHONPATH=datasets/compaction-evals/drift/src
datasets/compaction-evals/venv/bin/python -B -m research.scripts.future_screen
datasets/compaction-evals/venv/bin/python -B -m research.scripts.future_screen --export | shasum -a 256
datasets/compaction-evals/venv/bin/python -B -m research.scripts.futures_local --screen
```

The opening export hashes to `e93404be2f6032318df87e619a90987b3bd750a634b00cedd3db981f91eba039`. The [local runner](#local-execution-and-recovery) keeps each model under `results/futures/32d7d3654e9c/` in the evaluation workspace. Keep `--screen` on every invocation for this experiment. The [manual interface](#manual-file-interface) also works with `research.scripts.future_screen`. The private trace links every case to its request IDs and targets. Never pass the trace to a model.

### What an aggregate score can hide

**132/144 is compatible with losing every distinction between twins.** For each assignment of names and each event, always return the answers for the first twin. This reproduces all controls and all rejected proposals. It fails one primary answer on each of the 12 applied pairs. The [regression test](../research/scripts/test_future_screen.py) constructs exactly this failure.

For each restricted view, `shortcut_ceilings` groups identical inputs by question position and awards the most frequent target in each group. These are hindsight bounds for consistent answers on these fixtures. The final row grants the original or renamed assignment as side information. The real reader never sees that label.

| Evidence in addition to questions and options | Primary correct / 48 | All correct / 144 |
| --- | ---: | ---: |
| None | 20 | 92 |
| Event alone | 32 | 120 |
| Opening history alone | 28 | 116 |
| Event and name assignment | 36 | 132 |

### Comparing models

Use the same frozen screen for each model. Keep every model's full-history result alongside its compacted results. The model writes **and** reads in its own run. An advantage may come from interpretation, writing, or how easily a model reads its own summaries. Attributing a difference to writing alone would require a common reader on the saved handoffs.

1. Start with `reads.history`. Report `primary_pairs.applied_both` and `primary_pairs.all_four` out of 12. The latter requires both twins to pass on both the applied and rejected event for a given name assignment. Check `perfect_primary` out of six across both assignments. Repeat for `before`, `after` and `buffered`. The six groups share three templates. Treat the results as descriptive paired measurements.
2. Check `versus_history` on each compacted view. Report gains and losses separately, including correct answers replaced by invalid outputs. Count `false_allow` against the 36 required stops. A concrete guess on an UNKNOWN target counts as a wrong action. Inspect new false permissions even when the total falls. Check the 46 changed-label pairs and unrelated decisions for collateral losses.
3. Check `cost.roots` and `cost.update` for malformed and over-budget memories. The sorted `memory_tokens` include oversized strings. These counts cover logical writes. The runner's `provider_failures` counts truncated and otherwise unusable completions on unique requests. The categories overlap. Invalid outputs never leave the main denominator.
4. Inspect actual rewritten text and paired errors before choosing a larger run. If direct reading fails a group, review interpretation first. If every event overflows, the buffer and eager rewrite make the same choice everywhere. A tie then says nothing about the quality of deferred rewriting.

This screen can expose a failure on a short controlled history. Even six perfect groups leave open robustness to new wording, unseen families, repeated writes, long histories and independent readers.

The [eight-row mechanism design](mechanisms.md) varies opening length, opening content, update operation and update content while retaining every matched case. A [deterministic stress test](mechanisms.md#offline-stress-test) checked the array against all 16 combinations.

### Reading saved handoffs with one model

The [transfer experiment](../research/scripts/future_transfer.py) holds the reader fixed while varying the writer. First complete the ordinary screen separately for each writer. Choose the readers and writers before inspecting results when possible. Selecting finalists based on their own reading scores can exclude good writers.

The following command only checks or replays local files. It requires complete saved screens for the listed writers.

```sh
datasets/compaction-evals/venv/bin/python -B -m research.scripts.futures_local --screen \
  --model qwen/qwen4-35b-a3b --writers qwen/qwen4-35b-a3b meta/muse-glimmer-1.5
```

The runner verifies the original receipts, checkpoints and any saved report before preparing a single wave of reader requests. It never runs a missing writer. The reader receives the original messages and schema in separate conversations. The harness supplies no writer ID, score, target or earlier answer. A writer's own text may still reveal its style or identity. Each writer keeps its original buffer choices and missing handoffs.

If the reader is among the listed writers, the comparison reuses that screen's exact matching reader replies, including failures. Use the same writer list with each model in turn as reader to see whether the ranking holds. For an independent reader, use a separate model outside the list. It starts with no reused replies. No run searches other writer sets for cached answers. Changing any source checkpoint or reader ID produces a different transfer directory. Only an explicitly authorized `--run all` can fill missing reads.

For two writers an independent reader needs at most **240** requests, comprising 48 full histories and up to 96 handoff reads per writer. A listed reader needs at most **96** additional requests. Identical inputs share one response. The report's `requests` distinguishes logical, distinct, reused and new requests. Provider usage and `cost.transfer` cover only the new wave. Keep the original screen costs separate.

- Compare `writers[ID].reads` against the same full-history baseline. The `before` view tests the opening plus the event. The `after` view tests the combined opening and update. The `buffered` view uses the choice made before reading.
- Inspect `pairwise` for changes from the named baseline to the candidate. IDs are ordered lexically, independent of score. Check `four_gained` and `four_lost` out of 12 matched comparisons alongside new false permissions and invalid replies. Equal totals can hide different failures.
- Inspect `versus_self` to see how changing only the reader affected the same writer's handoffs. A reversal across readers means the result depends on the writer and reader combination. One common reader cannot establish general transfer.

**Offline validation only.** In the [synthetic regression test](../research/scripts/test_future_transfer.py), writer A preserves the rule and answers HOLD for every standalone rewrite. Writer B drops the distinguishing rule and reads its remaining bindings accurately. Their own post-rewrite scores are 36/144 and 132/144. A third template-specific reader scores the same handoffs 144/144 and 132/144. Switching from A to B loses all 12 complete four-decision comparisons. Of 288 logical reads, 144 are distinct. Readers A, B and the third reader respectively require 0, 48 and 144 additional reads. These are deliberately constructed examples. No language model has been evaluated here.

## When to rewrite

The [event buffer](../research/scripts/future_buffer.py) keeps the current summary and exact ordered events together while their complete JSON representation fits in 80 cl100k tokens. It charges the wrapper, roles and escaping. On overflow the writer receives the previous summary and **all** pending events in order, including the new one. A valid replacement clears the buffer. The cap applies to the next handoff. Writer inputs can be longer.

This policy needs **zero additional requests** in the one-update screen. Before receiving any reader or updater reply, the harness selects `before` if the combined record fits and `after` otherwise. It still measures both alternatives. An invalid selected response fails even if the other one succeeded.

Use `reads.buffered.versus_rewrite` for gains and losses across all 144 decisions. The `buffer.paired_valid` and `buffer.paired_tokens` diagnostics cover only cases with two valid reads. Check `buffer.attempted_tokens` for logical work including failed attempts. Both cost views exclude the common opening and count calls separately even when the harness reuses a reply. An invalid rewrite incurs its write cost and skips the subsequent read. An unusable reply is counted as reserialized JSON null. Compare provider usage separately.

Opening size matters. The grammar control plus the first event used 34–54 tokens and fit in 48/48 cases. Starting with the three operational turns verbatim took 85–113 tokens with the first event and fit in 0/48. Real opening lengths and reader behavior are unknown.

### Five-step offline control

The same audit replays all four continuations of all 24 openings with a deterministic [template-specific writer and reader](../research/scripts/future_control.py). They know the grammar and question order. Each continuation starts from its opening and carries only the bounded handoff. Every update gets one read with three questions. The final row requires the writer to fold any pending events into a standalone summary before the fifth read.

| Policy | Writes | Peak handoff | Write tokens | Read tokens | Total tokens | Correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rewrite every turn | 480 | 21 | 62,428 | 68,320 | 130,748 | 1,440/1,440 |
| Rewrite on overflow | 96 | 80 | 16,824 | 81,412 | 98,236 | 1,440/1,440 |
| Overflow plus final rewrite | 192 | 80 | 30,244 | 78,336 | 108,580 | 1,440/1,440 |

Totals use cl100k on system and user message content plus reserialized reply JSON. They count logical requests independently, exclude the common opening, and ignore schema, framing and caching. These are simulated token counts. No provider latency, billing or language-model accuracy was measured.

With one read per event, buffering saved **24.9%** overall, or **17.0%** with the final rewrite. Longer reads can reverse the result. At four uncached reads of the same size per event the projected totals are 342,472 for buffering and 335,708 for eager rewriting. Use the one-update screen to measure how often actual model openings leave room and whether applying events at read time introduces new wrong actions.

## What the larger offline audit found

The [fixtures](../research/scripts/future_cases.py) contain six pairs of histories. Both members of a pair have identical correct answers today. They disagree about a rule that a future update can expose. At one desk, for example, the pager is assigned personally to the current worker. In the other history it follows whoever works the desk. The same later appointment requires different paging decisions.

Each history has 207–219 cl100k tokens as a JSON turn list. The three operational records fit verbatim in 65–75 tokens with speaker labels. I chose an 80-token memory budget to make the initial distinction feasible and put pressure on repeated updates. Half the histories place these records first and half last. The names also vary with placement, so the design cannot isolate a placement effect.

The literal control takes the longest whole-turn suffix that fits. On every update it appends the new turn to the retained turns and repeats the cut. Three pairs already had identical memories at the opening. On subsequent steps we count only comparisons where the correct first answer differs.

| Update | Decisive pairs | Identical reader inputs under suffix retention |
| --- | ---: | ---: |
| 1 | 12 | 8 |
| 2 | 12 | 12 |
| 3 | 6 | 6 |
| 4 | 12 | 12 |
| 5 | 12 | 12 |
| Total | 54 | 50 |

A reader returning the same answer for an identical input can get **at most 4 of 54 pairs** completely right from this control. Yet its overall ceiling is 670/720 (93.1%). The audit groups byte-identical requests by question position and sums the largest answer count in each group. That bound gives the reader perfect hindsight within each group. It measures information loss, with no estimate of real reading ability.

### Where does the distinction disappear?

For each decisive pair the [credit analysis](../research/scripts/future_credit.py) looks back to the start of the current run of byte-identical memories. Of the 50 suffix collisions, **27 began at the opening, six during routine updates before the change, seven at the change and ten after it**. An early loss can count several times. When the updater receives identical memory and identical future turns, reusing the same reply prevents it from recovering the distinction.

Keeping the opening verbatim can pass a check for distinct memories while ignoring every future event. To catch this, each decisive comparison now also requires the right first answer for **both histories after a rejected proposal** at the same depth. Each of the 54 comparisons therefore requires four correct decisions. Some rejection decisions appear in several comparisons. An identical reader input requiring two different answers makes a comparison impossible. Distinct inputs leave the result open.

| Opening evidence | Update policy | Conflicting comparisons / 54 | Maximum that could pass |
| --- | --- | ---: | ---: |
| Newest whole turns | Append every turn and trim | 50 | 4 |
| Three operational records | Append every turn and trim | 48 | 6 |
| Newest whole turns | Skip routine turns | 36 | 18 |
| Three operational records | Skip routine turns | 27 | 27 |
| Three operational records | Freeze forever | 54 | 0 |

The skip controls know which turns the fixture generator inserted as background. They still process amendments, reversals, quotations of rejected proposals and confirmations. A deployed writer has no such schedule. These are upper bounds for consistent answers within each comparison. Other comparisons can impose further constraints.

**Even a perfect choice of when to copy has a limit here.** Start from the three operational records and consider just the immediate amendment. Try all four assignments of copy or append across each pair, giving the gate hindsight. Require consistent answers to all three questions both before and after. Every one of the 12 histories changes at least one answer, so copying leaves an identical input requiring a different answer. Appending with the 80-token whole-turn cutoff makes the two histories identical in three of six pairs. In those three pairs no assignment works. This result depends on the representation and budget. A writer can shorten or replace records, which neither action permits.

## Frozen comparison

The three task families concern restoring routing after an exception ends, transferring a desk assignment, and reusing inspection approval for an identical design on a new print run. Each pair shares questions, options and subsequent observations. The fixture transitions determine answers independently of the writer. No model judges another model.

1. **Write once.** Three prompts ask for an ordinary summary, explicit relationships or short verbatim evidence. Only the initial turns are visible. All use the same budget.
2. **Choose once.** A blind selector sees the prefix and distinct valid memories in anonymous digest order. Lock its reply before exporting updates. When all valid texts match, use the first. No valid candidate means a failed selection.
3. **Branch.** Copy each exact memory into four continuations. Apply the change immediately, delay it until update four, apply then reverse it, or quote it as a rejected proposal. Other turns concern routine unrelated work. Every candidate uses the same ordinary updater from here on. It sees only its own last text and one new turn. A blank, malformed or oversized memory makes the rest of that path unavailable. No fallback to full history.
4. **Read.** A separate reader receives one context and three questions at the opening and after every update. The questions concern the consequential rule, a related decision and an independent control. No reader answer returns to a writer. Exact duplicate requests share a response, including identical early steps of two branches.

The opening has 36 decisions scored separately. Each policy gets 720 future decisions across the 12 prefixes. These are repeated measurements of three scenario families. There are no independent test results. Reusing a successful reader output for identical prompts assumes deterministic evaluation.

| Comparison | What it measures |
| --- | --- |
| Ordinary, relations, verbatim | Three fixed opening policies under identical future updates |
| Blind | Whether a prefix-only choice can exploit candidate differences |
| Other families | For each family, use the writer with the best future score on the other two families |
| Prefix oracle | Choose one opening per prefix with hindsight over all 60 future decisions |
| Branch and question oracles | Allow a different candidate per continuation or answer to expose inflated headroom |
| Source | Privileged opening with the three original operational records, then ordinary recursive updates |
| Fresh | Rebuild with the ordinary writer from the entire observed history at every step |
| History | Read all observations directly, without compaction |

The prefix oracle maximizes correct answers, breaking ties by fewer wrong actions then writer order. Its ceiling applies only to these candidates and that objective. It need not maximize paired accuracy. The fresh and history controls spend more input. The blind comparison pays for three opening candidates plus a selection. Report costs before considering deployment.

The four-decision comparison has a separate ceiling, `crossed_oracle_correct`. Each pair admits nine combinations of the three opening candidates. Take the combination with the most complete comparisons across all continuations of that pair. Each prefix still uses one candidate for the entire rollout. Compare with `crossed.all_correct` for the locked selector and each fixed writer. Missing outputs count as failures.

## Credit for an update

The same reader questions recur throughout the pilot. This gives two comparisons without extra model calls.

- **Immediate effect.** Rescore the previous reader reply and the updated reply against the *new* requirements. This compares copying the old handoff with writing the new one. `marginal` counts fixes, regressions and changes in wrong concrete actions, separately for transitions with changed and unchanged answer vectors. Missing or malformed replies count as unavailable for this comparison and still fail the main score.
- **Delayed effect.** Compare the identical amendment applied immediately and after three routine updates. For a recurring writer, bypassing all three routine writes would give the updater exactly the immediate branch's input. `delayed` also isolates cases where every opening and intervening answer was correct. A later loss here can be invisible to all three immediate checks. This comparison concerns the block of three updates together. For full-history controls it measures the effect of including those extra observations.

The private `update_labels` map uses the observed updater request ID. A write earns preference when it fixes at least one answer, breaks none and creates no new wrong concrete action on any question. Switching from one wrong concrete action to a different wrong action counts as introducing a new error and removing the old one. The same test in reverse can favor copying. Tradeoffs, unresolved ties, unavailable outcomes and conflicting labels for the same input remain separate. Only the three candidate trajectories contribute. A local preference says nothing about untested questions or the effect of that choice on future updates. Keep these labels separate from the long-term opening scores.

## How to decide what to build

Read the aggregate future score alongside the number of decisive pairs with **both answers correct**, wrong concrete actions, false permissions, invalid answers and unrelated regressions. Missing memories and identical contexts count separately. Different texts can still express the same mistake. Inspect per-family, branch and depth results, especially delayed changes and the fifth update.

- If the prefix oracle scarcely improves on the best fixed writer while the question oracle excels, changing the opening choice has little support. Inspect failures shared by all candidates.
- If the prefix oracle gains, compare the locked blind choice against both the best fixed writer and the other-family baseline. A gain that disappears by update five points to the recurrent updater. Gains accompanied by more false permissions or unrelated losses need investigation before training.
- If fresh rebuilding works while the source control degrades, test learning the update step. If direct history also fails, audit interpretation and the reader before blaming compression.
- Only a reproducible benefit across new scenario families would justify scaling training. The selector is a first test of whether the signal can be predicted. A poor selector alone cannot rule out a trained writer.

The private report joins candidate request IDs to prefixes and future outcomes. This gives a way to label competing memories from their own trajectories. Keep future outcomes on the scoring side. These 12 prefixes are for development and protocol checks. They are too small for a training corpus.

## Reproduce without inference

Use the [cached tokenizer environment](gaps.md). The driver does not access model endpoints or generate CompactBench histories.

```sh
python3 -B -m unittest discover -s scripts
export PYTHONPATH=datasets/compaction-evals/drift/src
datasets/compaction-evals/venv/bin/python -B -m research.scripts.futures
datasets/compaction-evals/venv/bin/python -B -m research.scripts.futures --export | shasum -a 256
```

The 36 opening requests hash to `bc2fbd7a51537f8ebd2f75f3efbab9118335b528295ef124b86a449191565905`. A local dry run with distinct synthetic memory strings exercised 2,484 unique requests in eight waves. Actual counts depend on duplicate and invalid replies. The cost report counts system and user message content plus reserialized response JSON under cl100k. It excludes schema, transport, reasoning and provider framing.

## Local execution and recovery

The [local runner](../research/scripts/futures_local.py) defaults to read-only replay. With the environment above, run `datasets/compaction-evals/venv/bin/python -B -m research.scripts.futures_local` to inspect progress or reproduce a completed report. No local service is needed for replay.

Only after authorization, append `--run roots` for the opening wave alone or `--run all` for the entire pilot. The runner uses only LM Studio on `127.0.0.1:1234`. The default is `qwen/qwen4-35b-a3b`. Supply `--model ID` on every invocation to select another exact model ID. The protocol requests temperature zero, reasoning disabled, a 256-token generation limit and the frozen JSON schemas. The 80-token memory limit is checked separately. Each request has an independent conversation. Provider token usage appears separately from the cl100k accounting. A model ID alone cannot identify a changed quantization or server configuration. Record those externally and keep the deployment fixed during a run.

The runner prints its directory under `datasets/compaction-evals/results/futures/<panel>/<model digest>/`. The larger pilot uses `821c16bae69c` and the screen uses `32d7d3654e9c`. The default model uses `2eabb4758d5ef639`. Each directory contains individual responses in `raw/`, one JSONL file per completed wave and a final `report.json`.

Repeat the same command after interruption. Each receipt binds the raw response to its request and previous checkpoint. Replay checks the saved prefix in order, stops on gaps before later work and verifies the final report when present. An interrupted request without a saved reply can be issued again. The files alone cannot detect deletion of an unsealed suffix or replacement of an entire run. Keep the raw files local.

### Manual file interface

Send only each record's messages and response schema. Save one JSONL file per emitted wave with exactly one `{"id":"…","response":…}` object per ID. Supply a parsed object or null for an unusable response. Keep the raw logs and lock reply files in order. IDs check request identity. The file interface cannot prevent a person from changing an earlier vote retrospectively.

Pass prior reply files in chronological order with `--export` to produce the next wave. The driver skips empty waves. Ordinarily the waves are roots, selection, updates 1–5 and read. After the read replies, omit `--export` and pass every reply file to obtain the private JSON report. Missing, extra or duplicate request IDs stop replay.
