# What should survive compaction?

The [cross-branch review](decision-reliability.md) extends this analysis to complete five-cycle paths and matched changes to the latest Qwen4 reader inputs. It gives the current experiment proposal.

**Keep the evidence for a decision, the conditions under which it was useful, and a way to tell when to reconsider it.** The working summary can be small and disposable. The durable record needs to explain what changed, what stayed true and what we still cannot establish.

Suppose the user says “Send Friday reports to Jo unless there is a freeze.” Then “Use Lin instead.” The current recipient, Friday restriction, freeze exception and evidence for interpreting “instead” have different lifetimes. A successful delivery to Lin tells us little about what to do during a freeze. A later question about who authorized the change requires evidence that a perfectly adequate delivery plan could discard.

That example connects our three research branches. The journal protects the observations. The decision experiments identify distinctions that can change behavior. The recovery experiments show how to recover missing distinctions and when a reader should withhold an answer. **The open question is how to recognize which distinctions matter without already knowing the right answer.**

## What we should reuse

| Earlier work | Observation | Design consequence |
| --- | --- | --- |
| [Ordered journal](ordered-commits.md), [living summary](living-summary.md) and [work state](working-state.md) | We can recover versioned evidence, check dependencies and reject stale approvals. A real citation can still support an incorrect paraphrase. | Keep one history. Store the model's interpretation separately and make it replaceable. |
| Autoresearch and view selection | The development winner scored 29/48 on validation against 30/48 for compiled history. Wrong dispatches rose from two to six. | Freeze the failure being addressed and measure new regressions. More search over the same views has a low priority. |
| Qwen selective unfolding and shared reads | Qwen got 12/24 after adaptive line selection and 23/24 with both original turns. It never asked to expand a line. Shared reading reached 129/144 against 116/144 separately and saved 74.9% of input, while unsupported contacts rose from one to three. | The host should detect missing context and bring related evidence together. Sharing a read across unknown requests has already been tested. |
| Incremental role updates and dependency chains | Factored edits reached 41/48 on a short role trial. On longer chains the same approach reached 44/192 against 77/192 for full history. Correcting the first two dependencies offline restored 184/192 stored values. | A wrong opening interpretation can contaminate a whole chain. Preserve evidence at the first dependency and trace which conclusions depend on it. |
| Tool continuation and contrastive review | The tool-aware view showed decisive inputs on 32/32 tasks but readers still made 11 mistakes. Asking about a possible wrong action tied ordinary review on both decision splits. The same three missed updates survived six more compactions. | Exposing the evidence and asking for self-critique are insufficient checks. Preserve independently observed outcomes and track recurrences. |
| Deferred resolution and compound rules | Adaptive questioning scored 121/144 against 135/144 for direct clause reading. Four of five false permissions from direct reading followed one amendment that changed unrelated answers. | Always compare with direct joint reading. Test the unaffected cases after an edit as carefully as the intended change. |
| [Recovery and ambiguity](recovery.md#incorrect-links-and-missing-turns) | Exact links can omit consequential evidence. A missing turn can make opposite answers consistent with the same visible text. | Preserve uncertainty and distinguish a missing source from a real withdrawal. Reader agreement alone cannot establish coverage. |
| [Correction scope](recovery.md#recovering-correction-scope-from-the-source) | Synthetic packets preserving all tested decisions retained only 17.7% of answerable individual rule questions. | Record what a view can answer. A new question can require fresh source evidence even if nothing changed in the world. |
| [Recorded assertions](exercise.md#can-recorded-assertions-replace-replays) | Logging the comparison and its inputs matched the paired equality result without replays. Full operands conveyed exactly what the independent specification already said. | Separate what was requested from what actually happened. A passing test copied from the proposed work cannot verify intent. |
| [Passing tests](exercise.md) | In 21,152 synthetic pairs each test by itself needed both quotes. Together they needed at most one. An unchanged test could still pass after the user's rules changed. | Preserve relationships between possible settings across checks. Reuse them only while the assertion and its source revision remain aligned. |

The historical reports remain in Git at `c78f098`. Use `git show c78f098:docs/shared-reads.md` or substitute `autoresearch.md`, `selective-unfolding.md`, `role-operations.md`, `relation-chains.md`, `tool-continuation.md`, `decision-trial.md`, `decision-boundaries.md`, `continuation-equivalence.md` or `compound-rules.md`. These results come from different panels. They cannot be combined into a single performance estimate.

## Does a useful interpretation stay useful?

The earlier `continuation-design.md` found that six different writing approaches together covered 328 of 352 answerable questions on four previously used CompactBench Practice histories. We tested how often the successful method had to change. The new [continuity audit](../research/scripts/continuity.py) reuses saved Qwen4 results. It makes no new predictions.

| Granularity of a choice made with hindsight | Full credit out of 352 |
| --- | ---: |
| One method for everything | 233 |
| One per history | 246 |
| One per history and compaction cycle | 260 |
| One per history and question family | 304 |
| One per history and question key | 323 |
| One per unchanged question version | 328 |
| Free to change on every occurrence | 328 |

A version begins after a gap, a wording change or a change in the accepted answer set. Among 84 repeated versions, 76 had a correct candidate at every occurrence. **All 76 had at least one method that succeeded throughout.** Different questions could need different methods in the same summary. Choosing by family using the other three histories reached only 234.5, averaged over tied choices. The table measures available answers with hindsight. It cannot show that those answers fit together in one artifact.

On 136 unchanged repeats where some methods had previously succeeded and others failed, a uniformly selected previous winner earned 122.6 full credits in expectation. Permuting previous winner sets within a history among cases with the same number of winners gave 95.11. On the 81 with another contested unchanged question in the same family, history and cycle, picking from the other question's previous winners gave 48.36 against 72.4 for the same question. The pairing advantage was small on history 29. On changed answers only six such pairs existed, all in one history. Prior success is weak evidence for transfer to a new instruction.

### How much feedback would help?

We simulated observing only the result of the chosen method. Start uniformly. When a failure is reported, switch to a uniformly chosen alternative for the next occurrence of that question. Otherwise keep the method. The policy does not see changes in the answer key. Feedback arrives after scoring the current answer. The script computes the exact expectation over random choices.

| Failure detection | False alarms on correct answers | Six writing approaches | Four fits of the same drafts |
| ---: | ---: | ---: | ---: |
| 0% | 0% | 217.33 | 234.00 |
| 25% | 0% | 230.32 | 233.97 |
| 50% | 0% | 240.04 | 233.86 |
| 50% | 10% | 234.72 | 233.88 |
| 100% | 0% | 253.19 | 233.44 |

Against the best fixed rollout's 233, imperfect feedback erased most of the apparent advantage. Perfect feedback still left the 79 first appearances unchanged. Across any four of the six writing approaches, hindsight coverage ranged from 296 to 323. The four fits of Windowed's drafts together covered only 242. Those fits share earlier summaries and isolate presentation and fitting changes. The comparison does not isolate which part of an independent rollout created the diversity. They do not rule out better ways to render evidence.

**These scores describe a simulation.** Each rollout already consumed its own earlier artifacts. Switching among its answers assumes all those separate trajectories exist. Feedback is simulated, method costs are unequal, and the real agent has no access to benchmark grades. Repetition, option order and question difficulty can affect these observations.

### Where to intervene

For 152 questions with prior human evidence annotations across Spend, Grounded and Windowed, 56 received no full-credit answer from any of the three.

- On **37**, all three lacked complete visible support according to the annotations. Looking again at only the same summary cannot recover omitted source language.
- On **19**, at least one displayed the reviewed evidence. Seven had it in all three. Review the reading, context and ambiguity before allocating more retrieval budget.
- Of the other 96, 92 had a correct answer and reviewed support in the same method. Four achieved full credit without that conjunction. Annotations can miss valid paraphrases, and a correct guess can lack evidence.

### Can earlier evidence fill the gaps?

We returned to the three manually reviewed Qwen4 rollouts on Practice 26–29. The audit now tracks **which parts of each answer had evidence in the draft**, before the 1,024-token fitting step. For buried constraints each required option is a separate part. For scope and decision questions the reviewer required one row covering the entire answer. This limits what combining drafts can recover.

| Question family | Occurrences | Any fitted summary | Any one draft | Combine parts across current drafts | Also allow earlier complete evidence for the same version |
| --- | ---: | ---: | ---: | ---: | ---: |
| Buried constraints | 42 | 30 | 30 | 32 | 32 |
| Conditional scope | 52 | 42 | 42 | 42 | 42 |
| Decision overrides | 58 | 42 | 45 | 45 | 58 |
| Total | 152 | 114 | 117 | 119 | 132 |

Combining parts added two occurrences of one buried question. Reusing earlier complete evidence added **13 decision occurrences across just four question versions**. At each cycle we allow complete support from any one prior cycle in the same version. We never align individual parts across time. Earlier fitted summaries alone increased fitted coverage from 114 to 120. Some useful evidence had already disappeared by the time a summary reached its reader.

A previous complete set existed on 99 occurrences. On 26 the answer version had changed since that set. With hindsight, requiring a gap in all three current drafts before falling back avoided all 26. On Windowed alone, such a fallback would recover five current occurrences and also reuse four stale ones. Spend would recover 18 and reuse five stale ones. Grounded would recover 18 and reuse three stale ones. Completeness and version boundaries here depend on the answer key. A compactor cannot rely on either signal. These are coverage diagnostics across separate trajectories with no joint token limit.

**The remaining 20 occurrences span 13 versions.** Ten involve buried constraints and ten involve conditional scope. Thirteen were new or changed and seven repeated a gap. None received full credit in the three reviewed runs. At least one of the six earlier rollouts received full credit on 11 of the 20. We have no equivalent evidence annotations for those alternative successes. A correct selection could reflect a guess or a difference in reader behavior.

The [follow-up review](gaps.md) found complete support for eight of the 11 alternative successes. The other three repeated one rule with a missing qualifier. Four ticket lines were absent from every alternative artifact even under the relaxed interpretation. They reached every writer at input. Ranking lines by novelty missed both copies in all 49 synthetic repetition trials. On a different question, two writers preserved the exact scope on ten occasions but the reader added seven extraneous selections. Separate missing evidence from the reader combining unrelated rules.

The [scope study](scope.md) checked all 52 scope questions. Of 68 incorrect membership answers, 43 lacked an exact target list. In the other 25, all 24 extra selections appeared on a different active list. Position and name preferences remain plausible explanations. The offline pilot controls both, with 11 primary comparisons and four exploratory ones. It has no new reader results.

The [ticket study](obligations.md) found that only one of 27 incomplete handoffs lost a complete obligation during fitting. Both indexed writers lost all explicit withdrawals during or before drafting. Four of twelve still stated the old rule. Even with known obsolete lines removed, adding the shortest available endings from two alternative writers fit only seven of 26 summaries.

The [reversible layout](rewrite.md) fit every complete withdrawal bullet in 26/26 handoffs when given the reviewed stale rows. The best automatic strategies reached 17/26 exact handoffs. Matching terms across two snapshots removed four unrelated rows and tied the control that deleted nothing.

The [semantic pilot](change-pilot.md) isolates interpretation from table reading. Simulating a check only when a deletion was proposed let through 24 of 56 false withdrawals. Checking all proposed endings caught those errors with a perfect second response. Repeating the original mistake defeated every check. The requests are frozen and model performance remains unmeasured.

The [evidence experiment](evidence.md) preserved all 40 reviewed change occurrences alongside their original drafts. After a simulated restoration the previous wording was recoverable in 5/16 cases with shortest lines first and 12/16 with a correct prior hint. On the wider panel of incomplete obligations, optimal eviction with hindsight preserved 85 of 95 source occurrences against 84 for oldest first. Improving how we recover a prior rule looks more promising than tuning eviction on this panel.

## Can a writer learn from the consequences of its handoff?

The [branching pilot](futures.md) gives each candidate one opening memory for four different continuations. Each path then consumes its own previous output. The selector commits before seeing any updates. The earlier 328/352 result motivated a stricter comparison between the best opening in hindsight and the best writer for each individual question. The new scenarios use a different task and budget, so the scores cannot be compared directly. No writer or selector has been evaluated on this pilot yet.

In the 80-token offline control, supplying the relevant records at the opening still left 48 of 54 four-decision comparisons impossible after repeated whole-turn trimming. Skipping known routine turns reduced this to 27. All 27 remaining collisions began at the amendment itself. The [update analysis](futures.md#credit-for-an-update) separates the immediate value of rewriting from the later cost of losing an initially dormant rule.

Run the [one-update screen](futures.md#first-experiment-with-one-update) first. It tests whether correct decisions already fail when a reader sees the opening memory and a new event together. A consistent renaming changes 46 of 72 required answers. The hand-coded control tracks the assignments in at most 21 cl100k tokens and solves all 144 decisions. Model accuracy remains unknown.

The [bounded event buffer](futures.md#when-to-rewrite) tests whether a rewrite is needed at all. With the short grammar-specific openings, rewriting on overflow reduced 480 logical writes to 96 while preserving all 1,440 synthetic decisions. Longer reads consumed part of the savings. Requiring a final standalone rewrite still saved 17.0% in total tokens. With verbatim openings, no first event fit. The screen now scores this policy without extra requests.

The [shortcut audit](futures.md#what-an-aggregate-score-can-hide) found that a hindsight lookup ignoring the rule difference between twins can score 132/144 and fail all 12 applied pairs. Compare both twins on both events, regressions against direct reading and new false permissions before interpreting aggregate gains. This is a diagnostic on six groups across three templates.

The [mechanism array](mechanisms.md#offline-stress-test) exposed an apparent semantic penalty for exact edits that vanished in the complementary rows taken together with the original eight. Paired updates produced identical bytes. In the short literal control a smaller event envelope changed first-event fits from 40/48 to 48/48, yet no secondary notes survived the opening. Compact relationship fields preserved 24 notes while fitting all 48 events. A reader that repeated the updater's mistake still failed every matched comparison. Measure transfer with a [common reader](futures.md#reading-saved-handoffs-with-one-model) and check secondary details before crediting avoided writes.

## Earlier design for verified commitments

Use a small **versioned record of each consequential commitment**. Reuse the journal, inline source offers, branch checks and dependency tracking. Treat an observed success as evidence about one use under one set of conditions.

1. **Capture** the exact user clause, its scope, dependent observations and unresolved alternatives. The working model proposes interpretations. The host owns order, eligibility and authority. A missed link leaves the original turn discoverable.
2. **Check** the proposed use against an independent observation when available. A passing test establishes its tested behavior at a particular revision. A user's explicit correction establishes the corrected scope. Silence, a model vote and a successful send cannot grant permission.
3. **Reconsider** a commitment when a dependency changes, when the requested distinction falls outside the prior check, or when an external check fails. Reopen the original instruction, the binding at the time and later amendments together. If evidence is incomplete, retain the unresolved part and preserve independent work.
4. **Render** the smallest useful view for the current task. A standalone handoff must carry its own exceptions and revision evidence. Archive-backed execution can reopen eligible sources. Keep their costs and evaluations separate.

### The next falsification test

**Completed offline.** The [executable feedback study](feedback.md) found that targeted source reads beat equally expensive random reads for a single error with a sound test. Broken tests reversed that result. At two errors, occasional joint reads already beat targeting at the same average cost. Keep the direct joint reader as a control. The original plan follows.

Test whether **real, narrowly scoped failure signals** can improve the next use of a commitment. Start from identical saved prefixes and the same current evidence. Compare direct joint rereading, retrying after every failure, repairing only the implicated dependency and repairing a randomly chosen dependency at equal cost. Include an unrelated failing tool, a genuine scope change and a superficially successful action that violates an exception. The host may observe the tool result and the user's actual corrections. Keep expected answers and future probes outside the repair path.

For example, replay a proposed patch against a disposable local fixture that enforces two independent requirements. Give all methods the same failing test output. Change whether the cause is a misread limit, stale code or a broken test fixture. Measure the *next* proposal after a compaction boundary and a different input. The earlier tool trial measured the immediate proposal. The contrastive trial supplied no observed consequence. A fix that blindly changes the stored limit will fail the stale-code and broken-fixture controls.

Measure first-use errors separately from recovery, recurrence after repair, unsupported actions, unrelated regressions and total reader, writer and tool cost. Stop if targeted repair fails to beat an ordinary reread or increases unsupported actions. This isolates the missing mechanism before investing in a router, a new summary format or a longer multi-turn cache simulation.

## Reproduce offline

```sh
python3 -B research/scripts/continuity.py
python3 -B -m unittest research.scripts.test_continuity
```

The [derived panel](../research/scripts/continuity.tsv) contains local item numbers, transitions, question families, full-credit flags and reviewed support flags in Spend, Grounded, Windowed order. A dash means unreviewed. It contains no prompts, answers or source text. Results count full credit on 352 answerable occurrences, excluding 25 abstention probes. Official scoring uses partial credit and family weighting. All four histories were already used for development. These figures do not establish public benchmark performance.

With the original local reports, cached evaluator at `6ab2d5e` and Git history containing `c78f098:scripts/open_eval/source_evidence.json`, verify the panel directly. The optional command regenerates only Practice 26–29 from four fixed seeds. It checks protocol, history, budget, cycle, question order and annotation alignment.

```sh
PYTHONPATH=datasets/compaction-evals/drift/src datasets/compaction-evals/venv/bin/python -B research/scripts/continuity.py --verify-local
```

Historical methods and controls are recorded in `c78f098:docs/continuation-design.md`, `c78f098:docs/source-updates.md` and `c78f098:docs/exact-values.md`. The model was `qwen/qwen4-35b-a3b`, with five cycles and a 1,024-token artifact limit.
