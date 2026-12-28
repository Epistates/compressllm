# Where did the other writers find the missing evidence?

**One explicit withdrawal survived three subsequent updates. A complete scope list still produced wrong answers.** These failures need different remedies. The evidence review also found four obligations embedded in ticket descriptions that every alternative summary missed.

We revisited the [20 gaps](research.md#can-earlier-evidence-fill-the-gaps) on previously used CompactBench Practice 2.0.1 histories 26–29. These are 13 question versions from three histories. All writer and reader results came from saved `qwen/qwen4-35b-a3b` calls. No new inference or reserved cases were used.

## Which answers had evidence?

An occurrence counts as supported when at least one of the four alternative summaries contains the reviewed evidence for every required part. A supported win requires a full-credit answer **from that same summary**. A version resets after a gap, changed question or changed accepted answer set.

| Outcome across the four alternatives | Occurrences | Distinct versions with this outcome |
| --- | ---: | ---: |
| Full credit with complete support | 8 | 5 |
| Full credit only with weaker evidence | 3 | 1 |
| Complete support, no full credit | 2 | 2 |
| Neither complete support nor full credit | 7 | 6 |

One version had different outcomes on consecutive cycles. The version counts overlap. The five versions with supported wins include two withdrawals and three versions of one changing list. These are small, correlated observations selected because three earlier writers lacked complete evidence.

| Writer | Complete new draft or patch | Complete visible artifact | Full credit with support | Full credit without strict support |
| --- | ---: | ---: | ---: | ---: |
| Opening | 0 | 0 | 0 | 0 |
| Schema | 5 | 5 | 2 | 3 |
| Grouped | 7 | 10 | 7 | 0 |
| Template | 5 | 5 | 5 | 0 |

Each row covers the same 20 occurrences. Opening extracts decisions at the start and rewrites later. Schema rewrites the whole memory. Grouped writes patches to selected subjects and can carry other lines unchanged. Template is the benchmark starter writer. Three Grouped successes came from carrying the same withdrawal through subsequent updates. This panel cannot rank these writers overall.

### Three different failure mechanisms

1. **A withdrawal disappeared.** In history 28, Grouped and Template explicitly recorded that two rules had ended. Both answered all five related occurrences correctly. Opening and Schema omitted one termination and kept the other requirement active. A missing rule gives a reader no way to distinguish a withdrawal from a lost instruction.
2. **A qualifier disappeared.** Three correct answers in history 26 repeat the same password rule. Schema preserved the named method but dropped its exclusivity. Counting that as sufficient moves the supported wins from 8 to 11. The strict review also distinguishes a ban on self-merges from a requirement for independent approval. Relaxing the latter alone changes no complete answer.
3. **The reader added extra components.** Schema and Grouped each displayed the exact deployment freeze membership for all five cycles of history 29. Across those ten cached answers, every correct component was selected. Only four answers were exact. The other six added seven selections, all named elsewhere in the artifact. The invoice generator, for example, belonged to a different rollout rule in the opening. The two methods shared their opening artifact. This comparison does not establish whether layout, option order or another influence caused the errors.

### Which stage lost the evidence?

We checked the 20 distinct source lines cited by the review, including the amendments behind each component list. All 20 occurred verbatim in the final writer input in their arrival cycle for each of the four alternatives and the earlier Grounded and Windowed runs. Seven were user lines, six were file lines and seven were ticket bullets. The local replay verified 90 fitted artifact hashes across these six methods.

The earlier extraction pass is informative here. The accepted Grounded index included an excerpt from three of these lines. Windowed included ten. Windowed had excerpts for both withdrawals and the initial deployment freeze, yet its drafts lacked the explicit terminations and initial scope. Checking a citation before writing cannot guarantee it survives the rewrite.

The seven occurrences without full credit or complete evidence still had at least one missing part even if we allowed approximate qualifiers and combined the four visible outputs. **Four distinct ticket lines account for those missing parts.** They concerned localized text, paired production access, accessibility and credential storage. Neither earlier index contained a matching excerpt for any of those four lines. This check counts a whitespace-normalized, accepted verbatim excerpt within that exact line. An index might still have described the rule using a different excerpt.

## Does one extra line per ticket suffice?

The [ticket diagnostic](../research/scripts/tickets.py) measures which original lines could be highlighted for a second inspection. It processes all 101 tickets across the four development histories, including tickets unrelated to the gaps. Each method sees only bullet text and source positions from the current cycle. Questions, answers, tags and review labels stay outside selection.

The distinctness rule measures the overlap of sets of consecutive word pairs with every line in other tickets using the Sørensen–Dice coefficient. It chooses the line with the smallest maximum overlap, breaking ties by character length and then source order. A control takes the longest line. Uniform random choice would expose 1.13 of the seven reviewed lines in expectation.

| Selection | Lines | Payload tokens | Peak per cycle | Reviewed lines reached | Four omitted lines reached |
| --- | ---: | ---: | ---: | ---: | ---: |
| All ticket bullets | 619 | 13,051 | 2,210 | 7/7 | 4/4 |
| Longest per ticket | 101 | 2,833 | 465 | 4/7 | 2/4 |
| Most distinct per ticket | 101 | 2,638 | 426 | 5/7 | 3/4 |

Costs count cl100k tokens in compact JSON arrays of source turn, line number and verbatim bullet. They exclude instructions, responses and the existing compaction request. These are possible extra writer inputs. They are not final artifacts, and no reader has used them.

**Repetition broke selection.** For each of the seven reviewed lines, append a copy to each other ticket in the same cycle, one trial at a time. Count success generously when either occurrence is selected. The original and copy have different source addresses. Keeping the copy alone cannot prove equivalent authority.

| Selector | Exact duplicate, either copy | Duplicate prefixed with “Reminder”, either copy |
| --- | ---: | ---: |
| Longest | 20/49 | 25/49 |
| Most distinct | 0/49 | 0/49 |
| Most distinct, ignoring exact copies | 47/49 | 0/49 |

Ignoring exact duplicates also reached five of seven on the unchanged panel. Even a short prefix defeated that adjustment. These perturbations are synthetic, and novelty was chosen after inspecting the gaps. Do not use a rarity threshold to decide which statements may disappear.

## Reproduce

The [citation table](../research/scripts/gaps.tsv) and previously verified [continuity panel](../research/scripts/continuity.tsv) suffice for the evidence counts. Run from the repository root.

```sh
python3 -B -m research.scripts.gaps
python3 -B -m unittest research.scripts.test_continuity research.scripts.test_gaps
```

The review used source and answer text with individual reader grades hidden until after annotation. Aggregate results from the prior study were already known. This was a single review with no independent adjudication. For buried constraints, each required option needs evidence. For scope, one row must explicitly terminate the rule or give the complete membership. We do not count language count alone as evidence of a localization requirement. These checks concern positive support. They cannot establish that the writer excluded every distractor.

- Each source entry is a turn ID and a one-based line number separated by a dot. A plus joins successive changes to the same scope. Commas separate required parts.
- Writer entries pair one-based draft and visible line numbers with a slash. Zero marks a missing line at that stage, including a carried line absent from a patch. A dash marks no match. A question mark flags a weaker qualifier and an exclamation mark flags a conflicting rule.
- The optional [replay](../research/scripts/gap_replay.py) checks the exact source, question, draft and artifact fingerprint, matching draft and fitted lines, and the previous visible line for carry. It uses the original writer code at `c78f098`, the cached evaluator, tokenizer and completions. The evidence view prints local development text without reader grades. Verification also checks cached scope selections against the saved scores. A missing completion stops the replay.

```sh
export PYTHONPATH=datasets/compaction-evals/drift/src
datasets/compaction-evals/venv/bin/python -B research/scripts/continuity.py --verify-local
datasets/compaction-evals/venv/bin/python -B -m research.scripts.gaps --review
datasets/compaction-evals/venv/bin/python -B -m research.scripts.gaps --verify-local
datasets/compaction-evals/venv/bin/python -B -m research.scripts.tickets
```

## Follow-up

The [scope audit](scope.md) extended the comparison to all 52 scope questions. Among summaries with an exact target list, every extra appeared on another active list. Only one comparison held target wording, option position and name fixed while moving a distractor from another list to an ordinary mention. A blinded comparison is prepared offline.

The [ticket study](obligations.md) priced a separate review of the 619 incoming bullets and checked candidate flags against the proposed handoff. Ten of twelve withdrawals reached the index. None survived as an explicit ending in the two indexed writers.
