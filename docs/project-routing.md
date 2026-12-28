# Which project and rule does the user mean?

**The next model has a concrete job.** On this controlled panel, a conservative resolver identified 100 of 420 targets with no errors. Identical visible inputs ruled out unassisted certainty on 220 more. That leaves **100 potentially avoidable clarifications**. They involve the scope of a correction, distinguishing a request from a comparison, or interpreting a rule description.

This follows the [two-passage study](paired-reads.md). The questions and their prior reads are synthetic. The evidence trial uses edited copies of four generated CompactBench development histories. It is a mechanism test. No language model, training, held-out data or production code was used.

## Separate routing from retrieval

An address is a project and a rule. We pair Practice histories 26–29 whenever they share two reviewed rule names. Five project pairs qualify. Each pair has four valid addresses. We exchange projects and rules across the same request forms, including corrections within one question. Prior reads carry a project, a rule and sometimes a previously accepted alias. These records are supplied to the experiment. Their collection cost and reliability in real conversations are unknown.

The [router](../research/scripts/project_route.py) sees the two catalogs, the prompt and the earlier reads in order. It sees no source text, answer options, hidden target, experiment type or indication of corrupted state. It returns a set of possible addresses. A singleton causes a read. Larger sets defer the read. Narrowing this set grants no access.

Three examples illustrate why the association between fields matters.

- After discussing Ember's deploy freeze and Granite's canary rule, “Back to Ember” resumes the earlier Ember topic. Asking for “the same rule for Ember too” carries the latest rule across projects. Always using the latest topic missed all 20 return requests.
- When a user starts with a formal rule name and corrects it to a learned nickname, resolving formal names first picked the discarded rule on all 20 trials. Processing both kinds of names in order recovered all 20 with an accurate alias.
- A correction to the team that reported an issue can be mistaken for a change of the project under discussion. An unrestricted correction marker changed the project incorrectly in 20/20 cases. Requiring the correction to be adjacent to the earlier project mention left all 20 open.

The audit also injects stale aliases. One statement such as “review the release check” can have the same earlier read and two different intended meanings. Even a unique entry in the alias table can be wrong. Cross-checking the nickname across projects caught the collision cases but missed every silently wrong single entry.

## How much information is missing?

We grouped the 420 views by the entire observable request and catalogs, including across fault treatments. This yields 305 distinct inputs. The 200 views with a unanimous target are the most this panel permits without any error or external information. A selector forced to guess on every input could get at most 305 correct. These are empirical limits for the constructed worlds. A unique target in the panel does not establish that the language is universally unambiguous.

| Routing policy | Correct | Wrong | Abstained | Simulated checks |
| --- | ---: | ---: | ---: | ---: |
| Use latest topic when absent | 110 | 130 | 180 | 0 |
| Project-specific history and inline corrections | 100 | 40 | 280 | 0 |
| Also accept aliases after formal-name lookup | 160 | 80 | 180 | 0 |
| Resolve formal names and aliases together | 180 | 60 | 180 | 0 |
| Cross-check aliases across projects | 160 | 40 | 220 | 0 |
| Conservative, verify aliases and restrict corrections | 100 | 0 | 320 | 0 |
| Conservative, up to one check | 400 | 0 | 20 | 320 |
| Conservative, up to two checks | 420 | 0 | 0 | 340 |

The conservative policy treats a nickname as a reason to check the rule, even if its old mapping is unique. It also preserves explicit pairs such as “the freeze for Ember or the rollout on Granite” when each project and rule appears in such a pair. Keeping those links removed 40 second checks compared with independently combining the same project and rule alternatives under the cross-check policy. Neither approach identified a target from an unmarked project switch with two legitimate interpretations.

A simulated check supplies one correct field, project or rule. We choose the field minimizing the largest remaining set, with project first on ties. A confident wrong answer triggers no check. Even two checks left 60 wrong for the joint alias resolver. These are perfect simulated replies with no measured latency or user effort.

The independent grader computes the fewest field checks needed for exact resolution on this panel. For each ambiguous input, try asking about each field first. Every view still sharing that field value with a different target requires a second check. The lower bound is **240 checks** against the conservative resolver's 340. At most one check can settle 400 views. The remaining 20 omit both fields. The gap of 100 extra checks consists of 20 trials each for a correction to an intervening team, a comparison, an indirect description, a previously confirmed description and a correction to that description. The last two contain meaningful language even if their saved mappings are treated as unreliable.

## Does the selected project supply clean evidence?

The [source trial](../research/scripts/project_pilot.py) separately fixes the correct address. It reads both histories through the final cycle. We added three terminal cancellations beyond the earlier question-based annotations. The test replaces each reviewed competing note with a new instruction for the other active project, removing the previous disclaimer. An assertion rejects any candidate retaining that wording. The two copied-note layouts also label the original instruction with both its subject and its recipient, reversing their order between layouts. These are derived transcripts. The experiment recomputes byte ranges and charges the native guard for each actual line, its workspace, turn, role and citation.

We search for the canonical rule name, newest lines first, and repeat with the two workspace orders reversed. A complete trail contains every reviewed instruction and amendment on its original occurrence. An isolated trail also excludes the competing line and all evidence from another workspace. Non-authoritative acknowledgments can consume budget. Each column below contains 40 views, which reuse 20 project-pair and target combinations in both orders.

| Isolated trails at 512 guard units | One name on competing note | Subject first | Recipient first |
| --- | ---: | ---: | ---: |
| All workspaces, matching rule | 0 | 0 | 0 |
| Restrict to originating workspace | 0 | 0 | 0 |
| Reject any line mentioning the other project | 40 | 0 | 0 |
| First project mentioned | 40 | 40 | 0 |
| Last project mentioned | 40 | 0 | 40 |
| Read the structured subject field when present | 40 | 40 | 40 |

The workspace alone contained the full trail in all 40 views in every layout, alongside the competing instruction. The subject-field control understands the injected “For …, copied to …” format. It falls back to rejecting a competing name on unstructured lines. Its success depends on that grammar and accurate attribution. This is a reason to preserve an existing subject field across compaction, with its source revision. It does not show that a model can infer it from arbitrary text.

At 256 units the subject control recovered 30, 28 and 28 isolated trails respectively. Excluding assistant messages reached the grader's feasible counts of 34, 30 and 30. No reviewed instruction here originated with the assistant. That role filter would be unsafe to generalize to histories where an assistant draft is itself the evidence.

Combining conservative routing with at most one simulated check and the subject control gave 800/840 isolated views at 512 units in each layout. At 256 it gave 600/840 on the single-name layout and 560/840 in each copied-note layout. The additional failures at the lower budget occurred after routing. Checks are counted separately and never charged as quote tokens.

## Blinded model comparison

The [offline export](../research/scripts/project_blind.py) emits one JSON line per distinct input sorted by the digest of the visible payload. It omits labels, source occurrence IDs and fault indicators. For a future trial present the task, history, question and four choices independently. The output should be a nonempty set of plausible zero-based indices. Keep the ID outside the model exchange. Store one prediction per line with fields `id` and `indices`. The scorer rejects missing, duplicated or unknown IDs and malformed choices. The scorer never runs a model.

Measure wrong singletons and excluded targets alongside coverage. A multi-answer prediction can defer a decision while still eliminating the correct target. The conservative control reproduced 205 exact candidate sets out of 305 inputs and excluded zero targets. Its next meaningful improvement is to reduce checks without adding exclusions. Reusing these templates for training and testing would contaminate that comparison.

## Reproduce

The source audit requires the [local development suite](working-state.md#routing-current-and-historical-requests). The export, scorer and unit tests need only the repository and Python.

```sh
cargo build --locked --offline -p compressllm-core --example guard_cost --target-dir target
PYTHONPATH=datasets/compaction-evals/drift/src datasets/compaction-evals/venv/bin/python \
  -B -m research.scripts.project_pilot --runner target/debug/examples/guard_cost
python3 -B -m unittest research.scripts.test_project_pilot
python3 -B -m research.scripts.project_blind > target/project-requests.jsonl
# Once predictions exist locally
python3 -B -m research.scripts.project_blind --score target/project-predictions.jsonl
```
