# Which subject is current, and which conditions belong with its rule?

**A perfect subject label fixed the original layout. Moving one unrelated line exposed a separate problem.** The selector found the right rule in every layout but left out its condition in 48 of 192 views. Preserving the original rule blocks solved those omissions on this synthetic panel. A wrong label with a current turn stamp then selected the competing rule in every view.

This is an upper-bound experiment for the [free-form read study](context-search.md#free-form-stress-test). The harness supplies the correct subject from the fixture for one treatment, and the other subject for a fault injection. It measures what these inputs would enable. We used no model inference, training or reserved data and made no runtime changes.

## What the selector sees

The [pilot](../research/scripts/subject_pilot.py) reuses eight handwritten scenarios. Each has two subjects, two source orders, two budgets and a distractor about a calendar. Move the calendar line to the start, middle or end without changing any rule. Each treatment therefore has 48 paired cases and 192 individual views. A pair passes only if **both subjects in both source orders** retain the requested rule, its condition, and any required independent receipt while excluding the competing rule. These are repeated stress tests on eight scenarios.

The question, visible request, candidate quotes, prices and allowances stay fixed when the assignment changes. The host supplies a subject name, never a target row or answer. The lexical router uses the existing authorized proposals. It prioritizes retained prior evidence, subject coverage, question coverage and then the original length and price tie breaks. Where boundaries are provided, it can choose only a complete source block. Every rule and condition forms one block by construction, and the distractor is another block. The router sees byte intervals for **all** blocks. These ideal boundaries are extra supervision. Every emitted quote is checked against the original source and budget.

## Does the subject help?

Counts are complete pairs out of 48 per column. The condition follows its rule throughout this comparison.

| Read strategy | Explicit name | Paraphrase | Unrelated detail | Obsolete name plus current name |
| --- | ---: | ---: | ---: | ---: |
| Previous guarded shortlist | 14 | 0 | 10 | 0 |
| Append correct subject to context, same shortlist | 14 | 14 | 10 | 0 |
| Replace context with correct subject, same shortlist | 14 | 14 | 14 | 14 |
| Route all passages using correct subject | 16 | 16 | 16 | 16 |
| Route complete blocks using raw context | 48 | 0 | 0 | 0 |
| Use the only mentioned catalog name to route blocks, otherwise guarded | 48 | 0 | 48 | 0 |
| Route complete blocks using correct subject | 48 | 48 | 48 | 48 |

On the original middle layout alone, the guarded control reproduced 14/16, 0/16, 10/16 and 0/16. Routing all passages with the correct subject passed 16/16 there and 0/16 in each other layout. In those other layouts it still kept the correct rule in all 128 views, but dropped the condition in 26 prefix and 22 suffix views.

The catalog contains the two fixture names in an unordered set. A name counts as mentioned when all its normalized words and adjacent word pairs occur in the visible request. The lookup routes complete blocks only for a unique mention and falls back to the guarded choice otherwise. The catalog and source boundaries are additional host inputs even for this model-free control.

## Is adjacency enough?

For this test the subject is always correct. We separately put each condition before its rule and after it. The fixed-neighbor controls find the strongest single line and take it with its immediate neighbor in one direction if that quote fits. The shifted control rotates the three block lengths by one position, keeping the source bytes and number of blocks unchanged.

| Strategy | Condition after, pairs / 48 | Condition before, pairs / 48 | After, intact views / 192 | Before, intact views / 192 |
| --- | ---: | ---: | ---: | ---: |
| All passages | 16 | 32 | 144 | 176 |
| Always take following line | 48 | 0 | 192 | 0 |
| Always take preceding line | 0 | 48 | 0 | 192 |
| Original boundaries | 48 | 48 | 192 | 192 |
| Shifted boundaries | 0 | 0 | 64 | 64 |

All 96 corresponding document and budget combinations had identical caps across directions. The before-condition layout deliberately tests the grouping assumption. A flat transcript can be ambiguous about which neighboring sentence a condition qualifies. The test gives the host that information directly.

## What happens when the host is wrong?

An absent assignment or an assignment bound to another read falls back to the guarded choice. The harness checks plan equality on every view. The turn token is simulated with an in-process object. This tests the effect of detectable expiry, without establishing a production freshness protocol.

With a current stamp and the wrong subject, trusting the assignment on complete blocks exposed the competing rule in **192/192 views per treatment**. The guard costs for correct and wrong assignments were identical at 11,838 heuristic units per treatment. A valid quote and a current stamp say nothing about semantic fit.

- Vetoing a conflicting name when exactly one catalog name is mentioned restored the guarded result for direct requests and unrelated detail. The veto accepted all wrong assignments for paraphrases and obsolete-name requests.
- Requiring unique textual confirmation prevented all assignment-induced losses here. It also forfeited every improvement from correct assignments in the two difficult treatments. With no recognizable name or both names present, it simply fell back to the guarded plan.
- In the paraphrase treatment, correct block routing gained 111 views over the guarded control. A wrong current assignment lost all 81 earlier successes. In the obsolete-name treatment those counts were 112 and 80. A mixed error rate can conceal regressions, so report both counts when testing a learned resolver.

**Next test.** Preserve source-native units where the source supplies them. Evaluate subject resolution and condition attachment independently on new histories with varying block sizes, multiple rules per subject, and qualifiers that cross source boundaries. Include an abstention option and stale assignments. Use the catalog-only lookup as the cheap control. These results do not justify training or a production switch by themselves.

## Reproduce

```sh
cargo build --offline --locked -p compressllm-core --example guard_cost --target-dir target
python3 -B -m research.scripts.subject_pilot --runner target/debug/examples/guard_cost
python3 -B -m unittest research.scripts.test_subject_pilot
```

The command emits JSON grouped by layout, request type and policy for the subject comparison, and by condition direction and policy for the attachment comparison. Gains and losses are per view against the guarded shortlist and unrestricted routing respectively. The `wrong` field counts competing-rule exposure even if the correct rule also appears. The `incomplete` field counts a correct rule missing its condition. No generative answers are graded.
