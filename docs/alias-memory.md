# What should survive when a nickname is evicted?

**Keep a warning that the words have been used as a name.** A user might have called the pairing rule “the halt on shipping releases”. Later, that phrase could refer to either the pairing rule or a deploy freeze. Even agreement between today's language and yesterday's mapping can be misleading if the private name changed meaning.

The [previous development panel](project-routing.md) had 100 potentially avoidable field checks. Interpreting reporting teams and excluded comparisons saved 40. Handwritten vocabulary saved another 20 while treating any remembered alias as uncertain. Resolving the last 40 by trusting the language also passed this panel. A second panel exposed **48 confident errors** with that choice.

These are offline mechanism tests. The vocabulary and grammar were written with knowledge of the fixtures. Labels, fault types, IDs and source text stay out of the decision function. Blinding the JSON exchange does not turn these examples into independent validation. No inference, training, reserved histories or production behavior changed.

## Resolve scope before choosing a rule

The [resolver](../research/scripts/project_resolve.py) uses the current request, offered addresses and ordered reads. Its scope control recognizes a narrow grammar for a single question, excluded asides and reporting teams. It reopens the rule when a correction or alternative introduces unfamiliar wording. “The freeze, I mean the shipping pause” might be a restatement. Eliminating the first option would assume a change. A bare project correction preserves the rule.

The meaning control adds two required sets of words per rule, such as a small quantity and an audience. A unique match needs a word from each set. This supervised control illustrates what a semantic selector could contribute. It cannot interpret arbitrary clauses, and it missed all eight distant descriptions on the second panel.

| Original, 305 inputs and 420 views | Exact sets | Direct correct | Wrong | Deferred | Excluded | Checks to settle all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous conservative control | 205 | 100 | 0 | 320 | 0 | 340 |
| Scope only | 245 | 140 | 0 | 280 | 0 | 300 |
| Meaning, ignore alias history | 305 | 200 | 0 | 220 | 0 | 240 |
| Reopen on disagreement | 305 | 200 | 0 | 220 | 0 | 240 |
| Reopen on any recorded name | 265 | 160 | 0 | 260 | 0 | 280 |

The [second panel](../research/scripts/project_stress.py) uses two new projects, four rules and eight choices. It includes restatements, replacements, partial alternatives and unrelated details. In the conflict cases the same input permits the earlier alias binding or the literal meaning. In the reuse cases the earlier binding agrees with the words, but the same name can now mean any of four rules. These are constructed failure scenarios with equal weight per labeled view.

| Stress, 160 inputs and 232 views | Exact sets | Direct correct | Wrong | Deferred | Excluded | Checks to settle all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous conservative control | 40 | 56 | 48 | 128 | 48 | — |
| Scope only | 64 | 56 | 0 | 176 | 0 | 176 |
| Meaning, ignore alias history | 120 | 128 | 48 | 56 | 48 | — |
| Reopen on disagreement | 120 | 104 | 24 | 104 | 24 | — |
| Reopen on any recorded name | 128 | 96 | 0 | 136 | 0 | 136 |

One output must cover every label for its visible input. Exclusions count all omitted target views, even when multiple choices remain. Checks assume a truthful reply about a single field, with up to two checks per view. An excluded address cannot be restored by those checks. The previous control lost 24 replacements and 24 alternatives. Meaning alone lost 24 conflicts and 24 reuses. Checking agreement recovered only the conflicts.

## Compact the warning

The [replay](../research/scripts/alias_replay.py) keeps read addresses for explicit topic transfers. It removes alias strings from the interpretation step. For each question the host can retain the proposed set or widen it to every rule on the proposed projects. Widening cannot remove a candidate or introduce a new confident decision. It cannot repair a missing project.

The [filter](../research/scripts/alias_memory.py) stores a one-byte header and a bit array. The header identifies the probe count, matching mode and occupied phrase lengths. The host case-folds words, ignores punctuation and indexes up to the first six tokens of each name. Queries inspect all contiguous windows of those lengths. Unindexable punctuation-only aliases cause universal deferral of the rule. An empty string means no alias. Long names can trigger on their prefix alone.

Each key sets four or eleven bit positions. Inserting other keys never clears a bit. With intact bytes and the same tokenization, an indexed phrase must trigger on an exact occurrence. Collisions cost coverage. This guarantee requires recording the original alias before eviction and keeping the warning available on the right branch. The filter has no integrity protection and is unsuitable as a permission boundary or as a way to conceal sensitive names.

### One changed token

A third panel replaces each remembered word in turn with “redacted” while keeping the user's question fixed. It includes 136 altered inputs with 340 labeled views and 24 unrelated names sharing a prefix. Exact matching at 129 bytes made 204 wrong choices across 364 views. The masked variant deferred all 340 altered views and correctly answered all 24 controls.

For names of three or more tokens, the masked variant indexes one key per indexed position with that word replaced by a wildcard. It applies the same operation to each query window. One substitution leaves at least one equal key. Shorter names use exact matching. This says nothing about insertions, deletions, multiword paraphrases or names absent from the recorded history.

### Cost under unrelated archive load

We serialized and restored the filter for each request. The table averages eight runs with 64 additional names per run, cycling through lengths one to six. Every background token varies by run, name and position. Figures are mean direct correct views. All masked runs had zero wrong choices or exclusions. The exact variant remained unsafe on the altered panel.

| Total filter bytes | Mode | Probes | Original / 420 | Stress / 232 | Altered / 364 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 33 | Exact | 11 | 0 | 0 | — |
| 129 | Exact | 4 | 145.13 | 81.25 | — |
| 129 | Exact | 11 | 156.25 | 93.63 | — |
| 513 | Exact | 11 | 160 | 96 | — |
| 129 | Masked | 11 | 0 | 0 | 0 |
| 513 | Masked | 11 | 155.25 | 95.25 | 23.25 |

At 513 bytes masking averaged 285.25, 136.75 and 340.75 checks respectively. The 129-byte masked filter triggered on every input under this load. Each name can add six keys and a question can require up to 20 hashes per starting token. Bytes cover only the serialized filter. Address history, CPU time, branch metadata and any later source reads are extra. The replay reports totals across runs, including warnings beyond exact matching. For masked runs those include intended near matches.

The [scoped source experiment](alias-sources.md) follows up on these warnings. It compares reading the original names against retaining more precise per-source fingerprints and measures what happens when the inventory is incomplete.

## Reproduce offline

Run from the repository root. The first two loops exercise the same JSONL boundary as a future reader. The last command runs all filter sizes directly in memory.

```sh
out=$(mktemp -d)
for panel in project_blind project_stress; do
  python3 -B -m scripts.$panel > "$out/$panel.jsonl"
  for policy in verify scope meaning agree guard; do
    python3 -B -m research.scripts.project_resolve "$policy" < "$out/$panel.jsonl" > "$out/$policy.jsonl"
    python3 -B -m scripts.$panel --score "$out/$policy.jsonl"
  done
done
python3 -B -m research.scripts.project_stress --edits > "$out/edits.jsonl"
python3 -B -m research.scripts.project_resolve guard < "$out/edits.jsonl" > "$out/guard.jsonl"
python3 -B -m research.scripts.project_stress --edits --score "$out/guard.jsonl"
python3 -B -m unittest research.scripts.test_project_resolve
python3 -B -m research.scripts.alias_replay
```
