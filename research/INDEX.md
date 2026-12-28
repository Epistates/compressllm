# Quarantined Research Scripts (`research/scripts/`)

Per the v0.4.x quarantine roadmap in [docs/v0.4-architecture.md](../docs/v0.4-architecture.md#4-quarantine--cleanup-roadmap-4-system-sprawl), `scripts/` now holds only the **10 maintained CI, release, and Compact-Bench E1/E2 adapters**:

- `scripts/retention.py`, `scripts/test_retention.py` (Compact-Bench E2)
- `scripts/preservation.py`, `scripts/test_preservation.py`, `scripts/e1_continue.py`, `scripts/e1_preflight.py`, `scripts/e1_local.py`, `scripts/e1.lock.json`, `scripts/e1_preflight.lock.json` (Compact-Bench E1)
- `scripts/check_release.py` (release archive and README smoke checks)

This directory holds the **181 historical development studies, offline replays, TSV panels, and unit tests** (`118` study scripts, `4` TSV data panels, and `59` `test_*.py` modules) moved from `scripts/` without altering their analytical logic.

## Running Quarantined Checks

From the repository root:

```sh
# Full quarantined unit test suite
python3 -B -m unittest discover -s research/scripts -t .

# Selected dataset-free studies referenced in docs/experiments.md
python3 -B -m research.scripts.robustness
python3 -B -m research.scripts.gaps
```

Some scripts require local cached histories under `datasets/compaction-evals/` or read frozen historical objects via `git show <commit>:scripts/open_eval/...` (those Git tree paths intentionally remain unchanged).

## Study Clusters

See [docs/experiments.md](../docs/experiments.md) for methodology, caveats, and reproduction details.

| Cluster | Representative files in `research/scripts/` | Related docs |
| --- | --- | --- |
| **Continuity & robustness** | `continuity.py`, `continuity.tsv`, `robustness.py`, `counterexamples.py`, `mechanisms.py`, `survivors.py` | [decision-reliability.md](../docs/decision-reliability.md), [research.md](../docs/research.md) |
| **Working-state & replays** | `check_replay.py`, `update_replay.py`, `focus_replay.py`, `roll_replay.py`, `competition_replay.py`, `passage_replay.py`, `read_replay.py`, `lineage_replay.py`, `version_replay.py`, `paired_replay.py`, `record_replay.py`, `work_sync.py` | [working-state.md](../docs/working-state.md), [work-sync.md](../docs/work-sync.md) |
| **Quote memory, authority & reopening** | `quote_memory.py`, `quote_authority.py`, `quote_binding.py`, `quote_capacity.py`, `quote_chain.py`, `quote_chain_study.py`, `quote_gate.py`, `quote_pilot.py`, `quote_reopen.py`, `quote_replay.py`, `quote_review.py`, `quote_study.py`, `quote_transfer.py` | [quote-memory.md](../docs/quote-memory.md), [quote-authority.md](../docs/quote-authority.md), [quote-chains.md](../docs/quote-chains.md), [quote-reopening.md](../docs/quote-reopening.md) |
| **Alias & project routing** | `alias_lookup.py`, `alias_memory.py`, `alias_replay.py`, `alias_sources.py`, `project_blind.py`, `project_pilot.py`, `project_resolve.py`, `project_route.py`, `project_stress.py`, `rule_resolution.py` | [alias-memory.md](../docs/alias-memory.md), [alias-sources.md](../docs/alias-sources.md), [project-routing.md](../docs/project-routing.md) |
| **Obligations, amendments, gaps & futures** | `obligations.py`, `obligations.tsv`, `amendments.py`, `amendments.tsv`, `gaps.py`, `gaps.tsv`, `gap_replay.py`, `futures.py`, `futures_local.py`, `future_*.py`, `dependency*.py`, `lifetime*.py`, `revision*.py`, `scope*.py`, `ticket*.py`, `tickets.py` | [obligations.md](../docs/obligations.md), [gaps.md](../docs/gaps.md), [futures.md](../docs/futures.md), [scope.md](../docs/scope.md), [revision.md](../docs/revision.md) |
| **Occurrence, inventory & context pilots** | `occurrence*.py`, `assignment_names.py`, `assignment_spans.py`, `turn_evidence.py`, `turn_inventory.py`, `inventory_local.py`, `inventory_replay.py`, `context_pilot.py`, `context_search.py`, `change_*.py`, `field_trace.py`, `record_*.py`, `semantic_*.py`, `subject_pilot.py`, `paired_reads.py`, `partial_effects.py`, `interpret*.py`, `evidence.py`, `reinspection.py`, `retry_review.py`, `review_*.py`, `rewrite.py`, `second_*.py`, `transition.py`, `verification.py`, `dispatch.py`, `binding.py`, `effect_study.py`, `freeform_reads.py`, `joint_bound.py`, `refit.py`, `roster.py`, `search_pilot.py`, `transfer_audit.py` | [occurrence.md](../docs/occurrence.md), [assignment-spans.md](../docs/assignment-spans.md), [turn-inventory.md](../docs/turn-inventory.md), [field-trace.md](../docs/field-trace.md), [interpretation.md](../docs/interpretation.md) |
