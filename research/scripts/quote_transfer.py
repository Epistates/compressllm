"""Audit sealed project and ruling readings under independent later corrections."""
import json
import sys
from collections import Counter, defaultdict

from . import quote_gate, quote_pilot
from .futures_local import MODEL, output_dir, replay
from .gap_replay import offline

SEALED = {
    "authority": "34ba430fd942587d914f102f4314523f109f4b5c6a058d890051fc94bad475b0",
    "gate": "b6f175c34acd4841d30be965926b5d66c19382d7e1fcdb143d538cc4fdac1a21",
}


def load(pilot, examples, stage):
    root = output_dir(pilot, MODEL)
    if pilot.manifest(examples, None)[0] != pilot.STAMP:
        raise ValueError("changed panel")
    result = replay(root, examples, None, pilot=pilot)
    if not result or result["checkpoint"] != SEALED[stage]:
        raise ValueError("expected sealed development replies")
    usage = defaultdict(Counter)
    answers = {}
    for line in (root / f"{stage}.jsonl").read_text().splitlines():
        row = json.loads(line)
        name = row["id"]
        answers[name] = row["response"]
        tokens = json.loads((root / "raw" / f"{name}.json").read_text())["raw"]["usage"]
        family = name.split("-")[0] if stage == "authority" else examples[name].family
        usage[family].update(input=tokens["prompt_tokens"], output=tokens["completion_tokens"])
    print(stage, dict(usage))
    return answers


def audit(examples, readings, gates):
    stats, groups = Counter(), defaultdict(list)
    for name, e in examples.items():
        source = readings["source-" + name]
        project, ruling = source["project"], source["ruling"]
        gate = gates[name]["decision"]

        def decide(owner, verdict):
            return quote_pilot.answer("source", e, dict(project=owner, ruling=verdict), Counter())

        picked = decide(project, ruling)
        exact = (project, ruling) == (e.project, e.ruling)
        current = picked == e.expected
        # Supply one corrected field and retain the other's recorded value.
        moved = decide(e.active, ruling) == (e.candidate if e.ruling == "approved" else 0)
        approved = decide(project, "approved") == (e.candidate if e.project == e.active else 0)
        complete = current and moved and approved
        groups[e.group].append((exact, complete))
        stats.update(current=current, exact=exact, fortunate=current and not exact,
                     moved=moved, approved=approved, complete=complete,
                     breaks_after=current and not complete,
                     direct_selects_candidate=readings["direct-" + name]["pick"] == e.candidate,
                     both_apply=bool(picked) and gate == "apply",
                     both_wrong=bool(picked) and gate == "apply" and not e.expected)
    stats["exact_groups"] = sum(all(x for x, _ in g) for g in groups.values())
    stats["complete_groups"] = sum(all(x for _, x in g) for g in groups.values())
    return stats


if __name__ == "__main__":
    sys.addaudithook(offline)
    examples = quote_pilot.panel()
    print(dict(audit(examples, load(quote_pilot, examples, "authority"),
                     load(quote_gate, quote_gate.panel(), "gate"))))
