"""Replay blinded inputs after alias eviction, with synthetic archive pressure."""
import json
from collections import Counter
from itertools import chain, product

from . import project_blind, project_stress
from .alias_memory import AliasMemory, bindings
from .project_resolve import decode, reopen, resolve


def background(seed, count):
    """Distinct unrelated names of one to six tokens, shared across requests."""
    for i in range(count):
        yield " ".join(f"slot{seed}x{i}y{j}" for j in range(1 + i % 6))


def prepare(payload):
    request, choices = decode(payload)
    options = resolve(request, choices, "meaning")
    widened = reopen(options, choices)
    exact = bool(set(bindings(request)))
    aliases = tuple(r.alias for r in request.history if r.alias)
    return request.question, aliases, exact, [
        [i for i, a in enumerate(choices) if a in subset] for subset in (options, widened)
    ]


def replay(visible, size, names, stats, probes, *, masked=False):
    archive = AliasMemory.empty(size, probes, masked=masked)
    for name in names:
        archive.add(name)
    for key, (question, aliases, exact, alternatives) in visible.items():
        memory = AliasMemory(archive.data)
        for alias in aliases:
            memory.add(alias)
        saved = bytes(memory.data)
        hit = AliasMemory(saved).matches(question)
        if exact and not hit:
            raise AssertionError("eviction lost an alias warning")
        stats.update(negative_inputs=not exact, extra_warnings=hit and not exact,
                     widened=hit and not exact and alternatives[0] != alternatives[1])
        yield json.dumps(dict(id=key, indices=alternatives[hit]))


def audit(items, seeds=8, *, edits=False):
    visible = {key: prepare(payload) for key, (payload, _) in items.items()}
    rows = []
    plain = (product((0, 64), (129, 513), (False,), (11,)) if edits
             else product((0, 16, 64, 256), (33, 129, 513), (False,), (4, 11)))
    masked_runs = product((0, 64), (129, 513), (True,), (11,))
    for count, size, masked, probes in chain(plain, masked_runs):
        totals = Counter()
        runs = seeds if count else 1
        for seed in range(runs):
            lines = replay(visible, size, background(seed, count), totals, probes, masked=masked)
            result = project_blind.score(items, lines)
            totals.update(direct=result["direct"]["correct"], wrong=result["direct"]["wrong"],
                          checks=result["two_checks"]["checks"], excluded=result["excluded"])
        rows.append(dict(aliases=count, bytes=size, runs=runs, probes=probes, masked=masked, **totals))
    return rows


if __name__ == "__main__":
    print(json.dumps(dict(original=audit(project_blind.trials()),
                          stress=audit(project_stress.trials()[0]),
                          edits=audit(project_stress.trials(edits=True)[0], edits=True)), indent=2))
