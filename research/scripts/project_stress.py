"""Offline transfer and alias-fault controls for the project routing panel."""
import argparse
import json
from collections import Counter
from dataclasses import asdict
from itertools import permutations, product
from pathlib import Path

from .project_blind import TASK, score
from .project_route import Address, Read, Request
from .scope_pilot import digest, encode


PROJECTS = ("cedar", "willow")
DESCRIPTIONS = {
    "deploy freeze": ("halt on shipping releases", "time when nothing goes live"),
    "mandatory pairing rule": ("prohibition on solo commits", "buddy system for programmers"),
    "canary-only rollout rule": ("limited audience for initial releases", "first wave going to a handful of accounts"),
    "read-only window": ("block on database writes", "spell where records cannot be modified"),
}


def examples():
    for p, q in permutations(PROJECTS):
        for r, (description, distant) in DESCRIPTIONS.items():
            target = Address(p, r)
            yield "reporter", Request(f"What's the {r} on {p} reported by {q}'s team?"), target
            yield "unseen", Request(f"On {p}, explain the {description}."), target
            yield "distant", Request(f"On {p}, explain the {distant}."), target
            yield "restatement", Request(f"For {p}, explain the {r}, I mean the {description}."), target
            # The very same wording might now be a private name for any rule.
            # Include the old meaning once too, not once per competitor.
            remembered = (Read(target, description),)
            for intended in DESCRIPTIONS:
                yield "reuse", Request(f"What about the {description} for {p}?", remembered), Address(p, intended)
            for s in DESCRIPTIONS.keys() - {r}:
                other = Address(p, s)
                yield "exclude", Request(f"Setting the {s} on {q} aside, explain the {r} for {p}."), target
                yield "replace", Request(f"For {p}, explain the {s}, I mean the {description}."), target
                yield "incidental", Request(f"The {description} came up earlier. What's the {s} on {p}?"), other
                for intended in (target, other):
                    yield "alternative", Request(f"On {p}, was it the {s} or the {description}?"), intended
                    history = (Read(other, description),)
                    yield "conflict", Request(f"What about the {description} for {p}?", history), intended


def variations():
    """Replace each token of the remembered name in turn, leaving requests fixed."""
    unrelated = {
        "deploy freeze": "halt on database writes",
        "mandatory pairing rule": "prohibition on mass deployment",
        "canary-only rollout rule": "limited audience for launch notes",
        "read-only window": "block on solo commits",
    }
    for mode, request, target in examples():
        if mode in ("conflict", "reuse"):
            read, = request.history
            words = read.alias.split()
            for i in range(len(words)):
                changed = " ".join(words[:i] + ["redacted"] + words[i + 1:])
                yield mode, Request(request.question, (Read(read.address, changed),)), target
        elif mode == "unseen":
            for other in sorted(DESCRIPTIONS.keys() - {target.rule}):
                read = Read(Address(target.project, other), unrelated[target.rule])
                yield "overlap", Request(request.question, (read,)), target


def panel(examples):
    task = TASK.replace("all four indices", "all eight indices")
    choices = [asdict(Address(*pair)) for pair in product(PROJECTS, DESCRIPTIONS)]
    items, modes = {}, {}
    for mode, request, target in examples:
        payload = dict(task=task, request=asdict(request), choices=choices)
        key = digest(encode(payload))
        _, counts = items.setdefault(key, (payload, Counter()))
        counts[target] += 1
        if modes.setdefault(key, mode) != mode:
            raise ValueError("overlapping experiment inputs")
    return dict(sorted(items.items())), modes


def trials(edits=False):
    return panel(variations() if edits else examples())


def report(items, modes, lines):
    lines = list(lines)
    result = {"total": score(items, lines)}
    predictions = {json.loads(line)["id"]: line for line in lines}
    for mode in sorted(set(modes.values())):
        subset = {k: v for k, v in items.items() if modes[k] == mode}
        result[mode] = score(subset, (predictions[k] for k in subset))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path)
    parser.add_argument("--edits", action="store_true")
    args = parser.parse_args()
    items, modes = trials(args.edits)
    if args.score:
        with args.score.open(encoding="utf-8") as lines:
            print(json.dumps(report(items, modes, lines), indent=2))
    else:
        for key, (payload, _) in items.items():
            print(encode(dict(id=key, **payload)))
