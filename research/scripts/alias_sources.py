"""Measure branch-scoped checks after alias eviction. No inference."""
import argparse
import json
import subprocess
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from . import project_blind, project_stress
from .alias_lookup import Checkpoint, Index, clear, possible
from .alias_memory import AliasMemory, tokens
from .alias_replay import background, prepare
from .focus_replay import offline
from .project_route import Address, Read, Request


def neighbors():
    """One changed word can still name any rule. Two changes identify a distractor."""
    rules = project_stress.DESCRIPTIONS
    for project in project_stress.PROJECTS:
        for rule, (description, _) in rules.items():
            target = Address(project, rule)
            words = ("usual team " + description).split()
            question = f"What about the {' '.join(words)} for {project}?"

            def read(indices):
                alias = " ".join("old" if i in indices else w for i, w in enumerate(words))
                return Read(target, alias)

            for n in (1, 2):
                for positions in combinations(range(len(words)), n):
                    request = Request(question, (read(positions),))
                    if n == 1:
                        for intended in rules:
                            yield "near", request, Address(project, intended)
                    else:
                        yield "far", request, target
            # Two separate partial hits, in both orders. A later candidate
            # can still be a valid name after the first one was dismissed.
            for second in ((1, 4), (1,)):
                pair = read((0, 3)), read(second)
                for history in (pair, pair[::-1]):
                    request = Request(question, history)
                    for intended in (rules if len(second) == 1 else [rule]):
                        yield "pair", request, Address(project, intended)


def plans(visible, seed):
    """Build the host index at write time. Planning sees only the index and question."""
    base = tuple(background(seed, 64))
    bloom = AliasMemory.empty(513, 11, masked=True)
    for name in base:
        bloom.add(name)
    for ordinal, (key, (question, aliases, _, options)) in enumerate(visible.items()):
        if options[0] == options[1]:
            yield key, {}, (), options
            continue
        memory = AliasMemory(bloom.data)
        for name in aliases:
            memory.add(name)
        names = base + aliases
        # Simulated immutable host snapshot, keyed separately from the model input.
        revision = ("main", seed, ordinal)
        small = Index.build(revision, names, "small")
        wide = Index.build(revision, names, "wide")
        packed = Index.build(revision, names, "packed")
        count = len(names)
        checkpoint = Checkpoint.capture(packed)
        missing = Index(revision, "packed", packed.data[:-7])
        gap = Index(revision, "packed", missing.data + bytes(7))
        yield key, dict(
            bloom=None if memory.matches(question) else (),
            small=small.plan(revision, count, question),
            wide=wide.plan(revision, count, question),
            packed=packed.plan(revision, count, question),
            gap=gap.plan(revision, count, question),
            tracked=missing.plan(revision, count, question),
            parity=() if checkpoint.can_clear(missing, question) else None,
            silent=missing.plan(revision, count - 1, question),
        ), names, options


def recover(runner, rows):
    """Batch identical immutable archives. Only fetch slots selected before reading."""
    selected = defaultdict(set)
    for _, plans_for_input, names, _ in rows:
        for plan in plans_for_input.values():
            if plan and len(plan) <= 2:
                selected[names].update(plan)
    return read_slots(runner, selected)


def read_slots(runner, selected):
    if not selected:
        return {}
    cases = [dict(names=names, slots=sorted(slots)) for names, slots in selected.items()]
    raw = subprocess.check_output([runner], input=json.dumps(cases).encode())
    replies = {}
    for names, reply in zip(selected, json.loads(raw), strict=True):
        entries = {}
        for slot, name, cost in reply["reads"]:
            if slot not in selected[names] or slot in entries or names[slot] != name:
                raise ValueError("unexpected source")
            entries[slot] = name, cost
        replies[names] = reply["anchor_tokens"], entries
    return replies


def audit(items, runner, seeds=8):
    visible = {k: prepare(payload) for k, (payload, _) in items.items()}
    totals = defaultdict(Counter)
    arms = (("bloom", 0), ("small", 0), ("small", 1), ("small", 2),
            ("wide", 0), ("wide", 2), ("packed", 0), ("packed", 2),
            ("gap", 1), ("tracked", 1), ("parity", 0), ("silent", 1))
    for seed in range(seeds):
        rows = list(plans(visible, seed))
        archives = recover(runner, rows)
        warnings = {key for key, _, names, _ in rows
                    if any(possible(tokens(visible[key][0]), a) for a in names)}
        for kind, budget in arms:
            predictions = []
            result = totals[f"{kind}/{budget}"]
            for key, planned, names, options in rows:
                question = visible[key][0]
                plan = planned.get(kind, ())
                costs = Counter()

                def fetch(slot):
                    anchor, entries = archives[names]
                    costs["opens"] = 1
                    costs["anchor_tokens"] = anchor
                    costs["reads"] += 1
                    if slot not in entries:
                        costs["unavailable"] += 1
                        return None
                    alias, price = entries[slot]
                    costs["source_tokens"] += price
                    return alias

                ok = clear(question, plan, budget, fetch)
                if ok and kind != "silent" and key in warnings:
                    raise AssertionError("lost a warning")
                predictions.append(json.dumps(dict(id=key, indices=options[not ok])))
                # Charge each labeled view separately, even for cached fixture reads.
                for field, value in costs.items():
                    result[field] += value * sum(items[key][1].values())
            score = project_blind.score(items, predictions)
            result.update(correct=score["direct"]["correct"], wrong=score["direct"]["wrong"],
                          views=score["direct"]["views"], excluded=score["excluded"],
                          checks=score["two_checks"]["checks"], exact_sets=score["exact_set"])
    return {name: {key: value / seeds for key, value in row.items()} for name, row in totals.items()}


def length_probe(runner):
    """Hold the archive fixed and change each one or two query words in turn."""
    rows = defaultdict(Counter)
    for length in (6, 8, 9, 12, 16, 24, 36):
        words = [f"part{i}" for i in range(length)]
        names = (" ".join(words),)
        revision = ("main", length)
        index = Index.build(revision, names, "packed")
        archive = None
        for changes in (1, 2):
            row = rows[f"{length}/{changes}"]
            for positions in combinations(range(length), changes):
                query = " ".join("changed" if i in positions else w for i, w in enumerate(words))
                plan = index.plan(revision, 1, query)
                if plan and archive is None:
                    archive = read_slots(runner, {names: plan})[names]

                def fetch(slot):
                    anchor, entries = archive
                    row.update(reads=1, tokens=anchor)
                    if slot not in entries:
                        row.update(unavailable=1)
                        return None
                    alias, price = entries[slot]
                    row.update(tokens=price)
                    return alias

                passed = clear(query, plan, 1, fetch)
                if passed and changes == 1:
                    raise AssertionError("missed a single substitution")
                row.update(queries=1, direct=plan == (), cleared=passed)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--lengths", action="store_true")
    args = parser.parse_args()
    sys.addaudithook(offline)
    if args.lengths:
        print(json.dumps(length_probe(args.runner), indent=2))
        sys.exit()
    panels = dict(original=project_blind.trials(), stress=project_stress.trials()[0],
                  edits=project_stress.trials(edits=True)[0], neighbors=project_stress.panel(neighbors())[0])
    print(json.dumps({name: audit(items, args.runner) for name, items in panels.items()}, indent=2))
