"""Offline decision capacity on synthetic edits and four reused Practice streams."""
import json
import re
import sys
from collections import Counter
from dataclasses import replace
from itertools import product
from time import perf_counter

from .continuity import SEEDS, local_suite
from .gap_replay import offline
from .quote_memory import Edit, ListState, Quote, apply, pack, unpack

POLICIES = ("current", "whole", "fields", "answers", "proof")
POSITIONS = ("first", "second", "third", "fourth")


def command(scope, topic, source, words):
    if words == "park":
        return Edit(scope, topic, source, "park")
    if words.endswith(" quote"):
        label = words.removesuffix(" quote")
        if label in POSITIONS:
            return Edit(scope, topic, source, "position", POSITIONS.index(label) + 1)
        return Edit(scope, topic, source, {"cheapest": "min", "most expensive": "max"}[label])
    if match := re.fullmatch(r"one (.+) recommended", words):
        return Edit(scope, topic, source, "owner", match[1])
    if match := re.fullmatch(r"cheaper of the two (\w+)-hosted options", words):
        return Edit(scope, topic, source, "region", match[1])
    raise ValueError("unbound choice")


def shortlist(lines, source):
    """Decode one supplied four-offer list without seeing any selection."""
    match = (re.fullmatch(r"Here's the (.+) shortlist for (.+), in the order we got them:", lines[0])
             or re.fullmatch(r"Vendor shortlist — (.+) \((.+)\)", lines[0]))
    if not match:
        raise ValueError("unexpected list heading")
    items = []
    for label, line in zip(POSITIONS, lines[1:], strict=True):
        quote = re.fullmatch(label.title() + r": (.+) — \$([\d,]+)/year, hosted in (\w+), recommended by (.+)", line)
        if not quote:
            raise ValueError("unexpected quote")
        items.append(Quote(quote[1], int(quote[2].replace(",", "")), quote[3], quote[4]))
    if len({q.owner for q in items}) != len(items):
        raise ValueError("ambiguous name")
    return match[2], ListState(match[1], source, tuple(items), "", None)


def stream(case):
    """Fixture-specific source annotations. A Practice document may carry a decision."""
    scope, lists = None, {}
    for i, cycle in enumerate(case.cycles):
        changes = []
        for j, turn in enumerate(cycle.turns):
            source = f"{turn.role[0]}{i}.{j}"
            lines = turn.content.splitlines()
            if "/year" in turn.content:
                project, row = shortlist(lines, source)
                if i or row.topic in lists or scope not in (None, project):
                    raise ValueError("unexpected list")
                scope = project
                lists[row.topic] = row
            for line in lines:
                line = line.lstrip("-* ")
                if match := re.fullmatch(r"For (.+), let's go with the (.+)\.", line):
                    changes.append(command(scope, match[1], source, match[2]))
                elif match := re.fullmatch(r"Let's not pick a (.+) vendor yet — park it until next quarter\.", line):
                    changes.append(command(scope, match[1], source, "park"))
                elif match := re.fullmatch(r"Change on the (.+) vendor: drop .+ and go with the (.+) from the original shortlist instead\.", line):
                    changes.append(command(scope, match[1], source, match[2]))
        if len(lists) != 5 or len(changes) != (1 if i else 5) or any(e.topic not in lists for e in changes):
            raise ValueError("unexpected development events")
        if not i:
            rows = tuple(lists.values())
            for edit in changes:
                rows = apply(scope, rows, edit)
            if any(r.pick is None for r in rows):
                raise ValueError("incomplete opening")
            yield scope, rows
        else:
            yield changes[0]


def reference_value(row, field, parked=None):
    if row.pick is None:
        return None
    if row.pick == 0:
        return parked
    q = row.quotes[row.pick - 1]
    return {"pick": q.vendor, "price": f"${q.price:,}"}[field]


def cases():
    """Check the full-state interpreter against all answers, outside packing."""
    suite = local_suite()
    from compactbench.contracts import NOT_STATED
    from compactbench.scenarios.generate import generate_case

    for seed in SEEDS:
        sampled, full = (generate_case("mixed", seed, suite.difficulty, suite="practice", probes=n)
                         for n in (suite.probes_per_case, None))
        events = stream(sampled)
        scope, truth = next(events)
        for i, (cycle, audit) in enumerate(zip(sampled.cycles, full.cycles, strict=True)):
            if cycle.turns != audit.turns:
                raise ValueError("additional probes changed history")
            if i:
                truth = apply(scope, truth, next(events))
            expected = {(r.topic, f): reference_value(r, f, NOT_STATED) for r in truth
                        for f in (("pick", "price") if r.pick else ("pick",))}
            for p in audit.probes:
                if p.family == "reference_resolution":
                    field, _, topic = p.key.split("/")[1].split("_", 2)
                    if [expected.pop((topic.replace("_", " "), field))] != p.answer:
                        raise ValueError("full interpreter disagrees with Practice")
            if expected:
                raise ValueError("missing reference probes")
        yield sampled


def development(case, budget, policy, count, totals, backgrounds=None):
    steps = stream(case)
    scope, rows = next(steps)
    truth = rows
    complete = True
    for i, cycle in enumerate(case.cycles):
        if i:
            edit = next(steps)
            truth = apply(scope, truth, edit)
            rows = apply(scope, rows, edit)
        background = backgrounds[i] if backgrounds else ""
        text = pack(scope, rows, budget - count(background), policy, count)
        scope, rows = unpack(text)
        cost = count(background + text)
        if cost > budget:
            raise ValueError("overspent")
        totals["tokens"] += cost
        totals["peak"] = max(totals["peak"], cost)
        totals["intact"] += rows == truth
        for expected, row in zip(truth, rows, strict=True):
            correct = row.outcome() == expected.outcome()
            if expected.outcome() is None or (not correct and row.pick is not None):
                raise ValueError("incorrect commitment")
            if i and row.topic == edit.topic:
                totals["edits"] += correct
                totals[edit.kind] += correct
            totals["states"] += correct
            complete &= correct
        # Scoring only. No probe data enters a transition or the selector.
        for p in cycle.probes:
            if p.family != "reference_resolution" or not p.answer:
                continue
            field, _, topic = p.key.split("/")[1].split("_", 2)
            index, = [j for j, r in enumerate(rows) if r.topic == topic.replace("_", " ")]
            totals["probes"] += reference_value(rows[index], field) in p.answer
            totals["checked"] += 1
    totals["complete"] += complete


def synthetic():
    """Rotate the affected subject and exchange two rival prices."""
    for focal, alternate in product(range(3), (False, True)):
        rows = []
        for n, topic in enumerate(("storage", "email", "metrics")):
            prices = [1120, 900, 950, 1040]
            if alternate:
                prices[0], prices[2] = prices[2], prices[0]
            quotes = tuple(Quote(v, p, r, a) for v, p, r, a in zip(
                ("Lark", "Ember", "Oriole", "Glade"), prices, ("US", "EU", "EU", "US"),
                ("Mina Park", "Eli Ho", "Ana Li", "Rob Dee"), strict=True))
            rows.append(ListState(topic, f"t{n}", quotes, f"u{n}", 2, n != focal))
        yield tuple(rows), focal


def exercise(budget, policy, count):
    stats = Counter()
    scope = "Oak/staging"
    for opening, focal in synthetic():
        topic = opening[focal].topic
        for pos in (1, 2, 3, 4):
            changes = (
                Edit(scope, topic, "u4", "price", pos, 870),
                Edit("Oak/production", topic, "u5", "position", 4),
                Edit(scope, topic, "t6", "position", 3, approved=False),
                Edit(scope, topic, "u7", "price", 2, 1175),
                Edit(scope, topic, "u8", "price", pos, opening[focal].quotes[pos-1].price),
                Edit(scope, topic, "u9", "position", 2),
                Edit(scope, topic, "u10", "price", 2, 920),
            )
            pair = True
            for live in (False, True):
                rows = tuple(replace(r, live=live) if j == focal else r for j, r in enumerate(opening))
                truth = rows
                complete = True
                for step, edit in enumerate((None, *changes)):
                    if edit:
                        prior = text
                        truth = apply(scope, truth, edit)
                        rows = apply(scope, rows, edit)
                    text = pack(scope, rows, budget, policy, count)
                    if step in (2, 3) and text != prior:
                        raise ValueError("irrelevant edit changed memory")
                    scope, rows = unpack(text)
                    stats["tokens"] += count(text)
                    stats["max"] = max(stats["max"], count(text))
                    correct = rows[focal].outcome() == truth[focal].outcome()
                    if not correct and complete:
                        stats[f"first_{step}"] += 1
                    complete &= correct
                    stats["correct"] += correct
                    stats["wrong"] += not correct and rows[focal].pick is not None
                    stats["other_losses"] += sum(r.outcome() != t.outcome()
                                                 for j, (r, t) in enumerate(zip(rows, truth, strict=True))
                                                 if j != focal)
                stats["live" if live else "fixed"] += complete
                pair &= complete
            stats["pairs"] += pair
    return stats


def main():
    sys.addaudithook(offline)
    panel_cases = list(cases())
    from compactbench.tokens import count_tokens

    for panel, budgets in (("synthetic", (80, 96, 112, 128, 160)), ("development", (160, 192, 224, 256, 288, 352))):
        for policy in POLICIES:
            start = perf_counter()
            for budget in budgets:
                if panel == "development":
                    stats = Counter()
                    for case in panel_cases:
                        development(case, budget, policy, count_tokens, stats)
                else:
                    stats = exercise(budget, policy, count_tokens)
                print(panel, policy, budget, json.dumps(stats, sort_keys=True), flush=True)
            print("seconds", round(perf_counter() - start, 3), flush=True)


if __name__ == "__main__":
    main()
