"""Offline cost of invalidating source reviews after corrections to one ticket."""
import json
import sys
from collections import Counter
from dataclasses import dataclass, replace
from itertools import groupby

from . import second_read as first
from .gap_replay import offline
from .ticket_context import source_projects, ticket


@dataclass(frozen=True)
class Ticket:
    address: tuple
    project: str
    lines: tuple


def inventory(batch, projects):
    groups = groupby(zip(batch.refs, batch.bullets, strict=True), lambda pair: ticket(pair[0]))
    items = tuple(Ticket(k, projects[k], tuple(rows)) for k, rows in groups)
    if not items or len({t.address for t in items}) != len(items):
        raise ValueError("expected nonempty contiguous tickets")
    return items


def packet(project, items):
    """Original direct request, renumbered locally. The title is outside the prompt."""
    refs, texts = zip(*(row for item in items for row in item.lines), strict=True)
    batch = first.Batch(project, texts, refs)
    return next(first.jobs({"packet": batch}, "direct"))[1]


@dataclass(frozen=True)
class Plan:
    initial: int
    exposure: int
    ends: tuple


def partitions(prices, n):
    """Pareto frontier by initial input and summed input invalidated by n single edits."""
    if n < 1:
        raise ValueError("empty cycle")
    best = [[Plan(0, 0, ())]]
    for end in range(1, n + 1):
        options = []
        for start in range(end):
            cost = prices[start, end]
            for prefix in best[start]:
                options.append(Plan(prefix.initial + cost, prefix.exposure + cost * (end - start),
                                    prefix.ends + (end,)))
        # Every suffix has the same cost from this boundary. A more expensive
        # prefix is useful only if it strictly reduces correction exposure.
        frontier = []
        for p in sorted(options, key=lambda p: (p.initial, p.exposure, len(p.ends), p.ends)):
            if not frontier or p.exposure < frontier[-1].exposure:
                frontier.append(p)
        best.append(frontier)
    return best[-1]


def schedules(prices, n):
    whole = prices[0, n]
    yield "cycle", (n,)
    yield "ticket", tuple(range(1, n + 1))
    mid = n // 2
    split = mid and 100 * (prices[0, mid] + prices[mid, n]) <= 110 * whole
    yield "halves_10", (mid, n) if split else (n,)
    frontier = partitions(prices, n)
    for percent in (10, 25, 50):
        allowed = (100 + percent) * whole // 100
        yield f"budget_{percent}", next(p.ends for p in reversed(frontier) if p.initial <= allowed)


def revise(item, kind):
    """Synthetic independent changes to a title default and/or one bullet."""
    if kind not in ("project", "line", "both"):
        raise ValueError("unknown edit")
    if kind != "line":
        item = replace(item, project=item.project + " (transferred)")
    if kind != "project":
        (ref, text), *rest = item.lines
        item = replace(item, lines=((ref, text + " [corrected]"), *rest))
    return item


def dependencies(items):
    # Prompt static fields (active workspace, model, schema, instructions)
    # are fixed for these edits. Pin both ordered text and occurrence IDs.
    source = tuple(row for item in items for row in item.lines)
    return {ref: (text, source, item.project) for item in items for ref, text in item.lines}


def exercise(items, edits):
    """Count reuses that would cross a dependency change, never prediction errors."""
    original = dependencies(items)
    for i, item in enumerate(items):
        for kind, stats in edits.items():
            current = dependencies(items[:i] + (revise(item, kind),) + items[i+1:])
            stats.update(trials=1)
            for ref, (text, packet_rows, project) in current.items():
                old_text, old_packet, old_project = original[ref]
                if packet_rows == old_packet and project == old_project:
                    continue
                stats.update(invalidated=1, row_only=text == old_text,
                             row_project=text == old_text and project == old_project,
                             packet_only=packet_rows == old_packet)


def study(batches, projects, count):
    totals, risks = {}, {}
    for batch in batches.values():
        items = inventory(batch, projects)
        n = len(items)
        prices = {}
        for a in range(n):
            for b in range(a+1, n+1):
                job = packet(batch.project, items[a:b])
                prices[a, b] = sum(count(m["content"]) for m in job["messages"])
        for policy, ends in schedules(prices, n):
            stats = totals.setdefault(policy, Counter())
            edits = risks.setdefault(policy, {k: Counter() for k in ("project", "line", "both")})
            for a, b in zip((0, *ends[:-1]), ends, strict=True):
                price = prices[a, b]
                stats.update(calls=1, initial=price, exposure=price * (b-a), tickets=b-a)
                stats["max_packet"] = max(stats["max_packet"], price)
                exercise(items[a:b], edits)
    return dict(cost=totals, edits=risks)


def main():
    sys.addaudithook(offline)
    batches = first.panel()
    from compactbench.tokens import count_tokens

    print(json.dumps(study(batches, dict(source_projects()), count_tokens), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
