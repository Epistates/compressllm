"""Measure the effect of record boundaries on cached Practice 26–29 drafts."""
import argparse
import asyncio
import json
import sys
from collections import defaultdict
from pathlib import Path

from .context_pilot import Editions, measure, shortlist
from .context_search import proposals, requested, select
from .joint_bound import feasible
from .revision_quotes import minimum_supplement
from .semantic_grade import outcome, preserves
from .version_replay import collect, grade, offline


def separate_rows(r, d):
    """Grader only. One priced citation per required line, plus ordinary refill."""
    if d.primary & d.opposing:
        return False
    prices = {}
    for w in r.windows:
        if "\n" not in w.quote.body and w.rows <= d.primary:
            for row in w.rows:
                prices[row] = min(w.cost, prices.get(row, w.cost))
    if prices.keys() != d.primary:
        return False
    cost = minimum_supplement(r.windows, r.independent, d.other - d.primary, d.adjacent, d.opposing)
    return cost is not None and sum(prices.values()) + cost <= r.room


def citation_count(r, d):
    """Fewest affordable citations if every cited window can contribute to the answer."""
    need = d.primary | d.other
    cost = minimum_supplement((), r.independent, set(), d.adjacent, d.opposing)
    if cost is None or cost > r.room:
        return None
    prices = {}
    for w in r.windows:
        hits = need & w.rows
        if hits and not d.opposing & w.rows:
            prices[hits] = min(w.cost, prices.get(hits, w.cost))
    best = {frozenset(): cost}
    for count in range(1, len(need) + 1):
        following = {}
        for rows, spent in best.items():
            for hits, price in prices.items():
                union = rows | hits
                total = spent + price
                if total <= r.room and union != rows and total < following.get(union, r.room + 1):
                    following[union] = total
        if need in following:
            return count
        best = following
    return None


def joined(plan, d):
    """Same plan, allowing the second citation to supply part of the answer."""
    return (d.primary <= requested(plan) and preserves(plan, d)
            and not grade(plan, None, d.primary, d.opposing)["conflict"])


def opportunities(r, d, plans, guarded):
    """Grader-only feasibility at fixed source grants and guard cap."""
    candidates = [p for _, p in plans if d.primary <= p.selected.rows]
    count = citation_count(r, d)
    return dict(primary=bool(candidates), contiguous=feasible(r, [d], "joint"),
                two=count is not None and count <= 2, any_count=count is not None,
                joined=joined(guarded, d), joined_pool=any(joined(p, d) for _, p in plans),
                separate=separate_rows(r, d), completion=any(outcome(p, d)[1] for p in candidates))


def replay(audit, editions):
    paths = defaultdict(set)
    chosen = {}
    multiple = set()
    for r, groups in audit.requests.items():
        pool, plans = shortlist(r), proposals(r)
        if tuple(pool[0].blocks) != audit.outputs[r][1]:
            raise ValueError("joint control changed")
        seen, obligations = {}, {}
        for g, demands in groups.items():
            options = editions.views[g, r].options
            if options not in seen:
                seen[options] = select(r, options, plans, pool)["guarded"]
            chosen[g, r] = seen[options]
            if len(set(demands)) != 1:
                raise ValueError("ambiguous repeated demand within group")
            d = demands[0]
            if obligations.setdefault(options, d) != d:
                raise ValueError("identical visible requests have different obligations")
            if len(d.primary) > 1:
                multiple.add(g)
            for key, possible in opportunities(r, d, plans, chosen[g, r]).items():
                if not possible:
                    paths[key].add(g)

    control, guard = measure(audit, editions, chosen)
    all_groups = set(audit.groups)
    intact = control["intact"]
    contiguous = all_groups - paths["contiguous"]
    separate = all_groups - paths["separate"]
    completion = all_groups - paths["completion"]
    two = all_groups - paths["two"]
    pooled = all_groups - paths["joined_pool"]
    relaxed = all_groups - paths["joined"]
    unlimited = all_groups - paths["any_count"]
    if not intact <= completion <= contiguous <= two <= unlimited or not separate <= unlimited:
        raise ValueError("observed result exceeds individual bound")
    if not intact <= relaxed <= pooled <= two or not completion <= pooled:
        raise ValueError("inconsistent joint-citation bound")
    stages = dict(
        guarded=intact,
        alternative_selection=completion - intact,
        alternative_refill=contiguous - completion,
        outside_window=paths["primary"],
        other_obligations=paths["contiguous"] - paths["primary"],
    )
    if sum(map(len, stages.values())) != len(all_groups):
        raise ValueError("incomplete failure attribution")
    reports = {}
    for label, groups in (("all", all_groups), ("single", all_groups - multiple), ("multi", multiple)):
        reports[label] = dict(groups=len(groups), contiguous=len(groups & contiguous),
                              joined=len(groups & relaxed), joined_pool=len(groups & pooled),
                              two=len(groups & two), any_count=len(groups & unlimited),
                              separate=len(groups & separate), gained=len(groups & (separate - contiguous)),
                              lost=len(groups & (contiguous - separate)),
                              stages={k: len(groups & v) for k, v in stages.items()})
    return dict(guard=guard, reports=reports)


async def run(args):
    editions = Editions()
    _, audit, _ = await collect(args, observer=editions)
    print(json.dumps(replay(audit, editions), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    sys.addaudithook(offline)
    asyncio.run(run(parser.parse_args()))
