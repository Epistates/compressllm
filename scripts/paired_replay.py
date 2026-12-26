"""Compare two-window selection against the guarded read on Practice 26–29."""
import argparse
import asyncio
import json
import sys
from collections import defaultdict
from pathlib import Path

from .context_pilot import Editions, literal, measure, shortlist
from .context_search import proposals, requested, select
from .paired_reads import pair
from .passage_replay import features
from .record_replay import joined
from .version_replay import collect, offline


def controls(audit, editions):
    for r, groups in audit.requests.items():
        pool, plans = shortlist(r), proposals(r)
        if tuple(pool[0].blocks) != audit.outputs[r][1]:
            raise ValueError("joint control changed")
        for options in sorted({editions.views[g, r].options for g in groups}):
            yield (r, options), select(r, options, plans, pool)["guarded"]


def check(r, base, choices):
    original = base.blocks[:-2] if base.extra else base.blocks[:-1]
    prices = dict(r.independent)
    for name, plan in choices.items():
        quotes = [plan.selected] + ([plan.extra] if plan.extra else [])
        offers = plan.blocks[:-len(quotes)]
        if (any(w not in r.windows for w in quotes)
                or plan.blocks[len(offers):] != [w.quote.render() for w in reversed(quotes)]
                or plan.quote != plan.selected.cost or offers != original
                or (requested(base) & r.prior) - requested(plan)
                or plan.guard != sum(w.cost for w in quotes) + sum(prices[b] for b in offers)
                or plan.guard > r.room or (name in ("equal_cost", "matched_equal") and plan.guard > base.guard)):
            raise ValueError("unpriced quote, invalid retention or budget violation")
        if not name.startswith("matched") and (not base.selected.rows <= plan.selected.rows
                                               or not requested(base) <= requested(plan)):
            raise ValueError("lost protected evidence")


def mentions(plan, options):
    primary = literal(options, plan.selected.quote.body)
    extra = literal(options, plan.extra.quote.body) if plan.extra else set()
    return primary, primary | extra


def posthoc(r, options, base, candidates):
    """Sensitivity checks after observing literal regressions, without seeing answers."""
    before = mentions(base, options)
    for name in ("fixed", "matched", "matched_equal"):
        plan = candidates[name]
        candidates[name + "_stable"] = plan if mentions(plan, options) == before else base
    # Does an additional phrase justify spending more than the original read?
    plan = candidates["matched_stable"]
    terms = set().union(*(features(part) for part in (r.query, *options)))
    old = set().union(*(features(row) for row in requested(base)))
    new = set().union(*(features(row) for row in requested(plan)))
    if not any(isinstance(t, tuple) for t in (terms & new) - old):
        plan = candidates["matched_equal_stable"]
    candidates["phrase_stable"] = plan


def metrics(audit, editions, selected):
    sets, guard = measure(audit, editions, selected)
    sets["joined"] = set(audit.groups)
    sets["both_literal"] = sets["choice_groups"].copy()
    for (g, r), plan in selected.items():
        if not all(joined(plan, d) for d in audit.requests[r][g]):
            sets["joined"].discard(g)
        options = editions.views[g, r].options
        _, hits = mentions(plan, options)
        if hits != editions.answers[g, r]:
            sets["both_literal"].discard(g)
    return sets, guard


def replay(audit, editions, references):
    choices = defaultdict(dict)
    changed = defaultdict(int)
    multi = {g for groups in audit.requests.values() for g, ds in groups.items()
             if any(len(d.primary) > 1 for d in ds)}
    for (r, options), base in references.items():
        candidates = pair(r, options, base)
        check(r, base, candidates)
        posthoc(r, options, base, candidates)
        for name, plan in dict(guarded=base, **candidates).items():
            changed[name] += plan.blocks != base.blocks
            for g in audit.requests[r]:
                if editions.views[g, r].options == options:
                    choices[name][g, r] = plan
    reference = metrics(audit, editions, choices["guarded"])
    base, _ = reference
    result = {}
    for name, views in choices.items():
        if views.keys() != editions.views.keys():
            raise ValueError("incomplete replay")
        sets, guard = reference if name == "guarded" else metrics(audit, editions, views)
        changes = {k: dict(count=len(v), gains=len(v - base[k]), losses=len(base[k] - v))
                   for k, v in sets.items()}
        result[name] = dict(guard=guard, changed=changed[name],
                            multi_joined=len(sets["joined"] & multi), **changes)
    return dict(groups=len(audit.groups), inputs=len(references), results=result)


async def run(args):
    editions = Editions()
    _, audit, _ = await collect(args, observer=editions)
    print(json.dumps(replay(audit, editions, dict(controls(audit, editions))), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    sys.addaudithook(offline)
    asyncio.run(run(parser.parse_args()))
