"""Evaluate lexical candidate generation and preservation at fixed read budgets."""
import argparse
import asyncio
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .context_pilot import Editions, measure, shortlist
from .context_search import proposals, select
from .freeform_reads import panel
from .version_replay import collect, offline


def replay(audit, editions):
    chosen = defaultdict(dict)
    work = Counter()
    for r, groups in audit.requests.items():
        pool = shortlist(r)
        if tuple(pool[0].blocks) != audit.outputs[r][1]:
            raise ValueError("joint selection differs from native replay")
        plans = proposals(r)
        work.update(stems=1, windows=len(plans), shortlisted=len(pool))
        seen = {}
        for g in groups:
            key = g, r
            context = editions.views[key].options
            if context not in seen:
                seen[context] = select(r, context, plans, pool)
            for name, plan in seen[context].items():
                chosen[name][key] = plan
        work.update(requests=len(seen))

    baseline = measure(audit, editions, chosen["joint"])[0]
    previous = measure(audit, editions, chosen["shortlist"])[0]
    lost = baseline["intact"] - previous["intact"]
    counts = {}
    for name, choices in chosen.items():
        sets, guard = measure(audit, editions, choices)
        kept = sets["intact"]
        counts[name] = dict(guard=guard, **{k: len(v) for k, v in sets.items()},
                            gains=len(kept - baseline["intact"]), losses=len(baseline["intact"] - kept),
                            clean_losses=len(baseline["clean"] - sets["clean"]),
                            recovered=len(kept & lost), lost_vs_shortlist=len(previous["intact"] - kept),
                            by_panel=Counter(audit.panels[g] for g in kept))
    return dict(groups=len(audit.groups), work=work, counts=counts)


async def run(args):
    result = dict(freeform=panel(args.runner))
    if args.library:
        editions = Editions()
        _, audit, _ = await collect(args, observer=editions)
        result["development"] = replay(audit, editions)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, help="include cached Practice 26–29 replay")
    parser.add_argument("--runner", required=True, type=Path)
    sys.addaudithook(offline)
    asyncio.run(run(parser.parse_args()))
