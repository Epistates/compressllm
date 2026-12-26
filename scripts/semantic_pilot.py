"""Small development-only test of frozen semantic signals for cited passage selection."""
import argparse
import asyncio
import json
import sys
from pathlib import Path

from .passage_replay import coverage
from .revision_quotes import choose, joint_choice
from .roll_replay import retained
from .version_replay import collect, offline


def candidates(r, cosine, logits):
    base = choose(r.query, r.windows, 0, r.room)
    rows = sorted(set().union(*(w.rows for w in r.windows)) - {""})
    lex = coverage(r.query, set(rows), set())
    sparse = sorted(rows, key=lambda row: -lex({row}))
    dense = sorted(rows, key=lambda row: -cosine[r.query, row])

    def best(lines):
        return max(lines, key=lambda row: logits[r.query, row])

    cache = {}

    def select(anchor=None, guard=False):
        if (anchor, guard) not in cache:
            cache[anchor, guard] = joint_choice(r.query, base, r.room, r.prior, r.independent,
                                               anchor=anchor, protect=guard)
        return cache[anchor, guard]

    hybrid = best(dense[:4])
    options = dict(joint=select(), guarded=select(guard=True), lex_line=select(sparse[0]),
                   gemma=select(dense[0]), ettin=select(best(rows)), hybrid=select(hybrid),
                   guard_hybrid=select(hybrid, True))
    pools = {name: [select()] + [select(row) for row in lines[:4]]
             for name, lines in (("gemma_windows", dense), ("lex_windows", sparse))}
    unique = {tuple(v.blocks): v for pool in pools.values() for v in pool}
    pools["lex_eight"] = pools["lex_windows"] + [select(row) for row in sparse[4:8]]
    # Spend four more anchors on the highest ranked lines still missing
    # from every proposed primary. The grader alone uses these two controls.
    diverse = pools["lex_windows"].copy()
    for row in sparse[4:]:
        if len(diverse) == 9:
            break
        if all(row not in v.selected.rows for v in diverse):
            diverse.append(select(row))
    pools["lex_diverse"] = diverse
    return options, pools, list(unique.values())


def evaluate(audit, folds, scores):
    from .semantic_grade import report

    cosine, logits, rerank = scores
    plans = {r: candidates(r, cosine, logits) for r in audit.requests}
    pairs = {(r.query, v.selected.quote.body) for r, (_, _, pool) in plans.items() for v in pool}
    windows = rerank(pairs)
    return report(audit, folds, plans, cosine, logits, windows)


async def run(args):
    from .semantic_scores import score_lines

    _, audit, histories = await collect(args)
    folds = {}
    pairs = set()
    for histories_by_writer in histories.values():
        for fold, history in enumerate(histories_by_writer):
            for draft, targets in history:
                for target in targets:
                    query = target.question
                    if folds.setdefault(query, fold) != fold:
                        raise ValueError("question spans multiple histories")
                    pairs.update((query, row) for row in retained([draft]) if row)
    scores = score_lines(args.models, pairs)
    print(json.dumps(evaluate(audit, folds, scores), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "runner", "models"):
        parser.add_argument("--" + name, required=True, type=Path)
    sys.addaudithook(offline)
    asyncio.run(run(parser.parse_args()))
