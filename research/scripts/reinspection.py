"""Compare bounded reinspection schedules against frozen Practice 26–29 gaps."""
import asyncio
import json
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .continuity import REVIEW, local_suite
from .field_trace import study
from .gap_replay import load_writers, offline
from .review_packet import anchor, pack, prose, rank
from .review_trace import Audit
from .turn_evidence import cases


@dataclass(frozen=True)
class Batch:
    keys: frozenset
    tokens: int


def choose(order, sizes, visits, cap, policy):
    if policy == "top":
        return pack(order, sizes, cap)
    if policy in ("rotate", "twice"):
        passes = 1 if policy == "rotate" else 2
        return pack(sorted(order, key=lambda k: visits[k] // passes), sizes, cap)
    fraction = {"quarter": 4, "half": 2}[policy]
    # Retry once, without feedback about what the reviewer missed. Give unused
    # space back to the least-visited queue, including on the opening pass.
    retry = pack((k for k in order if visits[k] == 1), sizes, cap // fraction)
    left = cap - sum(sizes[k] for k in retry)
    rest = sorted((k for k in order if k not in retry), key=visits.__getitem__)
    return retry | pack(rest, sizes, left)


def prefixes(segments, count):
    """Price and rank only the source prefix available before each update."""
    history, sizes = [], {}
    for incoming in segments:
        if not history:
            name = anchor(incoming)
        for row in incoming:
            if history and row.key <= history[-1].key:
                raise ValueError("non-monotone occurrence")
            history.append(row)
            sizes[row.key] = count(row.encode() + "\n")
        _, orders = rank(history, name)
        yield orders, sizes.copy()


def schedule(segments, count, caps=(1024, 4096)):
    """Pick quotes for the *next* update. No draft, probes, labels or later turns."""
    visits = defaultdict(Counter)
    for orders, sizes in prefixes(segments, count):
        batches = {}
        for order_name, order in orders.items():
            for cap in caps:
                for group in ("top", "rotate", "twice", "quarter", "half"):
                    policy = f"{order_name}-{cap}-{group}"
                    times = visits[policy]
                    keys = frozenset(choose(order, sizes, times, cap, group))
                    times.update(keys)
                    batches[policy] = Batch(keys, sum(sizes[k] for k in keys))
        yield batches


def panel():
    """Only previously audited histories. Preserve actual roles, tool names and positions."""
    for h, case in cases():
        yield h, [tuple(prose(c.turns)) for c in case.cycles]


def compare(audit, histories, count):
    """Measure single-batch availability separately from retained past reads."""
    result = defaultdict(Counter)
    for h, segments in histories:
        visits = defaultdict(Counter)
        previous = {}
        sizes = {r.key: count(r.encode() + "\n") for segment in segments for r in segment}
        for cycle, batches in enumerate(schedule(segments[:-1], count), 1):
            for policy, batch in batches.items():
                stats, seen = result[policy], visits[policy]
                stats.update(tokens=batch.tokens, reads=len(batch.keys),
                             repeats=sum(k in seen for k in batch.keys))
                seen.update(batch.keys)
                recent = batch.keys | previous.get(policy, frozenset())
                previous[policy] = batch.keys
                stats["peak"] = max(stats["peak"], sum(sizes[k] for k in seen))
                for event, (trail, refresh) in audit.changes.items():
                    if event[1] != h or event[-1] != cycle:
                        continue
                    stats.update(changes=1, last_all=trail <= batch.keys,
                                 ever_all=all(seen[k] for k in trail))
                    if event not in audit.runs:
                        continue
                    stats.update(gaps=1, last=refresh <= batch.keys,
                                 recent=refresh <= recent,
                                 ever=all(seen[k] for k in refresh),
                                 twice=all(seen[k] >= 2 for k in refresh),
                                 complete=all(seen[k] for k in trail))
    reference = audit.report()["supplements"]
    for name, stats in result.items():
        order, cap, mechanism = name.split("-")
        if mechanism == "top":
            prior = reference[f"{order}-{cap}"]
            if (stats["last"], stats["last_all"], len(REVIEW) * stats["tokens"]) != (
                    prior["refresh"], prior["all"], prior["extra"]):
                raise ValueError("prior replay mismatch")
    return result


def main():
    sys.addaudithook(offline)
    suite = local_suite()
    from compactbench.tokens import count_tokens

    audit = Audit()
    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(study(suite, *load_writers(Path(tmp), include_spend=True), audit=audit))
        histories = list(panel())
        count = lru_cache(maxsize=16384)(count_tokens)
        results = compare(audit, histories, count)
        print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
