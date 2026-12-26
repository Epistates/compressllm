"""Causal, bounded retries for the offline source review experiments."""
import asyncio
import json
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from zlib import crc32

from .continuity import local_suite
from .field_trace import study
from .gap_replay import load_writers, offline
from .reinspection import panel, prefixes
from .review_packet import pack
from .review_trace import Audit
from .survivors import fixtures, score, simulate

POLICIES = ("rotate", "quarter", "fixed", "target", "mixed")
ADAPTIVE = ("target", "mixed")
CAPS = (1024, 4096)
# Two bits per occurrence in an immutable host inventory.
NEW, READ, FLAGGED, DONE = range(4)


@dataclass(frozen=True)
class Inspection:
    # Keep duplicates when one source reaches both passes.
    keys: tuple
    tokens: int
    warnings: int


class Reviewer:
    """One history, two sequential packets per update, at most two reads per row."""

    def __init__(self, policy, cap):
        if policy not in POLICIES or cap <= 0 or cap % 2:
            raise ValueError("invalid review policy or allowance")
        self.policy = policy
        self.limit = cap // 2
        self.state = {}

    def packed(self):
        """Counter payload only. Requires the same ordered eligible archive."""
        data = bytearray((len(self.state) + 3) // 4)
        for i, key in enumerate(sorted(self.state)):
            data[i // 4] |= self.state[key] << (2 * (i % 4))
        return bytes(data)

    def packet(self, order, sizes, feedback):
        # Reserve a bounded share for warnings. Fixed and mixed also retry
        # unflagged lines to cover silent omissions. Never charge a row twice
        # inside one packet.
        adaptive = self.policy in ADAPTIVE
        retry = set()
        if adaptive:
            retry = pack((k for k in order if self.state[k] == FLAGGED), sizes, self.limit // 2)
        used = sum(sizes[k] for k in retry)
        if self.policy in ("fixed", "quarter", "mixed"):
            floor = self.limit // (2 if self.policy == "fixed" else 4)
            if floor > used:
                retry.update(pack((k for k in order if self.state[k] == READ), sizes, floor - used))
            used = sum(sizes[k] for k in retry)
        # Model one output token per first-read verdict, including negatives.
        fresh = set()
        for k in order:
            if self.state[k] != NEW:
                continue
            price = sizes[k] + int(adaptive)
            if used + price <= self.limit:
                fresh.add(k)
                used += price
        flags = frozenset(feedback(tuple(sorted(fresh)))) if adaptive and fresh else frozenset()
        if not flags <= fresh:
            raise ValueError("warning outside the first reads of this packet")
        for k in fresh:
            self.state[k] = FLAGGED if k in flags else READ
        for k in retry:
            self.state[k] = DONE
        return Inspection(tuple(sorted(fresh | retry)), used, len(flags))

    def update(self, order, sizes, feedback):
        inventory = set(order)
        if len(inventory) != len(order) or not inventory.issuperset(self.state):
            raise ValueError("expected distinct rows in a growing inventory")
        if any(sizes[k] <= 0 for k in order):
            raise ValueError("expected positive row costs")
        for k in order:
            self.state.setdefault(k, NEW)
        a = self.packet(order, sizes, feedback)
        b = self.packet(order, sizes, feedback)
        return Inspection(a.keys + b.keys, a.tokens + b.tokens, a.warnings + b.warnings)


def opening_scores(audit):
    """Two cached opening drafts saw the same history with no prior handoff."""
    counts = defaultdict(Counter)
    for (h, key, base, writer), (trail, first) in audit.openings.items():
        if writer != "grounded":
            continue
        other, second = audit.openings[h, key, base, "windowed"]
        if trail != other:
            raise ValueError("different source chains for the same part")
        a, b = (audit.citations[h, 0, name] for name in ("grounded", "windowed"))
        state = ("missing_both", "missing_one", "both_supported")[first + second]
        counts[state].update(parts=1, either=bool(trail & (a | b)),
                             disagree=bool(trail & (a ^ b)))
    linked = defaultdict(dict)
    for (h, cycle, writer), keys in audit.citations.items():
        if cycle == 0 and writer in ("grounded", "windowed"):
            linked[h][writer] = len(keys)
    return dict(counts, linked_lines=linked)


def history_scores(audit, histories, count):
    """Archived citations are a possible signal, never a verdict or a gold label."""
    result = defaultdict(Counter)
    for h, segments in histories:
        readers = {}
        for i, (orders, sizes) in enumerate(prefixes(segments[:-1], count)):
            a, b = (audit.citations[h, i, name] for name in ("grounded", "windowed"))
            signals = {"either": a | b, "disagree": a ^ b, "uncited": set(sizes) - (a | b)}
            for order_name, order in orders.items():
                for cap in CAPS:
                    for policy in POLICIES:
                        for signal in (signals if policy in ADAPTIVE else ("none",)):
                            key = f"{order_name}-{cap}-{policy}-{signal}"
                            if i == 0:
                                readers[key] = Reviewer(policy, cap)
                            reader = readers[key]
                            batch = reader.update(order, sizes, signals.get(signal, set()).intersection)
                            stats = result[key]
                            stats.update(tokens=batch.tokens, warnings=batch.warnings)
                            stats["peak_bytes"] = max(stats["peak_bytes"], len(reader.packed()))
                            retained = sum(sizes[k] for k, state in reader.state.items() if state != NEW)
                            stats["peak_retained_tokens"] = max(stats["peak_retained_tokens"], retained)
                            for event, (trail, refresh) in audit.changes.items():
                                if event[1] != h or event[-1] != i + 1:
                                    continue
                                covered = all(reader.state[k] != NEW for k in trail)
                                stats.update(changes=1, complete=covered)
                                if event in audit.runs:
                                    stats.update(gaps=1, full=covered,
                                                 refresh=all(reader.state[k] != NEW for k in refresh),
                                                 repeated=all(reader.state[k] == DONE for k in refresh))
    return result


def warnings(keys, survivor, signal):
    """Fault injection after delivery. Add deterministic unrelated alarms by address."""
    flagged = set()
    if signal in ("noisy", "distracted"):
        flagged.update(k for k in keys if k != survivor and crc32(str(k).encode()) % 8 == 0)
    if signal in ("warned", "noisy") and survivor in keys:
        flagged.add(survivor)
    return flagged


def evaluate(paths, survivor, sibling, updates, fault, stats):
    results = [simulate(survivor, sibling, active, updates, side, fault)
               for active, side in zip((True, False), paths, strict=True)]
    score(results, fault, stats)


def pair_plans(plans, rank, cap, policy, feedback):
    paths = []
    for plan in plans:
        reviewer = Reviewer(policy, cap)
        paths.append([reviewer.update(orders[rank], sizes, feedback) for orders, sizes in plan])
    return paths


def paired_scores(histories, count, mode):
    result = defaultdict(lambda: defaultdict(Counter))
    for survivor, sibling, updates, worlds in fixtures(histories, count, mode=mode):
        plans = [list(prefixes(world[:-1], count)) for world in worlds]
        grade = partial(evaluate, survivor=survivor, sibling=sibling, updates=updates)
        for rank in ("plain", "anchor"):
            for cap in CAPS:
                for policy in POLICIES:
                    stats = result[f"{rank}-{cap}-{policy}"]
                    runs = {}
                    for signal in ("silent", "warned", "distracted", "noisy"):
                        feedback = partial(warnings, survivor=survivor, signal=signal)
                        if policy in ADAPTIVE or signal == "silent":
                            paths = pair_plans(plans, rank, cap, policy, feedback)
                        else:
                            paths = runs["silent"]
                        if mode == "balanced" and paths[0] != paths[1]:
                            raise ValueError("unmatched control")
                        runs[signal] = paths
                        for batches in paths:
                            stats[signal].update(tokens=sum(b.tokens for b in batches),
                                                 warnings=sum(b.warnings for b in batches))
                        grade(paths, fault="miss_review", stats=stats[signal])
                    grade(runs["silent"], fault=None, stats=stats["clean"])
                    grade(runs["silent"], fault="miss_edit", stats=stats["miss_edit"])
                    grade(runs["distracted"], fault=None, stats=stats["false_alarm"])
                    # Same unrelated alarms. Vary whether each side independently
                    # signals its omission without borrowing the other side's result.
                    for i in (0, 1):
                        mixed = runs["distracted"].copy()
                        mixed[i] = runs["noisy"][i]
                        grade(mixed, fault="miss_review", stats=stats["one_side"])
    return result


def main():
    sys.addaudithook(offline)
    suite = local_suite()
    from compactbench.tokens import count_tokens

    count = lru_cache(maxsize=16384)(count_tokens)
    audit = Audit()
    with tempfile.TemporaryDirectory() as tmp:
        asyncio.run(study(suite, *load_writers(Path(tmp), include_spend=True), audit=audit))
        histories = list(panel())
        report = {"history": history_scores(audit, histories, count), "openings": opening_scores(audit)}
        for mode in ("original", "balanced", "project"):
            report[mode] = paired_scores(histories, count, mode)
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
