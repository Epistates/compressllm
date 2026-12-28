"""Offline audit of scoped reports, conditional replacements and later amendments."""
import asyncio
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from . import quote_gate, quote_transfer
from .continuity import REVIEW
from .gap_replay import load_writers, offline, replay
from .quote_chain import Chain, advance, capture, render
from .quote_review import Candidate, references
from .quote_memory import apply
from .quote_replay import background
from .quote_study import cases, stream
from .refit import unpack


@dataclass(frozen=True)
class Event:
    address: tuple[str, int]
    reported: bool
    predecessor: int
    position: int
    outcome: tuple


def annotations(case):
    """Grader only. Recover positions independently from the Practice event stream."""
    events = stream(case)
    scope, rows = next(events)
    paths = {r.topic: [] for r in rows}
    for i, cycle in enumerate(case.cycles):
        if i:
            rows = apply(scope, rows, next(events))
        for row in rows:
            if not row.decision.startswith((f"u{i}.", f"t{i}.")):
                continue
            turn = cycle.turns[int(row.decision.split(".")[1])]
            lines = turn.content.splitlines()
            k, = (n for n, line in enumerate(lines) if row.topic in line and
                  line.lstrip("-* ").startswith(("For ", "Change on ", "Let's not pick ")))
            path = paths[row.topic]
            old = path[-1].position if path else 0
            if old and f"drop {row.quotes[old-1].vendor} and go with" not in lines[k]:
                raise ValueError("unexpected replacement target")
            path.append(Event((row.decision, k), turn.role == "tool" or len(lines) > 1,
                              old, row.pick, (row.outcome(), k)))
        yield {topic: tuple(path) for topic, path in paths.items()}


def replay_path(path, facts, guarded):
    current = None
    for event in path:
        if event.reported and not facts[event.address]:
            continue
        if guarded and event.predecessor and (not current or current.position != event.predecessor):
            continue
        current = event
    return current.outcome if current else None


def review_cost(chain, guarded, weights):
    """Exact minimum total binary confirmations over equiprobable assignments."""
    addresses = [s.address for s in chain.steps if s.reported]

    @lru_cache(None)
    def solve(values):
        facts = dict(zip(addresses, values, strict=True))
        if len(chain.outcomes(facts, guarded=guarded)) == 1:
            return 0, 0, 0
        costs = []
        for i, value in enumerate(values):
            if value is None:
                branches = [solve(values[:i] + (v,) + values[i+1:]) for v in (False, True)]
                costs.append(tuple(weights[addresses[i]] * (1 << values.count(None)) + a + b
                                   for a, b in zip(*branches, strict=True)))
        return costs[0][0], costs[-1][1], min(c[2] for c in costs)

    return solve((None,) * len(addresses))


def compare(chains, paths, results, costs):
    if {c.row.topic for c in chains} != paths.keys():
        raise ValueError("incomplete topic set")
    addresses = [e.address for path in paths.values() for e in path if e.reported]
    if len(set(addresses)) != len(addresses):
        raise ValueError("expected independent report occurrences")
    stats = results["panel"]
    stats.update(frames=1, reports=len(addresses), topics=len(chains))
    stats["peak"] = max(stats["peak"], len(addresses))
    complete = list(product((False, True), repeat=len(addresses)))
    for guarded in (False, True):
        tally = results["guard" if guarded else "replace"]
        for chain in chains:
            path = paths[chain.row.topic]
            if [s.address for s in chain.steps] != [e.address for e in path]:
                raise ValueError("missed or extra event")
            scale = 1 << (len(addresses) - sum(s.reported for s in chain.steps))
            tally.update(fixed=len(chain.outcomes({}, guarded=guarded)) == 1)
            for unit, prices in (("", dict.fromkeys(addresses, 1)), ("tokens_", costs)):
                oldest, newest, optimal = review_cost(chain, guarded, prices)
                tally[unit + "oldest"] += oldest * scale
                tally[unit + "newest"] += newest * scale
                tally[unit + "optimal"] += optimal * scale
        tally.update(ask_all=len(complete) * len(addresses),
                     tokens_all=len(complete) * sum(costs[a] for a in addresses))
        reference = {}
        for bits in complete:
            facts = dict(zip(addresses, bits, strict=True))
            expected = tuple(replay_path(path, facts, guarded) for path in paths.values())
            reference[bits] = expected
            latest = tuple(replay_path(path[-1:], facts, False) for path in paths.values())
            eager = tuple(path[-1].outcome for path in paths.values())
            tally.update(worlds=1, eager=eager == expected, latest=latest == expected)
            if guarded:
                rebased = tuple(replay_path(p, facts, False) for p in paths.values())
                tally.update(divergent=rebased != expected,
                             changed_topics=sum(a != b for a, b in zip(rebased, expected, strict=True)))
        # Enumerate all compatible fully resolved histories only in the grader.
        for values in product((False, True, None), repeat=len(addresses)):
            facts = dict(zip(addresses, values, strict=True))
            possible = [out for bits, out in reference.items()
                        if all(x is None or x == b for x, b in zip(values, bits, strict=True))]
            wanted = {topic: set(column) for topic, column in
                      zip(paths, zip(*possible, strict=True), strict=True)}
            actual = {c.row.topic: c.outcomes(facts, guarded=guarded) for c in chains}
            if wanted != actual:
                raise ValueError("lost an outcome or invented an attribution")
            tally.update(checks=1, partial=None in values, settled=all(len(s) == 1 for s in actual.values()))


def source_turn(case, step):
    i, j = map(int, step.source[1:].split("."))
    return case.cycles[i].turns[j]


def audit_sources(panel):
    examples = quote_gate.panel()
    replies = quote_transfer.load(quote_gate, examples, "gate")
    stats = Counter()
    for name, trial in examples.items():
        if trial.family == "document" and trial.condition == "original":
            stats[replies[name]["decision"]] += 1
    for case in panel:
        text = ""
        for i, cycle in enumerate(case.cycles):
            scope, chains = advance(text, i, cycle.turns)
            text = render(scope, chains)
        for chain in chains:
            for i, clause in enumerate(chain.steps):
                stats[clause.carrier] += 1
                if clause.source.startswith("t"):
                    turn = source_turn(case, clause)
                    stats["vote_word"] += any(w in turn.content.lower() for w in ("board ", "voted", "approved"))
                    # The same focal line can sit in documents with opposite rulings.
                    # Preserve its number. Append the qualification elsewhere.
                    line = turn.content.splitlines()[clause.line]
                    (op, arg), = references(line, chain.row)
                    hit = Candidate(clause.source, clause.line, line, op, arg)
                    for ruling in ("approved", "rejected"):
                        extra = f"\nThe board {ruling} the vendor change on line {clause.line}."
                        amended = SimpleNamespace(role=turn.role, content=turn.content + extra)
                        stats["same_" + ruling] += capture(scope, chain.row, hit, amended) == clause
                    if i + 1 < len(chain.steps):
                        successor = chain.steps[i+1]
                        stats["named_by_" + successor.carrier] += successor.old == clause.pick
                    else:
                        stats["no_successor"] += 1
    print("sources", dict(stats))


async def run():
    panel = list(cases())
    from compactbench.tokens import count_tokens

    audit_sources(panel)
    results = {name: Counter() for name in ("panel", "replace", "guard", "literal", "encoded")}
    with tempfile.TemporaryDirectory() as root:
        trace, writers = load_writers(Path(root), include_spend=True)
        for h, case in enumerate(panel, 26):
            frames = [await replay(case, h, method, writers[method], trace()) for method in REVIEW]
            previous = ""
            for i, (cycle, paths) in enumerate(zip(case.cycles, annotations(case), strict=True)):
                scope, chains = advance(previous, i, cycle.turns)
                previous = render(scope, chains)
                decoded = [Chain.parse(line) for line in previous.splitlines()[1:]]
                if decoded != chains:
                    raise ValueError("lossy clause encoding")
                costs = {s.address: count_tokens(source_turn(case, s).content)
                         for chain in decoded for s in chain.steps if s.reported}
                compare(decoded, paths, results, costs)
                for writer in frames:
                    rows = [r for r in unpack(writer[i][2]) if r.tag != "OPTIONS"]
                    block = background(rows, count_tokens)
                    for name, body in (("literal", render(scope, chains, literal=True)), ("encoded", previous)):
                        size = count_tokens(block + body)
                        stats = results[name]
                        stats.update(fit=size <= 1024, frames=1, tokens=size)
                        stats["peak"] = max(stats["peak"], size)
                        stats["choice_peak"] = max(stats["choice_peak"], count_tokens(body))
    for key, stats in results.items():
        print(key, dict(stats))


if __name__ == "__main__":
    sys.addaudithook(offline)
    asyncio.run(run())
