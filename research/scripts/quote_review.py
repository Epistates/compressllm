"""Offline check of saved list transitions against independent source references."""
import asyncio
import re
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .continuity import REVIEW
from .gap_replay import indexed, load_writers, offline, replay
from .quote_memory import apply, resolve
from .quote_study import POSITIONS, cases, shortlist, stream
from .refit import unpack


@dataclass(frozen=True)
class Candidate:
    source: str
    number: int
    text: str
    kind: str
    arg: int | str

    def position(self, row):
        return resolve(row.quotes, self.kind, self.arg)


def mentions(line, term):
    return re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", line, re.I) is not None


def references(line, row):
    """What would this phrase select if adopted? Never decide adoption here."""
    for index, word in enumerate(POSITIONS, 1):
        if mentions(line, word + " quote"):
            yield "position", index
    if mentions(line, "recommended"):
        for q in row.quotes:
            if mentions(line, q.owner):
                yield "owner", q.owner
    if mentions(line, "cheaper") or mentions(line, "cheapest"):
        for region in sorted({q.region for q in row.quotes}):
            if mentions(line, region + "-hosted"):
                yield "region", region
    if mentions(line, "cheapest quote"):
        yield "min", ""
    if mentions(line, "most expensive quote"):
        yield "max", ""
    if mentions(line, "park it"):
        yield "park", ""


def scan(lists, cycle, turns):
    """Maintain the original list independently of whether the writer returned a PICK."""
    hits = {topic: [] for topic in lists}
    counts = Counter()
    for j, turn in enumerate(turns):
        if turn.role not in ("user", "tool"):
            continue
        source = f"{turn.role[0]}{cycle}.{j}"
        lines = turn.content.splitlines()
        if "/year" in turn.content:
            project, row = shortlist(lines, source)
            if row.topic in lists or any(p != project for p, _ in lists.values()):
                raise ValueError("duplicate or cross-project shortlist")
            lists[row.topic] = project, row
            hits[row.topic] = []
            continue
        for k, line in enumerate(lines):
            for topic, (_, row) in lists.items():
                if mentions(line, topic):
                    counts["topic_lines"] += 1
                    for op, arg in references(line, row):
                        hits[topic].append(Candidate(source, k, line, op, arg))
                        counts["candidates"] += 1
    return hits, counts


def stored(text, lists):
    """Inspect the topic and offers before using a position in the saved artifact."""
    import ordered_choices

    decoded = {}
    for record in unpack(text):
        if record.tag != "OPTIONS":
            continue
        choice = ordered_choices.read_choice(record.body)
        topic, = [t for t in lists if t.casefold() == choice.topic.casefold()]
        _, row = lists[topic]
        items = tuple(f"{q.vendor} — ${q.price:,}/year @{q.region} by {q.owner}" for q in row.quotes)
        if topic in decoded or choice.items != items:
            raise ValueError("invalid original order")
        decoded[topic] = choice.pick
    return decoded


def review(row, hits, previous, current):
    """Given one indexed topic, flag disputed, unsupported or missing state."""
    if current is None:
        return "missing"
    if not hits:
        return "unsupported" if current != previous else ""
    if len(hits) != 1 or hits[0].position(row) != current:
        return "disputed"
    return ""


def pending(open_reviews, hits, flags):
    """Silence after a disputed change does not settle the dispute."""
    return {topic for topic, flag in flags.items()
            if flag or (topic in open_reviews and not hits[topic])}


def audit(case, frames, count):
    events = stream(case)
    scope, truth = next(events)
    lists, previous, failed, stats = {}, {}, set(), Counter()
    open_reviews = set()
    for i, (cycle, (prompt, _, visible)) in enumerate(zip(case.cycles, frames, strict=True)):
        hits, counts = scan(lists, i, cycle.turns)
        stats.update(counts)
        current = stored(visible, lists)
        flags = {topic: review(row, hits[topic], previous.get(topic), current.get(topic))
                 for topic, (_, row) in lists.items()}
        open_reviews = pending(open_reviews, hits, flags)
        stats["held"] += len(open_reviews)
        # Only the following scoring pass sees the reference trajectory.
        if i:
            truth = apply(scope, truth, next(events))
        if set(lists) != {r.topic for r in truth}:
            raise ValueError("incomplete inventory")
        for row in truth:
            topic = row.topic
            reason = flags[topic]
            bad = current.get(topic) != row.pick
            stats["held_bad"] += bad and topic in open_reviews
            first = bad and topic not in failed
            if bad:
                failed.add(topic)
            stats.update(states=1, bad=bad, first=first, flagged=bool(reason),
                         caught=bad and bool(reason), caught_first=first and bool(reason))
            if reason:
                stats[reason] += 1
            if row.decision[1:].split(".")[0] != str(i):
                continue
            source = row.decision[0]
            exact = [c for c in hits[topic] if c.source == row.decision and c.position(row) == row.pick]
            stats["events"] += 1
            stats["recovered"] += len(exact) == 1
            stats["event_miss"] += bad
            stats["event_caught"] += bad and bool(reason)
            if len(exact) == 1:
                candidate, = exact
                stats["quote_tokens"] += count(f"{candidate.source}.{candidate.number} {candidate.text}\n")
                if indexed(candidate.text, prompt):
                    stats[source + "_indexed"] += 1
                    stats[source + "_indexed_miss"] += bad
        previous = current
    return stats


async def run():
    panel = list(cases())
    from compactbench.tokens import count_tokens

    with tempfile.TemporaryDirectory() as root:
        trace, writers = load_writers(Path(root), include_spend=True)
        for method in REVIEW:
            stats = Counter()
            for history, case in enumerate(panel, 26):
                frames = await replay(case, history, method, writers[method], trace())
                stats.update(audit(case, frames, count_tokens))
            print(method, dict(stats))


if __name__ == "__main__":
    sys.addaudithook(offline)
    asyncio.run(run())
