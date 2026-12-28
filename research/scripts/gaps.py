"""Offline evidence audit on already reviewed Practice 26–29 gaps."""
import argparse
import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .continuity import PANEL, panel, trajectory

METHODS = ("opening", "schema", "grouped", "template")
LABELS = Path(__file__).with_suffix(".tsv")


@dataclass(frozen=True)
class Link:
    draft: int
    visible: int
    kind: str

    @classmethod
    def parse(cls, text):
        if text == "-":
            return cls(0, 0, "")
        match = re.fullmatch(r"([?!]?)(\d+)/(\d+)", text)
        if not match or not (int(match[2]) or int(match[3])):
            raise ValueError("invalid line citation")
        return cls(int(match[2]), int(match[3]), match[1])

    def supports(self, relaxed=False, *, draft=False):
        line = self.draft if draft else self.visible
        return bool(line) and (not self.kind or relaxed and self.kind == "?")


@dataclass(frozen=True)
class Review:
    history: int
    cycle: int
    item: str
    version: int
    family: str
    sources: tuple[tuple[str, ...], ...]
    links: dict[str, tuple[Link, ...]]


def gaps(rows):
    """Select from existing annotations before using any reader outcomes."""
    supported = set()
    for r in rows:
        if not r.drafts:
            continue
        version = r.history, r.key, r.version
        if all("1" in part for part in zip(*r.drafts, strict=True)):
            supported.add(version)
        if version not in supported:
            yield r


def reviews(data, path=LABELS):
    with path.open() as f:
        lines = csv.reader(f, delimiter="\t")
        if next(lines) != ["history", "cycle", "item", "sources", *METHODS]:
            raise ValueError("different review order")
        for r, line in zip(gaps(trajectory(data, ())), lines, strict=True):
            h, i, item, raw, *cells = line
            if (int(h), int(i), item) != (r.history, r.cycle, r.key):
                raise ValueError("different gap schedule")
            sources = tuple(tuple(part.split("+")) for part in raw.split(","))
            if any(not re.fullmatch(r"[0-9]+\.[1-9][0-9]*", ref) for part in sources for ref in part):
                raise ValueError("invalid source citation")
            links = {m: tuple(map(Link.parse, cell.split(",")))
                     for m, cell in zip(METHODS, cells, strict=True)}
            if len(sources) != len(r.drafts[0]) or any(len(v) != len(sources) for v in links.values()):
                raise ValueError("wrong number of parts")
            yield Review(r.history, r.cycle, r.key, r.version, r.family, sources, links)


def score(labels, data, relaxed=False):
    counts = Counter()
    versions = set()
    by_method = {m: Counter() for m in METHODS}
    for review, row in zip(labels, gaps(trajectory(data, METHODS)), strict=True):
        if (review.history, review.cycle, review.item, review.version) != (
                row.history, row.cycle, row.key, row.version):
            raise ValueError("review and outcomes do not align")
        supported = set()
        for method, parts in review.links.items():
            if all(p.supports(relaxed) for p in parts):
                supported.add(method)
            c = by_method[method]
            c["draft"] += all(p.supports(relaxed, draft=True) for p in parts)
            c["visible"] += method in supported
            c["correct_visible"] += method in supported and method in row.wins
            c["correct_other"] += method not in supported and method in row.wins
            c["carried"] += method in supported and any(not p.draft for p in parts)
            c["contradiction"] += any(p.kind == "!" for p in parts)
        version = review.history, review.item, review.version
        for key, event in (("all", True), ("supported", supported), ("correct", row.wins),
                           ("correct_supported", supported & row.wins),
                           ("correct_other_only", row.wins and not (supported & row.wins)),
                           ("no_support_no_win", not supported and not row.wins),
                           ("supported_no_win", supported and not row.wins)):
            if event:
                counts[key] += 1
                versions.add((key, version))
    return counts, Counter(k for k, _ in versions), by_method


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-local", action="store_true")
    mode.add_argument("--review", action="store_true", help="replay evidence without reader grades")
    args = parser.parse_args()
    data = list(panel(PANEL.read_text()))
    labels = list(reviews(data))
    if args.review or args.verify_local:
        from .gap_replay import verify
        verify(labels, args.review)
        if args.review:
            return
    for relaxed in (False, True):
        counts, versions, methods = score(labels, data, relaxed)
        print("relaxed" if relaxed else "strict", dict(counts), "versions", dict(sorted(versions.items())))
        for method, results in methods.items():
            print(method, dict(results))


if __name__ == "__main__":
    main()
