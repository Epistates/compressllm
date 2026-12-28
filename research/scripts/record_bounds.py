"""Offline recovery of record extents from incomplete or noisy source boundaries."""
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from math import prod
from operator import itemgetter

from .subject_pilot import mentions


@dataclass(frozen=True)
class Index:
    """One explicit subject and field per header, in document order."""
    size: int
    subjects: frozenset[str]
    fields: frozenset[str]
    headers: tuple[tuple[int, str, str], ...]

    @classmethod
    def scan(cls, lines, subjects, fields):
        headers = []
        for i, line in enumerate(lines):
            names, topics = mentions(subjects, line), mentions(fields, line)
            if names and topics:
                if len(names) != 1 or len(topics) != 1:
                    raise ValueError("ambiguous record header")
                headers.append((i, *names, *topics))
        if not headers:
            raise ValueError("missing record headers")
        return cls(len(lines), subjects, fields, tuple(headers))

    def gaps(self):
        return tuple(range(a[0] + 1, b[0] + 1) for a, b in pairwise(self.headers))

    def width(self):
        """Bits sufficient to distinguish every placement between known headers."""
        return (prod(map(len, self.gaps())) - 1).bit_length()

    def pack(self, cuts):
        value = 0
        for gap, cut in zip(self.gaps(), cuts, strict=True):
            value = value * len(gap) + gap.index(cut)
        return value.to_bytes((self.width() + 7) // 8, "big")

    def unpack(self, data):
        if len(data) != (self.width() + 7) // 8:
            raise ValueError("incorrect boundary payload length")
        value = int.from_bytes(data, "big")
        cuts = []
        for gap in reversed(self.gaps()):
            value, offset = divmod(value, len(gap))
            cuts.append(gap[offset])
        if value:
            raise ValueError("invalid boundary payload")
        return tuple(reversed(cuts))

    def resolve(self, context, question, turn, assignment=None):
        names = mentions(self.subjects, context)
        if assignment is not None and assignment.turn is turn:
            if assignment.subject not in self.subjects or (names and assignment.subject not in names):
                return None
            names = {assignment.subject}
        topics = mentions(self.fields, question)
        if len(names) != 1 or len(topics) != 1:
            return None
        matches = [i for i, (_, name, field) in enumerate(self.headers)
                   if name in names and field in topics]
        return matches[0] if len(matches) == 1 else None

    def edges(self, lengths):
        """Layer i contains possible [start, end) line intervals for header i."""
        positions = [i for i, _, _ in self.headers]
        layers = []
        for i, anchor in enumerate(positions):
            left = positions[i - 1] + 1 if i else 0
            right = positions[i + 1] if i + 1 < len(positions) else self.size
            starts = range(max(left, anchor - max(lengths) + 1), anchor + 1) if i else (0,)
            layers.append(tuple((s, s + n) for s in starts for n in lengths
                                if anchor < s + n <= right
                                and (i + 1 < len(positions) or s + n == self.size)))
        return layers


def alternatives(layers, cuts, *, drift=0, parity=None):
    """Intervals lying on complete paths through the document.

    Each internal cut is the next record's first line, or None if erased.
    Bound total absolute displacement of observed cuts. Optionally constrain
    the parity of the sum of original internal cuts. Quote price plays no role.
    """
    if not layers or len(cuts) != len(layers) - 1 or drift < 0 or parity not in (None, 0, 1):
        raise ValueError("invalid boundary observations")
    # State is (line offset, displacement spent, running parity). Merge
    # histories at identical states, retaining their incoming transitions.
    states = {(0, 0, 0)}
    graph = []
    for i, edges in enumerate(layers):
        links = []
        for state in states:
            start, spent, bit = state
            for s, e in edges:
                if s != start:
                    continue
                if i == len(cuts):
                    if parity is not None and parity != bit:
                        continue
                    dest = (e, spent, bit)
                else:
                    cost = spent + (0 if cuts[i] is None else abs(e - cuts[i]))
                    if cost > drift:
                        continue
                    dest = (e, cost, (bit + e) % 2 if parity is not None else 0)
                links.append((state, dest))
        states = {dest for _, dest in links}
        graph.append(links)

    possible = [set() for _ in layers]
    for i in reversed(range(len(graph))):
        previous = set()
        for state, dest in graph[i]:
            if dest in states:
                possible[i].add((state[0], dest[0]))
                previous.add(state)
        states = previous
    return possible


def resolve_span(options, limit=0, lookup=None):
    """Ask about an endpoint only if the target interval remains ambiguous."""
    reads = 0
    while len(options) > 1 and reads < limit:
        # Minimize the largest surviving set of distinct intervals.
        def worst(axis):
            return max(Counter(map(itemgetter(axis), options)).values())

        axis = min((0, 1), key=worst)
        value = lookup(axis)
        reads += 1
        options = {p for p in options if p[axis] == value}
    return (next(iter(options)) if len(options) == 1 else None), reads
