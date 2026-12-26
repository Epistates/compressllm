"""Exact same-session predictions for one unknown unary dependency and literal writes."""
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping


def index(value, limit):
    if type(value) is not int or not 0 <= value < limit:
        raise ValueError("invalid field or value")
    return value


@dataclass(frozen=True)
class Link:
    source: int
    target: int
    samples: Mapping[int, int]


@dataclass(frozen=True)
class State:
    """Base assumes no live rule. Each link is a separate alternative to that history."""

    size: int
    scope: str
    revision: int
    base: tuple[int, ...]
    static: bool
    links: tuple[Link, ...]
    write: tuple[int, int] | None = None

    @classmethod
    def open(cls, size, scope, revision, prior, adopted, *, certified_fixed=False):
        """A trusted one-time or rejected adoption excludes every live link."""
        if type(certified_fixed) is not bool:
            raise ValueError("invalid fixed-effect certificate")
        if type(size) is not int or size < 2 or not isinstance(scope, str) or not scope:
            raise ValueError("invalid domain or scope")
        if type(revision) is not int or revision < 0 or len(prior) != len(adopted) or len(prior) < 2:
            raise ValueError("invalid revision or fields")
        for value in (*prior, *adopted):
            index(value, size)
        changed = [i for i, v in enumerate(adopted) if v != prior[i]]
        if len(changed) > 1:
            raise ValueError("adoption changed more than one field")
        if certified_fixed:
            return cls(size, scope, revision, tuple(adopted), True, ())
        fields = range(len(prior))
        links = tuple(Link(s, t, MappingProxyType({prior[s]: adopted[t]}))
                      for t in changed or fields for s in fields if s != t)
        return cls(size, scope, revision, tuple(adopted), True, links)

    def advance(self, scope, revision, field, value):
        """Consume one ordered write, even when it repeats a visible value."""
        if scope != self.scope or type(revision) is not int or revision != self.revision + 1:
            raise ValueError("foreign or nonconsecutive write")
        base = list(self.base)
        base[index(field, len(base))] = index(value, self.size)
        remaining = tuple(link for link in self.links if link.target != field)
        # An overwritten live rule becomes a static alternative.
        return replace(self, revision=revision, base=tuple(base), write=(field, value),
                       static=self.static or len(remaining) < len(self.links), links=remaining)

    def observe(self, scope, revision, write, field, value):
        """Condition on one trusted field from the exact operation just applied."""
        if (scope != self.scope or type(revision) is not int or revision != self.revision
                or self.write is None or write != self.write or not all(type(x) is int for x in write)):
            raise ValueError("receipt does not match this write")
        same = self.base[index(field, len(self.base))] == index(value, self.size)
        kept = []
        for link in self.links:
            if link.target != field:
                if same:
                    kept.append(link)
                continue
            x = self.base[link.source]
            if x not in link.samples:
                kept.append(replace(link, samples=MappingProxyType({**link.samples, x: value})))
            elif link.samples[x] == value:
                kept.append(link)
        static = self.static and same
        if not kept and not static:
            raise ValueError("contradictory receipt")
        return replace(self, static=static, links=tuple(kept))

    def consensus(self):
        """Return a value per field exactly when every compatible program agrees."""
        result = list(self.base)
        if not self.static:
            # Only observing a divergence can exclude static. This fixes the target.
            link = self.links[0]
            result[link.target] = link.samples.get(self.base[link.source])
        for link in self.links:
            if result[link.target] != link.samples.get(self.base[link.source]):
                result[link.target] = None
        return tuple(result)

    def next_read(self):
        """Ask only for an unresolved field. Prefer one testing the most unseen inputs."""
        values = self.consensus()
        unseen = [0] * len(values)
        for link in self.links:
            unseen[link.target] += self.base[link.source] not in link.samples
        return max((i for i, v in enumerate(values) if v is None), key=unseen.__getitem__, default=None)
