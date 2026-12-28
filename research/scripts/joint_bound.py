"""Grader-only bounds for choosing both cited passages under a shared prompt cap."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

from .revision_quotes import Window, coverage_ties, minimum_supplement


@dataclass(frozen=True)
class Request:
    """The selector's input. No review key, run ID, source-order flag or answer."""
    query: str
    edition: str
    room: int
    prior: frozenset[str]
    windows: tuple[Window, ...]
    independent: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Demand:
    primary: frozenset[str]
    other: frozenset[str] = frozenset()
    adjacent: frozenset[str] = frozenset()
    opposing: frozenset[str] = frozenset()


def feasible(request, demands, mode):
    """A shared action must meet the union of the requested groups' obligations."""
    need = frozenset().union(*(d.primary for d in demands))
    opposing = frozenset().union(*(d.opposing for d in demands))
    other = frozenset().union(*(d.other for d in demands))
    adjacent = frozenset().union(*(d.adjacent for d in demands))
    pool = coverage_ties(request.query, request.windows) if mode == "coverage" else request.windows
    for w in pool:
        if w.cost > request.room or not need <= w.rows or w.rows & opposing:
            continue
        if mode == "primary":
            return True
        cost = minimum_supplement(request.windows, request.independent, other - w.rows, adjacent, opposing)
        if cost is not None and w.cost + cost <= request.room:
            return True
    return False


def components(groups, requests):
    """Only groups sharing a request can constrain one another."""
    unseen = set(groups)
    while unseen:
        pending = [unseen.pop()]
        component = set(pending)
        while pending:
            for request in groups[pending.pop()]:
                new = unseen.intersection(requests[request])
                pending.extend(new)
                component.update(new)
                unseen.difference_update(new)
        yield component


def maximum(component, accepts, required):
    """Exact on these small components. Satisfiability is downward closed."""
    if not accepts(required):
        raise ValueError("observed selection not feasible")
    optional = list(component - required)
    for size in range(len(optional), 0, -1):
        for subset in combinations(optional, size):
            if accepts(required.union(subset)):
                return len(required) + size
    return len(required)


class JointBound:
    def __init__(self):
        self.groups = defaultdict(list)
        self.requests = defaultdict(lambda: defaultdict(list))
        self.panels = {}
        self.intact = {}
        self.clean = {}
        self.outputs = {}

    def check_outputs(self, request, outputs):
        if self.outputs.setdefault(request, outputs) != outputs:
            raise ValueError("identical requests produced different selections")

    def add(self, group, panel, request, demand, intact, *, clean=False):
        if not demand.primary or self.panels.setdefault(group, panel) != panel:
            raise ValueError("inconsistent supported group")
        self.groups[group].append(request)
        self.requests[request][group].append(demand)
        self.intact[group] = self.intact.get(group, True) and intact
        self.clean[group] = self.clean.get(group, True) and (clean or intact)

    def report(self):
        totals = Counter(groups=len(self.groups), requests=len(self.requests),
                         shared_requests=sum(len(g) > 1 for g in self.requests.values()),
                         observed=sum(self.intact.values()), clean=sum(self.clean.values()))
        for group, views in self.groups.items():
            if len(views) != (2 if self.panels[group] == "unrelated" else 4):
                raise ValueError("incomplete joint group")
        for component in components(self.groups, self.requests):
            totals["largest_component"] = max(totals["largest_component"], len(component))
            totals["coupled_groups"] += len(component) if len(component) > 1 else 0
            required = {g for g in component if self.intact[g]}
            protected = {g for g in component if self.clean[g]}
            for mode in ("primary", "coverage", "joint"):
                cache = {}

                def accepts(subset, keep_clean=False):
                    # Preserve the primary answer even for baseline groups
                    # which already dropped secondary evidence.
                    primary_only = protected - subset if keep_clean else set()
                    for request in {r for g in subset | primary_only for r in self.groups[g]}:
                        by_group = self.requests[request]
                        common = frozenset(subset.intersection(by_group))
                        keep = frozenset(primary_only.intersection(by_group))
                        key = request, common, keep
                        if key not in cache:
                            demands = [d for g in common for d in by_group[g]]
                            demands.extend(Demand(d.primary, opposing=d.opposing)
                                           for g in keep for d in by_group[g])
                            cache[key] = feasible(request, demands, mode)
                        if not cache[key]:
                            return False
                    return True

                possible = {g for g in component if accepts({g})}
                totals[mode + "_individual"] += len(possible)
                totals[mode + "_shared"] += maximum(possible, accepts, set())
                totals[mode + "_preserving"] += maximum(possible, lambda s: accepts(s, True), required)
                if mode == "joint":
                    for g in possible:
                        totals[self.panels[g] + "_individual"] += 1
        return dict(totals)
