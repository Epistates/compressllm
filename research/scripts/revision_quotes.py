"""Meter a host-approved document passage with a session-local byte citation."""
from dataclasses import dataclass, replace
from itertools import combinations

from .lineage_replay import Revision
from .passage_replay import coverage, features, guard_costs, spans
from .read_replay import Reading
from .roll_replay import retained


@dataclass(frozen=True)
class Quote:
    revision: Revision
    start: int
    body: str

    def render(self):
        # Only this fixture's public alias can appear in a prompt.
        if self.revision.path != "draft":
            raise ValueError("unknown document alias")
        end = self.start + len(self.body.encode())
        return f"[draft@{self.revision.commit} bytes={self.start}..{end}] {self.body}"

    def verify(self, revision, original):
        """Grader only. Check the named occurrence even for byte-identical copies."""
        data = self.body.encode()
        if (revision != self.revision or self.start < 0 or not 0 < len(data) <= 512
                or original.encode()[self.start:self.start + len(data)] != data):
            raise ValueError("incorrect revision citation")


@dataclass(frozen=True)
class Window:
    quote: Quote
    rows: frozenset[str]
    cost: int
    body_cost: int


def price_quotes(runner, documents):
    quotes = {edition: [Quote(revision, start, text) for start, text in spans(body)]
              for edition, (revision, body) in documents.items()}
    costs = guard_costs(runner, [s for pool in quotes.values() for q in pool for s in (q.render(), q.body)])
    return {edition: [Window(q, frozenset(retained([q.body])), costs[q.render()], costs[q.body])
                      for q in pool] for edition, pool in quotes.items()}


@dataclass(frozen=True)
class CitedReading(Reading):
    selected: Window | None = None
    eligible: tuple[Window, ...] = ()
    extra: Window | None = None
    independent: tuple[tuple[str, int], ...] = ()
    prior: frozenset[str] = frozenset()

    def refill(self, context, cap):
        if self.selected is None:
            return self
        total = self.quote + context.guard
        if total > cap:
            raise ValueError("context and quote exceed cap")
        return replace(self, blocks=context.blocks + [self.selected.quote.render()], guard=total)

    def preserve(self, wide, costs, requested, independent):
        """Keep intact independent quotes first, then recover displaced source lines."""
        if not self.selected:
            return self
        room = wide.guard - self.guard
        blocks = []
        offers = tuple((b, costs[b]) for b in wide.blocks if independent and b.startswith(independent))
        for block, cost in offers:
            if cost <= room:
                blocks.append(block)
                room -= cost
        extra = None
        prior = frozenset()
        if requested:
            prior = frozenset(retained([b for b in wide.blocks if b.startswith(requested)]) - {""})
            displaced = prior - self.selected.rows
            candidates = (w for w in self.eligible if w.cost <= room and displaced & w.rows)
            extra = max(candidates, key=lambda w: (len(displaced & w.rows), -w.cost), default=None)
            if extra:
                blocks.append(extra.quote.render())
                room -= extra.cost
        return replace(self, blocks=blocks + self.blocks, guard=wide.guard - room, extra=extra,
                       independent=offers, prior=prior)

    def verify(self, expected):
        if self.extra is not None:
            self.extra.quote.verify(*expected)
            if self.blocks[-2] != self.extra.quote.render():
                raise ValueError("incorrect supplementary citation")
        if self.selected is not None:
            self.selected.quote.verify(*expected)
            if self.blocks[-1] != self.selected.quote.render() or self.quote != self.selected.cost:
                raise ValueError("displayed quote differs from priced citation")


def choose(query, pool, fixed, cap):
    """Use the archive replay's single-source coverage ranking, including ties."""
    if fixed > cap:
        raise ValueError("latest user turn exceeds cap")
    options = tuple(w for w in pool if w.cost <= cap - fixed)
    if not options:
        return CitedReading([], fixed)
    winner = max(coverage_ties(query, options), key=lambda w: (len(w.rows), -w.cost))
    return CitedReading([winner.quote.render()], fixed + winner.cost, quote=winner.cost,
                        selected=winner, eligible=options)


def coverage_ties(query, pool):
    if not pool:
        return ()
    rows = set().union(*(w.rows for w in pool))
    value = coverage(query, rows, set())
    scores = [value(w.rows) for w in pool]
    best = max(scores)
    return tuple(w for w, score in zip(pool, scores, strict=True) if score == best)


def block_subsets(offers):
    if len(offers) > 8:
        raise ValueError("unexpectedly many independent blocks in two-source replay")
    for n in range(len(offers) + 1):
        for subset in combinations(offers, n):
            blocks = [block for block, _ in subset]
            yield blocks, sum(cost for _, cost in subset), retained(blocks)


def joint_choice(query, primary, cap, prior, independent, *, protect=False, anchor=None):
    """Among coverage ties, maximize retained source lines across both documents."""
    if primary.selected is None:
        return primary
    fixed = primary.guard - primary.quote
    required = set()
    if protect:
        terms = features(query)
        required = {row for row in primary.selected.rows if terms & features(row)}
    pool = primary.eligible
    if anchor is not None:
        pool = [w for w in pool if anchor in w.rows and required <= w.rows] or pool
    windows = (w for w in coverage_ties(query, pool) if required <= w.rows)
    plans = completions(windows, primary.eligible, cap - fixed, prior, independent, fixed=fixed)
    best = max(plans, key=lambda item: item[0], default=None)
    if best is None:
        raise ValueError("original primary does not fit")
    return best[1]


def completions(windows, eligible, room, prior, independent, *, fixed=0):
    """Best source retention for each primary. Supplemental quotes use the full pool."""
    prior = frozenset(prior)
    subsets = list(block_subsets(independent))
    # Equal coverage has equal value for every possible missing set. Keep
    # the cheapest representative, breaking remaining ties in source order.
    cheapest = {}
    if prior:
        for i, w in enumerate(eligible):
            hits = prior.intersection(w.rows)
            if hits and (hits not in cheapest or w.cost < cheapest[hits][1].cost):
                cheapest[hits] = i, w
    supplements = [w for _, w in sorted(cheapest.values())]
    for window in windows:
        missing = prior - window.rows
        best = None
        for offered, cost, rows in subsets:
            guard = window.cost + cost
            if guard > room:
                continue
            candidates = (w for w in supplements if w.cost <= room - guard and w.rows & missing)
            extra = max(candidates, key=lambda w: (len(w.rows & missing), -w.cost), default=None)
            kept = len(rows - {""}) + len(prior & window.rows)
            blocks = list(offered)
            if extra:
                guard += extra.cost
                kept += len(extra.rows & missing)
                blocks.append(extra.quote.render())
            score = kept, len(window.rows), -window.cost, -guard
            if best is None or score > best:
                best = score
                winner = CitedReading(blocks + [window.quote.render()], guard + fixed, quote=window.cost,
                                      selected=window, eligible=eligible, extra=extra,
                                      independent=independent, prior=prior)
        if best is not None:
            yield best, winner


def minimum_refill(reading, required, adjacent, opposing):
    """Grader only. Minimum additional cost with one supplement and intact archive blocks."""
    return minimum_supplement(reading.eligible, reading.independent, required - reading.selected.rows,
                              adjacent, opposing)


def minimum_supplement(windows, offers, missing, adjacent, opposing):
    supplement = 0
    if missing:
        supplement = min((w.cost for w in windows if missing <= w.rows and not opposing & w.rows),
                         default=None)
        if supplement is None:
            return None
    if not adjacent:
        return supplement
    # Only the independent source's already published blocks can be reused.
    return min((supplement + cost for _, cost, rows in block_subsets(offers)
                if adjacent <= rows and not opposing & rows), default=None)
