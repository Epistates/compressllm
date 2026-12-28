"""Exhaustive offline comparison of partial execution records with whole-program replay."""
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import permutations, product

from .partial_effects import State


@dataclass(frozen=True)
class World:
    """Reference interpreter retains the complete function and current values."""

    pair: tuple
    rule: tuple | None = None
    scored: bool = True

    def apply(self, field, value):
        result = list(self.pair)
        result[field] = value
        rule = self.rule
        if rule is not None:
            source, target, table = rule
            if field == target:
                rule = None
            else:
                result[target] = table[result[source]]
        return World(tuple(result), rule, self.scored)


def programs(size, prior):
    """Count each adoption program once, including those with the same current state."""
    fields = range(len(prior))
    yield "reject", World(prior)
    for field, value in product(fields, range(size)):
        yield "literal", World(prior).apply(field, value)
    for source, target in permutations(fields, 2):
        for table in product(range(size), repeat=size):
            distinct = len(set(table))
            if distinct == 1:
                continue  # A constant assignment was counted with the literals.
            adopted = World(prior).apply(target, table[prior[source]])
            yield "once", adopted
            yield "bijective" if distinct == size else "many_to_one", World(
                adopted.pair, (source, target, table))


def weight(worlds):
    return sum(w.scored for w in worlds)


def group(items, key):
    groups = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    return groups


def condition(state, worlds, mode, count=0):
    """Partition by the requested receipt only. The policy never sees the hidden worlds."""
    field, _ = state.write
    if mode == "missing":
        ask = None
    elif mode == "full":
        fields = [i for i in range(len(state.base)) if i != field]
        ask = fields[count] if count < len(fields) else None
    elif mode == "cyclic":
        ask = None if count else (field + 1) % len(state.base)
    elif mode in ("one", "adaptive"):
        ask = None if mode == "one" and count else state.next_read()
    else:
        raise ValueError(mode)
    if ask is None:
        yield state, worlds, count
        return
    for value, subset in group(worlds, lambda w: w.pair[ask]).items():
        updated = state.observe(state.scope, state.revision, state.write, ask, value)
        yield from condition(updated, subset, mode, count + 1)


def check(state, worlds):
    """Independent identifiability bound for this exact visible transcript."""
    actual = state.consensus()
    columns = zip(*(world.pair for world in worlds), strict=True)
    expected = tuple(col[0] if len(set(col)) == 1 else None for col in columns)
    if actual != expected:
        raise AssertionError((state, actual, expected))
    return actual


def explain(worlds, write):
    """Offline only. Split unresolved questions by progressively revealing true metadata."""
    remaining = [worlds]
    counts = Counter()
    for name, label in (("live", lambda w: w.rule is not None),
                        ("target", lambda w: w.rule[1] if w.rule else None),
                        ("source", lambda w: w.rule[0] if w.rule else None)):
        groups = [part for block in remaining for part in group(block, label).values()]
        remaining = []
        for part in groups:
            if len({w.apply(*write).pair for w in part}) == 1:
                counts[name] += weight(part)
            else:
                remaining.append(part)
    for part in remaining:
        if any(not w.rule or w.rule[0] != write[0] for w in part):
            raise AssertionError("unexpected residual ambiguity")
        counts["mapping"] += weight(part)
    return counts


def panel(size, fields, depth, mode, *, certificates=False):
    prior = (0,) * fields
    writes = tuple(product(range(fields), range(size)))
    worlds = list(programs(size, prior))
    totals = Counter(programs=len(worlds))

    def visit(state, subset, remaining, reads):
        current = check(state, subset)
        if mode == "adaptive" and state.write and None in current:
            raise AssertionError("stopped before recovering the full observation")
        if remaining:
            for write in writes:
                step = state.advance(state.scope, state.revision + 1, *write)
                updated = [w.apply(*write) for w in subset]
                for child, kept, cost in condition(step, updated, mode):
                    visit(child, kept, remaining - 1, reads + cost)
            return
        count = weight(subset)
        totals.update(histories=count, reads=reads * count)
        solved = True
        for write in writes:
            step = state.advance(state.scope, state.revision + 1, *write)
            updated = [w.apply(*write) for w in subset]
            answer = check(step, updated)
            known = None not in answer
            if not known and mode == "full":
                totals.update(explain(subset, write))
            solved &= known
            totals.update(questions=count, correct=known * count, unknown=(not known) * count)
        totals.update(complete=solved * count)

    def opening(world):
        return world.pair, certificates and world.rule is None

    for (adopted, fixed), subset in group([w for _, w in worlds], opening).items():
        # Absence of a certificate is not evidence of liveness. Include the
        # compatible static history in the bound without counting it twice.
        if certificates and not fixed:
            subset.append(World(adopted, scored=False))
        visit(State.open(size, "dev", 0, prior, adopted, certified_fixed=fixed), subset, depth, 0)
    return totals


def first_change(size):
    """Match the earlier two-field experiment. A snapshot assumes the other value persists."""
    prior = (0, 0)
    rows = defaultdict(Counter)
    writes = tuple(product(range(2), range(size)))
    for kind, actual in programs(size, prior):
        initial = State.open(size, "dev", 0, prior, actual.pair)
        for field, value in writes:
            if actual.pair[field] == value:
                continue
            world = actual.apply(field, value)
            step = initial.advance("dev", 1, field, value)
            step = step.observe("dev", 1, (field, value), 1-field, world.pair[1-field])
            row = rows[kind]
            for write in writes:
                expected = world.apply(*write).pair
                prediction = step.advance("dev", 2, *write).consensus()
                snapshot = World(world.pair).apply(*write).pair
                row.update(questions=1, correct=prediction == expected, unknown=None in prediction,
                           wrong=None not in prediction and prediction != expected,
                           snapshot_wrong=snapshot != expected)
    return dict(rows)


def false_fixed(size, fields):
    """Inject one false adoption flag per live history. Count detectable and silent failures."""
    prior = (0,) * fields
    writes = tuple(product(range(fields), range(size)))
    row = Counter()
    for _, actual in programs(size, prior):
        if actual.rule is None:
            continue
        opening = State.open(size, "dev", 0, prior, actual.pair, certified_fixed=True)
        for first, second in product(writes, repeat=2):
            state, world = opening, actual
            detected = False
            for revision, write in enumerate((first, second), 1):
                state = state.advance("dev", revision, *write)
                world = world.apply(*write)
                if state.next_read() is not None:
                    raise AssertionError("fixed-effect policy requested a field")
                detected |= state.consensus() != world.pair
            row.update(histories=1, detectable=detected)
            for query in writes:
                answer = state.advance("dev", 3, *query).consensus()
                wrong = answer != world.apply(*query).pair
                row.update(questions=1, wrong=wrong, silent=wrong and not detected)
    return row


def closure(size, fields):
    """Follow every write and subset of result fields to a fixed point, ignoring revision names."""
    prior = (0,) * fields
    queue, visited = [], {}
    transitions = 0

    def add(state, candidates):
        nonlocal transitions
        transitions += 1
        links = tuple((a.source, a.target, tuple(sorted(a.samples.items()))) for a in state.links)
        key = state.base, state.static, links
        worlds = frozenset(candidates)
        if key in visited:
            if visited[key] != worlds:
                raise AssertionError("merged nonequivalent programs")
            return
        check(state, worlds)
        visited[key] = worlds
        queue.append((state, worlds))

    def results(state, worlds, start):
        add(state, worlds)
        for i in range(start, fields):
            if i == state.write[0]:
                continue
            for v, subset in group(worlds, lambda w: w.pair[i]).items():
                updated = state.observe(state.scope, state.revision, state.write, i, v)
                results(updated, subset, i + 1)

    for adopted, subset in group([w for _, w in programs(size, prior)], lambda w: w.pair).items():
        add(State.open(size, "dev", 0, prior, adopted), subset)
    while queue:
        state, worlds = queue.pop()
        for write in product(range(fields), range(size)):
            step = state.advance(state.scope, state.revision + 1, *write)
            results(step, {w.apply(*write) for w in worlds}, 0)
    return dict(states=len(visited), visits=transitions)


def run():
    sizes = (2, 3, 4)
    return dict(change={n: first_change(n) for n in sizes},
                closure=closure(3, 3), false_fixed=false_fixed(3, 3),
                certified_fixed=panel(3, 3, 2, "adaptive", certificates=True),
                three_fields={mode: panel(3, 3, 2, mode)
                              for mode in ("missing", "cyclic", "one", "adaptive", "full")})


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
