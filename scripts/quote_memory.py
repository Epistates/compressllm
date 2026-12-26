"""Finite, offline capacity experiment. Input bindings and authority are supplied."""
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product


@dataclass(frozen=True)
class Quote:
    vendor: str = ""
    price: int | None = None
    region: str = ""
    owner: str = ""
    correction: str = ""

    def render(self):
        if self.price is None:
            return "-"
        return (f"{self.vendor}{self.price}{self.region}"
                + ("!" + self.correction if self.correction else "")
                + (" " + self.owner if self.owner else ""))

    @classmethod
    def parse(cls, text):
        if text == "-":
            return cls()
        value, _, owner = text.partition(" ")
        value, _, source = value.partition("!")
        match = re.fullmatch(r"([A-Za-z]*)([0-9]+)([A-Z]*)", value)
        if not match:
            raise ValueError("unsupported quote")
        return cls(match[1], int(match[2]), match[3], owner, source)


@dataclass(frozen=True)
class ListState:
    topic: str
    source: str
    quotes: tuple[Quote, ...]
    decision: str
    pick: int | None  # one-based, zero for explicitly parked, None for unresolved
    live: bool = False

    def render(self):
        kind = "min" if self.live else "set"
        index = "?" if self.pick is None else str(self.pick)
        return "|".join((self.topic, self.source, self.decision, kind + index,
                         *(q.render() for q in self.quotes))) + "\n"

    @classmethod
    def parse(cls, text):
        topic, source, decision, selection, *items = text.split("|")
        pick = None if selection[3:] == "?" else int(selection[3:])
        return cls(topic, source, tuple(map(Quote.parse, items)), decision, pick,
                   selection.startswith("min"))

    def outcome(self):
        if self.pick is None:
            return None
        if not self.pick:
            return ("parked", self.decision)
        quote = self.quotes[self.pick - 1]
        if not quote.vendor or quote.price is None:
            raise ValueError("unbacked selection")
        return self.source, self.pick, quote.vendor, quote.price, quote.correction, self.decision


def resolve(quotes, kind, arg=""):
    """Return a supported position. The fixture guarantees unique recommenders per list."""
    if kind == "park":
        return 0
    if kind == "position":
        return arg if 1 <= arg <= len(quotes) and quotes[arg - 1].vendor else None
    if kind == "owner":
        hits = [i for i, q in enumerate(quotes, 1) if q.vendor and q.owner == arg and arg]
        return hits[0] if len(hits) == 1 else None
    if kind not in ("min", "max", "region"):
        raise ValueError("unknown operation")
    # A blank region can compete in any region. A missing amount could beat
    # either extreme. Never assume that a retained subset is the entire list.
    possible = [(i, q) for i, q in enumerate(quotes, 1)
                if kind != "region" or not q.region or q.region == arg]
    if not possible or any(q.price is None for _, q in possible):
        return None
    best = (max if kind == "max" else min)(q.price for _, q in possible)
    winners = [(i, q) for i, q in possible if q.price == best]
    if len(winners) != 1:
        return None
    i, q = winners[0]
    return i if q.vendor and (kind != "region" or q.region == arg) else None


@dataclass(frozen=True)
class Edit:
    scope: str
    topic: str
    source: str
    kind: str
    arg: str | int = ""
    price: int | None = None
    approved: bool = True


def apply(scope, rows, edit):
    if scope != edit.scope or not edit.approved:
        return rows
    result = []
    for row in rows:
        if row.topic != edit.topic:
            result.append(row)
        elif edit.kind == "price":
            if edit.price is None or edit.price < 0 or not 1 <= edit.arg <= len(row.quotes):
                raise ValueError("invalid correction")
            quotes = tuple(replace(q, price=edit.price, correction=edit.source)
                           if i == edit.arg else q for i, q in enumerate(row.quotes, 1))
            pick = resolve(quotes, "min") if row.live else row.pick
            result.append(replace(row, quotes=quotes, pick=pick))
        else:
            pick = resolve(row.quotes, edit.kind, edit.arg)
            result.append(replace(row, decision=edit.source, pick=pick, live=False))
    return tuple(result)


def variants(q, selected, allow_price):
    if not selected:
        yield Quote()
        if q.price is not None and allow_price:
            yield Quote(price=q.price, correction=q.correction)
    if q.vendor:
        for region, owner in product(dict.fromkeys(("", q.region)), dict.fromkeys(("", q.owner))):
            yield replace(q, region=region, owner=owner)


def score(quotes, live):
    """Count independently executable operations, including extreme live repricings."""
    named = sum(bool(q.vendor) for q in quotes)
    owners = sum(bool(q.owner) for q in quotes)
    fields = named + owners + sum((q.price is not None) + bool(q.region) for q in quotes)
    covered = named + owners
    covered += sum(resolve(quotes, op) is not None for op in ("min", "max"))
    covered += sum(resolve(quotes, "region", r) is not None for r in {q.region for q in quotes} - {""})
    # With positive distinct prices, undercutting all other offers requires
    # the edited name. Raising above all others requires the best remaining name.
    changes = 0
    if live:
        for i, q in enumerate(quotes):
            rest = quotes[:i] + quotes[i + 1:]
            if all(r.price is not None for r in rest):
                changes += bool(q.vendor)
                changes += resolve(rest, "min") is not None
    return covered + changes, fields


def frontier(options):
    """Keep only strictly improving scores as cost increases."""
    best = None
    for cost, (value, payload) in sorted(options.items()):
        if best is None or value > best:
            yield cost, value, payload
            best = value


def offer(options, cost, value, payload):
    if cost not in options or value > options[cost][0]:
        options[cost] = value, payload


@lru_cache(maxsize=1024)
def choices(row, policy, count):
    if policy not in ("current", "whole", "fields", "answers", "proof"):
        raise ValueError("unknown policy")
    columns = [tuple(variants(q, i == row.pick, policy in ("fields", "proof")))
               for i, q in enumerate(row.quotes, 1)]
    if policy in ("whole", "current"):
        projections = [tuple(col[0] for col in columns)]
        if policy == "whole":
            projections.append(row.quotes)
    else:
        projections = product(*columns)
    options = {}
    for quotes in projections:
        text = replace(row, quotes=quotes).render()
        actions, fields = score(quotes, row.live)
        value = (fields, actions) if policy == "fields" else (actions, fields)
        offer(options, count(text), value, text)
    return tuple(frontier(options))


def pack(scope, rows, budget, policy, count, *, protect=None):
    """Exact multiple-choice allocation over this codec's candidate projections."""
    if protect is not None and sum(r.topic == protect for r in rows) != 1:
        raise ValueError("missing or ambiguous protected topic")
    header = scope + "|USD/year\n"
    plans = {count(header): ((0, 0), header)}
    for row in rows:
        new = {}
        if protect is not None and row.topic == protect:
            # This row is fixed across every plan, so its score is constant.
            line = row.render()
            candidates = ((count(line), (0, 0), line),)
        else:
            candidates = choices(row, policy, count)
        for used, value, prefix in frontier(plans):
            for cost, gain, line in candidates:
                if used + cost <= budget:
                    offer(new, used + cost, (value[0] + gain[0], value[1] + gain[1]), prefix + line)
        plans = new
    if not plans:
        raise ValueError("current selections exceed budget")
    cost, _, text = tuple(frontier(plans))[-1]
    if count(text) != cost:
        raise ValueError("nonadditive token boundary")
    decoded_scope, decoded = unpack(text)
    if decoded_scope != scope or len(decoded) != len(rows):
        raise ValueError("invalid frame")
    for before, after in zip(rows, decoded, strict=True):
        if (replace(before, quotes=after.quotes) != after or before.outcome() != after.outcome()
                or len(before.quotes) != len(after.quotes)
                or any(q not in variants(old, i == before.pick, True)
                       for i, (old, q) in enumerate(zip(before.quotes, after.quotes, strict=True), 1))):
            raise ValueError("lossy current choice or unsupported evidence")
    return text


def unpack(text):
    header, *lines = text.splitlines()
    scope, unit = header.split("|")
    if unit != "USD/year":
        raise ValueError("wrong units")
    return scope, tuple(ListState.parse(line) for line in lines)
