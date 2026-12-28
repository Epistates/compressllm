"""Offline stress test for deciding when a cited record is identifiable."""
import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import cache
from itertools import pairwise, product
from pathlib import Path

from .context_pilot import shortlist
from .context_search import proposals, select
from .joint_bound import Request
from .lineage_replay import Revision
from .record_bounds import Index, alternatives, resolve_span
from .revision_quotes import price_quotes
from .subject_pilot import Assignment, boundaries, mentions, route, span


@dataclass(frozen=True)
class Sheet:
    names: tuple[str, str]
    aliases: tuple[str, str]
    fields: tuple[str, str]
    rules: tuple[str, ...]
    notes: tuple[str, ...]
    gaps: tuple[int, ...]


SHEETS = (
    Sheet(("cedar hall", "birch hall"), ("the evergreen venue", "the white bark venue"),
          ("setup", "cleanup"),
          ("Cedar Hall setup starts at six.", "Cedar Hall cleanup ends by ten.",
           "Birch Hall setup starts at noon.", "Birch Hall cleanup ends by eight."),
          ("Use the side gate.", "Collect a badge first.", "Keep the ramp clear.",
           "Bring a trolley.", "Check in with the porter."), (1, 1, 1, 1, 1)),
    Sheet(("city bikes", "trail bikes"), ("urban cycles", "off-road cycles"),
          ("collection", "return"),
          ("City bikes collection is at the pier.", "City bikes return is at the depot.",
           "Trail bikes collection is at the lodge.", "Trail bikes return is at the barn."),
          ("Take a photo.", "Scan the frame number.", "Use the blue stand.",
           "Bring the receipt.", "Check the lights.", "Report scratches."), (0, 2, 2, 1, 1)),
    Sheet(("audio lab", "print lab"), ("the sound studio", "the presses"),
          ("booking", "cancellation"),
          ("Audio lab booking goes through Lin.", "Audio lab cancellation goes through René.",
           "Print lab booking goes through Noor.", "Print lab cancellation goes through Sam."),
          ("Include a reference.", "Copy the tutor.", "Use a staff account.",
           "Attach the roster.", "Check the term dates.", "Allow two days.",
           "Keep the email."), (1, 2, 1, 2, 1)),
    Sheet(("east warehouse", "west warehouse"), ("the sunrise site", "the sunset site"),
          ("loading", "unloading"),
          ("East warehouse loading uses dock A.", "East warehouse unloading uses dock B.",
           "West warehouse loading uses dock C.", "West warehouse unloading uses dock D."),
          ("Log the seal.", "Wear gloves.", "Use the marked lane.", "Weigh the pallet.",
           "Call the desk first.", "Record the time."), (0, 2, 2, 2, 0)),
    Sheet(("poetry club", "film club"), ("verse group", "cinema group"),
          ("enrollment", "renewal"),
          ("Poetry club enrollment costs $8.", "Poetry club renewal costs $4.",
           "Film club enrollment costs $9.", "Film club renewal costs $5."),
          ("Pay by card.", "Bring a guest pass.", "Show student ID.",
           "Sign the register.", "Ask for a stamp.", "Use exact change."), (1, 2, 1, 1, 1)),
)


def documents():
    for sheet in SHEETS:
        for order in ((0, 3, 1, 2), (2, 1, 3, 0)):
            notes = iter(sheet.notes)
            lines = []
            for i, gap in enumerate(sheet.gaps):
                lines.extend(next(notes) for _ in range(gap))
                if i < len(order):
                    lines.append(sheet.rules[order[i]])
            index = Index.scan(lines, frozenset(sheet.names), frozenset(sheet.fields))
            if len(index.headers) != 4:
                raise ValueError("missing or extra header")
            yield sheet, index, lines


def partitions(index):
    """Independent exhaustive grader. A cut can sit anywhere between headers."""
    anchors = [h[0] for h in index.headers]
    for cuts in product(*(range(a + 1, b + 1) for a, b in zip(anchors, anchors[1:]))):
        records = tuple(pairwise((0, *cuts, index.size)))
        lengths = {e - s for s, e in records}
        if lengths <= {1, 2, 3, 4}:
            yield lengths <= {2, 3}, cuts, records


def observations(cuts):
    yield "intact", cuts
    yield "erased", (None,) * len(cuts)
    for i, cut in enumerate(cuts):
        for value in (None, cut - 1, cut + 1):
            yield ("missing" if value is None else "shifted"), cuts[:i] + (value,) + cuts[i + 1:]


def requests(sheet, name, field):
    other = sheet.names[1 - sheet.names.index(name)]
    question = f"What are the {field} instructions?"
    direct = f"I'm handling {name}."
    return dict(direct=(direct, question),
                alias=(f"I'm handling {sheet.aliases[sheet.names.index(name)]}.", question),
                obsolete=(f"I'm no longer handling {other}. {direct}", question),
                subject_unknown=("I'm handling that one.", question),
                field_unknown=(direct, "What's the procedure?"),
                both_unknown=("I'm handling that one.", "What's the procedure?"))


class Scores:
    def __init__(self):
        self.rows = defaultdict(Counter)
        self.targets = defaultdict(Counter)

    def record(self, group, policy, chosen, target, header, checks=0):
        row = self.rows[group + "/" + policy]
        row.update(views=1, checks=checks)
        if chosen is not None and chosen[0] <= target[0] and chosen[1] >= target[1]:
            row["covered"] += 1
        if chosen is None:
            row["abstain"] += 1
        elif chosen == target:
            row["exact"] += 1
        elif not chosen[0] <= header < chosen[1]:
            row["wrong_rule"] += 1
        elif chosen[0] < target[0] or chosen[1] > target[1]:
            row["foreign"] += 1
        else:
            row["incomplete"] += 1

    def observe(self, group, visible, target):
        self.targets[group, visible][target] += 1

    def report(self):
        bounds = defaultdict(Counter)
        for (group, _), counts in self.targets.items():
            total = sum(counts.values())
            bounds[group].update(inputs=1, views=total, forced=max(counts.values()),
                                 unanimous=total if len(counts) == 1 else 0)
        return dict(scores=self.rows, ceilings=bounds)


def priced(runner, lines):
    source = Revision("draft", 1), "\n".join(lines)
    windows = price_quotes(runner, {"current": source})["current"]
    room = max(w.cost for w in windows if w.quote.body.count("\n") <= 3)
    eligible = tuple(w for w in windows if w.cost <= room)
    r = Request("", "current", room, frozenset(), eligible, ())
    plans = proposals(r)
    offsets = sorted(boundaries(lines))
    starts = {s: i for i, (s, _) in enumerate(offsets)}
    ends = {e: i + 1 for i, (_, e) in enumerate(offsets)}
    quotes = {}
    for _, plan in plans:
        plan.verify(source)
        s, e = span(plan)
        quotes[starts[s], ends[e]] = plan
    return r, plans, quotes


def scope_controls(index, r, plans, quotes):
    @cache
    def guarded(context, question):
        request = replace(r, query=question)
        return select(request, (context,), plans, shortlist(request))["guarded"]

    @cache
    def choose(context, question, edges):
        base = guarded(context, question)
        names = mentions(index.subjects, context)
        request = replace(r, query=question)
        lookup = route(request, next(iter(names)), plans, edges) if len(names) == 1 else None
        return {policy: next(p for p, q in quotes.items() if q == plan)
                for policy, plan in (("guarded", base), ("catalog", lookup or base))}

    return choose


def scope_trial(scores, doc, sheet, index, quotes, payload, records, controls):
    """Decode the original boundaries to isolate reference ambiguity."""
    turn = object()
    restored = index.unpack(payload)
    units = tuple(pairwise((0, *restored, index.size)))
    edges = frozenset(span(quotes[p]) for p in units)
    for i, (header, name, field) in enumerate(index.headers):
        other = sheet.names[1 - sheet.names.index(name)]
        for mode, (context, question) in requests(sheet, name, field).items():
            group = "scope/" + mode
            visible = doc, payload, context, question
            scores.observe(group, visible, records[i])
            for policy, interval in controls(context, question, edges).items():
                scores.record(group, policy, interval, records[i], header)
            for policy, signal in (("literal", None), ("correct", Assignment(turn, name)),
                                   ("expired", Assignment(object(), other)), ("wrong", Assignment(turn, other))):
                selected = index.resolve(context, question, turn, signal)
                chosen = units[selected] if selected is not None else None
                scores.record(group, policy, chosen, records[i], header)


def attachment_controls(index):
    narrow = index.edges((2, 3))
    wide = index.edges((1, 2, 3, 4))

    @cache
    def choose(hints):
        ends = (0, *hints, index.size)
        local = [{(s, e) for s, e in layer
                  if ends[i] in (None, s) and ends[i + 1] in (None, e)}
                 for i, layer in enumerate(narrow)]
        # In the mixed panel, an erasure is visible. A displacement can
        # occur only when all cuts are present. No fault label is provided.
        drift = int(None not in hints)
        return dict(local=local, strict=alternatives(narrow, hints),
                    wide=alternatives(wide, hints),
                    mixed=alternatives(wide, hints, drift=drift),
                    bits=tuple(alternatives(wide, hints, drift=drift, parity=b) for b in (0, 1)))

    return choose


def attachment_trial(scores, doc, index, quotes, strict, cuts, records, controls, payload):
    """The parity and packed controls get separate metadata from before damage."""
    schema = "regular" if strict else "exception"
    bit = sum(cuts) % 2
    restored = index.unpack(payload)
    packed = [{interval} for interval in pairwise((0, *restored, index.size))]
    for fault, hints in observations(cuts):
        group = schema + "/" + fault
        choices = controls(hints).copy()
        bits = choices.pop("bits")
        choices.update(parity=bits[bit], flipped=bits[1 - bit], packed=packed)
        for i, (header, _, _) in enumerate(index.headers):
            target = records[i]
            visible = doc, hints, header
            scores.observe(group, visible, target)
            scores.observe("combined/mixed", visible, target)
            scores.observe("combined/parity", (*visible, bit), target)
            for policy, layers in choices.items():
                limits = (0, 1, 2) if policy in ("strict", "mixed", "parity") else (0,)
                for limit in limits:
                    chosen, checks = resolve_span(layers[i], limit, target.__getitem__)
                    if chosen is not None and chosen not in quotes:
                        raise ValueError("unpriced passage")
                    label = policy if not limit else f"{policy}+{limit}"
                    scores.record(group, label, chosen, target, header, checks)
                    scores.record("combined", label, chosen, target, header, checks)


def damage(index, payload, records):
    """Flip each significant bit once. Count whole documents before any reads."""
    totals = Counter()
    for bit in range(index.width()):
        damaged = (int.from_bytes(payload, "big") ^ (1 << bit)).to_bytes(len(payload), "big")
        try:
            cuts = index.unpack(damaged)
        except ValueError:
            totals["invalid"] += 1
            continue
        units = tuple(pairwise((0, *cuts, index.size)))
        if any(e - s > 4 for s, e in units):
            totals["length_violation"] += 1
        else:
            totals["silent"] += 1
            totals["changed_records"] += sum(a != b for a, b in zip(units, records, strict=True))
    return totals


def panel(runner):
    scores = Scores()
    storage = Counter()
    faults = Counter()
    for sheet, index, lines in documents():
        doc = tuple(lines)
        r, plans, quotes = priced(runner, lines)
        scope = scope_controls(index, r, plans, quotes)
        attach = attachment_controls(index)
        for strict, cuts, records in partitions(index):
            storage[index.width()] += 1
            payload = index.pack(cuts)
            faults.update(damage(index, payload, records))
            if not all(p in quotes for p in records):
                raise ValueError("unreachable record")
            if strict:
                scope_trial(scores, doc, sheet, index, quotes, payload, records, scope)
            attachment_trial(scores, doc, index, quotes, strict, cuts, records, attach, payload)
    return dict(**scores.report(), groupings_by_packed_bits=storage, packed_bit_flips=faults)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, type=Path)
    print(json.dumps(panel(parser.parse_args().runner), indent=2))
