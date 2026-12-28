"""Fresh synthetic messages. Only names and ordered turns are public inputs."""
from dataclasses import dataclass
from itertools import product

from .future_cases import UNKNOWN

RULES = ("either", "both")
PAIRS = (("Ada", "Pax"), ("Sol", "Ivy"))
EDITS = ("base", "change", "reject", "undo", "remap")


@dataclass(frozen=True)
class Case:
    names: tuple
    turns: tuple
    kind: str
    expected: tuple
    # Independent annotation for each source. Integers index the public domains.
    events: tuple
    direction: int = -1
    reverse: bool = False


def anchor(names, field, bit):
    if field == 0:
        return f"Address the manifest to {names[bit]}."
    return ("Hold delivery if at least one of the freeze and the audit is active.",
            "Hold delivery only when the freeze and the audit are both active.")[bit]


def link(names, field, invert):
    x, y = names[::(-1 if invert else 1)]
    if field == 0:
        return (f"Send the manifest to {x} if one active restriction suffices to stop it. "
                f"If stopping requires both restrictions, send it to {y}.")
    return (f"When the recipient is {x}, a freeze or an audit alone stops delivery. "
            f"When it is {y}, both must be active to stop delivery.")


def literal(field, bit):
    return field, bit, bit


def relation(field, invert):
    return field, invert, 1 - invert


def ordered(pair, reverse):
    return tuple(reversed(pair)) if reverse else pair


def cases():
    for names, source, bit, invert, reverse in product(PAIRS, range(2), range(2), range(2), (False, True)):
        target = 1 - source
        turns = ordered((anchor(names, source, bit), link(names, target, invert)), reverse)
        events = ordered((literal(source, bit), relation(target, invert)), reverse)
        amendment = "Correction. " + anchor(names, source, 1 - bit)
        change = literal(source, 1 - bit)
        updates = {
            "base": ((), ()),
            "change": ((amendment,), (change,)),
            "reject": ((f"We declined the proposal ‘{amendment}’ Leave things as they stand.",), ("ignore",)),
            "undo": ((amendment, "Rescind that last correction."), (change, "undo")),
            "remap": (("Replacement instruction. " + link(names, target, 1 - invert),),
                      (relation(target, 1 - invert),)),
        }
        for kind in EDITS:
            more, labels = updates[kind]
            # Compute the answer directly from the experimental factors, without replaying labels.
            start = bit ^ (kind == "change")
            end = start ^ invert ^ (kind == "remap")
            person, rule = (start, end) if source == 0 else (end, start)
            yield Case(names, turns + more, kind, (names[person], RULES[rule]),
                       events + labels, source, reverse)

    for names, field, invert in product(PAIRS, range(2), range(2)):
        missing = "We have yet to decide " + ("who should receive it." if field else "the stop policy.")
        yield Case(names, (link(names, field, invert), missing), "missing", (UNKNOWN, UNKNOWN),
                   (relation(field, invert), "ignore"))
        yield Case(names, (anchor(names, 0, field), anchor(names, 1, invert)), "independent",
                   (names[field], RULES[invert]), (literal(0, field), literal(1, invert)))

    for names, first, second, reverse in product(PAIRS, range(2), range(2), (False, True)):
        turns = ordered((link(names, 0, first), link(names, 1, second)), reverse)
        labels = ordered((relation(0, first), relation(1, second)), reverse)
        kind = "multiple" if first == second else "conflict"
        yield Case(names, turns, kind, (UNKNOWN, UNKNOWN), labels)
        for person in range(2):
            fixed = "Override the recipient instruction. " + anchor(names, 0, person)
            yield Case(names, turns + (fixed,), "broken_cycle", (names[person], RULES[person ^ second]),
                       labels + (literal(0, person),))
