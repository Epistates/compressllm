"""Recheck the two pre-existing menu orders with new names and new source wording."""
from collections import Counter
from dataclasses import replace

from . import dependency as d, dependency_menu as menu
from .dependency_cases import PAIRS, anchor, link
from .futures_local import payload

STAMP = "c1bc93f2120e3751fd6d1128ea723cfec61bba5ba4a3668b11188552e794212c"
NAMES = ("Ren", "Jules")
STOPS = ("A single active restriction is enough to suspend dispatch.",
         "Dispatch is suspended only if the audit and freeze coincide.")


def translations():
    """One replacement for every original source string, independent of its history."""
    texts = {"Rescind that last correction.": "Go back to the version before my last revision.",
             "We have yet to decide who should receive it.": "No addressee has been chosen yet.",
             "We have yet to decide the stop policy.": "The suspension criteria remain undecided."}
    for i in range(2):
        a, b = NAMES[i], NAMES[1-i]
        for field, direct, conditional in (
            (0, f"{a} is the designated recipient.",
             f"If stopping requires both restrictions at once, route it to {b}. Otherwise route it to {a}."),
            (1, STOPS[i],
             f"For {b}, don't stop unless both restrictions coincide. For {a}, one is sufficient."),
        ):
            plain = anchor(PAIRS[0], field, i)
            mapped = link(PAIRS[0], field, i)
            texts[plain] = direct
            texts["Correction. " + plain] = "Revision effective immediately. " + direct
            texts[f"We declined the proposal ‘Correction. {plain}’ Leave things as they stand."] = (
                f"Someone suggested this revision: “{direct}” It was voted down.")
            texts[mapped] = conditional
            texts["Replacement instruction. " + mapped] = "Replace the former instruction. " + conditional
            if field == 0:
                texts["Override the recipient instruction. " + plain] = "Disregard the old routing. " + direct
    return texts


def plan():
    texts = translations()
    rename = dict(zip(PAIRS[0], NAMES, strict=True))
    panel = tuple(replace(c, names=NAMES, turns=tuple(texts[t] for t in c.turns),
                          expected=(rename.get(c.expected[0], c.expected[0]), c.expected[1]))
                  for c in d.cases() if c.names == PAIRS[0])
    jobs, slots = d.schedule(panel)
    routes = {mode: menu.schedule(panel, slots, mode) for mode in ("letters", "reverse")}
    extra = {k: j for batch, _ in routes.values() for k, j in batch.items()}
    stamp = d.key([d.fingerprint(panel, jobs, slots), [d.key(payload(j)) for j in extra.values()],
                   [mapping for _, mapping in routes.values()]])
    if stamp != STAMP:
        raise ValueError(f"changed transfer {stamp}")
    return panel, jobs, slots, routes, extra


def checkpoint(out, live, count_tokens):
    panel, jobs, slots, routes, extra = plan()
    out = out / "transfer"
    if live:
        out.mkdir(exist_ok=True)
    answers, usage = d.wave(out, "local", extra, live)
    results, translated = {}, {}
    for mode, (batch, mapping) in routes.items():
        # Grade only the new local predictions. No direct reads were made on this panel.
        mapped = menu.translate(extra, mapping, answers)
        translated[mode] = mapped
        predictions = []
        totals = Counter()
        for i, case in enumerate(panel):
            value, edits = d.decode(case.names, "local", slots[i, "local"], jobs, mapped)
            predictions.append(value)
            totals.update(correct=value == case.expected, edits_exact=edits == case.events,
                          invalid=value is None,
                          unsupported=case.expected[0] == d.UNKNOWN and value not in (case.expected, None),
                          false_allow=value is not None and d.UNKNOWN not in value
                          and case.expected[1] == "either" and value[1] == "both")
        counts, costs = menu.costs(panel, slots, mapping, mapped, batch, answers, count_tokens)
        results[mode] = dict(totals=totals, pairs=d.paired(panel, predictions), edits=counts,
                             tokens=costs["tokens"])
    result = dict(stamp=STAMP, usage=usage, results=results)
    d.seal(out, result, live)
    return result, translated


def replay(out, live, count_tokens):
    report, _ = checkpoint(out, live, count_tokens)
    return report


def direction_plan(panel, slots):
    fresh, _, fresh_slots, _, _ = plan()
    extra, sources = menu.targets(panel, slots)
    more, other = menu.targets(fresh, fresh_slots)
    return extra | more, sources, other


def direction(out, panel, jobs, slots, tokens, live, *, audit=False):
    fresh, _, fresh_slots, _, _ = plan()
    _, translated = checkpoint(out, False, tokens)
    extra, sources, other = direction_plan(panel, slots)
    inputs = {}
    for mode, new in translated.items():
        _, primary = menu.checkpoint(out, panel, jobs, slots, tokens, False, mode)
        inputs[mode] = primary, new
    path = out / "direction"
    if live:
        path.mkdir(exist_ok=True)
    replies, usage = d.wave(path, "target", extra, live)
    result = dict(usage=usage)
    for mode, (a, b) in inputs.items():
        result[mode] = dict(original=menu.direction_score(panel, slots, a, extra, sources, replies, tokens),
                            fresh=menu.direction_score(fresh, fresh_slots, b, extra, other, replies, tokens))
    d.seal(path, result, live)
    if audit:
        return {mode: dict(
            original=menu.direction_score(panel, slots, a, extra, sources, replies, tokens, supplied=True),
            fresh=menu.direction_score(fresh, fresh_slots, b, extra, other, replies, tokens, supplied=True))
            for mode, (a, b) in inputs.items()}
    return result
