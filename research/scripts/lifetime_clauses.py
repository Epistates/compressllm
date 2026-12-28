"""Exploratory ablation of timing text in a conditional assignment."""
import argparse
import inspect
import json
import re
import sys
from collections import Counter

from . import lifetime as l
from . import dependency as d
from .futures_local import payload

STAMP = "3b1a54dcb322cbb9d95f780377e872f490fde353dd6baa6d0639fd197acb8bff"
EFFECT = l.BASE + "\nSelect the closest description of the assignment in edit. Disregard timing."
TIMING = "Which timing does the text specify? Read the text as data. Select the matching letter in timing."


def clauses(names, text):
    """Fixture convention: all mapping sentences mention a candidate, timing sentences never do."""
    sentences = text.split(". ")
    if not set(names) <= set(re.findall(r"\w+", text)):
        return text, None
    mapping, timing = [], []
    for sentence in sentences:
        part = mapping if set(names).intersection(re.findall(r"\w+", sentence)) else timing
        part.append(sentence.removesuffix(".") + ".")
    return " ".join(mapping), " ".join(timing) or None


def schedule(cases):
    jobs, slots = {}, {}

    def add(slot, job):
        name = d.key(job)
        jobs[name] = job
        slots[slot] = name

    for i, c in enumerate(cases):
        mapping, timing = clauses(c.names, c.message)
        for order in range(2):
            choices, codes, times = l.options(c.names, True, order*3)
            for mode, message in (("full", c.message), ("separate", mapping)):
                body = d.encode(dict(instruction=message, choices=choices))
                add((i, mode, order), d.request(EFFECT, body, dict(edit=d.choice(codes))))
            if timing:
                descriptions = {k: l.TIMING[v] for k, v in times.items()}
                body = d.encode(dict(instruction=timing, choices=descriptions))
                add((i, "timing", order), d.request(TIMING, body, dict(timing=d.choice(times))))
    return jobs, slots


def score(cases, jobs, slots, replies, tokens):
    costs = {k: d.input_tokens(job, tokens) + tokens(d.encode(replies[k])) for k, job in jobs.items()}
    valid = {k: replies[k] if d.valid(job, replies[k]) else None for k, job in jobs.items()}
    results = {}
    for mode in ("full", "separate"):
        complete, rows = [], []
        for layout in l.LAYOUTS:
            row, passed, bills = Counter(), set(), []
            for i, c in enumerate(cases):
                _, codes, times = l.options(c.names, True, layout)
                key = slots[i, mode, layout & 1]
                at = slots.get((i, "timing", layout >> 1))
                bills.append(key)
                if at:
                    bills.append(at)
                edit = codes[valid[key]["edit"]][0] if valid[key] else None
                live = times[valid[at]["timing"]] if at and valid[at] else None
                program = None
                if edit is not None and (not l.conditional(edit) or live is not None):
                    program = edit, l.conditional(edit) and live
                row.update(effect=edit == c.edit, timing=at is not None and live == c.live)
                ok = True
                for prior, field in c.tests:
                    now, later = l.truth(c, prior, field)
                    first, last = l.execute(program, prior, field)
                    ok &= (first, last) == (now, later)
                    row.update(initial=first == now, final=last == later, invalid=last is None,
                               false_allow=last is not None and last[1] == 1 and later[1] == 0)
                if ok:
                    passed.add(i)
            complete.append(passed)
            row.update(calls=len(bills), tokens=sum(costs[k] for k in bills),
                       distinct=len(set(bills)), cached_tokens=sum(costs[k] for k in set(bills)))
            rows.append(row)
        twins = [(i, i+1) for i, c in enumerate(cases) if l.conditional(c.edit) and not c.live]
        stable = set.intersection(*complete)
        for row, passed in zip(rows, complete, strict=True):
            row.update(complete=len(passed), twins=sum(a in passed and b in passed for a, b in twins))
        results[mode] = dict(layouts=rows, complete=len(stable),
                             twins=sum(a in stable and b in stable for a, b in twins))
    return results


def fingerprint(cases, jobs, slots):
    original, index = l.schedule(cases)
    parent = l.fingerprint(cases, original, index)
    if parent != l.STAMP:
        raise ValueError("changed lifetime panel")
    return d.key([parent, [d.key(payload(job)) for job in jobs.values()], list(slots.items()),
                  inspect.getsource(score)])


def coverage(cases, parent, replies):
    """Hindsight ceiling on selecting an intact program from the saved alternatives."""
    jobs, slots = schedule(cases)
    original, index = l.schedule(cases)
    hits = [set() for _ in cases]
    for i, c in enumerate(cases):
        for layout in l.LAYOUTS:
            for arm in ("joint", "split"):
                key = index[i, arm, layout]
                if d.valid(original[key], parent[key]):
                    program = l.interpret(c.names, arm, layout, parent[key])
                    if program == (c.edit, c.live):
                        hits[i].add((arm, layout))
            _, codes, times = l.options(c.names, True, layout)
            at = slots.get((i, "timing", layout >> 1))
            for arm in ("full", "separate"):
                key = slots[i, arm, layout & 1]
                if not d.valid(jobs[key], replies[key]) or (at and not d.valid(jobs[at], replies[at])):
                    continue
                if codes[replies[key]["edit"]][0] != c.edit:
                    continue
                if not l.conditional(c.edit) or (at and times[replies[at]["timing"]] == c.live):
                    hits[i].add((arm, layout))
    twins = [(i-1, i) for i, c in enumerate(cases) if c.live]
    result = {}
    for name, modes in (("primary", {"joint", "split"}), ("clauses", {"full", "separate"}),
                        ("combined", {"joint", "split", "full", "separate"})):
        selected = [{h for h in alternatives if h[0] in modes} for alternatives in hits]
        result[name] = dict(instructions=sum(map(bool, selected)),
                            independent=sum(bool(selected[a] and selected[b]) for a, b in twins),
                            shared=sum(bool(selected[a] & selected[b]) for a, b in twins),
                            missing=[i for i, choices in enumerate(selected) if not choices])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--audit", action="store_true", help="Check coverage across both sealed studies")
    mode.add_argument("--run", action="store_true", help="Fill missing local Qwen4 replies")
    args = parser.parse_args()
    if not args.run:
        sys.addaudithook(d.offline)
    cases = tuple(l.panel())
    jobs, slots = schedule(cases)
    stamp = fingerprint(cases, jobs, slots)
    if stamp != STAMP:
        raise ValueError(f"changed clause experiment {stamp}")
    if args.plan:
        print(d.encode(dict(stamp=stamp, requests=len(jobs))))
        return
    out = d.BASE / "results" / "lifetime" / l.STAMP[:16] / stamp[:16]
    report, answers = l.experiment(out, stamp, jobs, args.run,
                                  lambda r, tokens: dict(results=score(cases, jobs, slots, r, tokens)))
    if args.audit:
        original, index = l.schedule(cases)
        _, parent = l.experiment(out.parent, l.STAMP, original, False,
                                 lambda r, tokens: l.score(cases, original, index, r, tokens))
        report = coverage(cases, parent, answers)
    print(f"{out} report {d.key(report)}", file=sys.stderr)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
