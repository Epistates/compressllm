"""Can a source name identify a binary mapping without a threshold dictionary?"""
import argparse
import inspect
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, replace

from . import assignment_spans as a, dependency as d, lifetime as l
from .futures_local import payload

STAMP = "e6a735affe482956457ed3db91c5f5b5050ddbb57f27a3536d8b11c14929a29c"
SWAP = "c05d198202fdec39302478877050e65c349eb6dfab0d3719a7bbc1a346f43db9"
TASK = a.TASK + """
In target give the field that receives the new value, recipient or rule.
In either_name copy the name associated with a stop on a single restriction.
The other person is associated with a stop requiring both restrictions."""


def panels():
    return {"spans": tuple(a.panel()),
            "lifetime": tuple(c for c in l.panel() if l.conditional(c.edit))}


def mentions(names, text):
    """Require unambiguous occurrences of both candidates, with no policy vocabulary."""
    offsets = []
    for name in names:
        matches = list(re.finditer(r"\b" + re.escape(name) + r"\b", text))
        if len(matches) != 1:
            return None
        offsets.append(matches[0].span())
    return tuple(offsets)


def schedule(groups):
    jobs, slots = {}, {}
    for group, cases in groups.items():
        for i, c in enumerate(cases):
            if not mentions(c.names, c.message):
                continue
            for order in a.ORDERS:
                def choices(values):
                    return d.choice(values[::-1] if order else values)

                job = d.request(TASK, d.encode(dict(candidates=c.names, instruction=c.message)),
                                dict(target=choices(l.t.FIELDS), either_name=choices(c.names),
                                     timing=choices(("once", "live"))))
                key = d.key(job)
                jobs[key] = job
                slots[group, i, order] = key
    return jobs, slots


def program(names, answer):
    if not answer:
        return None
    bit = names.index(answer["either_name"])
    # In a binary bijection the inverse has the same identity/swap permutation.
    return (l.t.FIELDS.index(answer["target"]), bit, 1-bit), answer["timing"] == "live"


def score(groups, jobs, slots, replies, tokens):
    results = {}
    for group, cases in groups.items():
        rows, complete = [], []
        for order in a.ORDERS:
            passed, row = set(), Counter()
            for i, c in enumerate(cases):
                k = slots.get((group, i, order))
                answer = None
                if k:
                    row.update(calls=1, tokens=d.input_tokens(jobs[k], tokens) + tokens(d.encode(replies[k])))
                    if d.valid(jobs[k], replies[k]):
                        answer = replies[k]
                p = program(c.names, answer)
                row.update(direction=bool(p and p[0][0] == c.edit[0]),
                           mapping=bool(p and p[0][1:] == c.edit[1:]),
                           timing=bool(p and p[1] == c.live), unresolved=p is None)
                ok = True
                for test in c.tests:
                    now, after = l.truth(c, *test)
                    first, last = l.execute(p, *test)
                    ok &= first == now and last == after
                    row.update(initial=first == now, final=last == after,
                               false_allow=last is not None and last[1] > after[1])
                if ok:
                    passed.add(i)
            row.update(a.groups(cases, passed))
            rows.append(row)
            complete.append(passed)
        stable = set.intersection(*complete)
        results[group] = dict(orders=rows, stable=a.groups(cases, stable),
                              absent=sorted(set(range(len(cases))) - set.union(*complete)))
    return dict(results=results)


def fingerprint(groups, jobs, slots):
    functions = (mentions, program, score, a.groups, l.truth, l.execute, l.t.apply, l.t.follow,
                 l.t.overwrite, d.input_tokens, d.valid)
    return d.key([[(g, [asdict(c) for c in cases]) for g, cases in groups.items()],
                  [d.key(payload(j)) for j in jobs.values()], list(slots.items()),
                  [inspect.getsource(f) for f in functions]])


def order_audit(groups, jobs, slots, replies):
    """Check first-mention bias and the four previously uncovered lifetime cases."""
    old = tuple(l.panel())
    missing = {old[i]: i for i in (29, 30, 39, 40)}
    result = {}
    for group, cases in groups.items():
        rows = []
        for order in a.ORDERS:
            row, recovered = Counter(), []
            for i, c in enumerate(cases):
                key = slots.get((group, i, order))
                if key is None or not d.valid(jobs[key], replies[key]):
                    continue
                edit, live = program(c.names, replies[key])
                offsets = mentions(c.names, c.message)
                first = offsets.index(min(offsets))
                row.update(first=edit[1] == first, first_correct=c.edit[1] == first,
                           second_correct=edit[1] == c.edit[1] != first)
                if c in missing and (edit, live) == (c.edit, c.live):
                    recovered.append(missing[c])
            rows.append(dict(row, recovered=recovered))
        result[group] = rows
    return result


def swap(c):
    sentences = c.message.split(". ")
    first, second = (i for i, s in enumerate(sentences) if any(n in s for n in c.names))
    sentences = [s.removesuffix(".") for s in sentences]
    sentences[first], sentences[second] = sentences[second], sentences[first]
    return replace(c, message=". ".join(sentences) + ".")


def paired(cases, old, new):
    rows = []
    for order in a.ORDERS:
        row = Counter()
        for i, c in enumerate(cases):
            def read(source):
                jobs, slots, replies = source
                k = slots["spans", i, order]
                return program(c.names, replies[k]) if d.valid(jobs[k], replies[k]) else None

            left, right = read(old), read(new)
            if left is None or right is None:
                row.update(invalid=1)
                continue
            first = mentions(c.names, c.message)[0][0] > mentions(c.names, c.message)[1][0]
            row.update(switched=left[0][1] != right[0][1],
                       followed_first=left[0][1] == first and right[0][1] != first,
                       both_mappings=left[0][1] == right[0][1] == c.edit[1],
                       same_direction=left[0][0] == right[0][0], same_timing=left[1] == right[1])
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    parser.add_argument("--swap", action="store_true", help="Exchange the two source branches")
    mode.add_argument("--audit", action="store_true", help="Replay source order and earlier misses")
    mode.add_argument("--run", action="store_true", help="Fill missing local Qwen4 replies")
    args = parser.parse_args()
    if not args.run:
        sys.addaudithook(d.offline)
    groups = panels()
    jobs, slots = schedule(groups)
    stamp = fingerprint(groups, jobs, slots)
    if stamp != STAMP:
        raise ValueError(f"changed name experiment {stamp}")
    if args.swap:
        original = groups, jobs, slots
        groups = {"spans": tuple(map(swap, groups["spans"]))}
        jobs, slots = schedule(groups)
        stamp = d.key([STAMP, fingerprint(groups, jobs, slots), inspect.getsource(paired)])
        if stamp != SWAP:
            raise ValueError(f"changed order experiment {stamp}")
        if args.plan:
            print(d.encode(dict(stamp=stamp, requests=len(jobs))))
            return
        base, base_jobs, base_slots = original
        _, base_replies = l.experiment(d.BASE / "results" / "assignment-names" / STAMP[:16],
                                       STAMP, base_jobs, False,
                                       lambda r, t: score(base, base_jobs, base_slots, r, t))
    if args.plan:
        old = [c for c in l.t.examples() if c.kind in ("by_name", "by_rule")]
        coverage = {name: dict(total=len(cases),
                               pairs=sum(bool(a.bind(c.names, c.message)) for c in cases),
                               names=sum(bool(mentions(c.names, c.message)) for c in cases))
                    for name, cases in (groups | {"transition": old}).items()}
        print(d.encode(dict(stamp=stamp, requests=len(jobs), coverage=coverage)))
        return
    out = d.BASE / "results" / "assignment-names" / stamp[:16]
    result, replies = l.experiment(out, stamp, jobs, args.run,
                                   lambda answers, tokens: score(groups, jobs, slots, answers, tokens))
    if args.swap and args.audit:
        result = paired(base["spans"], (base_jobs, base_slots, base_replies), (jobs, slots, replies))
    elif args.audit:
        result = order_audit(groups, jobs, slots, replies)
    print(f"{out} report {d.key(result)}", file=sys.stderr)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
