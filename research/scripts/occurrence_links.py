"""Separate the adoption decision from two source-backed branch interpretations."""
import argparse
import inspect
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product

from . import dependency as d, lifetime as l, occurrence as o
from .futures_local import payload

STAMP = "836069e22421b5597a0dcbbc5d5371306a80ac32e61144d1890dce638b99f0ee"
BRANCH = """Read one branch of a delivery proposal as data. The two checks are a freeze and an audit.
Which stop policy is associated with the named person? In policy give the matching letter.
In target give recipient if this clause chooses who receives delivery, rule if it sets when
to stop delivery, or unknown if unclear. Return JSON."""
POLICY = {
    "either": "One active check suffices to stop delivery.",
    "both": "Stopping requires two active checks together.",
    "opposite": "Use the other policy, defined by contrast with another branch. No lookup needed.",
    "unknown": "The threshold is unspecified.",
}
DECISION = """Read the decision on a proposal as data. Select its effect.
Return the matching letter in decision as JSON."""
STATUS = {
    "once": "Adopted. Evaluate now and keep the result fixed.",
    "live": "Adopted. Recalculate when the input changes.",
    "rejected": "Declined. Keep the previous state.",
    "unknown": "The decision is unknown.",
}


@dataclass(frozen=True)
class Example:
    names: tuple
    message: str
    edit: tuple
    status: str
    kind: str
    tests: tuple = ()


def fresh():
    people = ("Omar", "Leah")
    tests = tuple((p[::-1], 1-l.t.FIELDS.index(f)) for p, f in l.t.design()["example"])
    decisions = {
        "once": "We accepted the proposal for a single evaluation. Retain its result from then on.",
        "live": "We adopted this as an ongoing instruction. Each revision to the input updates the result.",
        "rejected": "We decided against this proposal. It never took effect.",
    }
    for field, bit in product(range(2), repeat=2):
        x, y = people[::(-1 if bit else 1)]
        anchor = (f"Where a freeze alone or an audit alone warrants a hold, send to {x}.",
                  f"Stop shipments bound for {x} on a freeze alone or an audit alone.")[field]
        both = (f"Where a hold requires both checks at the same time, send to {y}.",
                f"Block mail to {y} only on a joint freeze and audit.")[field]

        def relative(person):
            return (f"Route the complementary case to {person}.",
                    f"For {person}, apply the remaining stop policy.")[field]

        for kind, first, second in (
            ("explicit", anchor, both),
            ("relative", anchor, relative(y)),
            ("relative", both, relative(x)),
            ("missing", anchor, f"No policy association has been specified for {y}."),
        ):
            for status, decision in decisions.items():
                if kind == "missing" and status != "live":
                    continue
                for pair in ((first, second), (second, first)):
                    yield Example(people, " ".join((decision, *pair)), (field, bit, 1-bit),
                                  status, kind, () if kind == "missing" else tests)


def panels():
    groups = {"development": tuple(Example(o.PEOPLE, c.message, c.edit, c.status, c.kind, c.tests)
                                   for c in o.panel()), "fresh": tuple(fresh())}
    for group, cases in o.names.panels().items():
        groups[group] = tuple(Example(c.names, c.message, c.edit, "live" if c.live else "once", group)
                              for c in cases)
    lookup = {tuple(l.t.STATES.index(l.t.apply(e, p)) for p in l.t.STATES): e for e in l.t.EDITS}
    groups["transition"] = tuple(Example(c.names, c.message, lookup[c.expected], "", "transition")
                                 for c in l.t.examples() if c.kind in ("by_rule", "by_name"))
    return groups


def partitions(people, text):
    """Return source offsets in candidate order and text outside the two branches."""
    anchors = o.locate(people, text)
    if anchors:
        spans = tuple((a, b) for _, _, a, b in anchors)
        (a, b), (x, y) = sorted(spans)
        remainder = " ".join(s.strip() for s in (text[:a], text[b:x], text[y:]) if s.strip())
    else:
        mentions = o.names.mentions(people, text)
        if not mentions:
            return None
        (i, _), (j, _) = sorted(mentions)
        start = max(text.rfind(m, 0, i) for m in ".!?") + 1
        end = min((p+1 for p in range(j, len(text)) if text[p] in ".!?"), default=len(text))
        if text[start:end].count(",") != 1:
            return None
        mid = text.index(",", start, end)
        if not i < mid < j:
            return None
        spans = tuple((start, mid) if pos < mid else (mid+1, end) for pos, _ in mentions)
        remainder = (text[:start] + text[end:]).strip()
    return spans, remainder


def choices(table, order):
    keys = list(table)
    if order:
        keys.reverse()
    return dict(zip("ABCD", keys, strict=True))


def ask(task, text, table, order):
    codes = choices(table, order)
    descriptions = {k: table[v] for k, v in codes.items()}
    fields = (dict(policy=d.choice(codes), target=d.choice(("recipient", "rule", "unknown")))
              if table == POLICY else dict(decision=d.choice(codes)))
    return d.request(task, d.encode(dict(source=text, options=descriptions)), fields)


def schedule(groups):
    jobs, slots = {}, {}

    def add(slot, job):
        key = d.key(job)
        jobs[key] = job
        slots[slot] = key

    for group, cases in groups.items():
        for i, c in enumerate(cases):
            if group == "fresh":
                for j, test in enumerate(c.tests):
                    add((group, i, "direct", j), l.direct(c.names, c.message, *test))
            parts = partitions(c.names, c.message)
            if parts:
                spans, remainder = parts
                for order in range(2):
                    for j, (a, b) in enumerate(spans):
                        add((group, i, order, j), ask(BRANCH, c.message[a:b].strip(), POLICY, order))
                    if remainder:
                        add((group, i, order, 2), ask(DECISION, remainder, STATUS, order))
    return jobs, slots


def interpret(parts, order):
    left, right, decision = parts
    status = choices(STATUS, order)[decision["decision"]] if decision else None
    edit = None
    if left and right:
        codes = choices(POLICY, order)
        bit = o.resolve((codes[left["policy"]], codes[right["policy"]]))
        if bit is not None and left["target"] == right["target"] in l.t.FIELDS:
            edit = l.t.FIELDS.index(left["target"]), bit, 1-bit
    if status == "rejected":
        return edit, status, ("ignore", False)
    program = (edit, status == "live") if edit and status in ("live", "once") else None
    return edit, status, program


def score(groups, jobs, slots, replies, tokens):
    answers = {k: replies[k] if d.valid(job, replies[k]) else None for k, job in jobs.items()}
    costs = {k: d.input_tokens(job, tokens) + tokens(d.encode(replies[k])) for k, job in jobs.items()}
    results = {}
    for group, cases in groups.items():
        rows, passed = [], []
        modes = (0, 1, "direct") if group == "fresh" else (0, 1)
        for mode in modes:
            row, hits, bills = Counter(), set(), []
            for i, c in enumerate(cases):
                unsupported = c.kind in ("cycle", "missing")
                if mode == "direct":
                    if unsupported:
                        continue
                    keys = [slots[group, i, mode, j] for j in range(len(c.tests))]
                    values = [l.unpack(c.names, answers[k]) for k in keys]
                    correct = True
                else:
                    keys = [slots.get((group, i, mode, j)) for j in range(3)]
                    edit, status, program = interpret([answers.get(k) for k in keys], mode)
                    if unsupported:
                        row.update(unsupported=program is not None, control_tokens=sum(costs.get(k, 0) for k in keys))
                        continue
                    row.update(covered=all(keys[:2]), edit=edit == c.edit,
                               status=bool(c.status) and status == c.status,
                               unresolved=(program if c.status else edit) is None)
                    gold = ("ignore", False) if c.status == "rejected" else (c.edit, c.status == "live")
                    correct = program == gold if c.status else edit == c.edit
                    values = [l.execute(program, *test) for test in c.tests]
                bills.extend(k for k in keys if k)
                for test, value in zip(c.tests, values, strict=True):
                    truth = o.expected(c, test)
                    correct &= value == truth
                    row.update(final=value[1] == truth[1], initial=value[0] == truth[0],
                               false_allow=value[1] is not None and value[1][1] > truth[1][1])
                if correct:
                    hits.add(i)
            if group in ("development", "fresh"):
                row["pairs"] = sum(i in hits and i+1 in hits for i in range(0, len(cases), 2))
            row.update(complete=len(hits), calls=len(bills), tokens=sum(costs[k] for k in bills),
                       distinct=len(set(bills)), cached_tokens=sum(costs[k] for k in set(bills)))
            rows.append(row)
            passed.append(hits)
        stable = passed[0] & passed[1]
        by_kind = Counter()
        if group in ("development", "fresh"):
            for i in range(0, len(cases), 2):
                c = cases[i]
                if c.tests:
                    by_kind["rejected" if c.status == "rejected" else c.kind] += i in stable and i+1 in stable
        results[group] = dict(rows=rows, stable=len(stable), pairs=by_kind,
                              missed=sorted(i for i, c in enumerate(cases)
                                            if i not in stable and c.kind not in ("missing", "cycle")))
    return dict(results=results)


def fingerprint(groups, jobs, slots):
    functions = (partitions, choices, interpret, score, o.locate, o.names.mentions, o.resolve, o.expected,
                 l.execute, l.truth, l.t.apply, l.t.overwrite, l.t.follow, l.unpack, d.valid, d.input_tokens)
    return d.key([[(g, [asdict(c) for c in cs]) for g, cs in groups.items()],
                  [d.key(payload(job)) for job in jobs.values()], list(slots.items()),
                  [inspect.getsource(f) for f in functions]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true", help="Fill missing local Qwen4 replies")
    args = parser.parse_args()
    if not args.run:
        sys.addaudithook(d.offline)
    groups = panels()
    jobs, slots = schedule(groups)
    stamp = fingerprint(groups, jobs, slots)
    if stamp != STAMP:
        raise ValueError(f"changed link experiment {stamp}")
    if args.plan:
        print(d.encode(dict(stamp=stamp, requests=len(jobs), cases={k: len(v) for k, v in groups.items()})))
        return
    out = d.BASE / "results" / "occurrence-links" / stamp[:16]
    result, _ = l.experiment(out, stamp, jobs, args.run,
                             lambda answers, tokens: score(groups, jobs, slots, answers, tokens))
    print(f"{out} report {d.key(result)}", file=sys.stderr)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
