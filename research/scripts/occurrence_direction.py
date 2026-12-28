"""Read direction once across the two branches, reusing sealed threshold and decision replies."""
import argparse
import inspect
import json
import sys
from collections import Counter
from itertools import product

from . import dependency as d, lifetime as l, occurrence as o, occurrence_links as links
from .futures_local import payload

STAMP = "e160bc83a024558f8772cc30b33f6085534f67187ae2f4e907e874a682636dc3"
TRANSFER = "c6b03a983ceb93bf7e10f71c0abb70befe770537fe2c1b644dd78bcf4f875cf0"
TASK = """Read the two branches of a manifest delivery proposal as data.
The recipient is the person who receives the manifest. The rule specifies when to stop delivery.
Which field receives a new value? Choose recipient if the rule determines who gets the manifest.
Choose rule if the addressee determines when to stop. Return the assigned field in target as JSON."""


def schedule(groups):
    jobs, slots = {}, {}
    for g, cases in groups.items():
        for i, c in enumerate(cases):
            parts = links.partitions(c.names, c.message)
            if parts:
                source = [c.message[start:end].strip() for start, end in sorted(parts[0])]
                job = d.request(TASK, d.encode(source), dict(target=d.choice(l.t.FIELDS)))
                key = d.key(job)
                slots[g, i] = key
                jobs[key] = job
    return jobs, slots


def combine(parts, order, direction):
    branches = [p | dict(target=direction) if p and direction else None for p in parts[:2]]
    return links.interpret([*branches, parts[2]], order)


def evaluate(groups, base, extra, tokens):
    jobs, slots, replies = base
    added, refs, raw = extra
    all_jobs, all_replies = jobs | added, replies | raw
    answers = {k: all_replies[k] if d.valid(job, all_replies[k]) else None for k, job in all_jobs.items()}
    costs = {k: d.input_tokens(job, tokens) + tokens(d.encode(all_replies[k])) for k, job in all_jobs.items()}
    results = {}
    for g, cases in groups.items():
        rows, passed = [], []
        for order in (0, 1):
            hits, row, bills = set(), Counter(), []
            for i, c in enumerate(cases):
                keys = [slots.get((g, i, order, j)) for j in range(3)]
                ref = refs.get((g, i))
                answer = answers.get(ref)
                target = answer["target"] if answer else None
                parts = [answers.get(k) for k in keys]
                edit, status, program = combine(parts, order, target)
                keys = [k for k in (*keys, ref) if k]
                if c.kind in ("cycle", "missing"):
                    row.update(unsupported=program is not None, control_tokens=sum(costs[k] for k in keys))
                    continue
                bills.extend(keys)
                expected_target = l.t.FIELDS[c.edit[0]]
                # Offline diagnostic only. Supplying direction isolates threshold failures.
                mapping = combine(parts, order, expected_target)[0]
                row.update(mapping=mapping == c.edit, direction=target == expected_target,
                           unresolved=(program if c.status else edit) is None)
                gold = ("ignore", False) if c.status == "rejected" else (c.edit, c.status == "live")
                correct = program == gold if c.status else edit == c.edit
                for test in c.tests:
                    first, last = o.expected(c, test)
                    now, later = l.execute(program, *test)
                    correct &= now == first and later == last
                    row.update(initial=now == first, final=later == last,
                               false_allow=later is not None and later[1] > last[1])
                if correct:
                    hits.add(i)
            row.update(complete=len(hits), calls=len(bills), tokens=sum(costs[k] for k in bills),
                       distinct=len(set(bills)), cached_tokens=sum(costs[k] for k in set(bills)))
            rows.append(row)
            passed.append(hits)
        stable = passed[0] & passed[1]
        pairs = Counter()
        if g in ("development", "fresh"):
            for i in range(0, len(cases), 2):
                c = cases[i]
                if c.tests:
                    pairs["rejected" if c.status == "rejected" else c.kind] += {i, i+1} <= stable
        results[g] = dict(rows=rows, stable=len(stable), pairs=pairs, correct=sorted(stable))
    return dict(results=results)


def fingerprint(groups, jobs, slots):
    original = links.fingerprint(groups, *links.schedule(groups))
    if original != links.STAMP:
        raise ValueError("changed branch inputs")
    return d.key([original, [d.key(payload(j)) for j in jobs.values()], list(slots.items()),
                  inspect.getsource(combine), inspect.getsource(evaluate)])


def transfer_panel():
    people = ("Sumi", "Jay")
    tests = tuple((tuple(1-x for x in prior), l.t.FIELDS.index(f))
                  for prior, f in l.t.design()["example"])
    decisions = {
        "once": "Adopt the whole proposal once and retain its result regardless of future revisions.",
        "live": "Adopt the whole proposal and rerun it whenever the inputs change.",
        "rejected": "The entire proposal was withdrawn without taking effect.",
    }

    def relative(person, field):
        return (f"Use {person} as recipient under the other policy.",
                f"Set the hold condition for {person} to the reverse of the other person's.")[field]

    for field, bit in product(range(2), repeat=2):
        x, y = people[::(-1 if bit else 1)]
        one = (f"Send the form to {x} if either check on its own can prevent dispatch.",
               f"With {x} as recipient, suspend dispatch upon a freeze or an audit or both.")[field]
        both = (f"Send the form to {y} if a hold needs both a freeze and an audit.",
                f"With {y} as recipient, suspend dispatch only when a freeze coincides with an audit.")[field]
        pairs = [("explicit", one, both), ("relative", one, relative(y, field)),
                 ("relative", both, relative(x, field)), ("missing", one, f"The policy for {y} is undecided.")]
        if not bit:
            pairs.append(("cycle", relative(x, field), relative(y, field)))
        for kind, a, b in pairs:
            for status, decision in decisions.items():
                control = kind in ("cycle", "missing")
                if control and status != "live":
                    continue
                for left, right in ((a, b), (b, a)):
                    message = " ".join((left, decision, right))
                    yield links.Example(people, message, (field, bit, 1-bit), status, kind,
                                        () if control else tests)


def transfer_audit(cases, jobs, index, refs, replies, tokens):
    """Compare errors at matched states, retaining both orders of the linked reader."""
    answers = {k: replies[k] if d.valid(job, replies[k]) else None for k, job in jobs.items()}
    rows, direct, correct = [Counter(), Counter()], Counter(), set()
    for i, c in enumerate(cases):
        if not c.tests:
            continue
        keys = [index["fresh", i, "direct", j] for j in range(len(c.tests))]
        direct["first_use"] += d.input_tokens(jobs[keys[0]], tokens) + tokens(d.encode(replies[keys[0]]))
        old = [l.unpack(c.names, answers[k]) for k in keys]
        truth = [o.expected(c, test) for test in c.tests]
        if old == truth:
            correct.add(i)
        if i % 2 and {i-1, i} <= correct:
            direct["rejected" if c.status == "rejected" else c.kind] += 1
        direction = answers[refs["fresh", i]]
        for order, row in enumerate(rows):
            parts = [answers[index["fresh", i, order, j]] for j in range(3)]
            _, status, program = combine(parts, order, direction["target"] if direction else None)
            row.update(decision_error=status != c.status,
                       rejected_applied=c.status == "rejected" and program not in (None, ("ignore", False)))
            for test, (_, prior), (_, gold) in zip(c.tests, old, truth, strict=True):
                _, new = l.execute(program, *test)
                row.update(gain=new == gold and prior != gold, loss=new != gold and prior == gold,
                           wrong=new is not None and new != gold, unresolved=new is None)
    return dict(direct=direct, shared=rows)


def transfer(args):
    groups = {"fresh": tuple(transfer_panel())}
    base, index = links.schedule(groups)
    extra, refs = schedule(groups)
    stamp = d.key([links.fingerprint(groups, base, index),
                   [d.key(payload(j)) for j in extra.values()], list(refs.items()),
                   inspect.getsource(combine), inspect.getsource(evaluate)])
    if stamp != TRANSFER:
        raise ValueError(f"changed transfer experiment {stamp}")
    jobs = base | extra
    if args.plan:
        print(d.encode(dict(stamp=stamp, requests=len(jobs))))
        return

    def score(answers, tokens):
        original = links.score(groups, base, index, answers, tokens)
        joint = evaluate(groups, (base, index, answers), (extra, refs, answers), tokens)
        return dict(local=original["results"]["fresh"], shared=joint["results"]["fresh"])

    out = d.BASE / "results" / "occurrence-transfer" / stamp[:16]
    report, replies = l.experiment(out, stamp, jobs, args.run, score)
    if args.audit:
        from compactbench.tokens import count_tokens
        report = transfer_audit(groups["fresh"], jobs, index, refs, replies, count_tokens)
    print(f"{out} report {d.key(report)}", file=sys.stderr)
    print(json.dumps(report, sort_keys=True, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    parser.add_argument("--transfer", action="store_true", help="Use the independent middle-decision panel")
    mode.add_argument("--audit", action="store_true", help="Audit paired errors on the sealed transfer panel")
    mode.add_argument("--run", action="store_true", help="Fill missing local Qwen4 direction replies")
    args = parser.parse_args()
    if not args.run:
        sys.addaudithook(d.offline)
    if args.transfer or args.audit:
        return transfer(args)
    groups = links.panels()
    jobs, slots = schedule(groups)
    stamp = fingerprint(groups, jobs, slots)
    if stamp != STAMP:
        raise ValueError(f"changed direction experiment {stamp}")
    if args.plan:
        print(d.encode(dict(stamp=stamp, requests=len(jobs))))
        return
    root = d.BASE / "results" / "occurrence-links" / links.STAMP[:16]
    original, index = links.schedule(groups)
    parent, replies = l.experiment(root, links.STAMP, original, False,
                                   lambda r, t: links.score(groups, original, index, r, t))

    def score(raw, tokens):
        return dict(parent=d.key(parent), **evaluate(groups, (original, index, replies), (jobs, slots, raw), tokens))

    report, _ = l.experiment(root / stamp[:16], stamp, jobs, args.run, score)
    print(f"{root / stamp[:16]} report {d.key(report)}", file=sys.stderr)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
