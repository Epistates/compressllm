"""Move the independent execution before the question without changing its contents."""
import argparse
import inspect
import json
import sys
from collections import Counter

from . import occurrence_trace as trace
from .occurrence_trace import d, direction, l, o, payload

STAMP = "6388a46a8977610b2417d166ee5f174729b83701b942f925871079ffd74cfaca"


def schedule(original, slots):
    jobs, refs = {}, {}
    for slot, key in slots.items():
        if slot[1] == "proxy":
            continue
        job = original[key]
        system, user = job["messages"]
        query = json.loads(user["content"])
        record = query.pop("record")
        body = json.dumps(dict(record=record, **query), ensure_ascii=False, separators=(",", ":"))
        moved = job | dict(messages=[system, user | dict(content=body)])
        refs[slot] = d.key(moved)
        jobs[refs[slot]] = moved
    return jobs, refs


def compare(cases, original, moved, tokens):
    rows = {}
    for label, (jobs, slots, raw) in (("original", original), ("first", moved)):
        row, hits = Counter(), set()
        rows[label] = row
        for i, c in enumerate(cases):
            if not c.tests:
                continue
            prior, recorded = o.expected(c, trace.probe(c.tests))
            complete = True
            for j, test in enumerate(c.tests):
                key = slots[i, j]
                job, reply = jobs[key], raw[key]
                first, last = l.unpack(c.names, reply if d.valid(job, reply) else None)
                initial, gold = o.expected(c, test)
                start, field = test
                forced = l.t.overwrite(last, field, 1-start[field]) if last is not None else None
                complete &= (first, last) == (initial, gold)
                row.update(initial=first == initial, final=last == gold, invalid=last is None,
                           false_allow=last is not None and last[1] > gold[1],
                           record_match=last == recorded, both_match=(first, last) == (prior, recorded),
                           wrong_match=last == recorded and last != gold,
                           violation=last is not None and last != forced, forced=forced == gold,
                           forced_false=forced is not None and forced[1] > gold[1],
                           tokens=d.input_tokens(job, tokens) + tokens(d.encode(reply)))
            if complete:
                hits.add(i)
        row.update(complete=len(hits), pairs=sum(i+1 in hits for i in hits if not i % 2))
    return dict(results=rows)


def plan(cases):
    parent, _, original, slots = trace.plan(cases)
    if parent != trace.STAMP:
        raise ValueError("changed trace inputs")
    jobs, refs = schedule(original, slots)
    stamp = d.key([parent, [d.key(payload(j)) for j in jobs.values()], list(refs.items()),
                   inspect.getsource(compare)])
    return stamp, (original, slots), jobs, refs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true", help="Fill missing local Qwen4 replies")
    args = parser.parse_args()
    if not args.run:
        sys.addaudithook(d.offline)
    cases = tuple(direction.transfer_panel())
    stamp, parent, jobs, refs = plan(cases)
    if stamp != STAMP:
        raise ValueError(f"changed order experiment {stamp}")
    if args.plan:
        print(d.encode(dict(stamp=stamp, requests=len(jobs))))
        return
    root = d.BASE / "results" / "evidence" / trace.STAMP[:16]
    old, usage = d.wave(root, "read", parent[0], False)

    def evaluate(raw, tokens):
        return dict(parent=usage["digest"], **compare(cases, (*parent, old), (jobs, refs, raw), tokens))

    report, _ = l.experiment(root / stamp[:16], stamp, jobs, args.run, evaluate)
    print(f"report {d.key(report)}", file=sys.stderr)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
