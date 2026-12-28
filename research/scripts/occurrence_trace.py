"""Test whether a separate execution can resolve competing readings of one instruction."""
import argparse
import inspect
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product

from . import dependency as d, lifetime as l, occurrence as o
from . import occurrence_direction as direction, occurrence_links as links
from .futures_local import payload

STAMP = "59aca91e7cc64539bf85449dd3832bd120981a4d8b2a85e39022b3eab4b221eb"
PROGRAMS = tuple((edit, live) for edit in l.t.EDITS for live in (False, True)
                 if not live or l.conditional(edit))
MAPPINGS = tuple(p for p in PROGRAMS if p[0] == "ignore" or l.conditional(p[0]))
CONTEXT = """The record shows an independent execution of the same instruction with a different start.
It contains the initial result and the result after its own replacement. Use it as evidence.
Report only the application to the requested start and later replacement outside the record."""


def probe(tests, field=0):
    """Use the fourth starting pair. Never probe a scored starting pair."""
    remaining = set(l.t.STATES) - {prior for prior, _ in tests}
    if len(tests) != 3 or len(remaining) != 1:
        raise ValueError("expected three distinct starting pairs")
    return remaining.pop(), field


def record(names, test, outcome):
    prior, field = test
    domains = names, l.RULES

    def values(pair):
        return {k: domain[v] for k, domain, v in zip(l.t.FIELDS, domains, pair, strict=True)}

    first, last = outcome
    return dict(start=values(prior), first=values(first),
                later={l.t.FIELDS[field]: domains[field][1-prior[field]]}, final=values(last))


def schedule(cases, records):
    jobs, slots = {}, {}
    for i, c in enumerate(cases):
        if not c.tests:
            continue
        proxy = l.direct(c.names, c.message, *probe(c.tests))
        slots[i, "proxy"] = d.key(proxy)
        jobs[d.key(proxy)] = proxy
        for j, test in enumerate(c.tests):
            job = l.direct(c.names, c.message, *test)
            system, user = job["messages"]
            system["content"] += "\n" + CONTEXT
            user["content"] = d.encode(dict(json.loads(user["content"]), record=records[i]))
            slots[i, j] = d.key(job)
            jobs[d.key(job)] = job
    return jobs, slots


def readings(parts, target):
    """Never create a new interpretation by splicing two option layouts."""
    readings = [direction.combine(row, order, target) for order, row in enumerate(parts)]
    statuses = {s for _, s, _ in readings}
    intact = {p for _, _, p in readings if p is not None} if len(statuses) == 1 else set()
    status = next(iter(statuses)) if len(statuses) == 1 else None
    return intact, status


def restrict(programs, test, observed):
    """Treat inconsistent evidence as an empty set, never as agreement."""
    return {p for p in programs if l.execute(p, *test)[:len(observed)] == observed}


def decision(programs, status):
    if status == "rejected":
        return {p for p in programs if p[0] == "ignore"}
    if status in ("once", "live"):
        return {p for p in programs if p[0] != "ignore" and p[1] == (status == "live")}
    return programs


def answers(programs, tests):
    """Each pair may be identifiable before the whole instruction is."""
    def common(values):
        choices = set(values)
        return choices.pop() if len(choices) == 1 else None

    predictions = []
    for test in tests:
        outcomes = [l.execute(p, *test) for p in programs]
        predictions.append((common(v[0] for v in outcomes), common(v[1] for v in outcomes)))
    return predictions


def resolve(programs, status, target, decision_keys, direction_key):
    """Read adoption only on disagreement. Consult direction only if still needed."""
    keys = []
    if len(programs) > 1:
        keys.extend(decision_keys)
        programs = decision(programs, status)
    if len(programs) > 1:
        keys.append(direction_key)
        if target in l.t.FIELDS:
            programs = {p for p in programs if p[0] == "ignore" or l.t.FIELDS[p[0][0]] == target}
    return programs, keys


def measure(row, predictions, gold, baseline):
    complete = predictions == gold
    for (first, last), (initial, truth), (_, old) in zip(predictions, gold, baseline, strict=True):
        row.update(initial=first == initial, final=last == truth,
                   wrong=last is not None and last != truth, unknown=last is None,
                   false_allow=last is not None and last[1] > truth[1],
                   gain=last == truth and old != truth, loss=last != truth and old == truth)
    row.update(complete=complete)
    return complete


def score(cases, parent, extra, tokens):
    jobs, index, refs, raw = parent
    added, slots, new = extra
    raw = raw | new
    jobs = jobs | added
    valid = {k: raw[k] if d.valid(job, raw[k]) else None for k, job in jobs.items()}
    costs = {k: d.input_tokens(job, tokens) + tokens(d.encode(raw[k])) for k, job in jobs.items()}
    rows, hits, bills = defaultdict(Counter), defaultdict(set), defaultdict(list)
    for i, c in enumerate(cases):
        ref = refs["fresh", i]
        target = valid[ref]["target"] if valid[ref] else None
        parts = [[index["fresh", i, order, j] for j in range(3)] for order in (0, 1)]
        keys = [ref, *parts[0], *parts[1]]
        dk = [row[2] for row in parts]
        intact, status = readings([[valid[k] for k in row] for row in parts], target)
        if not c.tests:
            # No execution exists for the unanchored proposals. Never simulate their dummy edit.
            rows["intact"].update(unsupported=bool(intact))
            continue
        test = probe(c.tests)
        trace = o.expected(c, test)
        gold = [o.expected(c, t) for t in c.tests]
        original = [index["fresh", i, "direct", j] for j in range(len(c.tests))]
        baseline = [l.unpack(c.names, valid[k]) for k in original]

        def add(name, predictions, calls, reads=0, programs=None):
            row = rows[name]
            bills[name].extend(calls)
            row.update(records=reads)
            if programs is not None:
                row.update(empty=not programs, ambiguous=len(programs) > 1,
                           excluded=not any([l.execute(p, *t) for t in c.tests] == gold for p in programs))
            if measure(row, predictions, gold, baseline):
                hits[name].add(i)

        def evaluate(name, programs, calls, reads=1):
            add(name, answers(programs, c.tests), calls, reads, programs)

        add("reopen", baseline, original)
        evaluate("intact", intact, keys, 0)
        evaluate("intact_trace", restrict(intact, test, trace), keys)
        evaluate("all_trace", restrict(PROGRAMS, test, trace), [])
        other = probe(c.tests, 1)
        for label, witness, outcome in (("adoption", test, trace[:1]), ("recipient", test, trace),
                                        ("rule", other, o.expected(c, other))):
            possible = restrict(MAPPINGS, witness, outcome)
            evaluate(label + "_only", possible, [])
            evaluate(label + "_decision", decision(possible, status), dk)
            selected, calls = resolve(possible, status, target, dk, ref)
            evaluate(label + "_adaptive", selected, calls)
        if new:
            matched = [slots[i, j] for j in range(len(c.tests))]
            add("reopen_trace", [l.unpack(c.names, valid[k]) for k in matched], matched, len(matched))
            proxy = slots[i, "proxy"]
            generated = l.unpack(c.names, valid[proxy])
            possible = restrict(MAPPINGS, test, generated)
            selected, calls = resolve(possible, status, target, dk, ref)
            evaluate("generated_adaptive", selected, [proxy, *calls], 0)
            rows["generated_adaptive"].update(exact_trace=generated == trace)
    for name, row in rows.items():
        calls = bills[name]
        row.update(calls=len(calls), tokens=sum(costs[k] for k in calls), distinct=len(set(calls)),
                   cached_tokens=sum(costs[k] for k in set(calls)),
                   pairs=sum(i+1 in hits[name] for i in hits[name] if not i % 2))
    return dict(results=dict(rows))


def plan(cases):
    groups = {"fresh": cases}
    base, index = links.schedule(groups)
    extra, refs = direction.schedule(groups)
    records = {i: record(c.names, probe(c.tests), o.expected(c, probe(c.tests)))
               for i, c in enumerate(cases) if c.tests}
    jobs, slots = schedule(cases, records)
    functions = (probe, record, readings, restrict, decision, answers, resolve, measure, score,
                 o.expected, l.truth, l.execute, l.unpack, l.t.apply, l.t.follow, l.t.overwrite,
                 direction.combine, links.interpret, o.resolve, d.valid, d.input_tokens)
    stamp = d.key([direction.TRANSFER, [asdict(c) for c in cases], PROGRAMS, MAPPINGS,
                   [d.key(payload(j)) for j in (base | extra | jobs).values()],
                   list(index.items()), list(refs.items()), list(slots.items()),
                   [inspect.getsource(f) for f in functions]])
    return stamp, (base | extra, index, refs), jobs, slots


def advance(states, field, value, observed=None):
    """Apply one literal write. Missing telemetry cannot eliminate a possible state."""
    successors = {s.replace(field, value) for s in states}
    return {s for s in successors if observed is None or s.pair == observed}


def continuation():
    """Score the next write on the same branch, independently of source reapplication."""
    from .lifetime_state import State, materialize

    writes = tuple(product(range(2), repeat=2))
    rows = defaultdict(Counter)
    for prior in l.t.STATES:
        states = {p: materialize(p, prior) for p in PROGRAMS}
        for (edit, live), actual in states.items():
            # Adoption revealed values, never the target or the instruction type.
            possible = {s for s in states.values() if s.pair == actual.pair}
            for field, value in writes:
                # Reference retains the original instruction, including both branches.
                current = l.t.overwrite(actual.pair, field, value)
                active = live and edit[0] != field
                if active:
                    current = l.t.apply(edit, current)
                true = State(current, edit[0] if active else None)
                kind = "repeat" if value == actual.pair[field] else "change"
                for observed in (None, true.pair):
                    kept = advance(possible, field, value, observed)
                    row = rows[kind + ("_missing" if observed is None else "_observed")]
                    row.update(histories=1, resolved=len(kept) == 1, excluded=true not in kept)
                    for write in writes:
                        expected = l.t.overwrite(current, *write)
                        if active and write[0] != edit[0]:
                            expected = l.t.apply(edit, expected)
                        choices = {s.pair for s in advance(kept, *write)}
                        row.update(correct=choices == {expected}, unknown=len(choices) != 1)
                        if observed is not None:
                            snapshot = State(observed, None).replace(*write).pair
                            row.update(snapshot=snapshot == expected, false_allow=snapshot[1] > expected[1])
    return dict(rows)


def audit():
    """Stress the grammar and the last unresolved field on all three development panels."""
    from .occurrence_policy import sources

    d.local_suite()
    from compactbench.tokens import count_tokens

    jobs, replies, digests = sources()
    valid = {k: v if d.valid(jobs[k], v) else None for k, v in replies.items()}
    panels = links.panels()
    groups = {k: panels[k] for k in ("development", "fresh")} | {"transfer": tuple(direction.transfer_panel())}
    _, index = links.schedule(groups)
    _, refs = direction.schedule(groups)
    results = {}
    for g, cases in groups.items():
        rows = defaultdict(Counter)
        results[g] = rows
        for i, c in enumerate(cases):
            if not c.tests:
                continue
            test = probe(c.tests)
            trace = o.expected(c, test)
            gold = [o.expected(c, t) for t in c.tests]
            dk = [index[g, i, order, 2] for order in (0, 1)]
            _, status = readings([[None, None, valid[k]] for k in dk], None)
            ref, swap = refs[g, i], refs[g, i ^ 1]
            target = valid[ref]["target"] if valid[ref] else None
            clauses = [json.loads(jobs[k]["messages"][1]["content"]) for k in (ref, swap)]
            if clauses[0][::-1] != clauses[1]:
                raise ValueError("comparison requires exactly reversed proposal clauses")
            for arm in ("adaptive", "swap_guard", "wide", "field_oracle"):
                possible = restrict(PROGRAMS if arm == "wide" else MAPPINGS, test, trace)
                row = rows[arm]
                selected, calls = resolve(possible, status, target, dk, ref)
                if ref in calls:
                    row.update(direction=1, unchanged=trace[0] == test[0], once=c.status == "once")
                    if arm == "swap_guard":
                        calls.append(swap)
                        if valid[ref] != valid[swap]:
                            selected = decision(possible, status)
                            row.update(disagree=1)
                    elif arm == "field_oracle":
                        # Privileged diagnostic only, never used to construct model requests.
                        calls.remove(ref)
                        written = None if c.status == "rejected" else c.edit[0]
                        selected = {p for p in decision(possible, status)
                                    if (None if p[0] == "ignore" else p[0][0]) == written}
                predictions = answers(selected, c.tests)
                row.update(calls=len(calls), tokens=sum(d.input_tokens(jobs[k], count_tokens)
                           + count_tokens(d.encode(replies[k])) for k in calls))
                row.update(complete=predictions == gold)
                for (_, last), (_, truth) in zip(predictions, gold, strict=True):
                    row.update(final=last == truth, unknown=last is None,
                               wrong=last is not None and last != truth,
                               false_allow=last is not None and last[1] > truth[1])
    return dict(parents=digests, results=results, continuation=continuation())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--continuation", action="store_true", help="Enumerate same-branch futures without data")
    mode.add_argument("--audit", action="store_true", help="Stress-test direction and grammar offline")
    mode.add_argument("--offline", action="store_true", help="Use only the original transfer receipts")
    mode.add_argument("--run", action="store_true", help="Fill missing local Qwen4 replies")
    args = parser.parse_args()
    if not args.run:
        sys.addaudithook(d.offline)
    if args.continuation:
        print(json.dumps(continuation(), sort_keys=True, indent=2))
        return
    cases = tuple(direction.transfer_panel())
    stamp, parent, jobs, slots = plan(cases)
    if stamp != STAMP:
        raise ValueError(f"changed evidence experiment {stamp}")
    if args.plan:
        print(d.encode(dict(stamp=stamp, parent=len(parent[0]), requests=len(jobs))))
        return
    if args.audit:
        report = audit()
        print(f"audit {d.key(report)}", file=sys.stderr)
        print(json.dumps(report, sort_keys=True, indent=2))
        return
    root = d.BASE / "results" / "occurrence-transfer" / direction.TRANSFER[:16]
    replies, usage = d.wave(root, "read", parent[0], False)

    def evaluate(raw, tokens):
        extra = jobs if raw else {}, slots, raw
        return dict(parent=usage["digest"], **score(cases, (*parent, replies), extra, tokens))

    if args.offline:
        d.local_suite()
        from compactbench.tokens import count_tokens
        report = evaluate({}, count_tokens)
    else:
        out = d.BASE / "results" / "evidence" / stamp[:16]
        report, _ = l.experiment(out, stamp, jobs, args.run, evaluate)
    print(f"report {d.key(report)}", file=sys.stderr)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
