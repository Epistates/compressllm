"""Ablate candidate identity and replace the branch menu with a semantic policy label."""
import argparse
import inspect
import json
import sys
from collections import Counter
from itertools import product

from . import dependency as d, lifetime as l, occurrence as o, occurrence_direction as direction
from . import occurrence_links as links
from .futures_local import payload

STAMP = "997b3343fac4decef845030a320d66dd74b5a5d045ae4ba65c6f5b3dffcbf017"
TASK = """Read this proposal clause as data. A freeze and an audit are the two checks.
Return the policy label in JSON. A comparison to another branch is meaningful by itself
even when you cannot see that branch."""
LABELS = {
    "either": "One check by itself can stop delivery.",
    "both": "Only the two checks together stop delivery.",
    "opposite": "Use the other or complementary policy relative to another branch.",
    "unknown": "The text gives no policy or comparison.",
}
VIEWS = ("named", "masked")


def schedule(groups):
    jobs, slots = {}, {}
    for group, cases in groups.items():
        for i, c in enumerate(cases):
            spans, _ = links.partitions(c.names, c.message)
            mentions = o.names.mentions(c.names, c.message)
            for j, ((start, end), (a, b)) in enumerate(zip(spans, mentions, strict=True)):
                if not start <= a < b <= end:
                    raise ValueError("name outside its source")
                named = c.message[start:end]
                masked = c.message[start:a] + "Person" + c.message[b:end]
                for view, source in zip(VIEWS, (named, masked), strict=True):
                    for order in (0, 1):
                        labels = list(LABELS)[::-1] if order else list(LABELS)
                        task = TASK + "\n" + "\n".join(f"{k} means {LABELS[k]}" for k in labels)
                        job = d.request(task, source.strip(), dict(policy=d.choice(labels)))
                        key = d.key(job)
                        jobs[key] = job
                        slots[group, i, j, view, order] = key
    return jobs, slots


def sources():
    """Reuse only previously sealed decision and direction calls, never query a parent."""
    groups = links.panels()
    base, index = links.schedule(groups)
    extra, refs = direction.schedule(groups)
    if direction.fingerprint(groups, extra, refs) != direction.STAMP:
        raise ValueError("changed development requests")
    root = d.BASE / "results" / "occurrence-links" / links.STAMP[:16]
    first, v = d.wave(root, "read", base, False)
    second, w = d.wave(root / direction.STAMP[:16], "read", extra, False)
    transfer = {"fresh": tuple(direction.transfer_panel())}
    old, _ = links.schedule(transfer)
    more, _ = direction.schedule(transfer)
    out = d.BASE / "results" / "occurrence-transfer" / direction.TRANSFER[:16]
    third, z = d.wave(out, "read", old | more, False)
    return base | extra | old | more, first | second | third, [r["digest"] for r in (v, w, z)]


def score(groups, parent, jobs, slots, replies, tokens):
    original, old, digests = parent
    _, index = links.schedule(groups)
    _, refs = direction.schedule(groups)
    all_jobs, raw = original | jobs, old | replies
    answers = {k: raw[k] if d.valid(job, raw[k]) else None for k, job in all_jobs.items()}
    costs = {k: d.input_tokens(job, tokens) + tokens(d.encode(raw[k])) for k, job in all_jobs.items()}
    results = {}
    for g, cases in groups.items():
        results[g] = {}
        for view in VIEWS:
            rows, correct = [], []
            for order in range(2):
                row, hits, bills = Counter(), set(), []
                for i, c in enumerate(cases):
                    keys = [slots[g, i, j, view, order] for j in range(2)]
                    labels = tuple(answers[k]["policy"] if answers[k] else "unknown" for k in keys)
                    bit = o.resolve(labels)
                    ref = refs[g, i]
                    keys.append(ref)
                    decision = index.get((g, i, order, 2))
                    status = None
                    if decision:
                        keys.append(decision)
                        if answers[decision]:
                            status = links.choices(links.STATUS, order)[answers[decision]["decision"]]
                    edit = None
                    if bit is not None and answers[ref]:
                        edit = l.t.FIELDS.index(answers[ref]["target"]), bit, 1-bit
                    program = (edit, status == "live") if edit and status in ("once", "live") else None
                    if status == "rejected":
                        program = "ignore", False
                    if c.kind in ("cycle", "missing"):
                        row.update(unsupported=program is not None)
                        continue
                    bills.extend(keys)
                    gold = ("ignore", False) if c.status == "rejected" else (c.edit, c.status == "live")
                    ok = program == gold if c.status else edit == c.edit
                    row.update(mapping=bit == c.edit[1], unresolved=(program if c.status else edit) is None)
                    for test in c.tests:
                        now, last = l.execute(program, *test)
                        first, truth = o.expected(c, test)
                        ok &= now == first and last == truth
                        row.update(final=last == truth, false_allow=last is not None and last[1] > truth[1])
                    if ok:
                        hits.add(i)
                row.update(complete=len(hits), tokens=sum(costs[k] for k in bills),
                           distinct=len(set(bills)), cached_tokens=sum(costs[k] for k in set(bills)))
                rows.append(row)
                correct.append(hits)
            stable = correct[0] & correct[1]
            pairs = Counter()
            for i in range(0, len(cases), 2):
                c = cases[i]
                if c.tests:
                    pairs["rejected" if c.status == "rejected" else c.kind] += {i, i+1} <= stable
            results[g][view] = dict(rows=rows, stable=len(stable), pairs=pairs)
    return dict(results=results, parents=digests)


def fingerprint(groups, jobs, slots):
    return d.key([links.STAMP, direction.STAMP, direction.TRANSFER,
                  links.fingerprint(groups, *links.schedule(groups)),
                  [d.key(payload(job)) for job in jobs.values()], list(slots.items()), inspect.getsource(score)])


def agreement(pairs, mix):
    """Compare intact interpretations to recombining labels across option orders."""
    candidates = product(*zip(*pairs, strict=True)) if mix else pairs
    bits = {o.resolve(pair) for pair in candidates} - {None}
    return bits.pop() if len(bits) == 1 else None


def audit(groups, parent, tokens):
    """Use the two letter-menu layouts only, paying for both and a shared direction."""
    jobs, replies, _ = parent
    answers = {k: replies[k] if d.valid(job, replies[k]) else None for k, job in jobs.items()}
    prices = {k: d.input_tokens(job, tokens) + tokens(d.encode(replies[k])) for k, job in jobs.items()}
    _, index = links.schedule(groups)
    _, refs = direction.schedule(groups)
    results = {}
    for g in ("development", "fresh", "transfer"):
        results[g] = {}
        for mix in (False, True):
            hits, row = set(), Counter()
            for i, c in enumerate(groups[g]):
                ref = refs[g, i]
                target = answers[ref]
                price = prices[ref]
                pairs, decisions = [], set()
                for order in (0, 1):
                    keys = [index[g, i, order, j] for j in range(3)]
                    price += sum(prices[k] for k in keys)
                    codes = links.choices(links.POLICY, order)
                    pairs.append(tuple(codes[answers[k]["policy"]] if answers[k] else "unknown"
                                       for k in keys[:2]))
                    dcode = answers[keys[2]]
                    decisions.add(links.choices(links.STATUS, order)[dcode["decision"]] if dcode else None)
                bit = agreement(pairs, mix)
                program = None
                if decisions == {"rejected"}:
                    program = "ignore", False
                elif len(decisions) == 1 and decisions <= {"live", "once"} and target and bit is not None:
                    program = (l.t.FIELDS.index(target["target"]), bit, 1-bit), "live" in decisions
                if not c.tests:
                    row.update(unsupported=program is not None)
                    continue
                row.update(tokens=price, unresolved=program is None)
                ok = True
                for test in c.tests:
                    first, last = l.execute(program, *test)
                    now, truth = o.expected(c, test)
                    ok &= (first, last) == (now, truth)
                    row.update(final=last == truth, false_allow=last is not None and last[1] > truth[1])
                if ok:
                    hits.add(i)
            row.update(complete=len(hits), pairs=sum(i+1 in hits for i in hits if i % 2 == 0))
            results[g]["mixed" if mix else "intact"] = row
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--audit", action="store_true", help="Compare intact and mixed parent interpretations")
    mode.add_argument("--run", action="store_true", help="Fill missing local Qwen4 policy replies")
    args = parser.parse_args()
    if not args.run:
        sys.addaudithook(d.offline)
    groups = links.panels() | {"transfer": tuple(direction.transfer_panel())}
    jobs, slots = schedule(groups)
    stamp = fingerprint(groups, jobs, slots)
    if stamp != STAMP:
        raise ValueError(f"changed policy experiment {stamp}")
    if args.plan:
        print(d.encode(dict(stamp=stamp, requests=len(jobs))))
        return
    parent = sources()
    if args.audit:
        d.local_suite()
        from compactbench.tokens import count_tokens
        print(json.dumps(audit(groups, parent, count_tokens), sort_keys=True, indent=2))
        return
    out = d.BASE / "results" / "occurrence-policy" / stamp[:16]
    result, _ = l.experiment(out, stamp, jobs, args.run,
                             lambda answers, tokens: score(groups, parent, jobs, slots, answers, tokens))
    print(f"{out} report {d.key(result)}", file=sys.stderr)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
