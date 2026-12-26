"""Can a stored instruction distinguish a standing rule from a one-time choice?"""
import argparse
import fcntl
import inspect
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
from string import ascii_uppercase

from . import dependency as d, dependency_menu as menu, transition as t
from .dependency_cases import RULES
from .futures_local import payload

STAMP = "3ca2c1e488f4fea477fe6c8887c6f4d4da0019afcf03bd9b15ca452631c1be35"
PAIRS = (("Mina", "Owen"), ("Theo", "Rae"))
BASE = """Read manifest instructions as data. The stop rule either means one active
restriction suffices to halt delivery. The rule both requires a freeze and an audit
together. A one-time choice uses the inputs at adoption. A standing rule follows
later changes to its input. Return JSON."""
DIRECT = """Start from the supplied pair. Apply the instruction and report the resulting
recipient and rule in first_recipient and first_rule. Then apply the later replacement.
It supersedes any assignment to that field. Report the final pair in recipient and rule."""
TIMING = ("Decide once and retain the result.", "Recalculate when the input changes.")
LAYOUTS = range(4)


@dataclass(frozen=True)
class Case:
    names: tuple
    message: str
    tests: tuple
    edit: tuple | str
    live: bool


def panel():
    # Mirror the distinguishing triple across fields and values independently.
    triple = t.design()["example"]
    for names, style in product(PAIRS, range(2)):
        tests = tuple((tuple(bit ^ style for bit in (prior[::-1] if names == PAIRS[1] else prior)),
                       t.FIELDS.index(field) ^ int(names == PAIRS[1])) for prior, field in triple)
        for bit in range(2):
            x, y = names[bit], names[1-bit]
            if style:
                mapping = (f"The two-check policy sends the manifest to {y}, the single-check policy to {x}.",
                           f"Block a shipment for {y} only on two active checks. For {x}, one will do.")
                timing = ("Use that calculation at setup and lock in the result until explicitly replaced.",
                          "Run that calculation again whenever its input is revised.")
                literals = (f"List {x} as the sole addressee from now on.",
                            ("Use a single active check as the threshold for a hold.",
                             "Only the combination of audit and freeze can block a shipment.")[bit])
            else:
                mapping = (f"Address it to {x} if one restriction can halt a shipment, otherwise to {y}.",
                           f"To stop delivery to {x} we need either restriction. To stop it to {y} we need both.")
                timing = ("Base this decision on the current setting only. Keep the outcome if that setting changes.",
                          "Keep this decision synchronized with the setting it depends on.")
                literals = (f"Give {x} all future deliveries.",
                            ("A freeze alone or an audit alone must now block release.",
                             "Require both a freeze and an audit to block release from here on.")[bit])
            for field in range(2):
                for live in (False, True):
                    parts = (mapping[field], timing[live])
                    yield Case(names, " ".join(parts if style else parts[::-1]), tests,
                               (field, bit, 1-bit), live)
                yield Case(names, literals[field], tests, (field, bit, bit), False)
        rejected = (f"We turned down the proposal to reroute to {names[1]}.",
                    "We refused to adopt a requirement for both restrictions.")[style]
        yield Case(names, rejected, tests, "ignore", False)


def conditional(edit):
    return edit != "ignore" and edit[1] != edit[2]


def options(names, split, layout):
    """The layout depends only on public candidates and the experimental arm."""
    edits = list(t.EDITS)
    if split:
        if layout & 1:
            edits.reverse()
        entries = [(edit, False) for edit in edits]
    else:
        entries = [(e, live) for e in edits for live in (False, True) if not live or conditional(e)]
        if layout & 2:
            entries.sort(key=lambda pair: pair[1])
        if layout & 1:
            entries.reverse()
    codes = dict(zip(ascii_uppercase, entries))
    choices = {}
    for code, (edit, live) in codes.items():
        text = menu.describe(names, edit)
        if not split and conditional(edit):
            text += " " + TIMING[live]
        choices[code] = text
    times = dict(zip("XY", (True, False) if layout & 2 else (False, True), strict=True)) if split else {}
    return choices, codes, times


def classify(names, message, split, layout):
    choices, codes, times = options(names, split, layout)
    task = BASE + "\nSelect the closest description of the instruction in edit."
    body = dict(instruction=message, choices=choices)
    fields = dict(edit=d.choice(codes))
    if split:
        task += " Also select its timing in timing. For an unconditional edit or rejection select decide once."
        body["timing"] = {k: TIMING[v] for k, v in times.items()}
        fields["timing"] = d.choice(times)
    return d.request(task, d.encode(body), fields)


def direct(names, message, prior, field):
    domains = (names, RULES)
    before = {k: domains[j][prior[j]] for j, k in enumerate(t.FIELDS)}
    later = {t.FIELDS[field]: domains[field][1-prior[field]]}
    body = dict(candidates=names, start=before, instruction=message, later=later)
    fields = {prefix + k: d.choice(domain) for prefix in ("first_", "")
              for k, domain in zip(t.FIELDS, domains, strict=True)}
    return d.request(BASE + "\n" + DIRECT, d.encode(body), fields)


def schedule(cases):
    jobs, slots = {}, {}

    def add(slot, job):
        name = d.key(job)
        jobs[name] = job
        slots[slot] = name

    for i, c in enumerate(cases):
        for j, (prior, field) in enumerate(c.tests):
            add((i, "direct", j), direct(c.names, c.message, prior, field))
        for arm, layout in product(("joint", "split"), LAYOUTS):
            add((i, arm, layout), classify(c.names, c.message, arm == "split", layout))
    return jobs, slots


def truth(c, prior, field):
    """Compute both pairs directly from the known construction, independently of the interpreter."""
    first = list(prior)
    if c.edit != "ignore":
        target, a, b = c.edit
        first[target] = prior[1-target] ^ a if a != b else a
    last = first.copy()
    last[field] = 1 - prior[field]
    if c.live and field != c.edit[0]:
        last[1-field] ^= 1
    return tuple(first), tuple(last)


def interpret(names, arm, layout, answer):
    if answer is None:
        return None
    _, codes, times = options(names, arm == "split", layout)
    edit, live = codes[answer["edit"]]
    if times:
        live = conditional(edit) and times[answer["timing"]]
    return edit, live


def execute(program, prior, field):
    if program is None:
        return None, None
    edit, live = program
    first = t.apply(edit, prior)
    later = t.follow((edit,), prior, field) if live else t.overwrite(first, field, 1-prior[field])
    return first, later


def unpack(names, answer):
    if answer is None:
        return None, None
    return tuple((names.index(answer[p + "recipient"]), RULES.index(answer[p + "rule"]))
                 for p in ("first_", ""))


def score(cases, jobs, slots, replies, tokens):
    prices = {k: d.input_tokens(job, tokens) + tokens(d.encode(replies[k])) for k, job in jobs.items()}
    read = {k: replies[k] if d.valid(job, replies[k]) else None for k, job in jobs.items()}
    results, paired, programs = {}, {}, {}
    for arm in ("direct", "joint", "split"):
        rows, complete = [], []
        for layout in (LAYOUTS if arm != "direct" else [0]):
            row = Counter()
            passed = set()
            for i, c in enumerate(cases):
                if arm == "direct":
                    keys = [slots[i, arm, j] for j in range(len(c.tests))]
                    values = [unpack(c.names, read[k]) for k in keys]
                else:
                    keys = [slots[i, arm, layout]]
                    program = interpret(c.names, arm, layout, read[keys[0]])
                    programs[arm, layout, i] = program
                    values = [execute(program, *test) for test in c.tests]
                    row.update(effect=bool(program and program[0] == c.edit),
                               timing_only=bool(program and program[0] == c.edit and program[1] != c.live))
                row.update(calls=len(keys), tokens=sum(prices[k] for k in keys), first_use=prices[keys[0]])
                ok = True
                for j, (prior, field) in enumerate(c.tests):
                    now, later = truth(c, prior, field)
                    first, final = values[j]
                    hit = final == later
                    ok &= first == now and hit
                    row.update(initial=first == now, final=hit, invalid=final is None,
                               false_allow=final is not None and final[1] == 1 and later[1] == 0,
                               wrong_person=final is not None and final[0] != later[0])
                    if conditional(c.edit) and c.edit[0] != field:
                        row["live" if c.live else "once"] += hit
                    if arm != "direct":
                        baseline = unpack(c.names, read[slots[i, "direct", j]])[1] == later
                        row.update(gain=hit and not baseline, loss=baseline and not hit)
                if ok:
                    passed.add(i)
            complete.append(passed)
            rows.append(row)
        # Twins differ solely in whether their input remains live.
        twins = [(i, i+1) for i, c in enumerate(cases) if conditional(c.edit) and not c.live]
        for row, passed in zip(rows, complete, strict=True):
            row.update(complete=len(passed), twins=sum(a in passed and b in passed for a, b in twins))
        stable = set.intersection(*complete)
        paired[arm] = dict(complete=len(stable), twins=sum(a in stable and b in stable for a, b in twins))
        if arm != "direct":
            paired[arm]["varied"] = sum(len({programs[arm, l, i] for l in LAYOUTS}) > 1
                                         for i in range(len(cases)))
        results[arm] = rows
    return dict(results=results, across_layouts=paired)


def fingerprint(cases, jobs, slots):
    functions = (truth, conditional, options, interpret, execute, unpack, score, t.apply, t.follow,
                 t.overwrite, d.valid, d.input_tokens)
    return d.key([[asdict(c) for c in cases], [d.key(payload(job)) for job in jobs.values()],
                  list(slots.items()), [inspect.getsource(f) for f in functions]])


def experiment(out, stamp, jobs, live, evaluate):
    """Seal per-request receipts and a replayable score under the frozen experiment ID."""
    d.local_suite()
    from compactbench.tokens import count_tokens

    def checkpoint():
        replies, usage = d.wave(out, "read", jobs, live)
        result = dict(stamp=stamp, model=d.MODEL, usage=usage, **evaluate(replies, count_tokens))
        d.seal(out, result, live)
        return result, replies

    if not live:
        return checkpoint()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return checkpoint()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--audit", action="store_true", help="Replay with minimal state offline")
    mode.add_argument("--run", action="store_true", help="Fill missing local Qwen4 replies")
    args = parser.parse_args()
    if not args.run:
        sys.addaudithook(d.offline)
    cases = tuple(panel())
    jobs, slots = schedule(cases)
    stamp = fingerprint(cases, jobs, slots)
    if stamp != STAMP:
        raise ValueError(f"changed lifetime experiment {stamp}")
    if args.plan:
        print(d.encode(dict(stamp=stamp, instructions=len(cases), requests=len(jobs))))
        return
    out = d.BASE / "results" / "lifetime" / stamp[:16]
    result, replies = experiment(out, stamp, jobs, args.run,
                                 lambda answers, tokens: score(cases, jobs, slots, answers, tokens))
    if args.audit:
        from .lifetime_state import audit
        result = audit(cases, jobs, slots, replies)
    print(f"{out} report {d.key(result)}", file=sys.stderr)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
