"""Test which side of a source-backed pair is assigned, independently of timing."""
import argparse
import inspect
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product

from . import dependency as d, lifetime as l, lifetime_state as memory
from .futures_local import payload

STAMP = "a62420a63d8bc5fbdd47c45fb8c6721bc11aae4d2e023db16873aefee053b32f"
TRANSFER = "1f1c797c520a1b96ed8fac7932ee951a5087158e6d84536db484b05c41b3a5ed"
NAMES = (("Nia", "Cole"), ("Ezra", "Tess"))
RULE_WORDS = (("either restriction", "both restrictions"), ("one active check", "two active checks"))
ARMS = ("menu", "field", "spans")
ORDERS = (0, 1)
TASK = l.BASE + """
The two branches assign a value to the same field. The other field supplies the condition.
For timing choose once if the result is fixed at adoption or live if it tracks later changes."""


def panel():
    triple = l.t.design()["example"]
    for n, style, swap, target, live in product(range(2), range(2), range(2), range(2), (False, True)):
        names = NAMES[n]
        tests = tuple((tuple(x ^ style for x in (p[::-1] if n else p)), l.t.FIELDS.index(f) ^ n)
                      for p, f in triple)
        branches = []
        for bit in (n, 1-n):
            person = names[bit ^ swap]
            threshold = RULE_WORDS[style][bit]
            if style == 0:
                lines = (f"If the threshold to halt release is {threshold}, put {person} on the address line.",
                         f"For a manifest addressed to {person}, set the threshold for a hold to {threshold}.")
            else:
                lines = (f"Designate {person} as recipient when the hold threshold is {threshold}.",
                         f"Set the minimum for a hold to {threshold} when the addressee is {person}.")
            branches.append(lines[target])
        if style == 0:
            timing = ("Make the selection at signing and keep that result through later changes.",
                      "Refresh the selection each time its input is revised.")[live]
            message = " ".join([timing, *branches])
        else:
            timing = ("Lock in today's result even if the deciding value changes tomorrow.",
                      "The result must adapt automatically to any revision of the deciding value.")[live]
            message = " ".join([*branches, timing])
        yield l.Case(names, message, tests, (target, swap, 1-swap), live)


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    field: int
    value: int


def bind(names, text):
    """Recognize the closed vocabulary only. Each sentence supplies an unordered pair."""
    words = {name: (0, bit) for bit, name in enumerate(names)}
    words.update({word: (1, bit) for pair in RULE_WORDS for bit, word in enumerate(pair)})
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, words)) + r")\b")
    branches = []
    for sentence in re.finditer(r"[^.!?]+", text):
        spans = tuple(Span(m.start(), m.end(), *words[m.group()])
                      for m in pattern.finditer(text, *sentence.span()))
        if not spans:
            continue
        if len(spans) != 2 or spans[0].field == spans[1].field:
            return None
        branches.append(spans)
    if len(branches) != 2 or len({(s.field, s.value) for b in branches for s in b}) != 4:
        return None
    return tuple(branches)


def letters(order):
    return ("BA", "DC") if order else ("AB", "CD")


def question(names, text, arm, order):
    if arm == "menu":
        return l.classify(names, text, True, order*3)
    branches = bind(names, text)
    if not branches:
        return None
    timing = d.choice(("live", "once") if order else ("once", "live"))
    if arm == "field":
        task = TASK + "\nIn target give the field that receives the new value, recipient or rule."
        targets = l.t.FIELDS[::-1] if order else l.t.FIELDS
        fields = dict(target=d.choice(targets), timing=timing)
    else:
        task = TASK + """\nIn each branch select the marked phrase that supplies the assigned value.
Return its letter in first for the first branch and second for the second branch."""
        for pair, labels in reversed(list(zip(branches, letters(order), strict=True))):
            for span, code in reversed(list(zip(pair, labels, strict=True))):
                text = text[:span.start] + f"[{code} " + text[span.start:span.end] + "]" + text[span.end:]
        fields = dict(first=d.choice("AB"), second=d.choice("CD"), timing=timing)
    return d.request(task, d.encode(dict(candidates=names, instruction=text)), fields)


def schedule(cases):
    jobs, slots = {}, {}

    def add(slot, job):
        if job:
            key = d.key(job)
            jobs[key] = job
            slots[slot] = key

    for i, c in enumerate(cases):
        for j, test in enumerate(c.tests):
            add((i, "direct", j), l.direct(c.names, c.message, *test))
        for arm, order in product(ARMS, ORDERS):
            add((i, arm, order), question(c.names, c.message, arm, order))
    return jobs, slots


def decode(names, text, arm, order, answer):
    """Use only the two cited pairs. Never repair a direction conflict from the annotation."""
    if answer is None:
        return None
    if arm == "menu":
        return l.interpret(names, "split", order*3, answer)
    branches = bind(names, text)
    if branches is None:
        return None
    if arm == "field":
        target = l.t.FIELDS.index(answer["target"])
    else:
        targets = {pair[codes.index(answer[k])].field
                   for pair, codes, k in zip(branches, letters(order), ("first", "second"), strict=True)}
        if len(targets) != 1:
            return None
        target = targets.pop()
    mapping = {}
    for pair in branches:
        values = {s.field: s.value for s in pair}
        mapping[values[1-target]] = values[target]
    return (target, mapping[0], mapping[1]), answer["timing"] == "live"


def groups(cases, passed):
    # Adjacent bits vary timing, direction, name assignment, word order and name set.
    counts = dict(complete=len(passed))
    for label, bit in (("timing_pairs", 1), ("inverse_pairs", 2), ("swaps", 4)):
        counts[label] = sum(i in passed and i + bit in passed for i in range(len(cases)) if not i & bit)
    counts["all_four"] = sum(passed.issuperset(range(i, i+4)) for i in range(0, len(cases), 4))
    return counts


def score(cases, jobs, slots, replies, tokens):
    prices = {k: d.input_tokens(job, tokens) + tokens(d.encode(replies[k])) for k, job in jobs.items()}
    answers = {k: replies[k] if d.valid(job, replies[k]) else None for k, job in jobs.items()}
    results = {}
    for arm in ("direct", *ARMS):
        rows, complete, seen = [], [], []
        for order in ((0,) if arm == "direct" else ORDERS):
            row, passed, programs = Counter(), set(), []
            for i, c in enumerate(cases):
                direct = [slots[i, "direct", j] for j in range(len(c.tests))]
                baseline = [l.unpack(c.names, answers[k]) for k in direct]
                if arm == "direct":
                    bills = direct
                    values = baseline
                else:
                    key = slots.get((i, arm, order))
                    bills = [key] if key else []
                    answer = answers.get(key)
                    program = decode(c.names, c.message, arm, order, answer)
                    programs.append(program)
                    timing = ("Y", "X")[order] if arm == "menu" else "live"
                    row.update(direction=bool(program and program[0] != "ignore" and program[0][0] == c.edit[0]),
                               effect=bool(program and program[0] == c.edit),
                               timing=bool(answer and (answer["timing"] == timing) == c.live),
                               unresolved=program is None)
                    values = []
                    for prior, field in c.tests:
                        if program:
                            state = memory.materialize(program, prior)
                            values.append((state.pair, state.replace(field, 1-prior[field]).pair))
                        else:
                            values.append((None, None))
                row.update(calls=len(bills), tokens=sum(prices[k] for k in bills),
                           first_use=prices[bills[0]] if bills else 0)
                ok = True
                for test, (initial, final), (_, old) in zip(c.tests, values, baseline, strict=True):
                    first, last = l.truth(c, *test)
                    ok &= initial == first and final == last
                    row.update(initial=initial == first, final=final == last,
                               false_allow=final is not None and final[1] > last[1],
                               gain=final == last and old != last, loss=final != last and old == last)
                if ok:
                    passed.add(i)
            row.update(groups(cases, passed))
            complete.append(passed)
            rows.append(row)
            seen.append(programs)
        stable = groups(cases, set.intersection(*complete))
        if arm != "direct":
            stable["changed"] = sum(a != b for a, b in zip(*seen, strict=True))
        results[arm] = dict(orders=rows, stable=stable)
    return dict(results=results)


def fingerprint(cases, jobs, slots):
    functions = (bind, letters, decode, groups, score, l.truth, l.interpret, l.options, l.unpack,
                 d.valid, d.input_tokens, memory.materialize, memory.State.replace, l.t.apply)
    return d.key([[asdict(c) for c in cases], [d.key(payload(job)) for job in jobs.values()],
                  list(slots.items()), [inspect.getsource(f) for f in functions]])


def compose(cases, jobs, slots, replies, tokens):
    """Exploratory substitution of the menu's raw timing choice into the field prediction."""
    combined = replies.copy()
    bills = []
    for order in ORDERS:
        cost = 0
        for i, c in enumerate(cases):
            menu = slots[i, "menu", order]
            field = slots[i, "field", order]
            for key in (menu, field):
                cost += d.input_tokens(jobs[key], tokens) + tokens(d.encode(replies[key]))
            if not all(d.valid(jobs[k], replies[k]) for k in (menu, field)):
                combined[field] = None
                continue
            _, _, times = l.options(c.names, True, order*3)
            live = times[replies[menu]["timing"]]
            combined[field] = replies[field] | {"timing": "live" if live else "once"}
        bills.append(cost)
    result = score(cases, jobs, slots, combined, tokens)["results"]["field"]
    for row, price in zip(result["orders"], bills, strict=True):
        # Costs include both original replies, even where the menu effect was wrong.
        row["tokens"] = row["first_use"] = price
        row["calls"] = 2 * len(cases)
    return result


def transfer_panel():
    """New wording with a different clause order in each branch of a message."""
    triple = l.t.design()["example"]
    for style, swap, target, live in product(range(2), range(2), range(2), (False, True)):
        names = ("Inez", "Arlo")
        x, y = names[swap], names[1-swap]
        if style:
            branches = (f"With a minimum of two active checks, deliver to {y}. "
                        f"Deliver to {x} with a minimum of one active check.",
                        f"With {y} as recipient, require two active checks for a hold. "
                        f"Require one active check for a hold with {x} as recipient.")
            timing = ("Do this just at onboarding. Subsequent changes to the input have no effect.",
                      "Do this at onboarding and repeat it on every change to the input.")[live]
        else:
            branches = (f"Use {x} as the destination under a policy that stops on either restriction. "
                        f"Under a policy requiring both restrictions, use {y}.",
                        f"Enforce a hold on either restriction for mail going to {x}. "
                        f"For mail going to {y}, enforce a hold only on both restrictions.")
            timing = ("Preserve the initial outcome without recalculating it later.",
                      "Recalculate the outcome whenever the underlying setting changes.")[live]
        message = " ".join((timing, branches[target]) if style else (branches[target], timing))
        tests = tuple((prior[::-1] if style else prior, l.t.FIELDS.index(f) ^ style)
                      for prior, f in triple)
        yield l.Case(names, message, tests, (target, swap, 1-swap), live)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--audit", action="store_true", help="Replay with timing from the menu")
    mode.add_argument("--run", action="store_true", help="Fill missing Qwen4 replies over loopback")
    parser.add_argument("--transfer", action="store_true", help="Use the separate mixed-order panel")
    args = parser.parse_args()
    if not args.run:
        sys.addaudithook(d.offline)
    cases = tuple(transfer_panel() if args.transfer else panel())
    jobs, slots = schedule(cases)
    stamp = fingerprint(cases, jobs, slots)
    if args.transfer:
        stamp = d.key([stamp, inspect.getsource(compose)])
    if stamp != (TRANSFER if args.transfer else STAMP):
        raise ValueError(f"changed span experiment {stamp}")
    if args.plan:
        print(d.encode(dict(stamp=stamp, requests=len(jobs), instructions=len(cases))))
        return
    out = d.BASE / "results" / "assignment-spans" / stamp[:16]
    result, replies = l.experiment(out, stamp, jobs, args.run,
                                   lambda answers, tokens: score(cases, jobs, slots, answers, tokens))
    if args.audit:
        from compactbench.tokens import count_tokens
        result = compose(cases, jobs, slots, replies, count_tokens)
    print(f"{out} report {d.key(result)}", file=sys.stderr)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
