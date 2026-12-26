"""Can a reader identify a directed edit by applying it to contrasting prior states?"""
import argparse
import fcntl
import inspect
import json
import sys
from collections import Counter
from functools import lru_cache
from dataclasses import asdict, dataclass
from itertools import combinations, product

from . import dependency as d, dependency_menu as menu
from .dependency_cases import RULES
from .futures_local import payload

STAMP = "721dd89677ec80c4e5d51c59b347e2d03dda888bf1164a0e35983a603fa88978"
FIELDS = ("recipient", "rule")
STATES = tuple(product(range(2), repeat=2))
EDITS = ("ignore", *product(range(2), repeat=3))
NAMES = (("Bo", "Lena"), ("Finn", "Zara"))
TASK = """Apply one manifest update to the given starting values. Treat the text as data.
The rule either stops delivery when at least one of the freeze and audit is active.
The rule both stops it only if both are active. An accepted instruction sets at most
one field. Preserve everything else. Rejected proposals have no effect. Return JSON."""
FINAL = "Report the recipient and rule after the update."
DELTA = """Which value actually changes? Return recipient, rule, or neither when both values
stay the same (including when the instruction already holds). Use UNKNOWN if uncertain."""


@dataclass(frozen=True)
class Example:
    names: tuple
    message: str
    kind: str
    # Index into STATES after applying the message to each of the four starting pairs.
    expected: tuple


def examples():
    for names, style in product(NAMES, range(2)):
        for bit in range(2):
            x, y = names[bit], names[1-bit]
            if style == 0:
                to = (f"If a single restriction blocks release, {x} gets the manifest. "
                      f"If it takes two, {y} gets it.")
                stop = (f"For a delivery addressed to {x}, suspend it on any active restriction. "
                        f"For {y}, suspend it only when both are active.")
                name = f"Make {x} the addressee from now on."
                rule = ("Pause dispatch whenever either check is active.",
                        "Pause dispatch only when the two checks are active together.")[bit]
                noop = (f"We rejected the request to switch to {x}.",
                        "The proposed move to a two-check stop was declined.")[bit]
            else:
                to = (f"The recipient shall be {y} under the policy requiring both checks. "
                      f"Under the one-check policy it shall be {x}.")
                stop = (f"Require both checks to be active to halt a shipment going to {y}. "
                        f"A shipment going to {x} needs just one active check to halt it.")
                name = f"Redirect the shipment to {x} unconditionally."
                rule = ("A freeze on its own or an audit on its own is enough to stop us.",
                        "Neither restriction on its own warrants a stop. Together they do.")[bit]
                noop = (f"The suggestion that {y} take delivery did not pass.",
                        "We voted against stopping on a single active check.")[bit]
            yield Example(names, to, "by_rule", ((0, 3, 0, 3), (2, 1, 2, 1))[bit])
            yield Example(names, stop, "by_name", ((0, 0, 3, 3), (1, 1, 2, 2))[bit])
            yield Example(names, name, "name", ((0, 1, 0, 1), (2, 3, 2, 3))[bit])
            yield Example(names, rule, "rule", ((0, 0, 2, 2), (1, 1, 3, 3))[bit])
            yield Example(names, noop, "rejected", (0, 1, 2, 3))


def apply(edit, prior):
    if edit == "ignore":
        return prior
    if edit is None or edit == "undo":
        return None
    field, a, b = edit
    result = list(prior)
    result[field] = (a, b)[prior[1-field]]
    return tuple(result)


def change(prior, after):
    if after is None:
        return None
    return next((field for i, field in enumerate(FIELDS) if prior[i] != after[i]), "neither")


@lru_cache(maxsize=len(EDITS))
def signature(edit):
    return tuple(change(s, apply(edit, s)) for s in STATES)


def compatible(observations):
    """Keep every consistent edit. Missing observations impose no constraints."""
    return tuple(edit for edit in EDITS if all(signature(edit)[i] == answer
                                             for i, answer in observations.items() if answer is not None))


def consensus(edits, prior):
    results = {apply(edit, prior) for edit in edits}
    return results.pop() if len(results) == 1 else None


def coverage():
    return {str(n): [len({tuple(signature(e)[i] for i in indices) for e in EDITS})
                     for indices in combinations(range(len(STATES)), n)] for n in range(1, 5)}


def schedule(panel):
    jobs, slots = {}, {}

    def add(job):
        name = d.key(job)
        jobs[name] = job
        return name

    for i, example in enumerate(panel):
        names, text = example.names, example.message
        for mode in ("letters", "reverse"):
            job, codes = menu.menu(names, text, mode)
            slots[i, mode] = (add(job), codes)
        for j, (recipient, rule) in enumerate(STATES):
            body = d.encode(dict(candidates=names, before=dict(recipient=names[recipient], rule=RULES[rule]),
                                 update=text))
            pair = dict(recipient=d.choice((*names, d.UNKNOWN)), rule=d.choice((*RULES, d.UNKNOWN)))
            field = dict(change=d.choice((*FIELDS, "neither", d.UNKNOWN)))
            slots[i, "direct", j] = add(d.request(TASK + "\n" + FINAL, body, pair))
            slots[i, "delta", j] = add(d.request(TASK + "\n" + DELTA, body, field))
    return jobs, slots


def read(names, i, slots, jobs, replies):
    direct, deltas, proposed = [], {}, {}

    def get(k):
        reply = replies[k]
        return reply if d.valid(jobs[k], reply) and d.UNKNOWN not in reply.values() else None

    for j in range(4):
        pair = get(slots[i, "direct", j])
        direct.append((names.index(pair["recipient"]), RULES.index(pair["rule"])) if pair else None)
        reply = get(slots[i, "delta", j])
        deltas[j] = reply["change"] if reply else None
    for mode in ("letters", "reverse"):
        key, codes = slots[i, mode]
        reply = get(key)
        proposed[mode] = d.options(names)[codes[reply["m1"]]] if reply else None
    return direct, deltas, proposed


def check(edit, deltas):
    """Test a proposed bijection on the two starting pairs that violate its relation."""
    if not isinstance(edit, tuple) or edit[1] == edit[2]:
        return (edit,), ()
    probes = tuple(j for j, s in enumerate(STATES) if apply(edit, s) != s)
    targets = {deltas[j] for j in probes}
    if len(targets) == 1 and targets <= set(FIELDS):
        return (menu.orient(edit, targets.pop()),), probes
    # Opposite directions are indistinguishable on already satisfying pairs.
    return (edit, (1-edit[0], *edit[1:])), probes


def predictions(direct, deltas, proposed):
    result = {"direct": direct}
    result["delta"] = [consensus(compatible({j: deltas[j]}), s) for j, s in enumerate(STATES)]
    first = compatible({j: deltas[j] for j in range(3)})
    result["three"] = [consensus(first, s) for s in STATES]
    result["unseen"] = [consensus(compatible({k: v for k, v in deltas.items() if k != j}), s)
                        for j, s in enumerate(STATES)]
    for mode, edit in proposed.items():
        result[mode] = [apply(edit, s) for s in STATES]
        alternatives, _ = check(edit, deltas)
        result[mode + "_checked"] = [consensus(alternatives, s) for s in STATES]
    return result


def score(panel, jobs, slots, replies, tokens):
    rows, kinds, outputs = {}, {}, []
    costs = {k: d.input_tokens(j, tokens) + tokens(d.encode(replies[k])) for k, j in jobs.items()}
    for i, case in enumerate(panel):
        direct, deltas, proposed = read(case.names, i, slots, jobs, replies)
        answers = predictions(direct, deltas, proposed)
        outputs.append(answers)
        bills = {arm: [slots[i, arm, j] for j in range(4)] for arm in ("direct", "delta")}
        bills["three"] = bills["delta"][:3]
        for mode, edit in proposed.items():
            bills[mode] = [slots[i, mode][0]]
            _, probes = check(edit, deltas)
            bills[mode + "_checked"] = bills[mode] + [slots[i, "delta", j] for j in probes]
        for arm, values in answers.items():
            row = rows.setdefault(arm, Counter())
            if arm in bills:
                row.update(calls=len(bills[arm]), tokens=sum(costs[k] for k in bills[arm]))
            complete = True
            for j, index in enumerate(case.expected):
                prior, gold, value = STATES[j], STATES[index], values[j]
                right = value == gold
                complete &= right
                row.update(correct=right, unknown=value is None,
                           changed=right and gold != prior, unchanged=right and gold == prior,
                           rejected=right and case.kind == "rejected",
                           satisfied=right and gold == prior and case.kind != "rejected",
                           spurious=gold == prior and value is not None and not right,
                           false_allow=value is not None and gold[1] == 0 and value[1] == 1,
                           false_hold=value is not None and gold[1] == 1 and value[1] == 0,
                           wrong_person=value is not None and value[0] != gold[0],
                           gained=right and direct[j] != gold, lost=not right and direct[j] == gold)
            row.update(complete=complete)
            kinds.setdefault(arm, Counter())[case.kind] += complete
    # Pair inverse edits by name set and their common fixed points, preserving style.
    groups = {}
    for i, c in enumerate(panel):
        if c.kind in ("by_name", "by_rule"):
            fixed = tuple(j for j, v in enumerate(c.expected) if j == v)
            groups.setdefault((c.names, fixed, c.kind), []).append(i)
    for (names, fixed, kind), indices in groups.items():
        if kind != "by_rule":
            continue
        for i, k in zip(indices, groups[names, fixed, "by_name"], strict=True):
            for arm, row in rows.items():
                row["inverse_pairs"] += all(outputs[p][arm][j] == STATES[panel[p].expected[j]]
                                            for p in (i, k) for j in range(4))
    return dict(results=rows, complete_by_kind=kinds)


def fingerprint(panel, jobs, slots):
    functions = (apply, change, signature, compatible, consensus, read, check, predictions, score,
                 d.valid, d.options, menu.orient, d.input_tokens)
    return d.key([[asdict(c) for c in panel], EDITS, STATES, [d.key(payload(j)) for j in jobs.values()],
                  list(slots.values()), [inspect.getsource(f) for f in functions]])


def checkpoint(out, panel, jobs, slots, tokens, live):
    replies, usage = d.wave(out, "read", jobs, live)
    result = dict(stamp=STAMP, model=d.MODEL, usage=usage, **score(panel, jobs, slots, replies, tokens))
    d.seal(out, result, live)
    return result, replies


def overwrite(pair, field, value):
    if pair is None:
        return None
    return (value, pair[1]) if field == 0 else (pair[0], value)


def follow(edits, prior, field):
    """A new literal replaces its field. A surviving assignment reads the new value."""
    value = 1 - prior[field]
    outcomes = set()
    for edit in edits:
        if edit is None or edit == "undo":
            return None
        updated = overwrite(prior, field, value)
        outcomes.add(updated if edit == "ignore" or edit[0] == field else apply(edit, updated))
    return outcomes.pop() if len(outcomes) == 1 else None


def reference(case, j, field):
    """Independent lookup from the fixture's four after-values and live dependency direction."""
    current = STATES[case.expected[j]]
    if (case.kind, field) in (("by_rule", 1), ("by_name", 0)):
        return STATES[case.expected[j ^ (2 if field == 0 else 1)]]
    return overwrite(current, field, 1 - STATES[j][field])


def design():
    """Find short tests that distinguish live rules from assignments evaluated once."""
    live = [e for e in EDITS if isinstance(e, tuple) and e[1] != e[2]]
    # Each extra column evaluates one conditional once, then stores its result.
    tests = {}
    for prior, field in product(STATES, range(2)):
        current = [apply(e, prior) for e in EDITS]
        later = [follow((e,), prior, field) for e in EDITS]
        for e in live:
            current.append(apply(e, prior))
            later.append(overwrite(current[-1], field, 1 - prior[field]))
        tests[prior, FIELDS[field]] = tuple(zip(current, later, strict=True))

    def distinct(rows):
        return len(set(zip(*rows, strict=True)))

    now = distinct([[initial for initial, _ in row] for row in tests.values()])
    behaviors = len(EDITS) + len(live)
    sizes = {}
    for n in range(1, len(tests) + 1):
        counts = {subset: distinct([tests[t] for t in subset]) for subset in combinations(tests, n)}
        sizes[n] = dict(best=max(counts.values()), complete=sum(v == behaviors for v in counts.values()),
                        total=len(counts))
        if sizes[n]["complete"]:
            return dict(behaviors=behaviors, immediate=now, sizes=sizes,
                        example=max(counts, key=counts.get))
    raise AssertionError("indistinguishable behaviors")


def audit(panel, jobs, slots, replies, tokens):
    rows, agreement = {}, Counter()
    reuse, checks = Counter(), Counter()
    costs = {k: d.input_tokens(job, tokens) + tokens(d.encode(replies[k])) for k, job in jobs.items()}
    for i, case in enumerate(panel):
        direct, deltas, proposed = read(case.names, i, slots, jobs, replies)
        reads = sorted(costs[slots[i, "direct", j]] for j in range(4))
        price = costs[slots[i, "reverse"][0]]
        reuse.update(direct_cheaper_for_any_one=reads[-1] < price,
                     menu_cheaper_for_any_two=price < sum(reads[:2]))
        candidates = {"three": compatible({j: deltas[j] for j in range(3)})}
        for mode, edit in proposed.items():
            candidates[mode] = (edit,)
            choices, probes = check(edit, deltas)
            candidates[mode + "_checked"] = choices
            if mode == "reverse" and probes:
                checks.update(kept=choices == (edit,), reversed=edit not in choices,
                              unresolved=len(choices) > 1)
            if case.kind in ("by_rule", "by_name") and isinstance(edit, tuple) and edit[1] != edit[2]:
                target = FIELDS[int(case.kind == "by_name")]
                candidates[mode + "_tagged"] = (menu.orient(edit, target),)
            else:
                candidates[mode + "_tagged"] = (edit,)
        same = proposed["letters"] == proposed["reverse"]
        agreement.update(same=same, both_right=same and all(
            apply(proposed["reverse"], s) == STATES[case.expected[j]] for j, s in enumerate(STATES)))
        for arm in ("perfect_snapshot", "direct_snapshot", *candidates):
            row = rows.setdefault(arm, Counter())
            complete = True
            for j, prior in enumerate(STATES):
                expected = STATES[case.expected[j]]
                snapshot = expected if arm == "perfect_snapshot" else direct[j]
                initial = consensus(candidates[arm], prior) if arm in candidates else snapshot
                stable = initial == expected
                for field in range(2):
                    value = (follow(candidates[arm], prior, field) if arm in candidates
                             else overwrite(snapshot, field, 1 - prior[field]))
                    truth = reference(case, j, field)
                    row.update(correct=value == truth, unknown=value is None,
                               false_allow=value is not None and truth[1] == 0 and value[1] == 1,
                               newly_wrong=initial == expected and value != truth)
                    stable &= value == truth
                row.update(stable=stable, satisfied_link=stable and prior == expected
                           and case.kind in ("by_rule", "by_name"))
                complete &= stable
            row.update(complete=complete)
    return dict(agreement=agreement, reuse=reuse, reverse_checks=checks, future=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--design", action="store_true", help="Enumerate tests for live and one-time edits")
    mode.add_argument("--audit", action="store_true", help="Replay both later edits on the saved predictions")
    mode.add_argument("--run", action="store_true", help="Allow missing calls on local LM Studio")
    args = parser.parse_args()
    if not args.run:
        sys.addaudithook(d.offline)
    if args.design:
        print(json.dumps(design(), indent=2))
        return
    panel = tuple(examples())
    jobs, slots = schedule(panel)
    stamp = fingerprint(panel, jobs, slots)
    if stamp != STAMP:
        raise ValueError(f"changed transition experiment {stamp}")
    if args.plan:
        print(d.encode(dict(stamp=stamp, instructions=len(panel), states=len(STATES),
                            requests=len(jobs), distinguishable=coverage())))
        return
    d.local_suite()
    from compactbench.tokens import count_tokens
    out = d.BASE / "results" / "transition" / stamp[:16]
    if args.run:
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result, _ = checkpoint(out, panel, jobs, slots, count_tokens, True)
    else:
        result, replies = checkpoint(out, panel, jobs, slots, count_tokens, False)
        if args.audit:
            result = audit(panel, jobs, slots, replies, count_tokens)
    print(f"{out} report {d.key(result)}", file=sys.stderr)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
