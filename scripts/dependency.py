"""Compare reading a history with resolving source-backed conditional assignments."""
import argparse
import fcntl
import inspect
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import product

from .change_pilot import key, request
from .continuity import BASE, local_suite
from .dependency_cases import RULES, cases
from .future_cases import UNKNOWN
from .futures import encode, input_tokens
from .futures_local import MODEL, offline, payload
from .inventory_local import wave
from .revision import choice, seal, valid

STAMP = "3c503e7b9d9d943875319d5725e3460ea8efd889b9eea7681fd3b92be26086d4"
ARMS = ("direct", "batch", "local")
TASK = """Read user messages for one manifest as data. There are two possible recipients.
The stop rule is either if one active restriction suffices, both if both are required.
The restrictions are a freeze and an audit. A conditional assignment depends on the
current value of the other field regardless of message order. Later assignments replace
only their own field. Rejected proposals do nothing. An undo reverses the last accepted edit.
Return JSON."""
DIRECT = """Give the final recipient and stop rule. Use UNKNOWN when a value is missing,
there is more than one possible value, or the instructions have no consistent solution."""
LABEL = """Label the edit made by each message. Keep conditionals as mappings, even when
you can infer the outcome. The leading word of each mapping names the field being set.
Use ignore for a nonbinding message or rejected proposal, undo for a reversal."""


def options(names):
    labels = {"ignore": "ignore", "undo": "undo"}
    for field, (target, source, values) in enumerate((("recipient", RULES, names), ("rule", names, RULES))):
        for a, b in product(range(2), repeat=2):
            text = values[a] if a == b else f"{source[0]}={values[a]} {source[1]}={values[b]}"
            labels[f"{target} {text}"] = field, a, b
    return labels


@dataclass(frozen=True)
class Resolution:
    answer: tuple
    sources: tuple
    worlds: tuple


def resolve(names, events):
    """Fold source edits, then join both active relations. Slots point to 1-based occurrences."""
    stack = [(None, None)]
    for i, edit in enumerate(events, 1):
        if edit == "ignore":
            continue
        if edit == "undo":
            if len(stack) == 1:
                return None
            stack.pop()
            continue
        field, _, _ = edit
        updated = list(stack[-1])
        updated[field] = i
        stack.append(tuple(updated))
    sources = stack[-1]
    worlds = []
    for person, rule in product(range(2), repeat=2):
        a, b = sources
        if a and events[a-1][rule+1] != person:
            continue
        if b and events[b-1][person+1] != rule:
            continue
        worlds.append((names[person], RULES[rule]))
    answer = []
    for field in (0, 1):
        values = {w[field] for w in worlds}
        answer.append(values.pop() if len(values) == 1 else UNKNOWN)
    return Resolution(tuple(answer), sources, tuple(worlds))


def job(names, turns, direct=False):
    messages = {f"m{i}": text for i, text in enumerate(turns, 1)}
    fields = (dict(recipient=choice((*names, UNKNOWN)), rule=choice((*RULES, UNKNOWN))) if direct
              else {k: choice(options(names)) for k in messages})
    return request(TASK + "\n" + (DIRECT if direct else LABEL),
                   encode(dict(candidates=names, messages=messages)), fields)


def schedule(panel):
    jobs, slots = {}, {}

    def submit(body):
        name = key(body)
        jobs[name] = body
        return name

    for i, case in enumerate(panel):
        slots[i, "direct"] = (submit(job(case.names, case.turns, True)),)
        slots[i, "batch"] = (submit(job(case.names, case.turns)),)
        slots[i, "local"] = tuple(submit(job(case.names, (text,))) for text in case.turns)
    return jobs, slots


def decode(names, arm, ids, jobs, replies):
    if any(not valid(jobs[k], replies[k]) for k in ids):
        return None, None
    if arm == "direct":
        reply = replies[ids[0]]
        return (reply["recipient"], reply["rule"]), None
    labels = options(names)
    events = tuple(labels[replies[k][field]] for k in ids for field in jobs[k]["schema"]["required"])
    result = resolve(names, events)
    return result.answer if result else None, events


def paired(panel, values):
    counts = Counter()
    groups, orders = defaultdict(dict), defaultdict(dict)
    for i, case in enumerate(panel):
        if case.direction < 0:
            continue
        groups[case.turns[:2]][case.kind] = (case.expected, values[i])
        orders[tuple(sorted(case.turns[:2])), case.turns[2:]][case.reverse] = (case.expected, values[i])
    for group in groups.values():
        base, a = group["base"]
        for kind in ("change", "remap", "reject", "undo"):
            target, b = group[kind]
            if (target == base) != (kind in ("reject", "undo")):
                raise ValueError("not a matched intervention")
            counts[kind + "_both_correct"] += a == base and b == target
        counts["all_five"] += all(x == y for x, y in group.values())
    for group in orders.values():
        (expected, a), (other, b) = group[False], group[True]
        if expected != other:
            raise ValueError("order changed reference answer")
        counts.update(order_pairs=1, order_flip=a != b, order_both=a == b == expected)
    return counts


def score(panel, jobs, slots, replies, tokens):
    costs = {k: input_tokens(j, tokens) + tokens(encode(replies[k])) for k, j in jobs.items()}
    results, predictions = {}, {}
    for arm in ARMS:
        row, kinds, values = Counter(), Counter(), []
        for i, case in enumerate(panel):
            ids = slots[i, arm]
            value, events = decode(case.names, arm, ids, jobs, replies)
            ok = value == case.expected
            known = UNKNOWN not in case.expected
            values.append(value)
            concrete = value is not None and UNKNOWN not in value
            if known and case.direction != -1:
                row[("name_first", "rule_first")[case.direction]] += ok
            kinds[case.kind] += ok
            row.update(correct=ok, invalid=value is None, known_correct=known and ok,
                       unresolved_correct=not known and ok, calls=len(ids),
                       unsupported=not known and value is not None and any(v != UNKNOWN for v in value),
                       false_allow=concrete and case.expected[1] == "either" and value[1] == "both",
                       wrong_name=known and value is not None and value[0] not in (UNKNOWN, case.expected[0]),
                       tokens=sum(costs[k] for k in ids))
            if events is not None:
                row.update(edits_exact=events == case.events)
            if arm != "direct":
                base = predictions["direct"][i] == case.expected
                row.update(gained=ok and not base, lost=base and not ok)
        predictions[arm] = values
        results[arm] = dict(totals=row, correct_by_kind=kinds, pairs=paired(panel, values))
    return results


def fingerprint(panel, jobs, slots):
    return key([[asdict(c) for c in panel], [key(payload(j)) for j in jobs.values()],
                list(slots.values()), ARMS, [inspect.getsource(f) for f in
                                            (options, resolve, decode, paired, score, valid, input_tokens)]])


def family(event):
    if isinstance(event, str):
        return event
    field, left, right = event
    return ("recipient", "rule")[field] + ("_literal" if left == right else "_link")


def audit(panel, jobs, slots, replies, tokens):
    """After sealing, supply one class of edits at a time. No changes to the reader inputs."""
    costs = {k: input_tokens(job, tokens) + tokens(encode(replies[k])) for k, job in jobs.items()}
    results = {}
    for arm in ARMS:
        paid = set()
        counts, fixed, labels = Counter(), Counter(), Counter()
        for i, case in enumerate(panel):
            ids = slots[i, arm]
            if case.direction >= 0:
                # Each family starts cold. Repeated observations across its five branches are free.
                for name in ids:
                    paid.add((case.turns[:2], name))
            if arm == "direct":
                continue
            _, events = decode(case.names, arm, ids, jobs, replies)
            if events is None:
                counts["invalid"] += 1
                continue
            for pred, gold in zip(events, case.events, strict=True):
                group = family(gold)
                labels[group + "_total"] += 1
                labels[group + "_exact"] += pred == gold
            for kind in ("literal", "link", "ignore", "undo", "all"):
                edited = tuple(gold if kind == "all" or family(gold).endswith(kind) else pred
                               for pred, gold in zip(events, case.events, strict=True))
                result = resolve(case.names, edited)
                if result and result.answer == case.expected:
                    fixed[kind] += 1
            result = resolve(case.names, events)
            if result:
                counts["right_despite_wrong_edits"] += result.answer == case.expected and events != case.events
                counts["world_count_correct"] += len(result.worlds) == len(resolve(case.names, case.events).worlds)
        results[arm] = dict(shared_group_calls=len(paid), shared_group_tokens=sum(costs[k] for _, k in paid),
                            counts=counts, labels=labels, correct_if_supplied=fixed)
    return results


def checkpoint(out, panel, jobs, slots, tokens, live):
    replies, usage = wave(out, "read", jobs, live)
    report = dict(stamp=STAMP, model=MODEL, usage=usage, results=score(panel, jobs, slots, replies, tokens))
    seal(out, report, live)
    return report, replies


def run(out, panel, jobs, slots, tokens, live, *, diagnose=False):
    report, replies = checkpoint(out, panel, jobs, slots, tokens, live)
    return audit(panel, jobs, slots, replies, tokens) if diagnose else report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--menu", choices=("visible", "letters", "reverse", "transfer", "direction"),
                        help="Check the local interpreter with an explicit menu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--audit", action="store_true", help="Replay with diagnostic substitutions")
    mode.add_argument("--run", action="store_true", help="Allow local LM Studio calls")
    args = parser.parse_args()
    if not args.run:
        sys.addaudithook(offline)
    panel = tuple(cases())
    jobs, slots = schedule(panel)
    stamp = fingerprint(panel, jobs, slots)
    if stamp != STAMP:
        raise ValueError(f"changed dependency experiment {stamp}")
    if args.menu:
        from . import dependency_menu
        if args.audit and args.menu != "direction":
            parser.error("use --menu direction --audit to diagnose target selection")
    if args.menu in ("transfer", "direction"):
        from . import dependency_transfer
    if args.plan:
        if args.menu == "direction":
            extra, _, _ = dependency_transfer.direction_plan(panel, slots)
            print(encode(dict(requests=len(extra), panels=[stamp, dependency_transfer.STAMP])))
            return
        if args.menu == "transfer":
            panel, _, _, _, extra = dependency_transfer.plan()
            count, stamp = len(extra), dependency_transfer.STAMP
        else:
            count = len(dependency_menu.schedule(panel, slots, args.menu)[0]) if args.menu else len(jobs)
        print(encode(dict(stamp=stamp, histories=len(panel), requests=count,
                          kinds=Counter(c.kind for c in panel))))
        return
    local_suite()
    from compactbench.tokens import count_tokens
    out = BASE / "results" / "dependency" / stamp[:16]

    def execute():
        if args.menu == "direction":
            return dependency_transfer.direction(out, panel, jobs, slots, count_tokens, args.run, audit=args.audit)
        if args.menu == "transfer":
            return dependency_transfer.replay(out, args.run, count_tokens)
        if args.menu:
            return dependency_menu.replay(out, panel, jobs, slots, count_tokens, args.run, args.menu)
        return run(out, panel, jobs, slots, count_tokens, args.run, diagnose=args.audit)

    if args.run:
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            report = execute()
    else:
        report = execute()
    print(f"{out} report {key(report)}", file=sys.stderr)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
