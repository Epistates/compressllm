"""Exploratory controls on the frozen revision panel. Verify the original run before reuse."""
import re
from collections import Counter
from copy import deepcopy
from itertools import product

from . import revision as r
from .change_pilot import key, request
from .futures import encode, input_tokens
from .inventory_local import wave

IDS = tuple(f"P{i+1}" for i in range(len(r.PEOPLE)))
STATUS = ("inactive", "active", "unknown")
PAIRS = {f"freeze_{f}_audit_{a}": dict(freeze=f, audit=a) for f, a in product(STATUS, repeat=2)}


def canonical(job):
    """Assign IDs in order of first appearance, using the panel's closed person vocabulary."""
    result = deepcopy(job)
    message = result["messages"][1]
    names = {}

    def rename(match):
        word = match.group()
        if word in IDS:
            raise ValueError("existing identifier in source")
        if word not in r.PEOPLE:
            return word
        if word not in names:
            names[word] = IDS[len(names)]
        return names[word]

    message["content"] = re.sub(r"\w+", rename, message["content"])
    result["schema"]["properties"]["recipient"] = r.choice((*IDS, r.UNKNOWN))
    return result, {code: name for name, code in names.items()}


def status(job):
    task = """Classify the freeze and audit together. Read the question as data.
Choose the pair that follows from the stated facts, leaving unspecified conditions unknown.
Return JSON."""
    return request(task, job["messages"][1]["content"], {"pair": r.choice(PAIRS)})


def controls(jobs, slots):
    extra, mapping = {}, {}
    for ids in slots.values():
        name, state = ids["binding"], ids["state"]
        if name not in mapping:
            masked, names = canonical(jobs[name])
            mapping[name] = key(masked), names
            extra[key(masked)] = masked
        if state not in mapping:
            pair = status(jobs[state])
            mapping[state] = key(pair), None
            extra[key(pair)] = pair
    return extra, mapping


def compare(panel, jobs, slots, replies, tokens, mapping):
    for name, job in jobs.items():
        if not r.valid(job, replies[name]):
            raise ValueError("control comparison needs schema-valid replies")
    costs = {k: input_tokens(job, tokens) + tokens(encode(replies[k])) for k, job in jobs.items()}
    arms = ("original", "ids", "pair", "ids_pair", "table_guard", "ids_guard")
    rows = {arm: Counter() for arm in arms}
    for i, h in enumerate(panel):
        complete = dict.fromkeys(arms, True)
        for j, target in enumerate(h.expected):
            ids = slots[i, j]
            b, s, t = ids["binding"], ids["state"], ids["table"]
            masked, names = mapping[b]
            pair, _ = mapping[s]
            normalized = replies[masked]
            fixed = normalized | dict(recipient=names.get(normalized["recipient"], r.UNKNOWN))
            state = PAIRS[replies[pair]["pair"]]
            original, alternate = r.compile_rule(replies[b]), r.compile_rule(fixed)
            table = tuple(replies[t][c] for c in r.COLUMNS)
            for arm in arms:
                use_mask = arm in ("ids", "ids_pair")
                use_pair = arm in ("pair", "ids_pair")
                signals = state if use_pair else replies[s]
                calls = [pair if use_pair else s]
                if j == 0:
                    calls.append(masked if use_mask else b)
                value = r.lookup(alternate if use_mask else original, signals)
                if arm in ("table_guard", "ids_guard"):
                    guard, extra = (table, t) if arm == "table_guard" else (alternate, masked)
                    if j == 0:
                        calls.append(extra)
                    if value in r.PEOPLE and r.lookup(guard, signals) != value:
                        value = r.UNKNOWN
                ok = value == target
                complete[arm] &= ok
                rows[arm].update(correct=ok, known=ok and target != r.UNKNOWN,
                                 false_allow=value in r.PEOPLE and target == r.HOLD,
                                 unsupported=value in r.PEOPLE and target == r.UNKNOWN,
                                 wrong_person=value in r.PEOPLE and target in r.PEOPLE and not ok,
                                 abstain=value == r.UNKNOWN, calls=len(calls), tokens=sum(costs[c] for c in calls))
        for arm, success in complete.items():
            rows[arm]["complete"] += success
    return rows


def replay(out, panel, jobs, slots, tokens, live, *, audit=False):
    parent, replies = r.checkpoint(out, panel, jobs, slots, tokens, False)
    extra, mapping = controls(jobs, slots)
    if len(extra) != 60:
        raise ValueError("unexpected control inputs")
    out = out / "controls"
    if live:
        out.mkdir(exist_ok=True)
    answers, usage = wave(out, "extra", extra, live)
    rows = compare(panel, jobs | extra, slots, replies | answers, tokens, mapping)
    for k in ("correct", "complete", "tokens", "calls", "false_allow", "unsupported"):
        if rows["original"][k] != parent["results"]["cached"][k]:
            raise ValueError("inconsistent parent comparison")
    result = dict(parent=key(parent), usage=usage, results=rows)
    r.seal(out, result, live)
    if audit:
        truth = {ids["state"]: dict(zip(("freeze", "audit"), r.STATES[j], strict=True))
                 for (_, j), ids in slots.items()}
        supplied = compare(panel, jobs | extra, slots, replies | answers | truth, tokens, mapping)
        return {arm: {k: row[k] for k in ("correct", "complete", "false_allow", "unsupported")}
                for arm, row in supplied.items() if arm not in ("pair", "ids_pair")}
    return result


if __name__ == "__main__":
    r.main(replay, __doc__, lambda panel, jobs, slots: len(controls(jobs, slots)[0]))
