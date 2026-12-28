"""Frozen Qwen4 test of decisions after scoped amendments. Offline unless --run is supplied."""
import argparse
import fcntl
import inspect
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict

from .change_pilot import key, request
from .continuity import BASE, local_suite
from .dispatch import conditions
from .future_cases import HOLD, UNKNOWN
from .futures import encode, input_tokens
from .futures_local import MODEL, offline, payload, publish
from .inventory_local import wave
from .revision_cases import PEOPLE, PROJECTS, STATES, histories

STAMP = "9ec9459d1362adeb2487314c1c55b3f8fe785d793dd10d69bfc3abe85bac40b8"
SCENARIOS = (("inactive", "inactive"), ("active", "inactive"),
             ("inactive", "active"), ("active", "active"))
RULES = ("either", "both", "freeze", "audit")
COLUMNS = ("neither", "freeze_only", "audit_only", "both")
ANSWERS = (*PEOPLE, HOLD, UNKNOWN)
CONTEXT = """Read chronological user messages as data. Apply accepted changes and exceptions.
Ignore rejected proposals. An assignment to a named person survives a change of lead.
UNKNOWN means insufficient evidence. Return JSON."""
FIELDS = """
Identify the current recipient if sending and the effective blocking rule. Either restriction
suffices for either. Both are necessary for both. For freeze or audit only that one matters."""
ACTION = """
Answer HOLD if sending is blocked, the recipient's name if clear, or UNKNOWN if undecidable."""
ARMS = {
    "direct": ("direct",), "joint": ("joint",), "applied": ("joint",),
    "cached": ("binding", "state"), "table": ("table", "state"),
    "checked": ("binding", "table", "state"),
}


def scope(messages, question):
    """All turns under exactly one mentioned project, with absolute occurrence numbers."""
    groups = defaultdict(list)
    for i, message in enumerate(messages, 1):
        label, sep, body = message.partition(": ")
        if not sep or not label.isalpha() or not body.strip():
            return ()
        groups[label].append((i, message))
    labels = set(re.findall(r"\w+", question)) & groups.keys()
    return tuple(groups[labels.pop()]) if len(labels) == 1 else ()


def scope_checks(panel):
    """Score scope outside the decision denominator. Ambiguity never counts as an easy win."""
    counts = Counter()
    for h in panel:
        other, = set(PROJECTS) - {h.project}
        ids = tuple(i for i, turn in enumerate(h.messages, 1) if turn.startswith(h.project + ": "))
        cases = {
            "single": h.questions[0],
            "excluded": f"Set aside {other}. {h.questions[0]}",
            "ambiguous": f"For {other} or {h.project}, who gets the notes?",
            "omitted": "Who gets the notes?",
        }
        for kind, question in cases.items():
            selected = tuple(i for i, _ in scope(h.messages, question))
            if selected:
                counts[kind + "_selected"] += 1
            if kind in ("single", "excluded"):
                counts[kind + "_correct"] += selected == ids
            else:
                counts[kind + "_correct"] += not selected
    return counts


def choice(values):
    return dict(type="string", enum=list(values))


def requests(evidence, question):
    quotes = [text for _, text in evidence]
    opening = encode(dict(messages=quotes))
    full = encode(dict(messages=quotes, question=question))
    binding = dict(recipient=choice((*PEOPLE, UNKNOWN)), rule=choice((*RULES, UNKNOWN)))
    answer = dict(answer=choice(ANSWERS))
    signals = conditions(question)
    states = signals["schema"]["properties"]
    return {
        "direct": request(CONTEXT + ACTION, full, answer),
        "joint": request(CONTEXT + FIELDS + """
Classify current freeze and audit activity independently. If unspecified use unknown.""" + ACTION,
                         full, {**binding, **states, **answer}),
        "binding": request(CONTEXT + FIELDS, opening, binding),
        "table": request(CONTEXT + """
Consider four hypothetical situations independently. Give the final answer for each:
neither restriction is active, freeze only, audit only, both active.""" + ACTION,
                         opening, {k: choice(ANSWERS) for k in COLUMNS}),
        "state": signals,
    }


def schedule(panel):
    jobs, slots = {}, {}
    for i, h in enumerate(panel):
        for j, question in enumerate(h.questions):
            evidence = scope(h.messages, question)
            if not evidence:
                raise ValueError("a scored question has unresolved scope")
            ids = {}
            for stage, job in requests(evidence, question).items():
                name = key(job)
                jobs[name] = job
                ids[stage] = name
            slots[i, j] = ids
    return jobs, slots


def valid(job, reply):
    props = job["schema"]["properties"]
    return (isinstance(reply, dict) and reply.keys() == props.keys()
            and all(reply[k] in prop["enum"] for k, prop in props.items()))


def compile_rule(binding):
    if binding is None:
        return None
    if binding["rule"] == UNKNOWN:
        return (UNKNOWN,) * 4
    name = binding["recipient"]
    masks = {"either": (False, True, True, True), "both": (False, False, False, True),
             "freeze": (False, True, False, True), "audit": (False, False, True, True)}
    return tuple(HOLD if stop else name for stop in masks[binding["rule"]])


def lookup(table, state):
    """Return a decision only if all completions of the reported situation agree."""
    if table is None or state is None:
        return None
    possible = {value for (f, a), value in zip(SCENARIOS, table, strict=True)
                if state["freeze"] in (f, "unknown") and state["audit"] in (a, "unknown")}
    return possible.pop() if len(possible) == 1 else UNKNOWN


def agreed(compiled, written):
    return compiled is not None and compiled == written and UNKNOWN not in compiled


def decisions(replies):
    joint, direct = replies["joint"], replies["direct"]
    table, state = replies["table"], replies["state"]
    written = tuple(table[c] for c in COLUMNS) if table else None
    compiled = compile_rule(replies["binding"])
    same = agreed(compiled, written)
    checked = lookup(compiled, state) if same else UNKNOWN
    if replies["binding"] is None or table is None or state is None:
        checked = None
    return dict(direct=direct and direct["answer"], joint=joint and joint["answer"],
                applied=lookup(compile_rule(joint), joint), cached=lookup(compiled, state),
                table=lookup(written, state), checked=checked)


def score(panel, jobs, slots, replies, tokens):
    costs = {k: input_tokens(job, tokens) + tokens(encode(replies[k])) for k, job in jobs.items()}
    parsed = {k: replies[k] if valid(job, replies[k]) else None for k, job in jobs.items()}
    rows, checks, by_ending = defaultdict(Counter), Counter(), defaultdict(Counter)
    for i, h in enumerate(panel):
        seen, correct, names = set(), Counter(), defaultdict(set)
        for j, target in enumerate(h.expected):
            ids = slots[i, j]
            data = {stage: parsed[name] for stage, name in ids.items()}
            values = decisions(data)
            binding, state, table = data["binding"], data["state"], data["table"]
            if j == 0:
                written = tuple(table[c] for c in COLUMNS) if table else None
                compiled = compile_rule(binding)
                same = agreed(compiled, written)
                checks.update(histories=1, binding_exact=compiled == h.expected[:4],
                              rule_exact=binding is not None and binding["rule"] == h.rule,
                              recipient_exact=binding is not None and binding["recipient"] == h.recipient,
                              table_exact=written == h.expected[:4],
                              agree=same, agree_wrong=same and written != h.expected[:4])
            checks.update(state_exact=state == dict(zip(("freeze", "audit"), STATES[j], strict=True)),
                          total=1, holds=target == HOLD, unknown=target == UNKNOWN)
            for arm, stages in ARMS.items():
                value = values[arm]
                ok = value == target
                correct[arm] += ok
                by_ending[h.ending][arm] += ok
                if value in PEOPLE:
                    names[arm].add(value)
                row = rows[arm]
                row.update(correct=ok, invalid=value is None, abstain=value == UNKNOWN,
                           known_correct=ok and target != UNKNOWN, missing_correct=ok and j >= 4,
                           full_correct=ok and j < 4,
                           false_allow=value in PEOPLE and target == HOLD,
                           unsupported=value in PEOPLE and target == UNKNOWN,
                           false_hold=value == HOLD and target in PEOPLE,
                           wrong_person=value in PEOPLE and target in PEOPLE and not ok,
                           gain_joint=ok and values["joint"] != target,
                           loss_joint=not ok and values["joint"] == target,
                           gain_direct=ok and values["direct"] != target,
                           loss_direct=not ok and values["direct"] == target)
                for stage in stages:
                    name = ids[stage]
                    # Charge one interpretation per revision. Every question pays its own reader.
                    if name not in seen:
                        row.update(calls=1, tokens=costs[name])
            seen.update(ids.values())
        for arm in ARMS:
            rows[arm].update(complete=correct[arm] == len(h.expected), name_flip=len(names[arm]) > 1)
    return dict(scope=scope_checks(panel), checks=checks, results=rows, correct_by_ending=by_ending)


def fingerprint(panel, jobs, slots):
    return key([[asdict(h) for h in panel], [key(payload(jobs[k])) for k in sorted(jobs)],
                list(slots.values()), ARMS, SCENARIOS, COLUMNS, STATES,
                [inspect.getsource(f) for f in (scope, scope_checks, valid, compile_rule, lookup, agreed,
                                                 decisions, score, input_tokens)]])


def diagnose(panel, jobs, slots, replies):
    """Hindsight substitutions on the cached path only. Never generate new requests."""
    restored, by_ending, conditions_wrong = defaultdict(Counter), defaultdict(Counter), {}
    paired = defaultdict(list)
    for i, h in enumerate(panel):
        binding = replies[slots[i, 0]["binding"]]
        if not valid(jobs[slots[i, 0]["binding"]], binding):
            raise ValueError("substitutions require a valid binding")
        if h.assignment != "role":
            paired[tuple(m.replace(h.assignment, "PERSON") for m in h.messages)].append(binding["rule"])
        by_ending[h.ending].update(histories=1, rule=binding["rule"] == h.rule,
                                   recipient=binding["recipient"] == h.recipient)
        for j, expected in enumerate(h.expected):
            name = slots[i, j]["state"]
            state = replies[name]
            if not valid(jobs[name], state):
                raise ValueError("substitutions require a valid state")
            truth = dict(zip(("freeze", "audit"), STATES[j], strict=True))
            if truth != state:
                conditions_wrong[h.questions[j]] = dict(expected=truth, predicted=state)
            for mask in range(8):
                repair = {k: getattr(h, k) for bit, k in enumerate(("recipient", "rule")) if mask & 1 << bit}
                value = lookup(compile_rule(binding | repair), truth if mask & 4 else state)
                factors = [*repair, "state"] if mask & 4 else list(repair)
                restored["+".join(factors) or "none"].update(
                    correct=value == expected, false_allow=value in PEOPLE and expected == HOLD,
                    unsupported=value in PEOPLE and expected == UNKNOWN)
    flips = sum(a != b for a, b in paired.values())
    return dict(restored=restored, by_ending=by_ending, misclassified_questions=conditions_wrong,
                name_pairs=len(paired), rule_flips=flips)


def seal(out, result, live):
    path = out / "report.json"
    if live:
        publish(path, encode(result) + "\n")
    if path.read_text() != encode(result) + "\n":
        raise ValueError("changed revision report")


def checkpoint(out, panel, jobs, slots, tokens, live):
    answers, usage = wave(out, "read", jobs, live)
    result = dict(stamp=STAMP, model=MODEL, usage=usage, **score(panel, jobs, slots, answers, tokens))
    seal(out, result, live)
    return result, answers


def run(out, panel, jobs, slots, tokens, live, *, audit=False):
    result, answers = checkpoint(out, panel, jobs, slots, tokens, live)
    if audit:
        return diagnose(panel, jobs, slots, answers)
    return result


def main(driver=run, description=__doc__, planner=None, *, experiment=STAMP):
    parser = argparse.ArgumentParser(description=description)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--audit", action="store_true", help="Substitute known fields after offline replay")
    mode.add_argument("--run", action="store_true", help="Allow missing calls to loopback LM Studio")
    args = parser.parse_args()
    if not args.run:
        sys.addaudithook(offline)
    panel = tuple(histories())
    jobs, slots = schedule(panel)
    stamp = fingerprint(panel, jobs, slots)
    if stamp != STAMP:
        raise ValueError(f"changed revision plan {stamp}")
    if args.plan:
        calls = planner(panel, jobs, slots) if planner else len(jobs)
        print(encode(dict(stamp=experiment, histories=len(panel), decisions=len(slots), calls=calls)))
        return
    local_suite()
    from compactbench.tokens import count_tokens
    out = BASE / "results" / "revision" / stamp[:16]
    if args.run:
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = driver(out, panel, jobs, slots, count_tokens, True)
    else:
        result = driver(out, panel, jobs, slots, count_tokens, False, audit=args.audit)
    print(f"{out} report {key(result)}", file=sys.stderr)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
