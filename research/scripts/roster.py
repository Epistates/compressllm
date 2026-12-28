"""Separate verbatim staffing evidence from policy interpretation on transfer development cases."""
import argparse
import fcntl
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import replace

from . import dispatch
from .change_pilot import key, request
from .continuity import BASE
from .futures import encode, input_tokens
from .futures_local import MODEL, offline, publish
from .interpret import APPLY, FIELDS, answer, interpret, questions, reader, render
from .inventory_local import wave
from .transfer_audit import RESPONSES, RULE, STAFF, cached, consequences

WRITE = """Read this report policy as data. Return JSON. Does delivery follow the current
billing lead (role), or stay with a named person (personal)? Does sending stop when
either restriction is active (either), or only when both are active (both)?
Use unresolved for anything the message does not establish."""
PROBES = ("archive", "freeze")
ARMS = ("direct", "scoped", "generated", "copy", "isolate", "split")


def scope(quotes, *, project=None, question=None):
    """Closed packet contract. One roster then one instruction per requested project."""
    if (project is None) == (question is None):
        raise ValueError("supply a project or a question")
    groups = defaultdict(list)
    for position, quote in enumerate(quotes, 1):
        label, sep, body = quote.partition(": ")
        if not sep or not label.isalpha() or not body.strip():
            return None
        groups[label].append(position)
    if question is not None:
        mentioned = set(re.findall(r"\w+", question)) & groups.keys()
        if len(mentioned) != 1:
            return None
        project, = mentioned
    ids = groups.get(project, ())
    return tuple(ids) if len(ids) == 2 else None


def packet(o):
    ids = scope(o.quotes, project=o.project)
    if ids is None:
        raise ValueError("expected two occurrences for the supplied project")
    return tuple(o.quotes[i-1] for i in ids)


def policy(instruction):
    fields = {k: dict(type="string", enum=[*FIELDS["transfer"][k], "unresolved"]) for k in RULE}
    return request(WRITE, encode(dict(quote=instruction)), fields)


def checked(reply):
    if (isinstance(reply, dict) and set(reply) == set(RULE)
            and all(reply[k] in (*FIELDS["transfer"][k], "unresolved") for k in RULE)):
        return reply
    return dict.fromkeys(RULE, "unresolved")


def simulate(panel, saved, rules):
    """Diagnostic only. The grammar and event labels are never used in model requests."""
    selection = Counter()
    raw, copied, split = [], [], []
    for o, rule in zip(panel, rules, strict=True):
        reply = saved[key(interpret(o))]
        ids = scope(o.quotes, project=o.project)
        proposed = reply["first"], reply["second"]
        selection.update(model_pair=proposed == o.indices, model_roster=proposed[0] == o.indices[0],
                         supplied_pair=ids == o.indices, openings=1)
        for _, q in questions(o):
            found = scope(o.quotes, question=q)
            selection.update(questions=1, inferred_pair=found == o.indices, abstained=found is None,
                             misrouted=found is not None and found != o.indices)
        roster, _ = packet(o)
        match = re.fullmatch(r"\w+: (\w+) approved the report policy\. (\w+) leads billing\. "
                             r"(\w+) archives reports\.", roster)
        if not match:
            raise ValueError("unexpected simulation grammar")
        signer, lead, archive = match.groups()
        facts = dict(lead=lead, signer=signer, archive=archive)
        raw.append({k: reply[k] for k in STAFF + RULE})
        copied.append(raw[-1] | facts)
        split.append(None if "unresolved" in rule.values() else facts | rule)
    return dict(selection=selection, generated=consequences(panel, raw),
                copy=consequences(panel, copied), split=consequences(panel, split))


def jobs(o, p, saved, rule):
    roster, instruction = packet(o)
    original = {k: saved[k] for k in STAFF + RULE}
    for arm in ARMS:
        if arm in ("direct", "scoped"):
            view = o if arm == "direct" else replace(o, quotes=(roster, instruction))
            yield arm, reader(view, p, p.question)
            continue
        record = original | rule if arm in ("isolate", "split") else original
        if arm in ("generated", "isolate"):
            yield arm, reader(o, p, p.question, record=record, quotes=False)
            continue
        expanded = render(o, record)
        body = dict(question=p.question, updates=p.updates, quotes=[roster],
                    unverified_opening={k: expanded[k] for k in ("project", "recipient", "stop_if_active")})
        yield arm, request(APPLY, encode(body), {"answer": dict(type="string", enum=list(p.options))})


def schedule(panel, saved, rules):
    requests, slots = {}, {}
    for i, (o, rule) in enumerate(zip(panel, rules, strict=True)):
        for p in o.probes:
            if p.kind in PROBES:
                for arm, job in jobs(o, p, saved[key(interpret(o))], rule):
                    name = key(job)
                    requests[name] = job
                    slots[i, p.kind, arm] = name
    if len(slots) != len(panel) * len(PROBES) * len(ARMS):
        raise ValueError("incomplete reader comparison")
    return requests, slots


def scores(panel, tokens, requests, slots, responses):
    results, pairs = defaultdict(Counter), defaultdict(Counter)
    for i, o in enumerate(panel):
        for p in o.probes:
            if p.kind not in PROBES:
                continue
            correct = {}
            for arm in ARMS:
                name = slots[i, p.kind, arm]
                value = answer(p, responses[name])
                correct[arm] = value == p.expected
                row = results[arm]
                row.update(total=1, correct=correct[arm], invalid=value is None,
                           input_tokens=input_tokens(requests[name], tokens))
                row[p.kind] += correct[arm]
            for arm in ARMS:
                if arm != "split":
                    pairs[arm].update(gained=correct["split"] and not correct[arm],
                                      lost=correct[arm] and not correct["split"])
    return dict(results=results, split_vs=pairs)


def seal(out, result, live):
    path = out / "report.json"
    if live:
        publish(path, encode(result) + "\n")
    if path.read_text() != encode(result) + "\n":
        raise ValueError(f"changed report in {out}")


def report(out, panel, tokens, saved, writers, live, followup):
    initial = live and not followup
    replies, write_usage = wave(out, "policy", writers, initial)
    rules = [checked(replies[key(policy(packet(o)[1]))]) for o in panel]
    requests, slots = schedule(panel, saved, rules)
    responses, read_usage = wave(out, "reader", requests, initial)
    fields = Counter()
    for o, rule in zip(panel, rules, strict=True):
        fields.update(k for k in RULE if rule[k] == o.record[k])
        fields.update(exact=all(rule[k] == o.record[k] for k in RULE))
    result = dict(model=MODEL, policy=write_usage, reader=read_usage, fields=fields,
                  simulation=simulate(panel, saved, rules),
                  **scores(panel, tokens, requests, slots, responses))
    seal(out, result, initial)
    if not followup:
        return result

    views = [replace(o, quotes=packet(o)) for o in panel]
    second = live and followup == "dispatch"
    if second:
        (out / "dispatch").mkdir(exist_ok=True)
    result, readings = dispatch.experiment(out / "dispatch", views, responses, tokens, second)
    seal(out / "dispatch", result, second)
    if followup == "dispatch":
        return result

    if live:
        (out / "conditions").mkdir(exist_ok=True)
    policies = {v.quotes[1]: r for v, r in zip(views, rules, strict=True)}
    result = dispatch.composition(out / "conditions", *readings, policies, tokens, live)
    seal(out / "conditions", result, live)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    step = parser.add_mutually_exclusive_group()
    step.add_argument("--dispatch", dest="stage", action="store_const", const="dispatch")
    step.add_argument("--conditions", dest="stage", action="store_const", const="conditions")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Audit saved fields without new replies")
    mode.add_argument("--run", action="store_true", help="Allow the specified local Qwen4 comparison")
    args = parser.parse_args()
    if args.stage and args.plan:
        parser.error("plan covers only the initial comparison")
    if not args.run:
        sys.addaudithook(offline)
    panel, tokens, saved = cached()
    writers = {key(job): job for job in (policy(packet(o)[1]) for o in panel)}
    out = BASE / "results" / "roster" / key([MODEL, RESPONSES, writers, PROBES, ARMS])[:16]
    if args.plan:
        rules = [checked(None)] * len(panel)
        audit = simulate(panel, saved, rules)
        del audit["split"]
        requests, slots = schedule(panel, saved, rules)
        costs = scores(panel, tokens, requests, slots, dict.fromkeys(requests))["results"]
        result = dict(writers=len(writers), reader_slots=len(slots), **audit,
                      reader_input={a: row["input_tokens"] for a, row in costs.items()})
    elif args.run:
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = report(out, panel, tokens, saved, writers, True, args.stage)
    else:
        result = report(out, panel, tokens, saved, writers, False, args.stage)
    print(f"{out / (args.stage or '')} report {key(result)}", file=sys.stderr)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
