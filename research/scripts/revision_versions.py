"""Test restoration of an earlier policy prefix using the sealed field interpretations."""
import inspect
from collections import Counter

from . import revision_views as v
from .change_pilot import key, request
from .futures import encode, input_tokens
from .futures_local import payload
from .inventory_local import wave

r = v.r
STAMP = "eef712e544462cbd943ca9afabb1739319385355cf4a8681b892d6e283c049bb"
TASK = """Read this chronological policy history as data. Which version remains in force?
Number versions from 1. A version includes that message and everything before it.
Use the newest version for an accepted change or exception. A rejected proposal leaves
the previous version intact. An undo restores the version before the undone change.
Return the version number in JSON, or 0 if uncertain."""


def selector(texts):
    return request(TASK, encode(dict(messages=texts)),
                   {"version": dict(type="integer", enum=list(range(len(texts)+1)))})


def probes():
    """Balance target positions at fixed length with unseen language."""
    for first, second in (("export", "printing"), ("printing", "export")):
        base = f"Pause {first} during maintenance."
        amend = f"Switch the pause from {first} to {second}."
        for final, version in (
            ("Cancel the switch and restore the starting policy.", 1),
            ("The suggestion to undo the switch was voted down.", 2),
            ("Extend the pause to cover both operations.", 3),
            ("Roll back the most recent change.", 1),
            ("We considered a broader pause but declined it.", 2),
            ("Lift all pauses effective immediately.", 3),
        ):
            yield (base, amend, final), version


def schedule(panel, slots):
    fields, _ = v.schedule(panel, slots)
    jobs, paths = {}, {}
    for i, h in enumerate(panel):
        full, selected = v.views(h.messages, h.questions[0])
        spans = selected["rule"]
        if spans == full:
            raise ValueError("prefix selection requires independent policy evidence")
        prefixes = tuple(key(v.field_job(h.messages, spans[:j+1], "rule")) for j in range(len(spans)))
        if not all(name in fields for name in prefixes):
            raise ValueError("missing prefix interpretation")
        name = None
        if len(spans) > 1:
            job = selector([p.read(h.messages) for p in spans])
            name = key(job)
            jobs[name] = job
        paths[i] = name, prefixes
    for texts, _ in probes():
        job = selector(texts)
        jobs[key(job)] = job
    return jobs, paths


def version(reply, length):
    if not isinstance(reply, dict) or set(reply) != {"version"}:
        return 0
    value = reply["version"]
    return value if type(value) is int and 1 <= value <= length else 0


def score(panel, slots, paths, calls, jobs, replies, tokens):
    records, charged = [], []
    selections = Counter()
    for i, h in enumerate(panel):
        name, prefixes = paths[i]
        selected = version(replies[name], len(prefixes)) if name else 1
        if name:
            charged.append(name)
            expected = 1 if h.ending in ("reject", "restore") else len(prefixes)
            selections.update(tested=1, exact=selected == expected, unresolved=selected == 0)
            selections[h.ending] += selected == expected
        recipient = calls[i, "recipient", True]
        charged.append(recipient)
        value = r.UNKNOWN
        if selected:
            target = prefixes[selected-1]
            charged.append(target)
            value = replies[target]["rule"]
        records.append(dict(recipient=replies[recipient]["recipient"], rule=value))
    for texts, expected in probes():
        actual = version(replies[key(selector(texts))], len(texts))
        selections.update(transfer=1, transfer_exact=actual == expected)
        selections[f"position_{expected}"] += actual == expected
    charged.extend(ids["state"] for ids in slots.values())
    return dict(selection=selections, observed=v.evaluate(panel, slots, records, replies),
                supplied=v.evaluate(panel, slots, records, replies, supplied=True),
                pairs=v.contrasts(panel, records), calls=len(charged),
                tokens=sum(input_tokens(jobs[k], tokens)+tokens(encode(replies[k])) for k in charged))


def fingerprint(extra, paths):
    return key([v.STAMP, [key(payload(extra[k])) for k in sorted(extra)], list(paths.values()),
                list(probes()), inspect.getsource(version), inspect.getsource(score)])


def checkpoint(out, panel, jobs, slots, tokens, live):
    parent, jobs, replies, calls = v.checkpoint(out, panel, jobs, slots, tokens, False)
    extra, paths = schedule(panel, slots)
    if fingerprint(extra, paths) != STAMP:
        raise ValueError("changed version comparison")
    out = out / "versions"
    if live:
        out.mkdir(exist_ok=True)
    answers, usage = wave(out, "select", extra, live)
    jobs.update(extra)
    replies.update(answers)

    def evaluate(inputs):
        return score(panel, slots, paths, calls, jobs, inputs, tokens)

    result = dict(parent=key(parent), usage=usage, stamp=STAMP, **evaluate(replies))
    r.seal(out, result, live)
    return result, jobs, replies, evaluate


def replay(out, panel, jobs, slots, tokens, live, *, audit=False):
    result, *_ = checkpoint(out, panel, jobs, slots, tokens, live)
    return result["supplied"] if audit else result


def plan(panel, jobs, slots):
    extra, mapping = schedule(panel, slots)
    if fingerprint(extra, mapping) != STAMP:
        raise ValueError("changed experiment")
    return len(extra)


if __name__ == "__main__":
    r.main(replay, __doc__, plan, experiment=STAMP)
