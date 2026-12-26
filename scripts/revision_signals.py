"""Cross project and request wording around the exact condition evidence."""
import inspect
import re
from collections import Counter

from . import revision_versions as versions
from .change_pilot import key
from .dispatch import conditions
from .futures import input_tokens
from .futures_local import payload
from .inventory_local import wave

r = versions.r
TRANSFER = (
    ("No freeze is active and no audit is open.", "Both the audit and the freeze have ended."),
    ("The audit is over, but the freeze continues.", "Only the freeze applies."),
    ("The freeze has ended while the audit continues.", "An audit is active without a freeze."),
    ("Both restrictions apply.", "An audit is running and we are under a freeze."),
    ("No audit is running. The freeze status is unclear.", "The audit ended. We have no freeze update."),
    ("The freeze is active. Audit status is unclear.", "A freeze is in effect. No news about the audit."),
)


STAMP = "36fce52078ca44910d3336c651ec92db886fc2f687d027458d366beb8919b594"
FRESH = (
    ("Neither the audit nor the freeze is in force.", "Both restrictions have been lifted."),
    ("The freeze alone remains in force.", "We are under a freeze and the audit is closed."),
    ("An audit is the sole active restriction.", "No freeze is in effect and the audit is ongoing."),
    ("We have an audit as well as a freeze.", "Both the audit and the freeze remain active."),
    ("The audit is inactive. The freeze has yet to be confirmed.", "No audit. We lack a freeze update."),
    ("A freeze is active. We have no information on the audit.", "We are frozen. Audit status is unconfirmed."),
)


def variants(question):
    # Restrict the intervention to the three-part template in the frozen panel.
    match = re.fullmatch(r"(Project \w+\. )(.+\.)( Should we hold these notes or send them now, and to whom\?)", question)
    if not match:
        raise ValueError("not a separable status question")
    header, facts, request = match.groups()
    return {"full": question, "no_header": facts + request, "no_request": header + facts, "facts": facts}


def schedule(panel, fresh=False):
    extra, inputs = {}, {}
    for h in panel:
        for j, q in enumerate(h.questions):
            if q in inputs:
                continue
            inputs[q] = {}
            question = q
            if fresh:
                text = FRESH[j][r.PROJECTS.index(h.project)]
                question = q.replace(variants(q)["facts"], text)
            for arm, text in variants(question).items():
                job = conditions(text)
                inputs[q][arm] = key(job)
                if fresh or arm != "full":
                    extra[key(job)] = job
    if not fresh:
        for pair in TRANSFER:
            for text in pair:
                job = conditions(text)
                extra[key(job)] = job
    return extra, inputs


def compare(panel, inputs, jobs, replies, tokens, baseline):
    rows = {}
    for arm in ("full", "no_header", "no_request", "facts"):
        overrides, change = {}, 0
        exact = 0
        for h in panel:
            for j, q in enumerate(h.questions):
                source, name = key(conditions(q)), inputs[q][arm]
                job, reply = jobs[name], replies[name]
                if not r.valid(job, reply):
                    raise ValueError("invalid state")
                overrides[source] = reply
                exact += reply == dict(zip(("freeze", "audit"), r.STATES[j], strict=True))
                change += input_tokens(job, tokens) - input_tokens(jobs[source], tokens)
        result = baseline(replies | overrides)
        rows[arm] = dict(**result["observed"], state_exact=exact, tokens=result["tokens"] + change)
    return rows


def transfer_score(replies):
    transfer = Counter()
    for truth, pair in zip(r.STATES, TRANSFER, strict=True):
        for text in pair:
            state = replies[key(conditions(text))]
            transfer.update(questions=1, exact=state == dict(zip(("freeze", "audit"), truth, strict=True)))
    return transfer


def fingerprint(panel):
    batches = [schedule(panel, fresh) for fresh in (False, True)]
    return key([versions.STAMP, FRESH, TRANSFER, inspect.getsource(compare),
                [([key(payload(j)) for j in batch.values()], inputs) for batch, inputs in batches]])


def plan(panel, jobs, slots):
    if fingerprint(panel) != STAMP:
        raise ValueError("changed question comparison")
    return sum(len(schedule(panel, fresh)[0]) for fresh in (False, True))


def paired(panel, slots, results, replies):
    """Post-hoc robustness. Reconstruct decisions from the selected sources on both wordings."""
    _, paths = versions.schedule(panel, slots)
    _, calls = versions.v.schedule(panel, slots)
    inputs = [schedule(panel, fresh)[1] for fresh in (False, True)]
    scores = {}
    for arm in results["original"]["results"]:
        counts = Counter()
        for i, h in enumerate(panel):
            name, prefixes = paths[i]
            position = versions.version(replies[name], len(prefixes)) if name else 1
            rule = replies[prefixes[position-1]]["rule"] if position else r.UNKNOWN
            recipient = replies[calls[i, "recipient", True]]["recipient"]
            table = r.compile_rule(dict(rule=rule, recipient=recipient))
            complete = True
            for q, expected in zip(h.questions, h.expected, strict=True):
                a, b = (r.lookup(table, replies[batch[q][arm]]) for batch in inputs)
                counts.update(original=a == expected, fresh=b == expected, both=a == b == expected,
                              changed=a != b)
                complete &= a == b == expected
            counts["complete"] += complete
        for label in ("original", "fresh"):
            if counts[label] != results[label]["results"][arm]["correct"]:
                raise ValueError("paired decisions disagree with original scores")
        scores[arm] = counts
    return scores


def replay(out, panel, jobs, slots, tokens, live, *, audit=False):
    plan(panel, jobs, slots)
    parent, jobs, replies, baseline = versions.checkpoint(out, panel, jobs, slots, tokens, False)
    path = out / "signals"
    results = {}
    for fresh in (False, True):
        extra, inputs = schedule(panel, fresh)
        if live:
            path.mkdir(exist_ok=True)
        answers, usage = wave(path, "state", extra, live)
        rows = compare(panel, inputs, jobs | extra, replies | answers, tokens, baseline)
        result = dict(parent=key(parent), usage=usage, results=rows)
        if not fresh:
            result["transfer"] = transfer_score(answers)
            if any(rows["full"][k] != n for k, n in parent["observed"].items()):
                raise ValueError("changed baseline")
        r.seal(path, result, live)
        replies.update(answers)
        results["fresh" if fresh else "original"] = result
        path = path / "fresh"
    return paired(panel, slots, results, replies) if audit else results


if __name__ == "__main__":
    r.main(replay, __doc__, plan, experiment=STAMP)
