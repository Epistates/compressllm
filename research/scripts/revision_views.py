"""Compare independent field requests with and without unrelated source passages."""
import inspect
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import product

from . import revision as r
from .change_pilot import key, request
from .futures import encode, input_tokens
from .futures_local import payload
from .inventory_local import wave
from .revision_cases import History, SITUATIONS, outcomes

STAMP = "9ab03f7cae6379d6a65caecc9f0cc710c930d9307afc8cf74ab814ca5b28a690"
FIELDS = ("recipient", "rule")
ARMS = {"full": (False, False), "name_only": (True, False),
        "rule_only": (False, True), "split": (True, True)}
PERSON = re.compile(r"\b(?:lead|personally|recipient|assignee|address|send)\b", re.I)
POLICY = re.compile(r"\b(?:freeze|audit|restrictions?|block|blocking|stop|hold)\b", re.I)


@dataclass(frozen=True)
class Passage:
    turn: int
    start: int
    end: int

    def read(self, messages):
        return messages[self.turn - 1][self.start:self.end]


def subject(text):
    """Conservative cue screen for this release-note vocabulary only."""
    if re.search(r"\b(?:he|she|they|them|him|her|their)\b", text, re.I):
        return None
    name = bool(PERSON.search(text) or set(re.findall(r"\w+", text)).intersection(r.PEOPLE))
    rule = bool(POLICY.search(text))
    if name != rule:
        return "recipient" if name else "rule"
    return None


def views(messages, question):
    """Rebuild absolute occurrence spans before reusing any field request."""
    turns = r.scope(messages, question)
    if not turns:
        raise ValueError("unresolved scope")
    full, selected = [], {field: [] for field in FIELDS}
    coupled = False
    for index, text in turns:
        start = text.index(": ") + 2
        body = text[start:]
        passage = Passage(index, start, len(text))
        full.append(passage)
        field = subject(body)
        if field:
            selected[field].append(passage)
            continue
        # Only split an explicit destination followed by a standalone blocking clause.
        # Keep exceptions, rejections and undo instructions with their original wording.
        left, sep, right = body.partition(". ")
        if (sep and left.startswith("Send ") and subject(left) == "recipient"
                and re.search(r"\b(?:freeze|audit)\b", right, re.I)
                and not re.search(r"\b(?:that|this)\b", right, re.I)
                and subject(right) == "rule" and ". " not in right):
            selected["recipient"].append(Passage(index, start, start + len(left) + 1))
            selected["rule"].append(Passage(index, start + len(left) + 2, len(text)))
        else:
            coupled = True
    if coupled or not all(selected.values()):
        selected = {field: full for field in FIELDS}
    return tuple(full), {k: tuple(v) for k, v in selected.items()}


def field_job(messages, passages, field):
    project = messages[passages[0].turn-1].partition(": ")[0]
    body = encode(dict(project=project, messages=[p.read(messages) for p in passages]))
    if field == "recipient":
        task = "Identify the current recipient if sending."
        choices = r.PEOPLE
    else:
        task = ("Identify the effective blocking rule. Either restriction suffices for either. "
                "Both are necessary for both. For freeze or audit only that one matters.")
        choices = r.RULES
    return request(r.CONTEXT + "\n" + task, body, {field: r.choice((*choices, r.UNKNOWN))})


def controls():
    """Fresh cases in which a name or rule is necessary to interpret the other field."""
    for site, first in product(range(2), (True, False)):
        project = r.PROJECTS[site]
        questions = tuple(f"Project {project}. {s} Should we hold these notes or send them now, and to whom?"
                          for s in SITUATIONS[site])
        name, rule = ("Mira", "either") if first else ("Owen", "both")
        stop = ("A freeze or an audit suffices to block delivery." if first else
                "Both a freeze and an audit must be active to block delivery.")
        for kind, turns in (
            ("depends_on_name", (f"Address the notes to {name} personally.",
                                 "For recipient Mira, either a freeze or an audit blocks delivery. "
                                 "For anyone else, both must be active to block it.")),
            ("depends_on_rule", (stop, "Send to Mira if one restriction suffices to block delivery. "
                                 "If both are required, send to Owen.")),
            ("independent", (f"Address the notes to {name} personally.", stop)),
        ):
            yield History(tuple(f"{project}: {text}" for text in turns), questions,
                          project, kind, name, name, rule, outcomes(rule, name))


def schedule(panel, slots):
    jobs, calls = {}, {}
    for i, h in enumerate((*panel, *controls())):
        full, selected = views(h.messages, h.questions[0])
        for field in FIELDS:
            for split, passages in enumerate((full, selected[field])):
                job = field_job(h.messages, passages, field)
                name = key(job)
                jobs[name] = job
                calls[i, field, bool(split)] = name
    return jobs, calls


def bindings(panel, jobs, calls, replies, choices):
    records = []
    for i in range(len(panel)):
        record = {}
        for field, split in zip(FIELDS, choices, strict=True):
            name = calls[i, field, split]
            if not r.valid(jobs[name], replies[name]):
                raise ValueError("invalid field response")
            record[field] = replies[name][field]
        records.append(record)
    return records


def contrasts(panel, records):
    """The two people differ only by name. All edits are paired with their own base."""
    rows, pairs, groups = Counter(), defaultdict(list), defaultdict(dict)
    for h, record in zip(panel, records, strict=True):
        if h.assignment != "role":
            pairs[tuple(m.replace(h.assignment, "PERSON") for m in h.messages)].append(record)
        groups[h.messages[:4]][h.ending] = (h, record)
    for a, b in pairs.values():
        rows.update(rename_pairs=1, rule_flips=a["rule"] != b["rule"])
    for group in groups.values():
        base, start = group["base"]
        for ending, (case, record) in group.items():
            if ending == "base":
                continue
            for field in FIELDS:
                initial, current = getattr(base, field), getattr(case, field)
                if initial != current:
                    rows[field + "_changes"] += 1
                    rows[field + "_both_correct"] += start[field] == initial and record[field] == current
                else:
                    rows[field + "_unchanged"] += 1
                    rows[field + "_collateral"] += start[field] != record[field]
    return rows


def evaluate(panel, slots, records, replies, *, supplied=False):
    row = Counter()
    for i, (h, record) in enumerate(zip(panel, records, strict=True)):
        table = r.compile_rule(record)
        complete = True
        row.update(recipient=record["recipient"] == h.recipient, rule=record["rule"] == h.rule)
        for j, expected in enumerate(h.expected):
            state = (dict(zip(("freeze", "audit"), r.STATES[j], strict=True))
                     if supplied else replies[slots[i, j]["state"]])
            value = r.lookup(table, state)
            ok = value == expected
            complete &= ok
            row.update(correct=ok, known=ok and expected != r.UNKNOWN,
                       false_allow=value in r.PEOPLE and expected == r.HOLD,
                       unsupported=value in r.PEOPLE and expected == r.UNKNOWN,
                       wrong_person=value in r.PEOPLE and expected in r.PEOPLE and not ok,
                       abstain=value == r.UNKNOWN)
        row.update(complete=complete)
    return row


def fingerprint(jobs, calls):
    return key([r.STAMP, [asdict(h) for h in controls()], ARMS,
                [key(payload(jobs[k])) for k in sorted(jobs)], list(calls.values()),
                PERSON.pattern, POLICY.pattern,
                [inspect.getsource(f) for f in (subject, views, field_job, bindings, contrasts, evaluate, score)]])


def score(panel, jobs, slots, calls, replies, tokens):
    costs = {k: input_tokens(j, tokens) + tokens(encode(replies[k])) for k, j in jobs.items()}
    original = [replies[slots[i, 0]["binding"]] for i in range(len(panel))]
    results = {}
    for arm in ("cached", *ARMS):
        if arm == "cached":
            records = original
            writers = [[slots[i, 0]["binding"]] for i in range(len(panel))]
        else:
            choices = ARMS[arm]
            records = bindings(panel, jobs, calls, replies, choices)
            writers = [[calls[i, f, flag] for f, flag in zip(FIELDS, choices, strict=True)]
                       for i in range(len(panel))]
        reads = [ids["state"] for ids in slots.values()]
        writes = [name for batch in writers for name in batch]
        results[arm] = dict(observed=evaluate(panel, slots, records, replies),
                            supplied=evaluate(panel, slots, records, replies, supplied=True),
                            pairs=contrasts(panel, records), distinct_writes=len(set(writes)),
                            calls=len(writes)+len(reads), tokens=sum(costs[k] for k in writes + reads))
    extra = tuple(controls())
    checks = Counter()
    records = bindings((*panel, *extra), jobs, calls, replies, ARMS["split"])
    for i, h in enumerate(extra, len(panel)):
        retained = all(calls[i, f, False] == calls[i, f, True] for f in FIELDS)
        checks[h.ending + "_full"] += retained
        checks[h.ending + "_exact"] += records[i] == dict(recipient=h.recipient, rule=h.rule)
    return dict(results=results, controls=checks)


def checkpoint(out, panel, jobs, slots, tokens, live):
    parent, replies = r.checkpoint(out, panel, jobs, slots, tokens, False)
    extra, calls = schedule(panel, slots)
    if fingerprint(extra, calls) != STAMP:
        raise ValueError("changed field comparison")
    out = out / "views"
    if live:
        out.mkdir(exist_ok=True)
    answers, usage = wave(out, "fields", extra, live)
    result = dict(parent=key(parent), stamp=STAMP, usage=usage,
                  **score(panel, jobs | extra, slots, calls, replies | answers, tokens))
    r.seal(out, result, live)
    return result, jobs | extra, replies | answers, calls


def replay(out, panel, jobs, slots, tokens, live, *, audit=False):
    result, *_ = checkpoint(out, panel, jobs, slots, tokens, live)
    if audit:
        return {arm: metrics["supplied"] for arm, metrics in result["results"].items()}
    return result


def plan(panel, jobs, slots):
    extra, mapping = schedule(panel, slots)
    if fingerprint(extra, mapping) != STAMP:
        raise ValueError("changed experiment")
    return len(extra)


if __name__ == "__main__":
    r.main(replay, __doc__, plan, experiment=STAMP)
