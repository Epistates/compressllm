"""Post-hoc offline audit of the 64 frozen Qwen4 transfer interpretations."""
import re
import sys
from collections import Counter, defaultdict

from .change_pilot import key, replies
from .future_cases import HOLD
from .futures import encode
from .futures_local import MODEL, offline, output_dir
from .interpret import FIELDS, Pilot, blind_screen, interpret, parse_record, questions, reader, summarize

RESPONSES = "fd4da66c0a21c1e4edd6fb3417f36d1a4555a919c5f81310e2c5e6bf4727f0d0"
STAFF = ("lead", "signer", "archive")
RULE = ("recipient", "stop")


def faults(o, reply):
    """Reasons can overlap. A well-formed citation can still be to the wrong project."""
    issues = set()
    if reply["first"] >= reply["second"]:
        issues.add("order")
    for field in ("first", "second"):
        words, position = reply[field + "_words"], reply[field]
        if len(words.split()) < 2:
            issues.add("short")
        if words != words.strip() or o.quotes[position-1].count(words) != 1:
            issues.add("mismatch")
    return issues


def apply(record, probe):
    """Trusted fixture event types. Only read the incoming name from an accepted handover."""
    if probe.kind == "archive":
        return record["archive"]
    if probe.kind == "authority":
        return record["signer"]
    if probe.kind == "both" or (probe.kind in ("audit", "freeze") and record["stop"] == "either"):
        return HOLD
    if record["recipient"] == "personal" or probe.kind in ("initial", "rejected", "other"):
        return record["lead"]
    if probe.kind == "reverse":
        pattern = r"\w+: Reverse that change\. (\w+) is billing lead again\."
    else:
        pattern = r"\w+: (\w+) takes over as billing lead effective immediately\."
    match = re.fullmatch(pattern, probe.updates[-1])
    if not match:
        raise ValueError("unrecognized handover")
    return match[1]


def consequences(panel, records, restore=()):
    totals = Counter()
    classes = defaultdict(Counter)
    for o, record in zip(panel, records, strict=True):
        if record is None:
            totals.update(unavailable=2 * len(o.probes))
            continue
        edited = record | {k: o.record[k] for k in restore}
        complete = True
        for p, q in questions(o):
            job = reader(o, p, q, record=edited, quotes=False)
            classes[key(job)][p.expected] += 1
            correct = apply(edited, p) == p.expected
            totals.update(delivered=1, correct=correct)
            if not correct:
                totals[p.kind + "_wrong"] += 1
                complete = False
        totals.update(complete=complete)
    return dict(totals, **summarize(classes))


def paired(panel, records, factor):
    pairs = defaultdict(list)
    for o, record in zip(panel, records, strict=True):
        # Vary one instruction or the position of the same competing message.
        position = None if factor == "placement" else o.last
        fixed = tuple((k, v) for k, v in sorted(o.record.items()) if k != factor)
        pairs[o.project, position, fixed].append((o, record))
    counts = Counter()
    for (left, a), (right, b) in pairs.values():
        if factor == "placement":
            if left.last == right.last or sorted(left.quotes) != sorted(right.quotes):
                raise ValueError("unmatched placement")
        else:
            if left.record[factor] == right.record[factor]:
                raise ValueError("identical treatment")
            counts["both_target_correct"] += a[factor] == left.record[factor] and b[factor] == right.record[factor]
        changed = {k for k in a if a[k] != b[k]}
        counts.update(pairs=1, identical=not changed, unrelated_flip=bool(changed - {factor}),
                      both_exact=a == left.record and b == right.record)
    return counts


def audit(panel, answers):
    rows = Counter()
    records, accepted = [], []
    for o in panel:
        reply = answers[key(interpret(o))]
        # This retrospective comparison requires all five concrete field predictions.
        if not reply or any(reply.get(k) not in choices for k, choices in FIELDS["transfer"].items()):
            raise ValueError("incomplete field predictions")
        fields = {k: reply[k] for k in o.record}
        record = parse_record(o, reply)
        issues = faults(o, reply)
        if bool(issues) != (record is None):
            raise ValueError("diagnostic disagrees with frozen citation check")
        rows.update(issues)
        rows.update(pair_correct=(reply["first"], reply["second"]) == o.indices,
                    fields_correct=fields == o.record, rejected_correct=record is None and fields == o.record)
        rows.update(k for k in fields if fields[k] == o.record[k])
        if fields["archive"] != o.record["archive"]:
            rows["wrong_archive_" + fields["archive"]] += 1
        records.append(fields)
        accepted.append(record)
    return dict(frozen=blind_screen(panel, answers), diagnostics=rows,
                pairs={k: paired(panel, records, k) for k in (*RULE, "placement")},
                simulation=dict(strict=consequences(panel, accepted),
                                fields_only=consequences(panel, records),
                                supplied_staff=consequences(panel, records, STAFF),
                                supplied_rule=consequences(panel, records, RULE),
                                supplied_all=consequences(panel, records, STAFF + RULE)))


def cached():
    pilot = Pilot("transfer")
    panel, tokens = pilot.frozen_panel()
    with (output_dir(pilot, MODEL) / "blind.jsonl").open() as stream:
        answers = replies(stream, dict.fromkeys(key(interpret(o)) for o in panel))
    if key(answers) != RESPONSES:
        raise ValueError("expected original Qwen4 responses")
    return panel, tokens, answers


def main():
    sys.addaudithook(offline)
    panel, _, answers = cached()
    print(encode(audit(panel, answers)))


if __name__ == "__main__":
    main()
