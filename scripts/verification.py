"""Compare verification triggers on saved decisions and finite synthetic controls."""
import json
from collections import Counter
from itertools import combinations, permutations

from . import amendments as a
from .counterexamples import Example, ReportMemory, veto


RULES = ("flip", "neighbor", "ready", "contrast")


def triggers(state, target):
    """Only the proposal and prior donor history are visible when choosing a check."""
    if state.report is None or target is None or not target.changed:
        return
    yield "flip"
    if (state.report ^ target.job).bit_count() == 1:
        yield "neighbor"
    records = state.contrast()
    if records:
        yield "ready"
        if veto(records, target.job):
            yield "contrast"


def select(events, feedback):
    """One online choice per rule. Reveal feedback only after passing that job."""
    state = ReportMemory()
    picks = {}
    for donor, target in events:
        for rule in triggers(state, target):
            picks.setdefault(rule, target.job)
        if len(picks) == len(RULES):
            break
        state = state.observe(donor, feedback.get(donor.job))
    return picks


def cached(rows, *, transfer=False, supplemental=False):
    for donor in rows:
        primary = a.jobs(donor, False)
        available = a.MASKS if supplemental else primary
        labels = {m: a.expected(donor.scene, int(donor.world), m, True) for m in available}
        feedback = {m: value for m, value in labels.items() if donor.after[m-1] != value}
        for row in rows:
            if row.scene != donor.scene or (row != donor) != transfer:
                continue
            if row.jobs != donor.jobs:
                raise ValueError("mismatched job panels")
            wrong = {m for m in primary
                     if row.after[m-1] != a.expected(row.scene, int(row.world), m, True)}
            events = [(Example(m, donor.before[m - 1], donor.after[m - 1]),
                       Example(m, row.before[m - 1], row.after[m - 1]) if m in primary else None)
                      for m in available]
            for order in permutations(events):
                yield donor.scene, select(order, feedback), wrong


def layouts():
    """Group all four-error tables by flag reordering and independent bit flips."""
    transforms = [
        [sum(((m >> i) & 1) << j for j, i in enumerate(order)) ^ mask for m in range(8)]
        for order in permutations(range(3)) for mask in range(8)
    ]
    return Counter(min(tuple(sorted(t[m] for m in wrong)) for t in transforms)
                   for wrong in combinations(range(8), 4))


def synthetic(wrong, report_number):
    """Eight proposed approvals, four false. Vary only structure and report timing."""
    jobs = [Example(i, "B", "A") for i in range(8)]
    events = [(job, job) for job in jobs]
    for order in permutations(events):
        report = [e.job for e, _ in order if e.job in wrong][report_number-1]
        yield "synthetic", select(order, {report: "B"}), wrong


def equal_spend(counts):
    """Uniform sampling without replacement from each rule's triggered checks."""
    budget = min(x["checks"] for x in counts.values())
    for c in counts.values():
        c["expected_errors_at_budget"] = budget * c["errors"] / c["checks"] if budget else 0
    return budget


def summarize(trials):
    """Compare equal pooled spend, then hold the sequence itself fixed."""
    counts = {rule: Counter(checks=0, errors=0) for rule in RULES}
    matched = {rule: Counter(both=0, same_job=0, contrast_wins=0, other_wins=0)
               for rule in RULES if rule != "contrast"}
    scenes = Counter()
    total = 0
    for scene, picks, wrong in trials:
        total += 1
        contrast = picks.get("contrast")
        if contrast is not None:
            scenes[scene] += 1
        for rule, job in picks.items():
            counts[rule]["checks"] += 1
            counts[rule]["errors"] += job in wrong
            if contrast is not None and rule != "contrast":
                paired = matched[rule]
                paired["both"] += 1
                paired["same_job"] += job == contrast
                paired["contrast_wins"] += contrast in wrong and job not in wrong
                paired["other_wins"] += job in wrong and contrast not in wrong
    return {"sequences": total, "budget": equal_spend(counts), "contrast_by_scene": scenes,
            "counts": counts, "same_sequence": matched}


def stress():
    """Weight by the number of distinct tables, not by the number of shapes."""
    results = {}
    pooled = {name: {rule: Counter(checks=0, errors=0) for rule in RULES}
              for name in ("first", "second")}
    for wrong, multiplicity in layouts().items():
        key = "".join(map(str, wrong))
        results[key] = {"tables": multiplicity}
        for index, (name, counts) in enumerate(pooled.items(), start=1):
            result = summarize(synthetic(wrong, index))
            results[key][name] = result
            for rule, c in counts.items():
                for field in c:
                    c[field] += multiplicity * result["counts"][rule][field]
    return {"layouts": results,
            "pooled": {k: {"budget": equal_spend(v), "counts": v} for k, v in pooled.items()}}


def audit(rows):
    return {"online": summarize(cached(rows)),
            "transfer": summarize(cached(rows, transfer=True)),
            "supplemental": summarize(cached(rows, supplemental=True)),
            "synthetic": stress()}


if __name__ == "__main__":
    print(json.dumps(audit(a.panel()), indent=2, sort_keys=True))
