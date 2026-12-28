"""Replay bounded memory of a changed decision and a contrasting example."""
import json
from collections import Counter
from itertools import permutations, product
from typing import NamedTuple

from . import amendments as a
from .change_boundary import excluded, exclusions


class Example(NamedTuple):
    job: int
    before: str
    after: str
    corrected: bool = False

    @property
    def changed(self):
        return self.before != self.after


def pair(records, *, correction=False):
    """Smallest flag difference, breaking ties by retained order."""
    candidates = ((hit, miss) for hit in records if hit.changed
                  for miss in records if not miss.changed and hit.after != miss.after
                  and (not correction or miss.corrected))
    return min(candidates, key=lambda p: (p[0].job ^ p[1].job).bit_count(), default=())


def fold(memory, event, *, correction=False):
    """Only two records survive. Once dropped, a job is unavailable to future folds."""
    records = memory + (event,)
    best = pair(records, correction=correction)
    if best:
        return best
    # Until a contrast is available, retain the latest distinct transition types.
    kept = []
    for record in reversed(records):
        if correction and not (record.changed or record.corrected):
            continue
        if all((r.before, r.after) != (record.before, record.after) for r in kept):
            kept.append(record)
            if len(kept) == 2:
                break
    return tuple(reversed(kept))


def veto(records, job):
    """Only exclude the amendment. The prior outcome belongs to the target."""
    if not records:
        return False
    hit, miss = records
    difference = hit.job ^ miss.job
    return (job ^ miss.job) & difference == 0


def observation(row, job, verified):
    before, after = row.before[job-1], row.after[job-1]
    if not verified:
        return Example(job, before, after)
    old, new = (a.expected(row.scene, int(row.world), job, t) for t in (False, True))
    return Example(job, old, new, new != after)


class ReportMemory(NamedTuple):
    """Unverified predictions with one correction to an earlier amended answer."""
    memory: tuple = ()
    report: int | None = None

    def observe(self, raw, correction):
        report = self.report
        if report is None and correction is not None:
            raw = raw._replace(after=correction, corrected=True)
            report = raw.job
        return ReportMemory(fold(self.memory, raw, correction=True), report)

    def contrast(self):
        return pair(self.memory, correction=True)


def stream(donor, order):
    """Reveal earlier donor outcomes only after yielding the current job."""
    nearest = correction = cached = history = ()
    sparse = ReportMemory()
    for index, job in enumerate(order):
        region = exclusions({r.job: (r.before, r.after) for r in history})
        yield job, {
            "recent": pair(history[-2:]),
            "cached": pair(cached),
            "first_report": sparse.contrast(),
            "correction": pair(correction, correction=True),
            "nearest": pair(nearest),
            "archive": pair(history),
        }, excluded(region, job), sparse.report is not None
        if index + 1 == len(order):
            break
        raw = observation(donor, job, False)
        cached = fold(cached, raw)
        event = observation(donor, job, True)
        # Only the first mistaken current answer receives simulated feedback.
        # Neither its prior answer nor any other prediction is certified.
        sparse = sparse.observe(raw, event.after if event.corrected else None)
        nearest = fold(nearest, event)
        correction = fold(correction, event, correction=True)
        history += (event,)


def predictions(row, job, pairs, outside):
    prior, current = row.before[job-1], row.after[job-1]
    answers = {name: prior if veto(records, job) else current for name, records in pairs.items()}
    answers.update(prior=prior, source=current, all=prior if outside else current,
                   conditions=a.decide(job, prior, current, (), a.LIMITS[row.scene]))
    # Negative control: generalize the example's action instead of its exclusion.
    nearest = pairs["nearest"]
    answers["copy"] = nearest[1].after if veto(nearest, job) else current
    return answers


def sequence(donor, target, order):
    """At most one extra historical check, only when it could affect the answer."""
    if (donor.scene != target.scene or donor.jobs != target.jobs
            or len(set(order)) != len(order) or not set(order).issubset(a.MASKS)):
        raise ValueError("requires one amendment and distinct jobs")
    checked_job = None
    flip_checked = False
    primary = a.jobs(donor, False)
    for job, pairs, outside, reported in stream(donor, order):
        if job not in primary:
            continue
        answers = predictions(target, job, pairs, outside)
        answers["checked"] = answers["source"]
        request = False
        if answers["first_report"] != answers["source"]:
            hit, _ = pairs["first_report"]
            if checked_job is None:
                request = True
                actual = observation(donor, hit.job, True)
                checked_job = hit.job if actual.changed and hit.after == actual.after else 0
            if checked_job == hit.job:
                answers["checked"] = answers["first_report"]
        first_flip = reported and not flip_checked and answers["source"] != answers["prior"]
        flip_checked |= first_flip
        yield job, answers, request, first_flip


def replay(rows, *, transfer=False, supplemental=False):
    totals, fixes, losses = {}, {}, {}
    feedback = Counter(sequences=0, requests=0, direct_gain=0, flip_requests=0, flip_gain=0)
    for donor in rows:
        primary = a.jobs(donor, False)
        for row in rows:
            if row.scene != donor.scene or (row != donor) != transfer:
                continue
            for order in permutations(a.MASKS if supplemental else primary):
                feedback["sequences"] += 1
                for job, answers, request, first_flip in sequence(donor, row, order):
                    key = row.scene, row.world, job
                    gold = a.expected(row.scene, int(row.world), job, True)
                    direct = row.after[job-1]
                    # Oracle cost control only. Never feed the target label to memory.
                    feedback["requests"] += request
                    feedback["direct_gain"] += request and gold != direct
                    feedback["flip_requests"] += first_flip
                    feedback["flip_gain"] += first_flip and gold != direct
                    for name, answer in answers.items():
                        if name not in totals:
                            totals[name] = Counter(correct=0, false_allow=0, missed=0,
                                                   fixed=0, regressed=0)
                            fixes[name], losses[name] = set(), set()
                        counts = totals[name]
                        if answer == gold:
                            counts["correct"] += 1
                            if direct != gold:
                                counts["fixed"] += 1
                                fixes[name].add(key)
                        else:
                            counts["false_allow" if answer == "A" else "missed"] += 1
                            if direct == gold:
                                counts["regressed"] += 1
                                losses[name].add(key)
    scores = {k: dict(v, distinct_fixes=len(fixes[k]), distinct_losses=len(losses[k]))
              for k, v in totals.items()}
    return {"scores": scores, "feedback": dict(feedback)}


def revision_audit():
    """Start from all blocked. Relax one requirement of a conditional grant."""
    counts = Counter(unsound=0, refreshed_unsound=0)
    for bits in product("01*", repeat=3):
        for i, bit in enumerate(bits):
            if bit == "*":
                continue
            relaxed = (*bits[:i], "*", *bits[i+1:])
            for h, m in permutations(range(8), 2):
                if not a.matches(h, bits) or a.matches(m, bits):
                    continue
                records = (Example(h, "B", "A"), Example(m, "B", "B"))
                # Widening cannot remove a match. Only the rejection needs rechecking.
                survives = not a.matches(m, relaxed)
                counts["rechecks"] += 1
                for job in range(8):
                    if job in (h, m) or not veto(records, job):
                        continue
                    counts["original_vetoes"] += 1
                    counts["unsound"] += a.matches(job, bits)
                    counts["stale_unsound"] += a.matches(job, relaxed)
                    if survives:
                        counts["refreshed"] += 1
                        counts["refreshed_unsound"] += a.matches(job, relaxed)
    return dict(counts)


if __name__ == "__main__":
    panel = a.panel()
    print(json.dumps({"online": replay(panel), "transfer": replay(panel, transfer=True),
                      "supplemental": replay(panel, supplemental=True),
                      "widening": revision_audit()}, indent=2))
