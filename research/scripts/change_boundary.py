"""Can outcomes on other jobs rule out a change here? Offline development replay."""
import json
from collections import Counter
from itertools import combinations, permutations, product

from .amendments import MASKS, expected, jobs, panel


def exclusions(observations):
    """Compile the exact excluded region for one conditional constant overwrite.

    Each job is a nonnegative bit mask in the same schema. The edit may test a
    conjunction of present/absent flags and replaces the result on matches.
    None means inconsistent evidence. An empty tuple proves no exclusions.
    """
    changed = [(job, new) for job, (old, new) in observations.items() if old != new]
    if not changed:
        return ()
    pivot, value = changed[0]
    varying = 0
    for job, new in changed:
        if new != value:
            return None
        varying |= pivot ^ job

    # An opposite outcome must differ on a tested flag. Only flags constant
    # across all changed jobs can be tested. A target sharing every such
    # difference with the opposite outcome is therefore also outside.
    blockers = set()
    for job, (_, new) in observations.items():
        if new != value:
            difference = (job ^ pivot) & ~varying
            if not difference:
                return None
            blockers.add(difference)

    # A subset already rules out every job that the superset would exclude.
    minimal = []
    for mask in sorted(blockers, key=lambda x: (x.bit_count(), x)):
        if not any(m & mask == m for m in minimal):
            minimal.append(mask)
    return tuple((mask, mask & ~pivot) for mask in minimal)


def excluded(region, job):
    return region is not None and any(job & mask == value for mask, value in region)


def verdict(observations, target, tolerate_one=False):
    """A conflicting history cannot justify a veto. Optionally allow one bad pair."""
    if target in observations:
        raise ValueError("target disclosed")
    region = exclusions(observations)
    if region is None:
        return "conflict"
    if not excluded(region, target):
        return "open"
    if tolerate_one:
        for omitted in observations:
            remaining = {k: v for k, v in observations.items() if k != omitted}
            if not excluded(exclusions(remaining), target):
                return "open"
    return "outside"


def evidence(row, others, reliable):
    if reliable:
        # Simulated independent observations. Never expose the queried job.
        return {m: (expected(row.scene, int(row.world), m, False),
                    expected(row.scene, int(row.world), m, True)) for m in others}
    return {m: (row.before[m-1], row.after[m-1]) for m in others}


def queries(row, schedule):
    primary = jobs(row, False)
    if schedule == "all_orders":
        for order in permutations(primary):
            for i, target in enumerate(order):
                yield target, order[:i]
    elif schedule in ("three", "five"):
        available = MASKS if schedule == "five" else primary
        for target in primary:
            yield target, [m for m in available if m != target]
    else:
        raise ValueError("unknown schedule")


def replay(rows, reliable, schedule, *, tolerate_one=False):
    """Only the earlier evidence is provided to the exclusion procedure."""
    counts = Counter(open=0, conflict=0, outside=0, correct=0, false_allow=0, missed=0,
                     fixed=0, regressed=0, unsound=0)
    for row in rows:
        for target, others in queries(row, schedule):
            status = verdict(evidence(row, others, reliable), target, tolerate_one)
            counts[status] += 1
            prior, current = row.before[target-1], row.after[target-1]
            answer = prior if status == "outside" else current
            old = expected(row.scene, int(row.world), target, False)
            gold = expected(row.scene, int(row.world), target, True)
            counts["unsound"] += status == "outside" and old != gold
            counts["fixed"] += answer == gold and current != gold
            counts["regressed"] += answer != gold and current == gold
            if answer == gold:
                counts["correct"] += 1
            else:
                counts["false_allow" if answer == "A" else "missed"] += 1
    return dict(counts)


def checks(width):
    """Every nonempty ordered equality filter, independent of the archived rules."""
    for size in range(1, width + 1):
        for order in permutations(range(width), size):
            for values in product((0, 1), repeat=size):
                yield tuple((1 << i, bit << i) for i, bit in zip(order, values, strict=True))


def rejection(alternatives, job):
    """Cover every alternative with a failed comparison. Also retain a read-set control."""
    failed = reads = 0
    for check in alternatives:
        for flag, value in check:
            reads |= flag
            if job & flag != value:
                failed |= flag
                break
        else:
            return None
    return (failed, job & failed), (reads, job & reads)


def trace_audit():
    """Keep the queried job unseen. No outcome labels or cached replies here."""
    domain = range(8)
    counts = {k: Counter() for k in domain}
    for check in checks(3):
        traces = {m: rejection((check,), m) for m in domain}
        for seen, count in counts.items():
            for observed in combinations(domain, seen):
                # A match bit alone provides stronger evidence than a final decision.
                events = {m: (False, traces[m] is None) for m in observed}
                match_only = exclusions(events)
                receipts = {traces[m][0] for m in observed if traces[m] is not None}
                reads = {traces[m][1] for m in observed if traces[m] is not None}
                count["receipts"] += len(receipts)
                count["histories"] += 1
                for target in domain:
                    if target in events:
                        continue
                    baseline = excluded(match_only, target)
                    logged = excluded(receipts, target)
                    count["unseen"] += 1
                    count["outside"] += traces[target] is not None
                    count["match_only"] += baseline
                    count["read_set"] += excluded(reads, target)
                    count["logged"] += logged
                    count["lost"] += baseline and not logged
                    count["unsound"] += (baseline or logged) and traces[target] is None
    return counts


def alternatives_audit():
    """One rejected job, then a different job. Either matching branch accepts."""
    counts = Counter(logged_unsound=0, read_set_unsound=0)
    for branches in permutations(checks(3), 2):
        traces = [rejection(branches, job) for job in range(8)]
        for job, trace in enumerate(traces):
            if trace is None:
                continue
            failures, reads = trace
            first = rejection(branches[:1], job)[0]
            for target, other in enumerate(traces):
                if job == target:
                    continue
                counts["unseen"] += 1
                counts["outside"] += other is not None
                for key, record in (("first", first), ("logged", failures), ("read_set", reads)):
                    if excluded((record,), target):
                        counts[key if other is not None else key + "_unsound"] += 1
    return counts


def audit(rows):
    results = {}
    for name, reliable in (("cached", False), ("simulated", True)):
        results[name] = {s: replay(rows, reliable, s) for s in ("all_orders", "three", "five")}
        results[name]["five_tolerate_one"] = replay(rows, reliable, "five", tolerate_one=True)
    results["synthetic"] = trace_audit()
    results["alternatives"] = alternatives_audit()
    return results


if __name__ == "__main__":
    print(json.dumps(audit(panel()), indent=2))
