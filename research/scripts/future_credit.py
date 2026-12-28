"""Local counterfactuals on a frozen rollout. No new requests or model judgments."""
from collections import Counter
from itertools import product

from .future_cases import BRANCHES, HOLD, UNKNOWN


def previous(i, b, d, arm):
    return i, b if d > 1 else -1, d-1, arm


def twins(panel):
    ids = {(w.family, w.example, w.twin): i for i, w in enumerate(panel)}
    for i, w in enumerate(panel):
        if not w.twin:
            yield i, ids[w.family, w.example, True]


def contrasts(panel):
    """Require both versions of the rule after a real and a rejected change."""
    rejected = BRANCHES.index("distract")
    for i, j in twins(panel):
        w, other = panel[i], panel[j]
        cases = []
        for b, path in enumerate(w.paths):
            for d, (_, expected) in enumerate(path, 1):
                if expected[0] == other.paths[b][d-1][1][0]:
                    continue
                cases.append(tuple((k, branch, d, panel[k].paths[branch][d-1][1][0])
                                   for k in (i, j) for branch in (b, rejected)))
        yield i, j, cases


def crossed(panel, contexts, choices, outcomes=None):
    """Count contradictory identical contexts separately from reader errors."""
    total = Counter()
    for _, _, cases in contrasts(panel):
        for case in cases:
            required = {}
            correct = True
            for i, b, d, expected in case:
                slot = i, b, d, choices[i]
                text = contexts.get(slot)
                if text is None:
                    total["missing"] += 1
                    break
                required.setdefault(text, set()).add(expected)
                if outcomes is not None:
                    correct &= outcomes[slot][0] == expected
            else:
                impossible = any(len(targets) > 1 for targets in required.values())
                total["conflicting"] += impossible
                if outcomes is not None:
                    total["all_correct"] += correct and not impossible
            total["cases"] += 1
    return total


def crossed_oracle(panel, outcomes, writers):
    """Each prefix belongs to one pair. Optimize two fixed choices over all its cases."""
    best = 0
    for i, j, cases in contrasts(panel):
        scores = []
        for left, right in product(writers, repeat=2):
            arms = {i: left, j: right}
            scores.append(sum(all(outcomes[k, b, d, arms[k]][0] == expected
                                  for k, b, d, expected in case) for case in cases))
        best += max(scores)
    return best


def first_update(panel, contexts):
    """Can any copy/append choice preserve opening and amended decisions?

    Give the gate hindsight and allow arbitrary independent choices for the twins.
    The reader still has to give one answer vector per visible memory.
    """
    b = BRANCHES.index("amend")
    result = Counter()
    for i, j in twins(panel):
        opening = [contexts[k, -1, 0, "source_tail"] for k in (i, j)]
        appended = [contexts[k, b, 1, "source_tail"] for k in (i, j)]
        before = [panel[k].initial for k in (i, j)]
        after = [panel[k].paths[b][0][1] for k in (i, j)]
        feasible = 0
        for memories in product(*zip(opening, appended)):
            required = {}
            if all(required.setdefault(text, y) == y
                   for text, y in zip((*opening, *memories), (*before, *after), strict=True)):
                feasible += 1
        result.update(pairs=1, impossible=feasible == 0, assignments=feasible,
                      must_change=sum(x != y for x, y in zip(before, after)))
    return result


def collision_origins(panel, contexts, choices):
    """When did each currently identical pair last become indistinguishable?"""
    totals = Counter()
    for i, j in twins(panel):
        w, other = panel[i], panel[j]
        if (w.questions, w.options) != (other.questions, other.options):
            raise ValueError("unmatched reader interface")
        for b, path in enumerate(w.paths):
            since = decisive = None
            for d in range(len(path)+1):
                branch = b if d else -1
                left = contexts.get((i, branch, d, choices[i]))
                right = contexts.get((j, branch, d, choices[j]))
                missing = left is None or right is None
                if missing or left != right:
                    since = None
                elif since is None:
                    since = d
                if not d:
                    continue
                (turn, x), (control, y) = path[d-1], other.paths[b][d-1]
                if turn != control:
                    raise ValueError("different follow-ups in a matched pair")
                if x[0] == y[0]:
                    continue
                if decisive is None:
                    decisive = d
                if missing:
                    category = "missing"
                elif since is None:
                    category = "distinct"
                elif since == 0:
                    category = "opening"
                elif since < decisive:
                    category = "before_change"
                elif since == decisive:
                    category = "at_change"
                else:
                    category = "after_change"
                totals[category] += 1
    return totals


def compare(keep, write, target):
    """Score both decisions against the same post-update requirements."""
    if None in keep or None in write:
        return Counter(unavailable=1)
    result = Counter(comparisons=1)
    for old, new, expected in zip(keep, write, target, strict=True):
        before = old not in (expected, HOLD, UNKNOWN)
        after = new not in (expected, HOLD, UNKNOWN)
        result.update(fixed=old != expected == new, broken=old == expected != new,
                      new_wrong=after and old != new, resolved_wrong=before and old != new)
    return result


def delayed_credit(panel, outcomes, choices):
    """Compare three real updates with copying through to the same amendment."""
    delayed, immediate = BRANCHES.index("delayed"), BRANCHES.index("amend")
    total = Counter()
    for i, w in enumerate(panel):
        path = w.paths[delayed]
        if path[3] != w.paths[immediate][0] or any(y != w.initial for _, y in path[:3]):
            raise ValueError("unmatched delayed amendment")
        arm = choices[i]
        if arm is None:
            total.update(unavailable=1)
            continue
        first = outcomes[i, immediate, 1, arm]
        later = outcomes[i, delayed, 4, arm]
        row = compare(first, later, path[3][1])
        # Equal, valid earlier decisions are a particularly useful delayed comparison.
        opening = outcomes[i, -1, 0, arm]
        stable = opening == w.initial and all(
            outcomes[i, delayed, d, arm] == w.initial for d in range(1, 4))
        if stable:
            total.update(stable_prefix=1, delayed_only_losses=row["broken"],
                         delayed_only_gains=row["fixed"])
        total.update(row)
    return total


def preference(row):
    """Only label improvements with no loss of correctness or increase in wrong actions."""
    if row["unavailable"]:
        return "unavailable"
    if row["fixed"] and not row["broken"] and not row["new_wrong"]:
        return "write"
    if row["broken"] and not row["fixed"] and not row["resolved_wrong"]:
        return "copy"
    return "tradeoff" if row["broken"] or row["fixed"] else "no_accuracy_change"
