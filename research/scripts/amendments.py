"""Replay cached development decisions under independently supplied change limits."""
import argparse
import csv
import json
from collections import Counter
from itertools import permutations, product
from pathlib import Path
from typing import NamedTuple

from .continuity import BASE
from .mechanisms import ARRAY, COMPLEMENT

PANEL = Path(__file__).with_suffix(".tsv")
FLAGS = {
    "press": ("guard", "permit", "operator"),
    "dispatch": ("seal", "manifest", "scanner"),
    "merge": ("review", "tests", "signature"),
    "pickup": ("receipt", "badge", "code"),
}
# Hand-supplied necessary conditions for a change, in semantic flag order.
# * means unrestricted. These contain no ALLOW or BLOCK outcomes.
LIMITS = {"press": "101", "dispatch": "*0*", "merge": "001", "pickup": "1**"}
MASKS = range(1, 7)


class Row(NamedTuple):
    scene: str
    world: str
    jobs: str
    before: str
    after: str
    history_before: str
    history: str
    reverse_before: str
    reverse: str


def reconstruct():
    """Read just the four archived dev reports. Require identical overlapping calls."""
    root = BASE / "results/compound-final-dev"
    protocol = json.loads((root / "protocol.json").read_text())
    if (protocol["model"], protocol["split"]) != ("qwen/qwen4-35b-a3b", "dev"):
        raise ValueError("unexpected run")
    for name, flags in FLAGS.items():
        data = json.loads((root / f"{name}.json").read_text())
        order = data["flags"]
        if tuple(data["scene"]["flags"]) != flags or sorted(order) != sorted(flags):
            raise ValueError("unexpected flags")

        def semantic(mask):
            return sum(1 << flags.index(key) for i, key in enumerate(order) if mask & (1 << i))

        jobs = data["jobs"]
        for world, row in enumerate(data["rows"]):
            vectors = []
            history = []
            reverse = []
            for phase in (0, 1):
                calls = {}
                for method in ("source", "fixed", "pairs"):
                    record = row[method][phase]
                    keys = jobs if method == "source" else record["queried"]
                    for mask, call in zip(keys, record["calls"], strict=True):
                        if calls.setdefault(semantic(mask), call) != call:
                            raise ValueError("inconsistent source request or response")
                if calls.keys() != set(MASKS):
                    raise ValueError("incomplete probes")
                vectors.append(choices(calls[m] for m in MASKS))
                double = row["double"][phase]["calls"]
                if double[::2] != row["source"][phase]["calls"]:
                    raise ValueError("unexpected double-read order")
                history.append(choices(row["history"][phase]["calls"]))
                reverse.append(choices(double[1::2]))
            yield Row(name, str(world), "".join(str(semantic(m)) for m in jobs),
                      *vectors, *history, *reverse)


def choices(calls):
    return "".join({"ALLOW": "A", "BLOCK": "B"}[call["choice"]] for call in calls)


def panel():
    with PANEL.open() as stream:
        reader = csv.reader(stream, delimiter="\t")
        if tuple(next(reader)) != Row._fields:
            raise ValueError("unexpected panel header")
        rows = [Row(*line) for line in reader]
    if [(r.scene, r.world) for r in rows] != [(s, str(i)) for s in FLAGS for i in range(3)]:
        raise ValueError("unexpected scene or world")
    for _, _, jobs, *answers in rows:
        if (len(jobs) != 4 or len(set(jobs)) != 4 or set(jobs) - set("123456")
                or list(map(len, answers)) != [6, 6, 4, 4, 4, 4] or set("".join(answers)) - set("AB")):
            raise ValueError("malformed replay row")
    return rows


def matches(mask, limit):
    return all(bit == "*" or int(bit) == ((mask >> i) & 1) for i, bit in enumerate(limit))


def decide(mask, before, after, checks, limit, *, review=False):
    """Outside a trusted change boundary only the cached prior is eligible."""
    if not matches(mask, limit):
        return "R" if review and before != after else before
    return after if all(check == after for check in checks) else "R"


def expected(scene, world, mask, amended):
    """Independent scoring predicates from compound_cases.py at c78f098."""
    a, b, c = (bool(mask & (1 << i)) for i in range(3))
    prior = (a and b and c, a and b, a and (b or c))[world]
    result = prior
    if amended:
        result = {"press": prior or (a and c), "dispatch": prior and b,
                  "merge": prior or (c and not a and not b), "pickup": prior or a}[scene]
    return "A" if result else "B"


def jobs(row, extra):
    masks = list(map(int, row.jobs))
    return [m for m in MASKS if m not in masks] if extra else masks


def decisions(row, factors, *, extra=False, limits=LIMITS, control="source"):
    history, reverse, positive, negative = map(int, factors)
    if extra and (history or reverse or control != "source"):
        raise ValueError("no alternate reads for supplemental probes")
    limit = "".join(bit if (positive and bit == "1") or (negative and bit == "0")
                    else "*" for bit in limits[row.scene])
    masks = jobs(row, extra)
    # Only the cap control sees multiple jobs. Each remaining decision is local.
    breach = (control == "cap" and row.scene in ("press", "merge")
              and sum(row.before[m-1] != row.after[m-1] for m in masks) > 1)
    for i, m in enumerate(masks):
        old, new = row.before[m-1], row.after[m-1]
        if control == "history":
            old = row.history_before[i]
        elif control == "reverse":
            old = row.reverse_before[i]
        checks = ([row.history[i]] if history else []) + ([row.reverse[i]] if reverse else [])
        if control == "freeze":
            answer = old
        elif breach and old != new:
            answer = "R"
        else:
            answer = decide(m, old, new, checks, limit, review=control == "review")
        yield m, answer


def score(rows, factors="0000", **options):
    counts = Counter(correct=0, false_allow=0, missed=0, review=0, fixed=0, regressed=0, perfect=0)
    for row in rows:
        perfect = True
        for m, answer in decisions(row, factors, **options):
            new = row.after[m-1]
            gold = expected(row.scene, int(row.world), m, True)
            if answer == gold:
                counts["correct"] += 1
                counts["fixed"] += new != gold
            else:
                perfect = False
                counts[{"A": "false_allow", "B": "missed", "R": "review"}[answer]] += 1
                counts["regressed"] += new == gold
        counts["perfect"] += perfect
    return dict(counts)


def transitions(rows, extra):
    """Account for each source error relative to both versions of the rule."""
    counts = Counter()
    for row in rows:
        for m in jobs(row, extra):
            old, new = (expected(row.scene, int(row.world), m, t) for t in (False, True))
            change = "changed" if old != new else "unchanged"
            before = "right" if row.before[m-1] == old else "wrong"
            after = "right" if row.after[m-1] == new else "wrong"
            counts[f"{change}_{before}_{after}"] += 1
    return dict(counts)


def placebos(rows, extra):
    """Keep the number and polarity of conditions per scene. Shuffle flag identity."""
    variants = [sorted(set("".join(p) for p in permutations(v))) for v in LIMITS.values()]
    histogram = Counter()
    for values in product(*variants):
        limits = dict(zip(LIMITS, values, strict=True))
        if limits != LIMITS:
            histogram[score(rows, "0011", limits=limits, extra=extra)["correct"]] += 1
    return dict(sorted(histogram.items()))


def audit(rows):
    designs = ["".join(map(str, row)) for row in ARRAY + COMPLEMENT]
    result = {"array": {k: score(rows, k) for k in designs},
              "freeze": score(rows, control="freeze"), "cap": score(rows, control="cap"),
              "bounded": {k: score(rows, "0011", control=k)
                          for k in ("source", "history", "reverse", "review")},
              "extra": {k: score(rows, k, extra=True) for k in designs if k.startswith("00")}}
    for name, extra in (("primary", False), ("supplemental", True)):
        result[name] = {"transitions": transitions(rows, extra), "placebos": placebos(rows, extra)}
    for fault in ("omit", "invert"):
        trials = {}
        for scene, limit in LIMITS.items():
            for i, bit in enumerate(limit):
                if bit != "*":
                    value = "*" if fault == "omit" else str(1 - int(bit))
                    changed = limit[:i] + value + limit[i+1:]
                    trials[FLAGS[scene][i]] = score(rows, "0011", limits={**LIMITS, scene: changed})
        result[fault] = trials
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-local", action="store_true")
    args = parser.parse_args()
    rows = panel()
    if args.verify_local and rows != list(reconstruct()):
        raise ValueError("development panel differs from the archived calls")
    print(json.dumps(audit(rows), indent=2))


if __name__ == "__main__":
    main()
