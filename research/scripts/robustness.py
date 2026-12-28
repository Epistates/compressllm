"""Offline joint success on complete Qwen trajectories and matched inventory reads."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from math import comb, prod
from pathlib import Path

from .continuity import FITS, PANEL, ROLLS, held_history, panel, trajectory


def shuffled_overlap(sizes, n):
    """Expected indicator of a common winner after independent relabeling per cycle."""
    # Inclusion-exclusion over k-element subsets of methods. Keep each win count.
    return sum((-1)**(k + 1) * comb(n, k) * prod(comb(s, k) / comb(n, k) for s in sizes)
               for k in range(1, min(sizes) + 1))


def streaks(groups, methods):
    # Collapse each history/key into one all-or-nothing outcome before cross-validation.
    complete = [replace(g[0], wins=frozenset.intersection(*(r.wins for r in g))) for g in groups]
    by_family = defaultdict(Counter)
    for r in complete:
        by_family[r.history, r.family].update(r.wins)
    return dict(
        keys=len(groups),
        fixed={m: sum(m in r.wins for r in complete) for m in methods},
        leave_history_out=held_history(complete, methods),
        per_history_family=sum(max(c.values(), default=0) for c in by_family.values()),
        per_key=sum(bool(r.wins) for r in complete),
        per_occurrence=sum(all(r.wins for r in group) for group in groups),
        random_first_winner=round(sum(len(r.wins) / max(1, len(g[0].wins))
                                      for g, r in zip(groups, complete, strict=True)), 2),
        shuffled=round(sum(shuffled_overlap([len(r.wins) for r in g], len(methods))
                           for g in groups), 2),
    )


def paths(data, methods):
    groups = defaultdict(list)
    for r in trajectory(data, methods):
        groups[r.history, r.key].append(r)
    full = [g for g in groups.values() if [r.cycle for r in g] == list(range(5))]
    return {
        "all_five": streaks(full, methods),
        "with_change": streaks([g for g in full if any(r.transition == "changed" for r in g)], methods),
        "fixed_wording": streaks([g for g in full if all(r.transition != "new" for r in g[1:])], methods),
    }


def contrasts(schedule, responses):
    """Restrict the interaction test to a single required quote plus one extra."""
    from .inventory_local import expected_status, status, visible
    totals = defaultdict(Counter)
    groups = defaultdict(dict)
    for placement, trial, arms, quotes, calls in schedule:
        target = expected_status(trial)
        required = {trial.denial} if trial.denial is not None else trial.required
        shown = visible(arms["weighted_wide"], quotes)
        if set(visible(arms["supplied"], quotes)) != required:
            raise ValueError("supplied control differs from required occurrences")
        a, b = (status(responses[calls[m]]) for m in ("supplied", "weighted_wide"))
        if not required <= set(shown):
            change = "missing"
        elif len(shown) > len(required):
            change = "extra" if required else "absent_with_hits"
        else:
            change = "same"
            if calls["supplied"] != calls["weighted_wide"]:
                raise ValueError("identical sources produced different jobs")
        totals[f"{placement}/{change}"].update(
            n=1, gain=a != target == b, loss=a == target != b, flips=a != b)
        if len(required) != 1:
            continue
        contrast = trial.mode == "contrast"
        question = trial.question
        if contrast:
            prefix, sep, question = question.partition(". ")
            if not sep or not prefix.startswith("Set aside "):
                raise ValueError("unexpected contrast")
        pair = groups[placement, target, question]
        if contrast in pair:
            raise ValueError("duplicate trial")
        # Compare actual ordered occurrences and quoted bytes before pairing.
        sources = (required, tuple((i, quotes[i][0]) for i in sorted(required.union(shown))))
        pair[contrast] = (change, sources, (a, b))
    for (placement, target, _), pair in groups.items():
        if pair.keys() != {False, True} or pair[False][:2] != pair[True][:2]:
            raise ValueError("unmatched evidence across wordings")
        change, _, base = pair[False]
        contrast = pair[True][2]
        a, other = base[0], contrast[0]
        totals[f"{placement}/{target}/wording"].update(
            pairs=1, flips=a != other, gain=a != target == other, loss=a == target != other,
            both=a == other == target)
        if change == "extra":
            pattern = "".join("1" if answer == target else "0" for answer in (*base, *contrast))
            totals[f"{placement}/{target}/square"][pattern] += 1
    return totals


def checkpoint(runner):
    from .inventory_local import MODEL, OUTPUT, evidence, key, offline, reader_jobs, selection_jobs, wave
    sys.addaudithook(offline)
    jobs = selection_jobs()
    out = OUTPUT / key([MODEL, jobs])[:16]
    selections, _ = wave(out, "select", jobs, False)
    jobs, schedule = reader_jobs(evidence(runner, selections))
    responses, _ = wave(out, "read", jobs, False)
    return contrasts(schedule, responses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, help="also replay the sealed local inventory checkpoint")
    args = parser.parse_args()
    data = list(panel(PANEL.read_text()))
    result = dict(rollouts=paths(data, ROLLS), fits=paths(data, FITS))
    if args.runner:
        result["inventory"] = checkpoint(args.runner)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
