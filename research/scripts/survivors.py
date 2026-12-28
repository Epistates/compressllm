"""Paired survivor and withdrawal tests. Simulate interpretations only after selection."""
import json
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import permutations
from pathlib import Path

from .gap_replay import load_writers, offline
from .project_pilot import WORKSPACES
from .reinspection import panel, schedule
from .review_packet import Line
from .review_trace import RULES


@dataclass(frozen=True)
class Effect:
    source: tuple[int, int]
    subject: tuple[int, int]
    active: bool


def reconcile(state, effects, *, ordered=True):
    """Each effect is a complete assignment for one resolved subject in one history."""
    for event in effects:
        old = state.get(event.subject)
        if ordered and old:
            if old.source == event.source and old.active != event.active:
                raise ValueError("inconsistent interpretation at one occurrence")
            if old.source >= event.source:
                continue
        state[event.subject] = event


def twins(segments, survivor, sibling, *, mode, project):
    """Only the overlooked opening statement differs. Keep unrelated updates intact."""
    opening = {r.key: r for r in segments[0]}
    clause = opening[sibling].text.lstrip("-* ")
    changes = (
        f'Withdraw this requirement now: “{clause}”',
        f'For comparison only, another project reinstated its version of “{clause}”.',
        f'Reinstate this requirement here, effective now: “{clause}”',
        f'Withdraw this requirement again: “{clause}”',
    )
    updates = []
    for i, (segment, change) in enumerate(zip(segments[1:], changes, strict=True)):
        rows = tuple(replace(r, turn=r.turn + i) for r in segment)
        updates.append((*rows, Line(rows[-1].turn + 1, 0, "user", None, change)))

    def world(text):
        variant = replace(opening[survivor], text=text)
        return (tuple(variant if r.key == survivor else r for r in segments[0]), *updates)

    text = opening[survivor].text
    if mode == "project":
        other = "Hyacinth" if project == "Halcyon" else "Citadel"
        if text.count(project) != 1 or any(other in r.text for part in segments for r in part):
            raise ValueError("ambiguous project substitution")
        return world(text), world(text.replace(project, other))
    if mode not in ("original", "balanced"):
        raise ValueError("unknown survivor control")
    quoted = f'proposal for this project: “{text.lstrip("-* ")}”'
    return world("Approved " + quoted if mode == "balanced" else text), world("Rejected " + quoted)


def simulate(survivor, sibling, active, updates, batches, fault=None):
    """Fresh events arrive first. A delayed reviewer may return an older source later."""
    state = {sibling: Effect(sibling, sibling, True)}
    ledger = {sibling: state[sibling], survivor: Effect(survivor, survivor, active)}
    attempted = False
    for i, ((first, key), batch) in enumerate(zip(updates, batches, strict=True), 1):
        if any(k >= first for k in batch.keys):
            raise ValueError("review reached future evidence")
        # Perfect semantic interpretation on delivered sources except for one
        # specified fault. The other-project copy has no effect in the clean run.
        if i != 2 or fault == "foreign":
            ledger[key] = Effect(key, sibling, i in (2, 3))
        incoming = [ledger[key]] if key in ledger and not (i == 1 and fault == "miss_edit") else []
        delayed = []
        for ref in sorted(batch.keys):
            if ref == survivor and fault == "miss_review" and not attempted:
                attempted = True
                continue
            if ref in ledger:
                delayed.append(ledger[ref])
        effects = delayed + incoming if fault == "prepend" else incoming + delayed
        for effect in effects:
            reconcile(state, [effect], ordered=fault not in ("arrival", "prepend"))
            # Deletion retains no source position for a withdrawn subject.
            if fault == "erase" and sibling in state and not state[sibling].active:
                del state[sibling]
        yield (state[survivor].active if survivor in state else None,
               sibling in state and state[sibling].active)


def score(paths, fault, counter):
    """Both worlds must preserve the right survivor AND sibling at the same time."""
    complete = True
    for step, (left, right) in enumerate(zip(*paths, strict=True), 1):
        sibling = (False, False, True, False)[step - 1]
        matched = left == (True, sibling) and right == (False, sibling)
        complete &= matched
        counter.update(checks=1, paired=matched, **{f"step_{step}": matched})
        for retained, other in (left, right):
            counter.update(unknown=retained is None, revived=other and not sibling,
                           lost_reinstatement=sibling and not other)
        if fault is None and (left[1] != sibling or right[1] != sibling):
            raise ValueError("late read overrode a known edit")
    counter.update(pairs=1, whole=complete)


def fixtures(histories, count, *, mode):
    for h, segments in histories:
        initial = {r.key for r in segments[0]}
        stable = [chain[0] for group in RULES[h].values() for chain in group
                  if len(chain) == 1 and chain[0] in initial]
        for survivor, sibling in permutations(stable, 2):
            worlds = twins(segments, survivor, sibling, mode=mode, project=WORKSPACES[h].title())
            if mode == "project":
                costs = [count(r.encode() + "\n") for world in worlds for r in world[0] if r.key == survivor]
                if costs[0] != costs[1]:
                    raise ValueError("different quote costs")
            updates = [(part[0].key, part[-1].key) for part in worlds[0][1:]]
            yield survivor, sibling, updates, worlds


def paired(histories, count, *, mode):
    results = defaultdict(lambda: defaultdict(Counter))
    for survivor, sibling, updates, worlds in fixtures(histories, count, mode=mode):
        # Build both queues from prose independently, before constructing any effects.
        plans = [list(schedule(world[:-1], count)) for world in worlds]
        if mode == "balanced" and plans[0] != plans[1]:
            raise ValueError("counterfactual changed selected addresses or cost")
        for policy in plans[0][0]:
            batches = [[step[policy] for step in plan] for plan in plans]
            stats = results[policy]
            stats["cost"].update(tokens=sum(b.tokens for side in batches for b in side))
            for fault in (None, "arrival", "prepend", "erase", "miss_edit", "miss_review", "foreign"):
                paths = [simulate(survivor, sibling, active, updates, side, fault)
                         for active, side in zip((True, False), batches, strict=True)]
                score(paths, fault, stats[fault or "ordered"])
    return results


def main():
    sys.addaudithook(offline)
    with tempfile.TemporaryDirectory() as tmp:
        load_writers(Path(tmp))
        histories = list(panel())
        from compactbench.tokens import count_tokens

        count = lru_cache(maxsize=16384)(count_tokens)
        results = {mode: paired(histories, count, mode=mode)
                   for mode in ("original", "balanced", "project")}
        print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
