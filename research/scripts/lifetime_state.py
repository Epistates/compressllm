"""Offline diagnostics for the two binary fields with a single possible live assignment."""
from collections import Counter
from dataclasses import dataclass
from itertools import product

from . import lifetime as l


@dataclass(frozen=True)
class State:
    pair: tuple
    target: int | None

    def replace(self, field, value):
        # An explicit overwrite cancels a standing assignment even if its value is unchanged.
        target = None if field == self.target else self.target
        pair = list(self.pair)
        if target is not None and pair[field] != value:
            # Every nonconstant map in this binary vocabulary is a bijection.
            pair[target] ^= 1
        pair[field] = value
        return State(tuple(pair), target)


def materialize(program, prior):
    edit, live = program
    return State(l.t.apply(edit, prior), edit[0] if live else None)


def distinguish():
    """Current pair and each possible one-step replacement witness all distinct states."""
    programs = [(edit, live) for edit in l.t.EDITS for live in (False, True)
                if not live or l.conditional(edit)]
    states = {materialize(p, s) for p in programs for s in l.t.STATES}
    signatures = {(s.pair, *(s.replace(f, b).pair for f, b in product(range(2), repeat=2)))
                  for s in states}
    return dict(openings=len(programs)*len(l.t.STATES), reachable=len(states),
                immediate=len({s.pair for s in states}), distinct=len(signatures))


def compare(cases, programs):
    """Treat the exact first result as privileged input for two separate diagnostics."""
    row = Counter()
    for i, (c, program) in enumerate(zip(cases, programs, strict=True)):
        if program is None:
            row.update(invalid=1)
        else:
            edit, live = program
            row.update(correct_target=(edit[0] if live else None) == (c.edit[0] if c.live else None))
            if l.conditional(c.edit) and not c.live and programs[i+1] is not None:
                row.update(effect_changed_across_twins=edit != programs[i+1][0])
            if edit != c.edit:
                if l.conditional(c.edit) and l.conditional(edit):
                    row.update(direction=edit[0] != c.edit[0], polarity=edit[1] != c.edit[1])
                else:
                    row.update(other_effect=1)
        for prior, field in c.tests:
            now, final = l.truth(c, prior, field)
            value = 1-prior[field]
            snapshot = State(now, None).replace(field, value).pair
            row.update(snapshot=snapshot == final, snapshot_false=snapshot[1] > final[1])
            if program is None:
                continue
            memory = materialize(program, prior)
            result = memory.replace(field, value).pair
            if (memory.pair, result) != l.execute(program, prior, field):
                raise ValueError("materialized state changed an answer")
            anchored = State(now, memory.target).replace(field, value).pair
            row.update(final=result == final, hidden=memory.pair == now and result != final,
                       anchored=anchored == final, anchored_false=anchored[1] > final[1],
                       repaired=result != final and anchored == final,
                       damaged=result == final and anchored != final)
    return row


def audit(cases, jobs, slots, replies):
    rows = {}
    for arm in ("joint", "split"):
        rows[arm] = []
        for layout in l.LAYOUTS:
            programs = []
            for i, c in enumerate(cases):
                key = slots[i, arm, layout]
                answer = replies[key] if l.d.valid(jobs[key], replies[key]) else None
                programs.append(l.interpret(c.names, arm, layout, answer))
            rows[arm].append(compare(cases, programs))
    return dict(states=distinguish(), results=rows)
