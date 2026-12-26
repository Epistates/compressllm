"""Read-time subject assignments and source boundaries on paired free-form requests."""
import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .context_pilot import shortlist
from .context_search import proposals, select
from .freeform_reads import contexts, demand_for, fixtures
from .passage_replay import coverage, features
from .semantic_grade import outcome


@dataclass(frozen=True)
class Assignment:
    turn: object
    subject: str


def boundaries(parts):
    """Host-provided byte intervals for every source block, including distractors."""
    offset = 0
    edges = set()
    for part in parts:
        end = offset + len(part.encode())
        edges.add((offset, end))
        offset = end + 1
    return edges


def span(plan):
    q = plan.selected.quote
    return q.start, q.start + len(q.body.encode())


def route(r, signal, plans, edges=None):
    """Preserve prior context, then rank by subject coverage and question coverage."""
    rows = set().union(*(w.rows for w in r.windows))
    subject = coverage(signal, rows, set())
    question = coverage(r.query, rows, set())

    def rank(item):
        (kept, *ties), plan = item
        primary = plan.selected.rows
        return kept, subject(primary), question(primary), ties

    eligible = (item for item in plans if edges is None or span(item[1]) in edges)
    best = max(eligible, key=rank, default=None)
    return best[1] if best else None


def mentions(catalog, context):
    words = features(context)
    return {s for s in catalog if set() < features(s) <= words}


def assigned(r, context, plans, pool, base, edges, catalog, turn, assignment):
    """Only a current, known name can influence ranking. No signal authorizes a read."""
    if assignment is None or assignment.turn is not turn or assignment.subject not in catalog:
        return dict.fromkeys(("append", "replace", "routed", "units", "veto", "confirm"), base)
    name = assignment.subject
    units = route(r, name, plans, edges) or base
    mentioned = mentions(catalog, context)
    veto = len(mentioned) == 1 and name not in mentioned
    return dict(append=select(r, (context, name), plans, pool)["guarded"],
                replace=select(r, (name,), plans, pool)["guarded"],
                routed=route(r, name, plans), units=units,
                veto=base if veto else units, confirm=units if mentioned == {name} else base)


def policies(r, text, plans, pool, edges, catalog, active, other):
    """The harness supplies only the canonical names, never the corresponding rows."""
    base = select(r, (text,), plans, pool)["guarded"]
    mentioned = mentions(catalog, text)
    lookup = route(r, next(iter(mentioned)), plans, edges) if len(mentioned) == 1 else None
    results = dict(guarded=base, text=route(r, text, plans),
                   text_units=route(r, text, plans, edges) or base, lookup=lookup or base)
    turn = object()
    signals = dict(correct=Assignment(turn, active), missing=None,
                   expired=Assignment(object(), other), wrong=Assignment(turn, other))
    for status, assignment in signals.items():
        choices = assigned(r, text, plans, pool, base, edges, catalog, turn, assignment)
        if status in ("missing", "expired"):
            if any(plan != base for plan in choices.values()):
                raise ValueError("unusable assignment changed the control")
            results[status] = choices["units"]
        else:
            results.update({name + "/" + status: plan for name, plan in choices.items()})
    return results


def adjacent(r, name, plans, *, following):
    """Take the best single line and a fixed neighbor, if both fit."""
    singles = [item for item in plans if "\n" not in item[1].selected.quote.body]
    anchor = route(r, name, singles)
    index = 0 if following else 1
    for _, plan in plans:
        if plan.selected.quote.body.count("\n") == 1 and span(plan)[index] == span(anchor)[index]:
            return plan
    return anchor


def boundary_controls(r, subject, plans, parts):
    """Displace the singleton block without changing any bytes or the number of blocks."""
    lines = "\n".join(parts).splitlines()
    sizes = [len(p.splitlines()) for p in parts]
    split = []
    start = 0
    for size in sizes[1:] + sizes[:1]:
        split.append("\n".join(lines[start:start + size]))
        start += size
    return dict(unrestricted=route(r, subject, plans),
                following=adjacent(r, subject, plans, following=True),
                preceding=adjacent(r, subject, plans, following=False),
                units=route(r, subject, plans, boundaries(parts)),
                shifted=route(r, subject, plans, boundaries(split)))


class Grader:
    def __init__(self):
        self.counts = defaultdict(Counter)
        self.paired = defaultdict(list)

    def record(self, treatment, pair, source, r, choices, active, other, reference):
        demand = demand_for(active, other, r.independent)
        before = outcome(choices[reference], demand)[1]
        for name, plan in choices.items():
            plan.verify(source)
            if plan.guard > r.room or plan.selected not in r.windows:
                raise ValueError("out-of-pool or over-budget passage")
            clean, intact = outcome(plan, demand)
            primary = plan.selected.rows
            key = treatment + "/" + name
            self.counts[key].update(views=1, clean=clean, intact=intact, guard=plan.guard,
                                    wrong=other.rule in primary,
                                    incomplete=active.rule in primary and active.condition not in primary,
                                    gains=intact and not before, losses=before and not intact)
            self.paired[key, pair].append(intact)

    def report(self):
        result = {key: values.copy() for key, values in self.counts.items()}
        for (key, _), outcomes in self.paired.items():
            if len(outcomes) != 4:
                raise ValueError("incomplete pair")
            result[key].update(pairs=1, both=all(outcomes))
        return result


def panel(runner):
    scopes, attachment = Grader(), Grader()
    for condition_first in (False, True):
        for pair, r, source, parts, (left, right) in fixtures(runner, (0, 1, 2), condition_first=condition_first):
            plans, pool = proposals(r), shortlist(r)
            edges = boundaries(parts)
            catalog = frozenset((left.subject, right.subject))
            layout = ("prefix", "middle", "suffix")[pair[2]]
            for active, other in ((left, right), (right, left)):
                demand = demand_for(active, other, r.independent)
                if not any(outcome(p, demand)[1] for _, p in plans):
                    raise ValueError("no feasible intact passage")
                choices = boundary_controls(r, active.subject, plans, parts)
                attachment.record("before" if condition_first else "after", pair, source, r,
                                  choices, active, other, "unrestricted")
                if not condition_first:
                    for mode, text in contexts(active, other).items():
                        choices = policies(r, text, plans, pool, edges, catalog, active.subject, other.subject)
                        scopes.record(layout + "/" + mode, pair, source, r, choices, active, other, "guarded")
    return dict(subject=scopes.report(), attachment=attachment.report())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, type=Path)
    print(json.dumps(panel(parser.parse_args().runner), indent=2))
