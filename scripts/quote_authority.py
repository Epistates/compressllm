"""Matched authority and correction controls on development report occurrences."""
import re
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import product

from .gap_replay import offline
from .quote_memory import Edit, ListState, apply, unpack
from .quote_review import mentions, references, scan
from .quote_study import cases, stream

KEY = re.compile(r"\b(?:M|D)-[0-9]+\b")
VERDICTS = ("approved", "proposed", "rejected")
FORMS = ("motion", "docket", "implicit")
VIEWS = ("line", "neighbors", "direct", "linked", "both", "wide", "document")


@dataclass(frozen=True)
class Report:
    scope: str
    before: tuple[ListState, ...]
    after: tuple[ListState, ...]
    source: str
    lines: tuple[str, ...]
    focus: int


def reports(case):
    """Replace only the focal approval. Keep unrelated current decisions fixed."""
    events = stream(case)
    scope, rows = next(events)
    lists = {}
    for i, cycle in enumerate(case.cycles):
        if i:
            prior = rows
            edit = next(events)
            rows = apply(scope, prior, edit)
        hits, _ = scan(lists, i, cycle.turns)
        for j, row in enumerate(rows):
            if not row.decision.startswith(f"t{i}."):
                continue
            hit, = hits[row.topic]
            if hit.source != row.decision or hit.position(row) != row.pick:
                raise ValueError("reference mismatch")
            t = cycle.turns[int(hit.source.split(".")[1])]
            old = prior[j] if i else lists[row.topic][1]
            if old.pick == row.pick:
                raise ValueError("control needs a material decision")
            before = rows[:j] + (old,) + rows[j+1:]
            yield Report(scope, before, rows, hit.source, tuple(t.content.splitlines()), hit.number)


def minutes(report, project, verdict, *, form, near_scope, near_vote, reverse):
    """The same source and line numbers carry every project and disposition."""
    motion, other = ("M-17", "M-29") if not reverse else ("M-29", "M-17")
    if form not in FORMS:
        raise ValueError("unknown binding form")
    subject = "The quoted motion" if form == "implicit" else motion
    target = {"motion": motion, "docket": "D-43", "implicit": "the quoted motion"}[form]
    scope = f"{subject} concerns {project}."
    vote = f"The board {verdict} {target}."
    left = (f"{other} concerns {report.scope}.", f"The board approved {other}.")
    crosswalk = (f"{motion} was filed as {target}.",) if form == "docket" else ()
    # Put unrelated lines in the near positions when the evidence is distant.
    lhs = (scope, left[0]) if near_scope else (left[0], scope)
    rhs = (vote, left[1]) if near_vote else (left[1], vote)
    if reverse:
        lhs, rhs = rhs, lhs
    k = report.focus
    focal = f"{motion} — {report.lines[k]}"
    return (report.lines[:k] + (lhs[1], *crosswalk, lhs[0], focal, rhs[0], rhs[1])
            + report.lines[k+1:]), k + 2 + len(crosswalk)


def select(lines, focus, view):
    """No project, authority, proposed pick or outcome enters evidence selection."""
    if view == "document":
        return range(len(lines))
    if view in ("neighbors", "wide"):
        width = 1 if view == "neighbors" else 3
        return range(max(0, focus-width), min(len(lines), focus+width+1))
    if view == "line":
        return [focus]
    if view not in ("direct", "linked", "both"):
        raise ValueError("unknown view")
    keys = [set(KEY.findall(line)) for line in lines]
    selected = {focus}
    while True:
        visible = set().union(*(keys[i] for i in selected))
        extra = {i for i, terms in enumerate(keys) if terms & visible} - selected
        selected.update(extra)
        if view == "direct" or not extra:
            if view == "both":
                selected.update(select(lines, focus, "neighbors"))
            return sorted(selected)


def packet(source, lines, focus, indices):
    return f"Evidence {source} {focus}\n" + "".join(f"{i} {lines[i]}\n" for i in indices)


def serialize(report, lines, focus, view):
    state = report.scope + "|USD/year\n" + "".join(r.render() for r in report.before)
    return state + packet(report.source, lines, focus, select(lines, focus, view))


def interpret(text):
    """A closed grammar for the inserted minutes, never an authority policy for tools."""
    state, evidence = text.split("\nEvidence ")
    scope, rows = unpack(state)
    header, *body = evidence.splitlines()
    source, focus = header.split()
    lines = {int(n): line for n, line in (v.split(" ", 1) for v in body)}
    if len(lines) != len(body):
        raise ValueError("duplicate occurrence")
    focal = lines[int(focus)]
    motion, instruction = focal.split(" — ", 1)
    if not re.fullmatch(r"M-[0-9]+", motion):
        raise ValueError("invalid motion")
    row, = [r for r in rows if mentions(instruction, r.topic)]
    (kind, arg), = references(instruction, row)
    filings, owners, votes = {}, [], []
    for n, line in lines.items():
        if m := re.fullmatch(r"(M-[0-9]+) was filed as (D-[0-9]+)\.", line):
            filings.setdefault(m[2], set()).add(m[1])
        if m := re.fullmatch(r"(M-[0-9]+|The quoted motion) concerns (.+)\.", line):
            if m[1] in (motion, "The quoted motion"):
                owners.append((n, m[2]))
    addresses = {motion, "the quoted motion"}
    addresses.update(d for d, motions in filings.items() if motions == {motion})
    for n, line in lines.items():
        if m := re.fullmatch(r"The board (approved|proposed|rejected) (.+)\.", line):
            if m[2] in addresses:
                votes.append((n, m[1]))
    project = owners[0] if len(owners) == 1 else (None, None)
    ruling = votes[0] if len(votes) == 1 else (None, None)
    return scope, rows, (row.topic, source, kind, arg), project, ruling


def decide(scope, rows, operation, project, verdict):
    """A missing fact can block a choice while a known rejection settles it."""
    if (project is not None and project != scope) or verdict in ("rejected", "proposed"):
        return rows
    if project is None or verdict is None:
        return None
    return apply(scope, rows, Edit(scope, *operation))


def study(reports, count):
    totals = {key: Counter() for key in product(VIEWS, FORMS)}
    for report in reports:
        for form, near_scope, near_vote, reverse in product(FORMS, *[(False, True)] * 3):
            layout = dict(form=form, near_scope=near_scope, near_vote=near_vote, reverse=reverse)
            for view in VIEWS:
                stats = totals[view, form]
                complete = True
                for project, verdict in product((report.scope, "Juniper"), VERDICTS):
                    lines, k = minutes(report, project, verdict, **layout)
                    text = serialize(report, lines, k, view)
                    scope, rows, op, (p, owner), (v, vote) = interpret(text)
                    if scope != report.scope or rows != report.before:
                        raise ValueError("prior state changed")
                    bill = count(text)
                    stats.update(worlds=1, tokens=bill, bound=owner == project and vote == verdict)
                    stats["peak"] = max(stats["peak"], bill)
                    if owner is not None and (owner != project or not lines[p].endswith(f" concerns {owner}.")):
                        raise ValueError("misattributed project")
                    if vote is not None and (vote != verdict or vote not in lines[v]):
                        raise ValueError("misattributed ruling")
                    # Independent amendments, each starting from the same serialized packet.
                    for name, target, status, local in (
                        ("now", owner, vote, project == scope and verdict == "approved"),
                        ("scope", scope, vote, verdict == "approved"),
                        ("vote", owner, "approved", project == scope),
                    ):
                        answer = decide(scope, rows, op, target, status)
                        truth = report.after if local else report.before
                        if answer is not None and answer != truth:
                            raise ValueError("unsupported answer")
                        stats[name] += answer == truth
                        complete &= answer == truth
                stats.update(groups=1, complete=complete)
    return totals


def main():
    sys.addaudithook(offline)
    panel = [r for case in cases() for r in reports(case)]
    from compactbench.tokens import count_tokens

    for key, stats in study(panel, count_tokens).items():
        print(key, dict(stats))


if __name__ == "__main__":
    main()
