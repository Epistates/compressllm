"""Offline test of carrying ordered ticket evidence without applying proposed edits."""
import asyncio
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

from .binding import rules
from .change_pilot import FINGERPRINTS, build, key, manifest
from .gap_replay import offline
from .obligations import address
from .rewrite import BUDGET, HEADER, expand, layouts, rows
from .tickets import Bullet

PANEL = "09e23441e9823e0a273a9afb916a2d3ad3dbb0960bc448e50367de501c00dd82"
PREFIX = re.compile(r"(WORK.*?) \[prefix bare IDs with ([A-Z]+-)\]")
ID = re.compile(r"([A-Z]+-)[0-9]+")
TICKETS = "\nTickets\n"
EARLIER = "\nEarlier rules\n"
DOTS = " [dot-separated]"


def restore(text):
    """Decode separators, then bare IDs, then column defaults."""
    lines = text.split("\n")
    for j, line in enumerate(lines):
        if line.endswith(DOTS):
            lines[j] = line = line.removesuffix(DOTS)
            for i in range(j + 1, len(lines)):
                if "." not in lines[i]:
                    break
                lines[i] = lines[i].replace(".", "|")
        match = PREFIX.fullmatch(line)
        if match and (match[1] == "WORK" or HEADER.fullmatch(match[1])):
            lines[j] = match[1]
            for i, fields in rows(lines, j):
                if re.fullmatch("[0-9]+", fields[0]):
                    lines[i] = match[2] + lines[i]
    return expand("\n".join(lines))


def shorten(view):
    lines = view.split("\n")
    starts = [i for i, line in enumerate(lines)
              if line == "WORK" or line.startswith("WORK ") and HEADER.fullmatch(line)]
    if len(starts) != 1:
        return None
    j, = starts
    block = list(rows(lines, j))
    if not block or any(not ID.fullmatch(fields[0]) for _, fields in block):
        return None
    prefixes = Counter(ID.fullmatch(fields[0])[1] for _, fields in block)
    prefix, count = prefixes.most_common(1)[0]
    if count < 2:
        return None
    lines[j] += f" [prefix bare IDs with {prefix}]"
    for i, _ in block:
        lines[i] = lines[i].removeprefix(prefix)
    return count, "\n".join(lines)


@dataclass(frozen=True)
class Layout:
    draft: str
    cells: int
    ids: int
    dotted: int = 0


def delimit(view, tokens):
    """Change a whole table only when the separator is unambiguous and saves tokens."""
    lines = view.split("\n")
    changed = 0
    for j, title in enumerate(lines):
        if not (title in ("WORK", "PEOPLE") or title.startswith("ORIGINAL ORDER (")
                or HEADER.fullmatch(title) or PREFIX.fullmatch(title)):
            continue
        end = j + 1
        while end < len(lines) and "|" in lines[end]:
            end += 1
        # A literal dot in the first non-row would extend the decoded block.
        if end == j + 1 or any("." in s for s in lines[j+1:end+1]):
            continue
        replacement = [title + DOTS, *(s.replace("|", ".") for s in lines[j+1:end])]
        if tokens("\n".join(replacement)) < tokens("\n".join(lines[j:end])):
            lines[j:end] = replacement
            changed += 1
    return changed, "\n".join(lines)


def projections(text, tokens):
    """At most sixteen alternatives. Verify each without source metadata."""
    for cells, view in layouts(text):
        for option in ((0, view), shorten(view)):
            if not option:
                continue
            ids, draft = option
            if restore(draft) != text:
                raise ValueError("reserved header or inexact ID projection")
            yield Layout(draft, cells, ids)
            changed, dotted = delimit(draft, tokens)
            if changed and restore(dotted) == text:
                yield Layout(dotted, cells, ids, changed)


@dataclass(frozen=True)
class Ticket:
    bullet: Bullet
    owners: tuple = ()


def line(value):
    if not value.strip() or value.splitlines() != [value]:
        raise ValueError("expected one nonempty record")
    return value


def render(draft, tickets, earlier=()):
    if "Tickets" in draft.split("\n") or "Tickets" in earlier or not tickets:
        raise ValueError("ambiguous or missing ticket block")
    records = []
    for ticket in tickets:
        b = ticket.bullet
        records.append(f"{address(b)} {line(b.text)}")
        records.extend("Owner " + line(s) for s in ticket.owners)
    suffix = EARLIER + "\n".join(map(line, earlier)) if earlier else ""
    return draft + TICKETS + "\n".join(records) + suffix


def recover(view):
    draft, tail = view.split(TICKETS, 1)
    records, _, previous = tail.partition(EARLIER)
    tickets = []
    for record in records.split("\n"):
        tag, _, value = record.partition(" ")
        if tag == "Owner" and tickets:
            last = tickets[-1]
            tickets[-1] = Ticket(last.bullet, last.owners + (line(value),))
        else:
            turn, pos = map(int, tag.split("."))
            tickets.append(Ticket(Bullet(turn, pos, line(value))))
    keys = [(x.bullet.turn, x.bullet.line) for x in tickets]
    if sorted(set(keys)) != keys:
        raise ValueError("duplicate or out-of-order ticket")
    return restore(draft), tuple(tickets), tuple(previous.splitlines())


@dataclass(frozen=True)
class Packed:
    layout: Layout
    text: str
    tokens: int


def pack(text, tickets, options, tokens, earlier=(), budget=BUDGET):
    """No partial ticket bundle on overflow. Prefer original separators, then IDs."""
    for layout in sorted(options, key=lambda a: (a.dotted, a.ids, a.cells)):
        view = render(layout.draft, tickets, earlier)
        cost = tokens(view)
        if cost <= budget:
            if recover(view) != (text, tickets, earlier):
                raise ValueError("inexact recovery")
            return Packed(layout, view, cost)
    return None


def bundles(items):
    """One historical snapshot or one owner intervention, keeping sibling tickets."""
    base = defaultdict(list)
    for item in items:
        if item.variant in ("arrival", "later"):
            base[item.group[:3]].append(item)
    for siblings in base.values():
        yield "historical", siblings
    for item in items:
        if item.variant not in ("arrival", "later"):
            yield item.variant, [item if s.group == item.group else s for s in base[item.group[:3]]]


def inputs(siblings, fixtures):
    text, = {fixtures[s.group][0] for s in siblings}
    tickets, prior = [], {}
    for s in siblings:
        bullet = fixtures[s.group][1]
        data = json.loads(s.calls["joint"]["messages"][1]["content"])
        first, *events = data["events"]
        if (address(bullet) != s.group[-1] or first != ["ticket", bullet.text]
                or any(role != "owner" for role, _ in events)):
            raise ValueError("fixture and event stream differ")
        tickets.append(Ticket(bullet, tuple(value for _, value in events)))
        prior[s.group] = dict(data["prior"])
    tickets.sort(key=lambda x: (x.bullet.turn, x.bullet.line))
    return text, tuple(tickets), prior


def supplement(text, tickets, options, tokens, missing, hint=None):
    """One optional advisory choice, then shortest first. Never replace evidence."""
    kept = ()
    for value in sorted(missing, key=lambda s: (s != hint, tokens(s), s)):
        if pack(text, tickets, options, tokens, kept + (value,)):
            kept += (value,)
    return kept


def retention(items, fixtures, snapshots, tokens):
    """Require every ticket to survive from arrival, including partial releases."""
    report = defaultdict(Counter)
    for run, drafts in snapshots.items():
        local = [s for s in items if s.group[:2] == run]
        arrivals = [s for s in local if s.variant == "arrival"]
        if not arrivals:
            continue
        options = [list(projections(d, tokens)) for d in drafts]
        for intervention in [None, *(s for s in local if s.variant not in ("arrival", "later"))]:
            schedule = defaultdict(list)
            for s in arrivals:
                if intervention and intervention.group == s.group:
                    s = intervention
                draft, (ticket,), _ = inputs([s], fixtures)
                i = s.group[2]
                if drafts[i] != draft:
                    raise ValueError("snapshot mismatch")
                schedule[i].append(ticket)
            totals = report[intervention.variant if intervention else "historical"]
            intact, carried, wanted = True, (), ()
            for i in range(min(schedule), len(drafts)):
                new = tuple(sorted(schedule[i], key=lambda x: (x.bullet.turn, x.bullet.line)))
                wanted += new
                result = pack(drafts[i], carried + new if intact else wanted, options[i], tokens)
                if intact and result:
                    carried = recover(result.text)[1]
                    if carried != wanted:
                        raise ValueError("carried evidence changed")
                else:
                    intact = False
                if not intervention or i >= intervention.group[2]:
                    minimum = min(tokens(render(o.draft, wanted)) for o in options[i])
                    totals.update(snapshots=1, fits=result is not None, continuous=intact,
                                  pipes=bool(result and not result.layout.dotted), fit_992=minimum <= 992)
                    totals["peak_minimum"] = max(totals["peak_minimum"], minimum)
            totals.update(runs=1, completed=intact)
    return report


def audit(items, fixtures, tokens):
    report = defaultdict(Counter)
    pairs = defaultdict(dict)
    for variant, siblings in bundles(items):
        text, tickets, prior = inputs(siblings, fixtures)
        options = list(projections(text, tokens))
        current = set(rules(text).values())
        missing = {s for block in prior.values() for s in block.values()} - current
        result = pack(text, tickets, options, tokens)
        extra = supplement(text, tickets, options, tokens, missing) if result else ()
        totals = report[variant]
        totals.update(snapshots=1, tickets=len(tickets), fits=result is not None,
                      explicit=tokens(render(text, tickets)) <= BUDGET,
                      defaults_only=bool(result and not (result.layout.ids or result.layout.dotted)),
                      pipes=bool(result and not result.layout.dotted))
        if result:
            totals.update(ids=result.layout.ids, cells=result.layout.cells, dotted=result.layout.dotted,
                          carried=len(tickets), all_prior=len(extra) == len(missing))
            totals["peak"] = max(totals["peak"], result.tokens)
        if variant in ("restored", "reapplied"):
            target, = (s for s in siblings if s.variant == variant)
            pairs[target.group][variant] = result.text if result else None

        # Only scoring and the separately labeled oracle can use reviewed bindings.
        targets = [s for s in siblings if variant == "historical" or s.variant == variant]
        known = [prior[s.group][s.expected["prior"]] for s in targets if s.expected["prior"]]
        required = tuple(sorted(set(known) - current))
        oracle = bool(result and pack(text, tickets, options, tokens, required))
        if variant == "restored" and result and known:
            # Perturb the prior hint only. All alternatives use literal earlier rows.
            row, = known
            block = prior[targets[0].group]
            wrong = [v for k, v in block.items() if k != targets[0].expected["prior"]] + [None]
            survived = [row in current or row in supplement(text, tickets, options, tokens, missing, hint)
                        for hint in wrong]
            totals.update(wrong_hints=len(wrong), robust=all(survived),
                          displaced=sum(not ok for ok in survived) if row in extra else 0)
        totals.update(prior_tests=len(targets), known=len(known),
                      already=sum(s in current for s in known) if result else 0,
                      supplemented=sum(s in current or s in extra for s in known) if result else 0,
                      blind_complete=bool(result and len(known) == len(targets)
                                          and set(required).issubset(extra)),
                      oracle_complete=oracle and len(known) == len(targets),
                      stale=sum(s.expected["effect"] == "end" and bool(s.expected["draft"])
                                for s in targets))
    for pair in pairs.values():
        a, b = pair["restored"], pair["reapplied"]
        report["order"].update(pairs=1, both_distinct=bool(a and b and a != b))
    return report


def survival(drafts, arrivals, tokens):
    """Exact small-panel ceiling. Every new gap is mandatory. A dropped line stays gone."""
    paths = {(): 0}
    fifo = ()
    fifo_score = 0
    for text, new in zip(drafts, arrivals, strict=True):
        if tokens(text) > BUDGET:
            raise ValueError("expected a budgeted historical draft")
        options = list(projections(text, tokens))
        next_paths = {}
        for live, score in paths.items():
            for size in range(len(live) + 1):
                for subset in combinations(live, size):
                    kept = subset + new
                    next_paths[kept] = max(next_paths.get(kept, 0), score + len(kept))
        paths = {kept: score for kept, score in next_paths.items()
                 if not kept or pack(text, kept, options, tokens)}
        if new not in paths:
            raise ValueError("mandatory arrivals exceed budget")
        fifo = next(fifo[i:] + new for i in range(len(fifo) + 1) if fifo[i:] + new in paths)
        fifo_score += len(fifo)
    best, final = max((score, len(live)) for live, score in paths.items())
    return Counter(optimal=best, final=final, fifo=fifo_score, fifo_final=len(fifo))


def pressure(snapshots, obligations, tokens):
    """Price every reviewed obligation, then only gaps identified at arrival."""
    report = defaultdict(Counter)
    for run, drafts in snapshots.items():
        carried = {"all": (), "gaps": ()}
        intact = dict.fromkeys(carried, True)
        arrivals = []
        for i, text in enumerate(drafts):
            options = list(projections(text, tokens))
            records = obligations.get((run, i), ())
            for name in carried:
                new = tuple(ticket for ticket, gap in records if name == "all" or gap)
                if name == "gaps":
                    arrivals.append(new)
                carried[name] += new
                for mode, tickets in (("arrival", new), ("persistent", carried[name])):
                    if not tickets:
                        continue
                    cost = min(tokens(render(o.draft, tickets)) for o in options)
                    fits = pack(text, tickets, options, tokens) is not None
                    totals = report[f"{name}_{mode}"]
                    totals.update(snapshots=1, fits=fits, tickets=len(tickets))
                    totals["peak_minimum"] = max(totals["peak_minimum"], cost)
                    if mode == "persistent":
                        intact[name] &= fits
                        totals.update(continuous=intact[name])
        for name in carried:
            report[f"{name}_persistent"].update(runs=1, completed=intact[name])
        report["gaps_survival"].update(survival(drafts, arrivals, tokens))
    return report


async def main():
    sys.addaudithook(offline)
    snapshots, obligations, panel = {}, defaultdict(list), {}

    def observe(h, method, frames, sources, reviewed):
        run = h, method
        snapshots[run] = tuple(text for _, _, text in frames)
        records = []
        for (i, ref), bullet in sources.items():
            if (h, i, ref) in reviewed:
                kind, citations = reviewed[h, i, ref]
                citations[method].check(kind, i, frames)
                state = citations[method].state()
                records.append((i, ref, bullet.text, state))
                obligations[run, i].append((Ticket(bullet), state != "visible"))
        panel[run] = snapshots[run], records

    items, fixtures = await build("rules", observe=observe)
    if manifest(items, fixtures)[1] != FINGERPRINTS["rules"] or key(sorted(panel.items())) != PANEL:
        raise ValueError("rule panel, obligations or historical drafts changed")
    from compactbench.tokens import count_tokens
    print(json.dumps({"snapshot": audit(items, fixtures, count_tokens),
                      "continuous": retention(items, fixtures, snapshots, count_tokens),
                      "pressure": pressure(snapshots, obligations, count_tokens)}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
