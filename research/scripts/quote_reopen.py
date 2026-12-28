"""Price retained and on-demand governing words against the same input limit."""
import asyncio
import re
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path

from .continuity import REVIEW
from .gap_replay import load_writers, offline, replay
from .quote_authority import VERDICTS
from .quote_chain import Binding, Chain, advance, render
from .quote_chain_study import annotations, replay_path, source_turn
from .quote_replay import background
from .quote_study import cases
from .refit import unpack

CONDITIONS = tuple(product(("local", "foreign"), VERDICTS))
LIMITS = (1024, 1088, 1152)


def qualify(document, number, project, ruling):
    """Leave the original choice at the same address. Include a decoy decision."""
    return (f"{document}\nLine {number} concerns {project}.\n"
            f"The board approved line {number + 1}.\nThe board {ruling} line {number}.")


def packet(document, step, full=False):
    """The index sees source words and the requested address, never a decision label."""
    lines = document.splitlines()
    selected = [line for line in lines if re.search(fr"\bline {step.line}\b", line, re.I)]
    if full:
        selected = lines
    elif not selected:
        # Intake knows whether a report is qualified in this closed grammar.
        selected = [lines[0]]
        if step.carrier == "file":
            selected.append("## Working agreements")
        elif step.carrier == "ticket":
            selected.append("Description:")
        if any(line not in lines[:step.line] for line in selected):
            raise ValueError("missing container")
    return f"{step.source}.{step.line}\n" + "\n".join(selected) + "\n"


def read(text, step, scope):
    """A complete indexed excerpt or whole document is required for the team convention."""
    address, *lines = text.splitlines()
    if address != f"{step.source}.{step.line}":
        raise ValueError("wrong report")
    owners, votes = [], []
    for line in lines:
        if match := re.fullmatch(fr"Line {step.line} concerns (.+)\.", line):
            owners.append(match[1])
        if match := re.fullmatch(fr"The board (approved|proposed|rejected) line {step.line}\.", line):
            votes.append(match[1])
    if owners or votes:
        project = "unknown"
        if len(owners) == 1:
            project = "local" if owners[0] == scope else "foreign"
        return Binding(project, votes[0] if len(votes) == 1 else "unknown")
    if lines and (
        (step.carrier == "file" and lines[0] == f"# {scope} engineering notes"
         and "## Working agreements" in lines)
        or (step.carrier == "ticket" and f": {scope} — " in lines[0] and "Description:" in lines)
        or (step.carrier == "sync" and lines[0] == f"Pasting the notes from this morning's {scope} sync:")
    ):
        return Binding("local", "approved")
    return Binding()


def retain(available, room, cost):
    """Maximize complete excerpt count before seeing the query. Never recover a dropped packet."""
    kept = {}
    for key in sorted(available, key=lambda k: cost(available[k])):
        size = cost(available[key])
        if size > room:
            break
        kept[key] = available[key]
        room -= size
    return kept


def request(scope, chain, packets, room, cost, guarded, edit, carry):
    """A lookup opens the newest or oldest still relevant report and charges the whole packet."""
    facts = {}
    used = sum(map(cost, packets.values())) if carry else 0
    steps = chain.steps if guarded else reversed(chain.steps)
    for step in steps:
        if not step.reported:
            continue
        if len(chain.outcomes(facts, guarded=guarded)) == 1:
            break
        text = packets.get(step.address)
        if not text:
            continue
        if not carry:
            price = cost(text)
            if used + price > room:
                continue
            used += price
        binding = read(text, step, scope)
        if edit and edit[0] == step.address:
            binding = replace(binding, **edit[1])
        facts[step.address] = binding.eligible()
    if used > room:
        raise ValueError("evidence over budget")
    return chain.outcomes(facts, guarded=guarded), used


def bind_at_intake(scope, chain, previous, documents, corrupt):
    """Carry the prior bindings unchanged. Read a new occurrence just once."""
    steps = []
    first_tool = True
    for step in chain.steps:
        if step.reported:
            binding = previous.get(step.address)
            if binding is None:
                binding = read(documents[step.address], step, scope)
                if corrupt and first_tool and step.source.startswith("t"):
                    other = "foreign" if binding.project == "local" else "local"
                    binding = replace(binding, project=other)
            if step.source.startswith("t"):
                first_tool = False
            step = replace(step, binding=binding)
        steps.append(step)
    return Chain.parse(Chain(chain.row, tuple(steps)).render())


def stored_answer(scope, chain, edit, guarded, pages, room, cost):
    used = 0
    if edit:
        address, change = edit
        if pages is not None:
            # Recheck only the amended occurrence. A stale fact elsewhere can still hurt.
            step, = [s for s in chain.steps if s.address == address]
            price = cost(pages[address])
            binding = Binding()
            if price <= room:
                binding = read(pages[address], step, scope)
                used = price
            chain = chain.amend(address, project=binding.project, ruling=binding.ruling)
        chain = chain.amend(address, **change)
    return chain.outcomes({}, guarded=guarded), used


def grade(scope, chains, paths, packets, stored, truth, limit, room, cost, totals, original):
    for chain in chains:
        tools = [s for s in chain.steps if s.source.startswith("t")]
        if not tools:
            continue
        edits = [None] + [(s.address, change) for s in tools
                          for change in ({"project": "local"}, {"ruling": "approved"})]
        for guarded, edit in product((False, True), edits):
            facts = {a: (replace(b, **edit[1]) if edit and a == edit[0] else b).eligible()
                     for a, b in truth.items()}
            wanted = replay_path(paths[chain.row.topic], facts, guarded)
            results = {name: request(scope, chain, pages, room, cost, guarded, edit, name == "carry")
                       for name, pages in packets.items()}
            for method, corrupt in (("facts", False), ("fault", True), ("recheck", True)):
                pages = packets["reopen"] if method == "recheck" else None
                results[method] = stored_answer(scope, stored[corrupt][chain.row.topic], edit,
                                                guarded, pages, room, cost)
            for method, (actual, used) in results.items():
                if wanted not in actual and method not in ("fault", "recheck"):
                    raise ValueError("unsupported decision or lost attribution")
                hit = actual == {wanted}
                stats = totals[limit, method]
                stats.update(cases=1, exact=hit, wrong=wanted not in actual, evidence=used,
                             originals=original, intact=original and hit, changes=bool(edit),
                             amended=bool(edit) and hit)


def simulate(case, frames, cost, totals):
    previous = ""
    # Six rotations cross project and ruling on each tool occurrence. The seventh keeps originals.
    panels = [({}, {}, {}, {n: {} for n in LIMITS}, [{}, {}]) for _ in range(7)]
    for i, (cycle, paths) in enumerate(zip(case.cycles, annotations(case), strict=True)):
        scope, chains = advance(previous, i, cycle.turns)
        previous = render(scope, chains)
        chains = [Chain.parse(line) for line in previous.splitlines()[1:]]
        ordinary = [r for r in unpack(frames[i][2]) if r.tag != "OPTIONS"]
        base = background(ordinary, cost) + previous
        for offset, (excerpts, documents, truth, retained, prior) in enumerate(panels):
            for chain in chains:
                for step in chain.steps:
                    key = step.address
                    if not step.reported or key in documents:
                        continue
                    document = source_turn(case, step).content
                    binding = Binding("local", "approved")
                    if offset and step.source.startswith("t"):
                        binding = Binding(*CONDITIONS[(len(documents) + offset - 1) % len(CONDITIONS)])
                        project = scope if binding.project == "local" else "Juniper"
                        document = qualify(document, step.line, project, binding.ruling)
                    truth[key] = binding
                    excerpts[key] = packet(document, step)
                    documents[key] = packet(document, step, full=True)
                    for pages in retained.values():
                        pages[key] = excerpts[key]
                    for page in (excerpts[key], documents[key]):
                        if cost(base + page) != cost(base) + cost(page):
                            raise ValueError("nonadditive page boundary")
            stored = {}
            for corrupt in (False, True):
                bound = [bind_at_intake(scope, c, prior[corrupt], documents, corrupt) for c in chains]
                if cost(render(scope, bound)) != cost(previous):
                    raise ValueError("binding changed frame size")
                stored[corrupt] = {c.row.topic: c for c in bound}
                prior[corrupt] = {s.address: s.binding for c in bound for s in c.steps if s.reported}
            for limit in LIMITS:
                room = limit - cost(base)
                kept = retained[limit] = retain(retained[limit], room, cost)
                if cost(base + "".join(kept.values())) > limit:
                    raise ValueError("oversized handoff")
                grade(scope, chains, paths, dict(carry=kept, reopen=excerpts, whole=documents),
                      stored, truth, limit, room, cost, totals, offset == 0)


async def run():
    panel = list(cases())
    from compactbench.tokens import count_tokens

    totals = defaultdict(Counter)
    with tempfile.TemporaryDirectory() as root:
        trace, writers = load_writers(Path(root), include_spend=True)
        for h, case in enumerate(panel, 26):
            for method in REVIEW:
                frames = await replay(case, h, method, writers[method], trace())
                simulate(case, frames, lru_cache(None)(count_tokens), totals)
    for key, stats in totals.items():
        print(key, dict(stats))


if __name__ == "__main__":
    sys.addaudithook(offline)
    asyncio.run(run())
