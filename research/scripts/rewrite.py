"""Offline capacity test for carrying verified changes without losing unrelated rows."""
import asyncio
import re
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from .continuity import SEEDS, local_suite
from .gap_replay import load_writers, offline, replay
from .obligations import METHODS, address, labels
from .tickets import packets

BUDGET = 1024
# Only these historical tables have a known second column. Other prose is opaque.
TABLES = ("PEOPLE", "WORK")
HEADER = re.compile(r"(PEOPLE|WORK) \[blank column 2 = ([^\[\]|\r\n]+)\]")


def rows(lines, start):
    for i in range(start + 1, len(lines)):
        if "|" not in lines[i]:
            break
        yield i, lines[i].split("|")


def expand(text):
    lines = text.split("\n")
    for j, line in enumerate(lines):
        header = HEADER.fullmatch(line)
        if header:
            lines[j] = header[1]
            for i, fields in rows(lines, j):
                if not fields[1]:
                    fields[1] = header[2]
                    lines[i] = "|".join(fields)
    return "\n".join(lines)


def defaults(text):
    return {m[1]: m[2] for line in text.split("\n") if (m := HEADER.fullmatch(line))}


def layouts(text, frozen=None):
    """Enumerate at most four views, leaving row order and all exceptions intact."""
    if expand(text) != text:
        raise ValueError("input already contains a reserved default header")
    lines = text.split("\n")
    edits = []
    for name in TABLES:
        if lines.count(name) != 1:
            continue
        j = lines.index(name)
        block = list(rows(lines, j))
        if not block or any(not fields[0] or not fields[1] for _, fields in block):
            continue
        counts = Counter(fields[1] for _, fields in block)
        default = frozen[name] if frozen and name in frozen else counts.most_common(1)[0][0]
        title = f"{name} [blank column 2 = {default}]"
        if counts[default] < 2 or not HEADER.fullmatch(title) or default.strip() != default:
            continue
        edit = {j: title}
        for i, fields in block:
            if fields[1] == default:
                fields[1] = ""
                edit[i] = "|".join(fields)
        edits.append(edit)
    for switches in product((False, True), repeat=len(edits)):
        view = lines.copy()
        cells = 0
        for use, edit in zip(switches, edits):
            if use:
                cells += len(edit) - 1
                for i, line in edit.items():
                    view[i] = line
        encoded = "\n".join(view)
        if expand(encoded) != text:
            raise ValueError("layout did not round-trip")
        yield cells, encoded


@dataclass(frozen=True)
class Fit:
    text: str
    tokens: int
    cells: int


def candidates(text, tokens, frozen=None):
    return [Fit(view, tokens(view), cells) for cells, view in layouts(text, frozen)]


def fit(options, budget=BUDGET):
    """Change as few cells as possible, returning no view on overflow."""
    return min((x for x in options if x.tokens <= budget),
               key=lambda x: (x.cells, x.tokens), default=None)


def compose(text, endings):
    """Given reviewed stale row numbers and complete ticket lines, carry all endings."""
    if not endings:
        return text
    stale = [n for n, _ in endings if n]
    lines = text.split("\n")
    if (len(stale) != len(set(stale)) or any(not 1 <= n <= len(lines) for n in stale)
            or len({address(b) for _, b in endings}) != len(endings)):
        raise ValueError("invalid or duplicate citation")
    retained = [line for i, line in enumerate(lines, 1) if i not in stale]
    return "\n".join([*retained, "Ended rules", *(f"{address(b)} {b.text}" for _, b in endings)])


def compare(text, endings, tokens, frozen):
    augmented = compose(text, endings)
    options = candidates(augmented, tokens)
    original = options[0].tokens
    minimum = min(x.tokens for x in options)
    result = fit(options)
    pinned = fit(candidates(augmented, tokens, frozen)) if frozen else result
    if pinned:
        frozen.update(defaults(pinned.text))
    return Counter(
        summaries=1, endings=len(endings), stale=sum(bool(n) for n, _ in endings),
        append_fit=original <= BUDGET, deficit=max(0, original-BUDGET),
        table_fit=result is not None, cells=result.cells if result else 0,
        preserved_endings=len(endings) if result else 0,
        one_table=any(x.tokens <= BUDGET and len(defaults(x.text)) <= 1 for x in options),
        pinned_fit=pinned is not None, pinned_cells=pinned.cells if pinned else 0,
        budget_992=minimum <= 992, budget_960=minimum <= 960,
    ), minimum, result


async def run():
    sys.addaudithook(offline)
    suite = local_suite()
    from compactbench.scenarios.generate import generate_case
    from compactbench.tokens import count_tokens
    reviewed = labels()
    totals = {m: Counter() for m in METHODS}
    with tempfile.TemporaryDirectory() as folder:
        trace, writers = load_writers(Path(folder))
        for h, seed in enumerate(SEEDS, 26):
            case = generate_case("mixed", seed, suite.difficulty, suite="practice", probes=suite.probes_per_case)
            for method in METHODS:
                frames = await replay(case, h, method, writers[method], trace())
                carry, frozen, last = [], {}, {}
                for i, (cycle, (_, _, artifact)) in enumerate(zip(case.cycles, frames, strict=True)):
                    for ticket in packets(cycle.turns):
                        for bullet in ticket:
                            item = reviewed.get((h, i, address(bullet)))
                            if item and item[0] == "end":
                                citation = item[1][method]
                                citation.check("end", i, frames)
                                carry.append((i, citation, bullet))
                    if not carry:
                        continue
                    endings = [(c.active[i-start+1], b) for start, c, b in carry]
                    counts, minimum, result = compare(artifact, endings, count_tokens, frozen)
                    total = totals[method]
                    total.update(counts)
                    total["largest_minimum"] = max(total["largest_minimum"], minimum)
                    if result:
                        total["largest_emitted"] = max(total["largest_emitted"], result.tokens)
                        for name, value in defaults(result.text).items():
                            if name in last:
                                total["reused_tables"] += 1
                                total["switched"] += last[name] != value
                            last[name] = value
    for m, total in totals.items():
        print(m, dict(total))


if __name__ == "__main__":
    asyncio.run(run())
