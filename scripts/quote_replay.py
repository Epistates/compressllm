"""Substitute rolling quote decisions beside frozen non-choice records. Cache only."""
import asyncio
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

from . import field_trace, refit
from .continuity import REVIEW
from .evidence import projections, restore
from .gap_replay import load_writers, offline, replay
from .quote_memory import apply
from .quote_study import POLICIES, cases, development, stream


RESERVES = (0, 312, 288, 256, 224, 192, 160)


def background(ordinary, count):
    import record_edits
    from compactbench.rendering import render_artifact

    text = render_artifact(record_edits.render(ordinary))
    best = min((v.draft for v in projections(text, count)), key=count)
    if restore(best) != text or refit.unpack(best) != ordinary:
        raise ValueError("unrelated records changed")
    return best + "\n"


def backgrounds(visible, full, count, stats):
    old, all_rows = ([r for r in refit.unpack(view) if r.tag != "OPTIONS"] for view in (visible, full))
    if Counter(old) - Counter(all_rows):
        raise ValueError("draft lost rows")
    extra = list((Counter(all_rows) - Counter(old)).elements())
    stats["extra"] += len(extra)
    base = background(old, count)
    rendered = {}
    for reserve in RESERVES:
        rows, result = old, base
        if reserve:
            for r in extra:
                trial = refit.insert(rows, r)
                key = tuple(trial)
                if key not in rendered:
                    rendered[key] = background(trial, count)
                candidate = rendered[key]
                if count(candidate) + reserve <= 1024:
                    rows, result = trial, candidate
        stats[reserve] += len(rows) - len(old)
        yield reserve, result


def review(prompt, draft, turns, opening):
    """Flag silent lists from the actual writer inputs, without target selections."""
    index = prompt.split("\nLIST INDEX\n")[1].split("\n\n")[0]
    written = {}
    for line in draft.splitlines():
        match = re.fullmatch(r"PICK\|(L[0-9]+)\|[^|]+\|([^|]+)", line.strip(), re.I)
        if match:
            written.setdefault(match[1].upper(), []).append(match[2].strip())
    incoming = "\n".join(t.content for t in turns if t.role in ("user", "tool"))
    flags = {}
    lines = iter(index.splitlines())
    for line, items in zip(lines, lines, strict=True):
        key, title = line.split(" ", 1)
        if not re.fullmatch(r"L[0-9]+", key) or not items.startswith("1. ") or items in flags:
            raise ValueError("unexpected list index")
        topic = title.partition(" (current ")[0]
        mentioned = opening or bool(re.search(r"(?<!\w)" + re.escape(topic) + r"(?!\w)", incoming, re.I))
        flags[items] = (written.get(key, []), mentioned)
    return flags


def compare(case, frames, totals):
    """Exact current positions on every list, including those without reader probes."""
    import ordered_choices

    events = stream(case)
    scope, rows = next(events)
    passed = [True] * len(rows)
    for i, (prompt, draft, visible) in enumerate(frames):
        if i:
            edit = next(events)
            rows = apply(scope, rows, edit)
        flags = review(prompt, draft, case.cycles[i].turns, not i)
        if len(flags) not in (4, 5):
            raise ValueError("unexpected indexed count")
        choices = [ordered_choices.read_choice(r.body) for r in refit.unpack(visible) if r.tag == "OPTIONS"]
        totals["lists"] += len(choices)
        asked = {p.key.split("/")[1].split("_", 2)[2].replace("_", " ") for p in case.cycles[i].probes
                 if p.family == "reference_resolution" and p.answer}
        for j, row in enumerate(rows):
            items = tuple(f"{q.vendor} — ${q.price:,}/year @{q.region} by {q.owner}" for q in row.quotes)
            address = " | ".join(f"{n}. {item}" for n, item in enumerate(items, 1))
            picks, mentioned = flags.get(address, ([], False))
            silent = not picks and address in flags
            totals["silent"] += silent
            totals["review"] += silent and mentioned
            exact = [c for c in choices if c.items == items]
            if exact:
                choice, = exact
                if choice.topic.casefold() != row.topic.casefold():
                    raise ValueError("topic mismatch")
                hit = choice.pick == row.pick
                totals["false_pick"] += not hit and bool(choice.pick)
            else:
                totals["absent"] += 1
                hit = False
            phase = "opening" if not i else "edited" if edit.topic == row.topic else "unchanged"
            totals[phase] += hit
            if phase != "unchanged":
                role = row.decision[0]
                totals[role + "_events"] += 1
                totals[role + "_hits"] += hit
                cycle, turn = map(int, row.decision[1:].split("."))
                if cycle != i:
                    raise ValueError("unexpected source cycle")
                lines = case.cycles[i].turns[turn].content.splitlines()
                line, = [s.lstrip("*- ") for s in lines if row.topic in s
                         and ("go with" in s or "park it" in s)]
                totals[role + "_visible"] += line in prompt
                if not hit:
                    totals[role + "_missing_index"] += address not in flags
                    totals[role + "_omitted"] += silent
                    totals["caught"] += silent and mentioned
                    if picks:
                        if len(picks) != 1:
                            raise ValueError("multiple selections")
                        candidate = ordered_choices.resolve(ordered_choices.Choice(row.topic, items), picks[0])
                        verdict = "lost" if candidate == row.pick else "wrong" if candidate else "withheld"
                        totals[role + "_" + verdict] += 1
            if not hit and passed[j]:
                totals["first_" + phase] += 1
                totals["caught_first"] += silent and mentioned
            if row.topic in asked:
                if not row.pick:
                    raise ValueError("expected an active selection")
                totals["asked"] += 1
                totals["asked_hits"] += hit
            elif row.pick:
                totals["other"] += 1
                totals["other_hits"] += hit
            totals["parked"] += hit and row.pick == 0
            passed[j] &= hit
    totals["paths"] += sum(passed)


async def run():
    panel = list(cases())
    from compactbench.tokens import count_tokens

    with tempfile.TemporaryDirectory() as root:
        trace, writers = load_writers(Path(root), include_spend=True)
        for method in REVIEW:
            totals = {(stage, policy): Counter() for stage in RESERVES for policy in POLICIES}
            saved = Counter()
            for h, case in enumerate(panel, 26):
                requests = []
                frames = await replay(case, h, method, writers[method], trace(),
                                      observe=lambda request, _: requests.append(request))
                compare(case, frames, saved)
                blocks = {stage: [] for stage, _ in totals}
                for request, (_, draft, visible) in zip(requests, frames, strict=True):
                    full = field_trace.assemble(writers[method], request, draft, visible, controls={})["draft"]
                    for stage, view in backgrounds(visible, full, count_tokens, saved):
                        blocks[stage].append(view)
                for (stage, policy), stats in totals.items():
                    development(case, 1024, policy, count_tokens, stats, blocks[stage])
            print(method, "saved", dict(saved))
            for (stage, policy), stats in totals.items():
                print(method, stage, policy, dict(stats), flush=True)


if __name__ == "__main__":
    sys.addaudithook(offline)
    asyncio.run(run())
