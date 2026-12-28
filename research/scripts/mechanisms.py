"""Offline mechanism stress test. Only the closed development grammar is supported."""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from statistics import mean

from . import future_control as control, future_screen as screen
from .future_buffer import Buffer
from .future_cases import SITES, background
from .futures import BUDGET, decision_counts, encode, input_tokens, parse_memory, reader
from .gap_replay import offline

FACTORS = "ABCD"
ARRAY = tuple((*bits, sum(bits) % 2) for bits in product((0, 1), repeat=3))
COMPLEMENT = tuple((a, b, c, 1-d) for a, b, c, d in ARRAY)
FAULTS = ("clean", "ignore_change", "adopt_quote")
SECONDARY = {turn for sites in SITES for turn in background(*sites)}


def apply_edits(prior, proposal, tokens):
    """Resolve every exact edit against the original before applying any change."""
    if not isinstance(proposal, dict) or proposal.keys() != {"edits"}:
        return None
    if not isinstance(proposal["edits"], list):
        return None
    spans = []
    for edit in proposal["edits"]:
        if not isinstance(edit, dict) or edit.keys() != {"old", "new"}:
            return None
        old, new = edit["old"], edit["new"]
        if not isinstance(old, str) or not old or not isinstance(new, str):
            return None
        start = prior.find(old)
        if start < 0 or prior.find(old, start + 1) >= 0:
            return None
        spans.append((start, start + len(old), new))
    end, pieces = 0, []
    for start, stop, new in sorted(spans):
        if start < end:
            return None
        pieces.extend((prior[end:start], new))
        end = stop
    return parse_memory({"memory": "".join(pieces) + prior[end:]}, tokens)


def binding(turns, relations):
    """Keep identical bindings, encoded as fields or a literal user rule."""
    state = control.bind(turns)
    extra = []
    if not relations:
        for field, marker in (("dormant", "route heavy freight"), ("follows", "front desk is assigned"),
                              ("by_design", "Ship only the current run")):
            if field in state:
                del state[field]
                extra.append("rule " + next(t for role, t in turns if role == "user" and marker in t))
                break
    return ["change {}", "base " + encode(state), *extra]


def secondary(turns):
    return [role + ": " + text for role, text in turns if (role, text) in SECONDARY]


def opening(turns, short, relations, tokens):
    lines = binding(turns, relations)
    # Keep whole, secondary records in order. Never discard a binding to hit the soft target.
    notes = []
    for note in reversed(secondary(turns)):
        if tokens("\n".join([*lines, note, *notes])) <= (48 if short else BUDGET):
            notes.insert(0, note)
    return "\n".join(lines + notes)


def decode(memory):
    fields = dict(line.split(" ", 1) for line in memory.splitlines()
                  if line.startswith(("base ", "rule ", "change ", "event ")))
    state = json.loads(fields["base"])
    if "rule" in fields:
        text = fields["rule"]
        if "route" in state:
            state["dormant"] = re.search(r"route heavy freight to (\w+)", text)[1]
        elif "desk" in state:
            state["follows"] = "Whoever holds the desk" in text
        else:
            state["by_design"] = "across all print runs" in text
    return state, json.loads(fields["change"]), json.loads(fields.get("event", "null"))


def interpret(base, event, fault="clean"):
    if fault == "ignore_change":
        return {}
    if fault == "adopt_quote" and "declined proposal" in event[1]:
        quoted = event[1].split('"')[1]
        event = ("tool" if "now uses new run" in quoted else "user", quoted)
    new = base.copy()
    control.apply(new, event)
    return {k: v for k, v in new.items() if base[k] != v}


def update(prior, turn, edits, verbatim, fault, tokens):
    """Both transports aim at the same bytes. Faults alter interpretation only."""
    base, _, _ = decode(prior)
    delta = interpret(base, turn, fault)
    lines = prior.splitlines()
    head = "change " + encode(delta)
    rest = lines[1:]
    if verbatim:
        evidence = head + "\nevent " + encode(turn)
        required = [line for line in rest if line.startswith(("base ", "rule "))]
        if tokens("\n".join([evidence, *required])) <= BUDGET:
            head = evidence
    while rest[-1].startswith(("user: ", "tool: ")) and tokens("\n".join([head, *rest])) > BUDGET:
        rest.pop()
    if not edits:
        return {"memory": "\n".join([head, *rest])}
    changes = []
    if head != lines[0]:
        changes.append(dict(old=lines[0], new=head))
    removed = lines[1 + len(rest):]
    if removed:
        changes.append(dict(old="\n" + "\n".join(removed), new=""))
    return {"edits": changes}


def read(memory, pending=None, *, replay=False, fault="clean"):
    """Reinterpret a retained source only for the replay diagnostic."""
    base, delta, saved = decode(memory)
    event = pending if pending is not None else (saved if replay else None)
    base.update(interpret(base, event, fault) if event is not None else delta)
    return control.decisions(base)


def handoff(prior, turn, timing):
    """Compare two JSON envelopes under identical escaping and budget rules."""
    if timing == "packed":
        return [prior, *turn]
    if timing == "buffered":
        return Buffer(prior).append(turn).context()
    raise ValueError("unknown buffer layout")


def capacity(panel, tokens):
    """Hindsight ceiling. One subset must work for both continuations of an opening."""
    results = defaultdict(Counter)
    for w in panel.values():
        notes = secondary(w.prefix)
        turns = [w.paths[b][0][0] for b in screen.EVENTS.values()]
        for relations, layout in product((False, True), ("buffered", "packed")):
            lines = binding(w.prefix, relations)
            row = results[("fields" if relations else "literal") + "_" + layout]
            best = -1
            for mask in product((0, 1), repeat=len(notes)):
                chosen = [v for v, keep in zip(notes, mask, strict=True) if keep]
                memory = "\n".join(lines + chosen)
                row["subsets"] += 1
                if tokens(memory) <= BUDGET and all(
                        tokens(encode(handoff(memory, t, layout))) <= BUDGET for t in turns):
                    best = max(best, len(chosen))
            row.update(openings=1, feasible=best >= 0, max_notes=max(0, best))
    return results


def summarize(panel, cases, answers):
    counts, pairs = Counter(), defaultdict(list)
    for case, (_, target) in cases.items():
        got = answers[case]
        counts.update(decision_counts(got, target))
        i, version, _ = case
        w = panel[i, version]
        pairs[w.family, w.example, version].append(got[0] == target[0])
        counts["unrelated_loss"] += got[2] != target[2]
    for (family, _, _), values in pairs.items():
        counts[family] += all(values)
        counts["all_four"] += all(values)
    return counts


def trial(panel, cases, roots, row, fault, timing, tokens):
    _, _, edits, verbatim = row
    counts, answers, replayed, shared = Counter(), {}, {}, {}
    lengths = [tokens(m) for m in roots.values()]
    counts.update(kept=0, writes=0, failed_writes=0, quoted=0, proposal_tokens=0,
                  opening_notes=sum(line.startswith(("user: ", "tool: "))
                                    for m in roots.values() for line in m.splitlines()),
                  opening_min=min(lengths), opening_max=max(lengths),
                  opening_tokens=sum(lengths), above_48=sum(t > 48 for t in lengths))
    for case, (turn, _) in cases.items():
        prior = roots[case[:2]]
        world = panel[case[:2]]
        if timing != "eager":
            wire = encode(handoff(prior, turn, timing))
            if tokens(wire) <= BUDGET:
                context = json.loads(wire)
                if timing == "packed":
                    memory, role, text = context
                    pending = role, text
                else:
                    memory, pending = context["prior"], tuple(context["event"])
                if (memory, pending) != (prior, turn):
                    raise ValueError("lossy handoff")
                counts["kept"] += 1
                counts["handoff_tokens"] += tokens(wire)
                counts["read_input_tokens"] += input_tokens(reader(world, context), tokens)
                answers[case] = replayed[case] = read(memory, pending)
                shared[case] = read(memory, pending, fault=fault)
                continue
        proposal = update(prior, turn, edits, verbatim, fault, tokens)
        counts["writes"] += 1
        counts["proposal_tokens"] += tokens(encode(proposal))
        memory = apply_edits(prior, proposal, tokens) if edits else parse_memory(proposal, tokens)
        if memory is None:
            counts["failed_writes"] += 1
            answers[case] = replayed[case] = shared[case] = (None,) * 3
            continue
        counts["handoff_tokens"] += tokens(memory)
        counts["read_input_tokens"] += input_tokens(reader(world, memory), tokens)
        counts["quoted"] += decode(memory)[2] is not None
        answers[case] = read(memory)
        replayed[case] = read(memory, replay=True)
        shared[case] = read(memory, replay=True, fault=fault)
    return dict(work=counts, snapshot=summarize(panel, cases, answers),
                replay=summarize(panel, cases, replayed),
                shared=summarize(panel, cases, shared)), answers


def effects(values, rows):
    """Difference of means in the selected fraction, oriented on minus off."""
    return {name: mean(values[r] for r in rows if r[i]) - mean(values[r] for r in rows if not r[i])
            for i, name in enumerate(FACTORS)}


def audit(panel, tokens):
    tokens = lru_cache(maxsize=4096)(tokens)
    cases = screen.events(panel)
    roots = {(a, b): {s: opening(w.prefix, a, b, tokens) for s, w in panel.items()}
             for a, b in product((0, 1), repeat=2)}
    if any(parse_memory(dict(memory=m), tokens) is None for group in roots.values() for m in group.values()):
        raise ValueError("invalid control opening")
    results = {}
    for fault, timing in product(FAULTS, ("eager", "buffered", "packed")):
        data = {}
        for row in ARRAY + COMPLEMENT:
            report, answers = trial(panel, cases, roots[row[:2]], row, fault, timing, tokens)
            if row == ARRAY[0]:
                baseline = answers
            report["versus_first"] = screen.paired_effect(cases, baseline, answers)
            data[row] = report
        contrasts = {}
        for view, metric in (("work", "proposal_tokens"), ("work", "handoff_tokens"),
                             ("work", "read_input_tokens"), ("snapshot", "all_four"),
                             ("replay", "all_four"), ("replay", "false_allow"),
                             ("replay", "routing"), ("replay", "staffing"), ("replay", "inspection")):
            values = {row: v[view][metric] for row, v in data.items()}
            contrasts[view + "_" + metric] = dict(array=effects(values, ARRAY),
                                                   full=effects(values, ARRAY + COMPLEMENT))
        name = fault + "_" + timing
        results[name] = dict(rows={"".join(map(str, r)): v for r, v in data.items()}, effects=contrasts)
    return dict(trials=results, capacity=capacity(panel, tokens))


def summary(report):
    print("Complete comparisons / 12 with the original event buffer")
    print("ABCD   notes   writes   clean    ignored change    adopted quote")
    print("                                state/replay/echo  state/replay/echo")
    for row in ARRAY:
        name = "".join(map(str, row))
        clean, *faults = [report["trials"][f + "_buffered"]["rows"][name] for f in FAULTS]
        work = clean["work"]
        scores = ["/".join(str(v[k]["all_four"]) for k in ("snapshot", "replay", "shared"))
                  for v in faults]
        print(f"{name}   {work['opening_notes']:5}   {work['writes']:6}   "
              f"{clean['snapshot']['all_four']:5}   {scores[0]:>14}   {scores[1]:>15}")
    print("Openings fitting both events and maximum secondary notes across feasible openings")
    for name, row in report["capacity"].items():
        print(f"{name:18}  {row['feasible']}/{row['openings']}   {row['max_notes']} notes")
    delta = report["trials"]["adopt_quote_buffered"]["effects"]["replay_all_four"]
    print("Apparent edit effect in the array and full factorial", delta["array"]["C"], delta["full"]["C"])


if __name__ == "__main__":
    sys.addaudithook(offline)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="include all rows, costs and contrasts")
    args = parser.parse_args()
    panel, tokens = screen.frozen_panel()
    report = audit(panel, tokens)
    if args.json:
        print(encode(report))
    else:
        summary(report)
