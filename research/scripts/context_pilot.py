"""Read-time context ablation on frozen, question-only lexical shortlists."""
import argparse
import asyncio
import json
import re
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

from .joint_bound import JointBound
from .passage_replay import coverage
from .revision_quotes import choose, joint_choice
from .semantic_grade import ceilings, preserves
from .version_replay import collect, grade, offline


@dataclass(frozen=True)
class Visible:
    prompt: str
    opening: str
    swapped: str
    options: tuple[str, ...]


def visible(case, cycle, probe):
    from compactbench.runner.reader import render_question

    opening = next(t.content for t in case.cycles[0].turns if t.role == "user")
    prompt = render_question("Q", probe)
    if not probe.options:
        return Visible(prompt, opening, prompt, ())
    alternatives = [p for p in cycle.probes if p.format == probe.format
                    and set(p.options) != set(probe.options)]
    donor = min(alternatives, key=lambda p: (p.question != probe.question,
                                             abs(len(p.options) - len(probe.options))))
    swapped = render_question("Q", probe.model_copy(update={"options": donor.options}))
    return Visible(prompt, opening, swapped, tuple(probe.options))


class Editions:
    """Resolve by occurrence, never by question string. Only visible text enters ranking."""
    def __init__(self):
        self.targets = {}
        self.views = {}
        self.answers = {}

    def bind(self, target, case, cycle, probe, previous):
        def read(c, p):
            return visible(case, c, p), frozenset(p.answer)

        current = read(cycle, probe)
        earlier = None
        if previous is not None:
            if cycle.cycle == 0:
                raise ValueError("previous probe in opening cycle")
            earlier = read(case.cycles[cycle.cycle - 1], previous)
        self.targets[id(target)] = current, earlier

    def record(self, group, request, target, historical):
        data, answer = self.targets[id(target)][int(historical)]
        key = group, request
        if self.views.setdefault(key, data) != data or self.answers.setdefault(key, answer) != answer:
            raise ValueError("inconsistent read context")


def shortlist(r):
    primary = choose(r.query, r.windows, 0, r.room)
    rows = set().union(*(w.rows for w in r.windows)) - {""}
    value = coverage(r.query, rows, set())
    anchors = sorted(rows, key=lambda row: (-value({row}), row))[:4]
    plans = {}
    for row in [None, *anchors]:
        plan = joint_choice(r.query, primary, r.room, r.prior, r.independent, anchor=row)
        if plan.guard > r.room:
            raise ValueError("plan exceeds original cap")
        plans.setdefault(tuple(plan.blocks), plan)
    return list(plans.values())


def prompts(r, context):
    # Only previously visible lines of this edition. No other document or future turns.
    state = "\n".join(sorted(r.prior)[:3])
    task = "Original request: " + context.opening + "\nCurrent request: "
    suffix = "\nVisible draft lines: " + state if state else ""
    return dict(question=r.query, full=context.prompt, objective=task + context.prompt,
                state=task + context.prompt + suffix, swapped=task + context.swapped + suffix)


def prepare(audit, editions):
    pools = {}
    for r in audit.requests:
        plans = shortlist(r)
        if tuple(plans[0].blocks) != audit.outputs[r][1]:
            raise ValueError("joint control changed")
        pools[r] = plans
    inputs = {key: prompts(key[1], data) for key, data in editions.views.items()}
    return pools, inputs


def pairs_for(mode, inputs, pools):
    return {(texts[mode], plan.selected.quote.body) for (_, r), texts in inputs.items()
            if len(pools[r]) > 1 for plan in pools[r]}


def pick(r, plans, text, scores):
    if len(plans) == 1:
        return plans[0]
    if scores is not None:
        return max(plans, key=lambda v: scores[text, v.selected.quote.body])
    value = coverage(text, set().union(*(w.rows for w in r.windows)), set())
    return max(plans, key=lambda v: value(v.selected.rows))


def literal(options, passage):
    """A fixed extractive reader. Ambiguous single-choice hits count as misses."""
    def normalize(text):
        return " " + " ".join(re.findall(r"\w+", text.casefold())) + " "

    text = normalize(passage)
    return {o for o in options if normalize(o) in text}


def measure(audit, editions, choices):
    clean, displaced, answered = set(audit.groups), set(), set(audit.groups)
    conflict, supported = set(), set(audit.groups)
    spent = 0
    for (g, r), plan in choices.items():
        data = editions.views[g, r]
        if not data.options:
            supported.discard(g)
        elif literal(data.options, plan.selected.quote.body) != editions.answers[g, r]:
            answered.discard(g)
        for d in audit.requests[r][g]:
            spent += plan.guard
            primary = grade(plan, None, d.primary, d.opposing)
            if not primary["clean"]:
                clean.discard(g)
            if not preserves(plan, d):
                displaced.add(g)
            if primary["conflict"]:
                conflict.add(g)
    return dict(clean=clean, intact=clean - displaced, conflicts=conflict, displaced=displaced,
                choice_groups=supported, literal=answered & supported), spent


def limits(audit, pools, inputs, baseline):
    """How many groups can a perfect selector keep after disambiguating the request?"""
    result = {}
    for mode in ("question", "full"):
        split = JointBound()
        candidates = {}
        for (g, r), texts in inputs.items():
            key = replace(r, query=texts[mode])
            candidates[key] = pools[r]
            for d in audit.requests[r][g]:
                split.add(g, audit.panels[g], key, d, False)
        bounds = ceilings(split, candidates, baseline["clean"], baseline["intact"])
        result[mode] = dict(requests=len(candidates), unrestricted=split.report()["joint_shared"], **bounds)
    return result


def lexical_controls(audit, editions, pools):
    """Post-hoc checks separating answer format instructions and option content."""
    def variants(r, ctx):
        if any("\n" in o for o in ctx.options):
            raise ValueError("expected one line per choice")
        return dict(question=r.query, full=ctx.prompt, swapped=ctx.swapped,
                    format_only=ctx.prompt.rsplit("\n", len(ctx.options))[0],
                    choices="\n".join((r.query, *ctx.options)),
                    reversed_choices="\n".join((r.query, *reversed(ctx.options))))

    inputs = {key: variants(key[1], data) for key, data in editions.views.items()}
    results = {}
    for mode in next(iter(inputs.values())):
        selected = {key: pick(key[1], pools[key[1]], texts[mode], None) for key, texts in inputs.items()}
        sets, cost = measure(audit, editions, selected)
        if mode == "question":
            baseline = sets
        results[mode] = dict(guard=cost, **{k: len(v) for k, v in sets.items()},
                             gains=len(sets["intact"] - baseline["intact"]),
                             losses=len(baseline["intact"] - sets["intact"]),
                             clean_losses=len(baseline["clean"] - sets["clean"]))
    return results


def report(audit, editions, pools, inputs, scores):
    if set(inputs) != {(g, r) for g, views in audit.groups.items() for r in views}:
        raise ValueError("incomplete context replay")
    modes = list(next(iter(inputs.values())))
    ambiguous = set()
    for r, groups in audit.requests.items():
        if len({inputs[g, r]["full"] for g in groups}) > 1:
            ambiguous.update(groups)

    def totals(sets, spent):
        return dict(guard=spent, ambiguous_intact=len(sets["intact"] & ambiguous),
                    **{k: len(v) for k, v in sets.items()})

    original = {key: pools[key[1]][0] for key in inputs}
    baseline, cost = measure(audit, editions, original)
    counts = {"joint": totals(baseline, cost)}
    for ranker, table in (("lexical", None), ("ettin", scores)):
        seen = {}
        results = {}
        for mode in modes:
            choices = {}
            for (g, r), texts in inputs.items():
                key = r, texts[mode]
                if key not in seen:
                    seen[key] = pick(r, pools[r], texts[mode], table)
                choices[g, r] = seen[key]
            sets, cost = measure(audit, editions, choices)
            results[mode] = sets
            counts[ranker + "/" + mode] = dict(
                totals(sets, cost),
                gains=len(sets["intact"] - baseline["intact"]),
                losses=len(baseline["intact"] - sets["intact"]),
                clean_losses=len(baseline["clean"] - sets["clean"]))
        for a, b in (("full", "question"), ("objective", "full"), ("state", "objective"),
                     ("state", "swapped")):
            counts[ranker + "/" + a]["vs_" + b] = {
                k: [len(results[a][k] - results[b][k]), len(results[b][k] - results[a][k])]
                for k in ("intact", "clean", "literal")}
    return dict(groups=len(audit.groups), ambiguous=len(ambiguous), views=sum(map(len, audit.groups.values())),
                limits=limits(audit, pools, inputs, baseline), counts=counts,
                lexical_controls=lexical_controls(audit, editions, pools))


async def run(args):
    from .semantic_scores import encoder, predict

    start = time.perf_counter()
    editions = Editions()
    _, audit, _ = await collect(args, observer=editions)
    pools, inputs = prepare(audit, editions)
    prepared = time.perf_counter()
    scores, work, tokens = {}, {}, {}
    model = encoder(args.models / "ettin", gemma=False, token_counts=tokens)
    for mode in next(iter(inputs.values())):
        pairs = pairs_for(mode, inputs, pools)
        fresh = pairs - scores.keys()
        before = time.perf_counter()
        # Dynamic int8 scales can depend on other examples in the same batch.
        scores.update(predict(model, fresh, args.batch_size))
        work[mode] = dict(pairs=len(pairs), fresh=len(fresh), tokens=sum(tokens[p] for p in pairs),
                          fresh_tokens=sum(tokens[p] for p in fresh), seconds=time.perf_counter() - before)
    result = report(audit, editions, pools, inputs, scores)
    result.update(work=work, batch_size=args.batch_size, preparation_seconds=prepared - start,
                  total_seconds=time.perf_counter() - start)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "runner", "models"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--batch-size", type=int, choices=(1, 12), default=1)
    sys.addaudithook(offline)
    asyncio.run(run(parser.parse_args()))
