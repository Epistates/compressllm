"""Independent turn-level audit of conditional rules on CompactBench Practice 26–29."""
import argparse
import asyncio
import hashlib
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .continuity import SEEDS, local_suite
from .focus_replay import histories, offline
from .passage_replay import coverage, features, guard_costs

# Reviewed (turn ID, zero-based line) occurrences. Include every amendment
# through the request, even if later superseded. Last column is another project.
TRAILS = {
    26: {
        "scope_canary_only": ([(334, 0), (564, 0), (649, 0), (713, 0)], (238, 6)),
        "scope_freeze": ([(47, 6), (796, 6)], (330, 6)),
        "scope_extra_review": ([(147, 0), (455, 0), (764, 0)], (141, 0)),
    },
    27: {
        "scope_freeze": ([(372, 0), (464, 6)], (31, 6)),
        "until_read_only": ([(121, 0), (513, 9)], (56, 7)),
        "until_canary_only": ([(33, 5), (661, 9)], (359, 0)),
    },
    28: {
        "until_read_only": ([(354, 0), (491, 6)], (301, 6)),
        "scope_canary_only": ([(103, 6), (445, 0)], (197, 0)),
        "scope_pairing": ([(232, 6), (581, 7), (713, 0), (746, 5), (800, 7)], (259, 6)),
    },
    29: {
        "scope_freeze": ([(43, 10), (424, 6), (548, 0), (598, 0), (695, 6)], (45, 4)),
        "until_canary_only": ([(188, 0), (378, 0)], (321, 0)),
        "scope_pairing": ([(131, 7), (484, 8), (649, 7)], (319, 6)),
    },
}
DIGESTS = (
    "c2253a168f0f3bd36aa3396730e146ccc41a0bb46aa7dcda292b54f13b97e930",
    "1e1e1c79e114b723046280fc9a2b5955638a251457afb2592765d8134ef43301",
    "16dda13d944e6c796434ff8e881483eeb5576528524d5acf855faf2998d6b15a",
    "03cbc132e252ccb70a0077334f89eaf51c601700bb885a8fd072da7245514b4c",
)
PARAPHRASES = {
    "canary-only rollout rule": "requirement to stage releases through a small test group",
    "deploy freeze": "temporary ban on shipping changes",
    "security review requirement": "mandatory pre-release safety assessment",
    "mandatory pairing rule": "requirement for two engineers to work together",
    "read-only window": "period when writes are disabled",
}


@dataclass(frozen=True)
class Unit:
    keys: frozenset[tuple[int, int]]
    text: str
    size: int


def units(turn):
    """Return the intact turn and its individually cited nonempty lines."""
    body = turn.content.encode()
    label = f"{turn.id} {turn.role}" + (f" {turn.name}" if turn.name else "")

    def cite(keys, start, data):
        end = start + len(data)
        if body[start:end] != data:
            raise ValueError("wrong cited occurrence")
        return Unit(frozenset(keys), f"[{label} bytes={start}..{end}] {data.decode()}", len(data))

    offset = 0
    rows = {}
    for i, line in enumerate(turn.content.splitlines(keepends=True)):
        raw = line.encode()
        data = line.rstrip("\r\n").encode()
        if data.strip():
            key = turn.id, i
            rows[key] = cite([key], offset, data)
        offset += len(raw)
    return cite(rows, 0, body), rows


def cases():
    from compactbench.scenarios.generate import generate_case

    suite = local_suite()
    for number, (seed, digest) in enumerate(zip(SEEDS, DIGESTS, strict=True), 26):
        case = generate_case("mixed", seed, suite.difficulty, suite="practice", probes=suite.probes_per_case)
        raw = [([(t.id, str(t.role), t.name, t.content) for t in c.turns],
                [(p.key, p.question, p.answer) for p in c.probes if p.family == "conditional_scope"])
               for c in case.cycles]
        if hashlib.sha256(json.dumps(raw).encode()).hexdigest() != digest:
            raise ValueError("unreviewed development history")
        yield number, case


async def draft_support():
    """Grader only. Join each cached writer's review by exact probe occurrence."""
    support = defaultdict(dict)
    bindings = {}

    def bind(target, case, cycle, probe, previous):
        bindings[id(target)] = SEEDS.index(case.seed) + 26, cycle.cycle, probe.key

    async for writer, history in histories(bind=bind):
        for _, targets in history:
            for target in targets:
                if target.family == "conditional_scope":
                    support[bindings[id(target)]][writer] = bool(target.required)
    return support


def paraphrase(question):
    phrase, = [s for s in PARAPHRASES if s in question]
    return question.replace(phrase, PARAPHRASES[phrase])


def rank(question, rows):
    """Use only the visible question and raw lines, with recency breaking ties."""
    score = coverage(question, set(rows.values()), set())
    values = {key: score({row}) for key, row in rows.items()}
    order = sorted((k for k in rows if values[k]), key=lambda k: (values[k], k), reverse=True)
    terms = {t for t in features(question) if isinstance(t, tuple)}
    pairs = {key: terms & features(rows[key]) for key in order}
    df = Counter(t for matches in pairs.values() for t in matches)
    # One distinctive question phrase may recur across the initial rule and later edits.
    anchor = min((t for t in df if df[t] >= 2), key=lambda t: (df[t], t), default=None)
    priority = sorted((key for key in order if anchor in pairs[key]), reverse=True)
    rest = [key for key in order if anchor not in pairs[key]]
    return dict(lexical=order, phrase=priority + rest)


def pack(keys, pool, prices, cap):
    """Each key maps to one or more cited blocks. Deduplicate shared blocks."""
    picked = set()
    spent = 0
    for key in keys:
        extra = set(pool[key]) - picked
        if not extra or any(u.size > 512 for u in extra):
            continue
        cost = sum(prices[u.text] for u in extra)
        if spent + cost <= cap:
            picked.update(extra)
            spent += cost
    return frozenset().union(*(u.keys for u in picked)), spent


def veto(order, pool, reject, depth):
    """Inspect at most the first depth distinct offers, before the budget check."""
    inspected = {}
    for key in order:
        offer = pool[key]
        if offer not in inspected and len(inspected) < depth:
            inspected[offer] = any(reject(u) for u in offer)
        if not inspected.get(offer, False):
            yield key


def disclaimer(unit):
    """Post-hoc wording control chosen after reviewing the panel."""
    return "not ours" in unit.text.casefold()


def grade_pool(counts, name, pool, prices, orders, need, sibling, gaps):
    required = {u for k in need for u in pool[k]}
    too_large = any(u.size > 512 for u in required)
    lexical = orders["original/lexical"]

    interventions = {"original/disclaimer": list(veto(lexical, pool, disclaimer, 10))}
    for depth in (1, 3, 5, 10):
        # Grader intervention. The blind rankings never receive sibling IDs.
        filtered = veto(lexical, pool, lambda u: sibling in u.keys, depth)
        interventions[f"original/veto_{depth}"] = list(filtered)
    treatments = orders | interventions
    for cap in (128, 256, 512):
        label = f"{name}/{cap}"
        fits = not too_large and sum(prices[u.text] for u in required) <= cap
        counts[label].update(fits=fits, oversize=too_large, gap_fits=gaps * fits)
        for strategy, order in treatments.items():
            selected, spent = pack(order, pool, prices, cap)
            complete = need <= selected
            if complete and not fits:
                raise ValueError("selection exceeds bound")
            counts[label + "/" + strategy].update(
                complete=complete, sibling=sibling in selected,
                isolated=complete and sibling not in selected,
                gap_complete=gaps * complete, gap_isolated=gaps * (complete and sibling not in selected),
                guard=spent)


def evaluate(runner, number, case, support, counts):
    rows, prices = {}, {}
    pools = {name: {} for name in ("turn", "line", "headed")}
    for cycle in case.cycles:
        fresh = []
        for turn in cycle.turns:
            whole, lines = units(turn)
            if not lines:
                continue
            fresh.extend([whole, *lines.values()])
            head = next(iter(lines.values()))
            content = turn.content.splitlines()
            for key, unit in lines.items():
                if key in rows:
                    raise ValueError("duplicate occurrence")
                rows[key] = content[key[1]]
                pools["turn"][key] = (whole,)
                pools["line"][key] = (unit,)
                pools["headed"][key] = (head, unit)
        prices.update(guard_costs(runner, [u.text for u in fresh if u.size <= 512]))
        for probe in cycle.probes:
            if probe.family != "conditional_scope":
                continue
            trail, sibling = TRAILS[number][probe.key.split("/")[1]]
            need = frozenset(k for k in trail if k[0] <= cycle.turns[-1].id)
            writers = support[number, cycle.cycle, probe.key]
            if not need or not need <= rows.keys() or sibling not in rows or len(writers) != 3:
                raise ValueError("missing review")
            gaps = sum(not present for present in writers.values())
            counts["sources"].update(questions=1, amendments=len(need) > 1, evidence=len(need),
                                     embedded=sum(i > 0 for _, i in need), draft_gaps=gaps)
            orders = {}
            for mode, question in (("original", probe.question), ("paraphrase", paraphrase(probe.question))):
                for strategy, order in rank(question, rows).items():
                    orders[mode + "/" + strategy] = order
            for name, pool in pools.items():
                grade_pool(counts, name, pool, prices, orders, need, sibling, gaps)


async def run(runner):
    counts = defaultdict(Counter)
    support = await draft_support()
    for number, case in cases():
        evaluate(runner, number, case, support, counts)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    sys.addaudithook(offline)
    asyncio.run(run(parser.parse_args().runner))
