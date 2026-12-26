"""Compare passage generation with blind selection at each compiled view's actual guard cost."""
import argparse
import asyncio
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from .competition_replay import (
    LIMITS, cases, changes, compiled_views, reversals, score,
)
from .focus_replay import BINDINGS, histories, offline
from .roll_replay import retained


@dataclass(frozen=True)
class Passage:
    text: str
    cost: int
    rows: frozenset[str]


def spans(draft):
    """Charge original line endings against 512 bytes before trimming the outer whitespace."""
    lines = draft.splitlines(keepends=True)
    sizes = [len(line.encode()) for line in lines]
    offset = 0
    for i, line in enumerate(lines):
        start = offset + sizes[i] - len(line.lstrip().encode())
        offset += sizes[i]
        if not line.strip():
            continue
        size = 0
        for j in range(i, len(lines)):
            size += sizes[j]
            if size > 512:
                break
            if lines[j].strip():
                yield start, "".join(lines[i:j + 1]).strip()


def intervals(draft, label):
    for _, body in spans(draft):
        yield label + body


def fallback_prefix(text):
    # This fixture rolls each draft separately, with one summary per source.
    # Keep the header and all completed rows of a clipped fallback together.
    if not text.endswith("..."):
        return text
    prefix = text.rpartition("\n")[0]
    return prefix + "\n..." if "\n" in prefix else ""


def labels(handles):
    # Two successive assistant turns. Rolls allocate separate summary handles.
    return [f"[past Assistant turn {i} {h}] " for i, h in enumerate(handles, 1)]


def check_sources(handles, view):
    """Only the two main-branch sources in this replay can earn direct attribution."""
    expected = dict(zip(labels(handles), handles, strict=True))
    for level in range(1, 4):
        for block in view[f"history_l{level}"]:
            text = block["text"]
            if not text.startswith("[past Assistant turn "):
                if block.get("source_handle") and not text.startswith("[newer match omitted,"):
                    raise ValueError("unrecognized source block")
                continue
            handle = expected.get(text.partition("] ")[0] + "] ")
            if not handle or block.get("source_handle") != {"branch": 0, "seq": int(handle[1:])}:
                raise ValueError("source handle disagrees with rendered label")


def guard_costs(runner, blocks):
    batch = list(dict.fromkeys(blocks))
    values = json.loads(subprocess.check_output([runner], input=json.dumps(batch).encode()))
    return dict(zip(batch, values, strict=True))


def price(runner, drafts, views):
    """Use the same uncalibrated heuristic guard, including rendered source labels."""
    handles = views[0][0]
    for current, view, _, _ in views:
        if current != handles:
            raise ValueError("inconsistent handles across views")
        check_sources(handles, view)
    sources = zip(drafts, labels(handles), strict=True)
    texts = [dict.fromkeys(intervals(draft, label)) if any(v[2][i] for v in views) else {}
             for i, (draft, label) in enumerate(sources)]
    originals = [b for _, v, _, _ in views for i in range(4) for b in v[f"history_l{i}"]]
    batch = [s for b in originals for s in (b["text"], fallback_prefix(b["text"]))]
    costs = guard_costs(runner, batch + [s for group in texts for s in group])
    if any(costs[b["text"]] != b["guard_tokens"] for b in originals):
        raise ValueError("native block costs differ from the baseline")
    pools = [[Passage(s, costs[s], frozenset(retained([s]))) for s in group] for group in texts]
    return pools, costs


def features(text):
    words = re.findall(r"[^\W_]+", text.casefold())
    return set(words) | set(zip(words, words[1:]))


def shortlist(pool, room, value):
    # Two windows per scale. Seek new matches after the strongest window,
    # then cover new lines even if they use different words from the query.
    choices = []
    for cap in (room, room // 2):
        covered = frozenset()
        def key(p):
            return value(covered | p.rows), len(p.rows - covered), -p.cost

        for _ in range(2):
            pick = max((p for p in pool if p.cost <= cap and p.rows - covered), key=key, default=None)
            if pick is None:
                break
            covered |= pick.rows
            if pick not in choices:
                choices.append(pick)
    return choices


def keeps_quotes(original, proposal):
    """Require exact text on its original handle, even for duplicate rows."""
    for block in original:
        if not block.startswith("[past Assistant turn "):
            continue
        header, _, quote = block.partition("] ")
        if not any(
            b.startswith(header + "] ") and f"\n{quote}\n" in "\n" + b.partition("] ")[2] + "\n"
            for b in proposal
        ):
            return False
    return True


def coverage(query, rows, original):
    """Distinct query words and adjacent pairs, weighted by inverse row frequency."""
    terms = features(query)
    matched = {row: features(row) & terms for row in rows | original}
    df = Counter(term for row in rows for term in matched[row])
    weights = {t: (2 if isinstance(t, tuple) else 1) * (len(rows) + 1) // (df[t] + 1)
               for t in terms}

    def value(lines):
        return sum(weights[t] for t in set().union(*(matched[line] for line in lines)))

    return value


def propose(query, view, hits, blocks, pools, costs):
    """No target source, question family, expected evidence or revision labels."""
    base = view["total_guard_tokens"]
    fixed = view["history_l0"][0]["guard_tokens"]
    room = base - fixed
    if (view["system_l_pin"] or view["ephemeral_post_turn_tail"]
            or sum(b["guard_tokens"] for i in range(1, 4) for b in view[f"history_l{i}"]) != room):
        raise ValueError("unexpected competition fixture")
    original = frozenset(retained(blocks))
    # Keep the entire compiled view on existing revision warnings or counted reversals.
    plans = dict(single=None, blind=None, anchored=None, preserve=None, extend=None)
    options = {k: [] for k in plans}
    if any(b.startswith("[newer match omitted,") or "\n[repeats counted " in b for b in blocks):
        return [], options, plans
    eligible = [[p for p in pool if p.cost <= room] if hit else []
                for hit, pool in zip(hits, pools, strict=True)]
    all_passages = eligible[0] + eligible[1]
    rows = set().union(*(p.rows for p in all_passages))
    value = coverage(query, rows, original)
    left, right = [shortlist(pool, room, value) for pool in eligible]
    menu = [(p,) for p in left + right]
    menu.extend((a, b) for a, b in product(left, right) if a.cost + b.cost <= room)
    ranked = [b for b in blocks if b.startswith("[past Assistant turn ")]
    prefixes = [fallback_prefix(b) for b in blocks if b not in ranked]
    prefixes = [s for s in prefixes if s]
    kept_cost = sum(costs[s] for s in prefixes)
    kept_rows = retained(prefixes) - {"..."}
    # Retain the original on a tie and for every ineligible proposal.
    keys = dict.fromkeys(plans, (value(original), 0, 0))

    def consider(policy, lines, cost, texts):
        if cost > base:
            return
        # A protected extension can add useful context without introducing
        # a new query word. Destructive swaps require a strict score gain.
        utility = len(lines - original) if policy in ("extend", "preserve") else -len(original - lines)
        key = value(lines), utility, -cost
        options[policy].append((lines, texts))
        if key > keys[policy]:
            plans[policy] = cost, hits, texts
            keys[policy] = key

    for proposal in menu:
        lines = frozenset().union(*(p.rows for p in proposal))
        cost = fixed + sum(p.cost for p in proposal)
        texts = [p.text for p in proposal]
        if len(texts) == 1:
            consider("single", lines, cost, texts)
        consider("blind", lines, cost, texts)
        if keeps_quotes(ranked, texts):
            consider("anchored", lines, cost, texts)
            consider("preserve", lines | kept_rows, cost + kept_cost, prefixes + texts)
    # Select *after* reserving space for existing evidence. Allow one
    # insertion or contiguous extension, keeping the other source intact.
    for pool in eligible:
        if not pool:
            continue
        header = pool[0].text.partition("] ")[0]
        slot = next((i for i, b in enumerate(ranked) if b.startswith(header + "] ")), len(ranked))
        other = ranked[:slot] + ranked[slot + 1:]
        unchanged = retained(other) | kept_rows
        overhead = fixed + kept_cost + sum(costs[b] for b in other)
        for p in pool:
            if overhead + p.cost > base:
                continue
            texts = other[:slot] + [p.text] + other[slot:]
            if keeps_quotes(ranked, texts):
                consider("extend", p.rows | unchanged,
                         overhead + p.cost, prefixes + texts)
    return all_passages, options, plans


def evaluate(args, drafts, targets, index, revision, action=None):
    queries = [t.question for t in targets]
    views = list(compiled_views(args.library, drafts, queries, [LIMITS] * len(targets)))
    if not views:
        return
    pools, costs = price(args.runner, drafts, views)
    schedule = ((t, n) for t in targets for n in LIMITS)
    for (t, n), (handles, view, hits, blocks) in zip(schedule, views, strict=True):
        old = (view["total_guard_tokens"], hits, blocks)
        passages, options, plans = propose(t.question, view, hits, blocks, pools, costs)
        # Only now can the grader see the reviewed target rows and the intended source.
        label = labels(handles)[index]

        def attributed(texts):
            return bool(t.required) and t.required <= retained([b for b in texts if b.startswith(label)])

        previous_attributed = attributed(blocks)
        single = plans["single"] or old
        single_hit = bool(t.required) and t.required <= retained(single[2])
        for policy, plan in plans.items():
            menu = options[policy]
            new = plan or old
            counts = score(t, index, old, new, revision, targets)
            if new[0] != view["history_l0"][0]["guard_tokens"] + sum(costs[b] for b in new[2]):
                raise ValueError("incorrect proposal charge")
            counts["changed"] = plan is not None
            current_attributed = attributed(new[2])
            counts["previous_attributed"] = previous_attributed
            counts["attributed"] = current_attributed
            counts["attributed_gain"] = counts["gains"] and current_attributed
            counts["lost_attribution"] = previous_attributed and not current_attributed
            if policy == "blind":
                counts["gains_over_single"] = counts["visible"] and not single_hit
                counts["losses_to_single"] = single_hit and not counts["visible"]
            counts["dropped_quote"] = not keeps_quotes(blocks, new[2])
            counts["alternatives"] = len(menu)
            missed = counts["available"] and not counts["previous"]
            counts["any_interval_gain"] = missed and any(t.required <= p.rows for p in passages)
            counts["menu_gain"] = missed and any(t.required <= rows for rows, _ in menu)
            counts["attributed_menu_gain"] = missed and any(attributed(texts) for _, texts in menu)
            if counts["menu_gain"]:
                gap = next(x for x in ("source", "excerpt", "allocation") if counts.get(f"previous_{x}_miss"))
                counts[f"menu_{gap}"] = 1
            if action:
                counts["split"] = action in retained(new[2]) and not counts["visible"]
            yield policy, t.family, n, counts


def position_pairs(first, last):
    """Pair the same requests after swapping the two unrelated sources."""
    for a, b in zip(first, last, strict=True):
        if a[:3] != b[:3] or a[3]["available"] != b[3]["available"]:
            raise ValueError("misaligned position control")
        stats = dict(pairs=1, available=a[3]["available"])
        for key in ("visible", "attributed"):
            left, right = a[3][key], b[3][key]
            stats["both_" + key] = left and right
            stats["one_" + key] = left != right
        yield a[0], stats


async def run(args, evaluator=evaluate, *, positions=False):
    sys.path.insert(0, str(BINDINGS))
    groups = defaultdict(list)
    async for name, history in histories():
        groups[name].append(history)
    totals = defaultdict(Counter)
    for group in groups.values():
        for i, history in enumerate(group):
            first = None
            for kind, drafts, index, targets in cases(history, group[(i + 1) % len(group)]):
                results = list(evaluator(args, drafts, targets, index, kind == "revision"))
                for policy, family, n, counts in results:
                    for key in ("all", str(n), kind, family):
                        totals[f"{policy}/{key}"].update(counts)
                if positions and kind == "first":
                    first = drafts, targets, results
                if positions and kind == "last":
                    if first is None or first[:2] != (drafts[::-1], targets):
                        raise ValueError("expected the same drafts and questions in reverse order")
                    for policy, counts in position_pairs(first[2], results):
                        totals[f"{policy}/positions"].update(counts)
                    first = None
    for _, drafts, t, action in reversals():
        for policy, _, _, counts in evaluator(args, drafts, [t], 1, True, action):
            totals[f"{policy}/reversal"].update(counts)
    for kind, drafts, index, t in changes():
        for policy, _, _, counts in evaluator(args, drafts, [t], index, True):
            totals[f"{policy}/change/{kind}"].update(counts)
    print(json.dumps(totals, indent=2, sort_keys=True))


def replay_cli(description, evaluator, *, positions=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--runner", required=True, type=Path)
    sys.addaudithook(offline)
    asyncio.run(run(parser.parse_args(), evaluator, positions=positions))


if __name__ == "__main__":
    replay_cli(__doc__, evaluate)
