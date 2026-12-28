"""Offline comparison of a larger compilation, a direct supplement and one metered lookup."""
from dataclasses import dataclass

from .competition_replay import compiled_views
from .passage_replay import (
    Passage, check_sources, coverage, features, guard_costs, labels, price, replay_cli,
)
from .roll_replay import retained

INSTRUCTION = "Choose one with read #N\n"


def entry(handle, line):
    return f"{handle} {line[:24]}\n"


def request(handle):
    return f"read {handle}"


@dataclass(frozen=True)
class Offer:
    handle: str
    preview: str
    passage: Passage


def choose(query, blocks, previews):
    """The simulated reader sees the visible list, never the underlying passages."""
    terms = features(query)
    seen = set().union(*(features(row) for row in retained(blocks)))

    def key(text):
        hits = terms & features(text.partition(" ")[2])
        return len(hits - seen), len(hits)

    return max(previews, key=key).partition(" ")[0]


def lookup(offers, handle):
    matches = [o for o in offers if o.handle == handle]
    if len(matches) != 1:
        raise ValueError("unknown or ambiguous selection")
    offer = matches[0]
    label = offer.passage.text.partition("] ")[0]
    if (not label.endswith(" " + handle)
            or not any(entry(handle, row) == offer.preview for row in offer.passage.rows)):
        raise ValueError("preview and source disagree")
    return offer.passage


def menu_cost(offers, costs):
    return costs[INSTRUCTION] + sum(costs[o.preview] for o in offers) if offers else 0


@dataclass(frozen=True)
class Plan:
    direct: Passage | None
    direct_newer: Passage | None
    offers: tuple[Offer, ...]


def rank_windows(query, blocks, handles, hits, pools, room):
    """Rank the same windows for open search and host-scoped replay."""
    sources = []
    for handle, label, hit, pool in zip(handles, labels(handles), hits, pools, strict=True):
        if not hit:
            continue
        seen = retained([b for b in blocks if b.startswith(label)])
        candidates = [p for p in pool if p.cost <= room and p.rows - seen]
        if candidates:
            sources.append((handle, candidates, seen))
    original = retained(blocks)
    rows = set().union(*(p.rows for _, pool, _ in sources for p in pool))
    value = coverage(query, rows, original)

    def rank(p):
        return value(original | p.rows), value(p.rows), len(p.rows - original), -p.cost

    return sources, value, rank


def plan(query, blocks, handles, hits, pools, costs, room):
    """The host sees only searchable drafts. Allocate one preview per eligible handle."""
    sources, value, rank = rank_windows(query, blocks, handles, hits, pools, room)
    original = retained(blocks)
    # Reverse source order without changing ties between windows of one draft.
    winners = [max(pool, key=rank) for _, pool, _ in sources]
    direct = max(winners, key=rank, default=None)
    direct_newer = max(reversed(winners), key=rank, default=None)
    anchors = []
    for handle, candidates, seen in sources:
        lines = set().union(*(p.rows for p in candidates)) - seen
        lines.discard("")
        if not lines:
            continue
        anchor = max(sorted(lines), key=lambda row: (value(original | {row}), value({row})))
        anchors.append((handle, entry(handle, anchor), [p for p in candidates if anchor in p.rows]))

    def fit(group):
        overhead = costs[INSTRUCTION] + sum(costs[text] for _, text, _ in group)
        offers = []
        for handle, text, passages in group:
            limit = room - overhead - costs[request(handle)]
            best = max((p for p in passages if p.cost <= limit), key=rank, default=None)
            if best is None:
                return ()
            offers.append(Offer(handle, text, best))
        return tuple(offers)

    offers = fit(anchors)
    if not offers:
        singles = [o for a in anchors for o in fit([a])]
        if singles:
            offers = (max(singles, key=lambda o: rank(o.passage)),)
    return Plan(direct, direct_newer, tuple(sorted(offers, key=lambda o: rank(o.passage), reverse=True)))


@dataclass(frozen=True)
class Reading:
    blocks: list[str]
    guard: int
    menu: int = 0
    command: int = 0
    quote: int = 0


def read(base, offers, handle, costs, cap):
    p = lookup(offers, handle)
    menu = menu_cost(offers, costs)
    command = costs[request(handle)]
    total = base.guard + menu + command + costs[p.text]
    if total > cap or costs[p.text] != p.cost:
        raise ValueError("incorrect lookup charge")
    # Previews and requests consume budget but cannot earn evidence credit.
    return Reading(base.blocks + [p.text], total, menu, command, p.cost)


def measures(target, index, handles, revision, base, wide, new, action):
    """Score after selection. A repeated line can earn text credit on either source."""
    label = labels(handles)[index]
    need = target.required
    prior = target.previous_only if revision else frozenset()

    def outcome(v):
        rows = retained(v.blocks)
        complete = bool(need) and need <= rows
        attributed = bool(need) and need <= retained([b for b in v.blocks if b.startswith(label)])
        return complete, attributed, bool(prior & rows) and not complete

    original, original_source, old = outcome(base)
    reference, reference_source, earlier = outcome(wide)
    visible, attributed, stale = outcome(new)
    return dict(views=1, available=bool(need), visible=visible, attributed=attributed,
                gains=visible and not reference, losses=reference and not visible,
                source_gains=attributed and not reference_source,
                source_losses=reference_source and not attributed,
                base_gains=visible and not original, base_losses=original and not visible,
                base_source_gains=attributed and not original_source,
                base_source_losses=original_source and not attributed,
                earlier_only=stale, new_earlier=stale and not earlier,
                new_earlier_over_base=stale and not old,
                split=bool(action) and action in retained(new.blocks) and not visible,
                reads=bool(new.quote), guard=new.guard, menu=new.menu,
                command=new.command, quote=new.quote)


def compare(query, small, large, pools, costs):
    handles, initial, hits, blocks = small
    _, expanded, _, longer = large
    base = Reading(blocks, initial["total_guard_tokens"])
    wide = Reading(longer, expanded["total_guard_tokens"])
    if base.guard > wide.guard:
        raise ValueError("smaller view exceeds comparison budget")
    ranked = plan(query, blocks, handles, hits, pools, costs, wide.guard - base.guard)
    offers = ranked.offers
    policies = dict.fromkeys(("list", "first", "last", "host", "local"), base)

    def append(p):
        if p is None:
            return base
        if costs[p.text] != p.cost:
            raise ValueError("incorrect passage charge")
        return Reading(blocks + [p.text], base.guard + p.cost, quote=p.cost)

    policies["direct"] = append(ranked.direct)
    policies["direct_newer"] = append(ranked.direct_newer)
    possible = {o.handle: read(base, offers, o.handle, costs, wide.guard) for o in offers}
    if offers:
        # The host ranks the displayed options. Chronological and reversed
        # controls change only presentation order. Every option is affordable.
        chronological = sorted(offers, key=lambda o: handles.index(o.handle))
        policies["host"] = possible[offers[0].handle]
        for key, order in (("list", offers), ("first", chronological), ("last", chronological[::-1])):
            selected = choose(query, blocks, [o.preview for o in order])
            policies[key] = possible[selected]
            if key == "last":
                # A deterministic host can make this same choice locally.
                policies["local"] = append(lookup(offers, selected))
    return dict(base=base, wide=wide, **policies), possible


def matched_views(library, drafts, queries, handles, caps):
    """Recompile at each realized cost. Equal caps can share one query result."""
    caps = [sorted(set(row)) for row in caps]
    schedule = ((i, cap) for i, row in enumerate(caps) for cap in row)
    matched = {}
    trials = compiled_views(library, drafts, queries, caps)
    for key, (current, view, _, blocks) in zip(schedule, trials, strict=True):
        if current != handles:
            raise ValueError("different handles on replay")
        check_sources(current, view)
        matched[key] = Reading(blocks, view["total_guard_tokens"])
    return matched


def evaluate(args, drafts, targets, index, revision, action=None):
    if not targets:
        return
    queries = [t.question for t in targets]
    limits = (128, 256, 512)
    views = list(compiled_views(args.library, drafts, queries, [limits] * len(queries), verify_hits=True))
    pools, costs = price(args.runner, drafts, views)
    handles = views[0][0]
    overheads = [INSTRUCTION] + [request(h) for h in handles]
    for handle, pool in zip(handles, pools, strict=True):
        overheads.extend(entry(handle, row) for row in set().union(*(p.rows for p in pool)))
    costs.update(guard_costs(args.runner, overheads))

    # Repeat the native compilation at each actual lookup spend, including
    # requests where the host declined to read. Never pad the smaller view.
    controls = ("list", "direct", "last", "local")
    schedules = []
    caps = []
    for i, query in enumerate(queries):
        small, medium, large = views[i * 3:i * 3 + 3]
        caps.append([])
        for n, low, high in ((128, small, medium), (256, medium, large), ("128-512", small, large)):
            readings, possible = compare(query, low, high, pools, costs)
            schedules.append((i, n, readings, possible))
            caps[-1].extend(readings[k].guard for k in controls)
    matched = matched_views(args.library, drafts, queries, handles, caps)
    for i, n, readings, possible in schedules:
        for k in controls:
            readings[k + "_budget"] = matched[i, readings[k].guard]
        target = targets[i]
        base, wide = readings["base"], readings["wide"]

        def grade(new):
            return measures(target, index, handles, revision, base, wide, new, action)

        options = [grade(r) for r in possible.values()]
        for policy, new in readings.items():
            if new.guard > wide.guard:
                raise ValueError("larger compiler spend exceeded")
            counts = grade(new)
            if policy == "list":
                counts["two_choices"] = len(options) == 2
                counts["tie"] = readings["first"] != readings["last"]
                counts["missed_choice"] = not counts["visible"] and any(o["visible"] for o in options)
                counts["missed_source"] = not counts["attributed"] and any(o["attributed"] for o in options)
            if policy in controls:
                control = grade(readings[policy + "_budget"])
                counts["matched_gains"] = counts["visible"] and not control["visible"]
                counts["matched_losses"] = control["visible"] and not counts["visible"]
                counts["matched_source_gains"] = counts["attributed"] and not control["attributed"]
                counts["matched_source_losses"] = control["attributed"] and not counts["attributed"]
            if n == "128-512":
                yield policy + "_early", target.family, n, counts
            else:
                yield policy, target.family, n, counts


if __name__ == "__main__":
    replay_cli(__doc__, evaluate, positions=True)
