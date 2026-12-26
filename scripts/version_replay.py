"""Offline, paired current and historical lookups with host-supplied version order."""
import argparse
import asyncio
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .competition_replay import indexed_views, offline_session
from .focus_replay import BINDINGS, histories, offline
from .joint_bound import Demand, JointBound, Request
from .lineage_replay import checkout, deliver, resolve, write
from .passage_replay import Passage, labels, price
from .read_replay import Reading, matched_views, rank_windows
from .revision_quotes import CitedReading, choose, joint_choice, minimum_refill, price_quotes
from .roll_replay import retained

LIMITS = (128, 256, 512)


@dataclass(frozen=True)
class RoutedReading(Reading):
    source: str | None = None


@dataclass(frozen=True)
class Versions:
    """Host document order. Ingestion order can differ from document order."""
    previous: str
    current: str

    def resolve(self, handles, edition):
        if len(handles) != 2 or self.previous == self.current or {self.previous, self.current} != set(handles):
            raise ValueError("invalid version handles")
        return {"previous": self.previous, "current": self.current}[edition]


@dataclass(frozen=True)
class Alternatives:
    wide: Reading
    direct: Reading
    append: dict[str, Reading]
    isolated: dict[str, Reading]
    native: dict[str, Reading]
    anchored: dict[str, Reading]
    windows: dict[str, list[Passage]]


def choices(query, small, large, pools, costs):
    """Generate the alternatives without any review data or version hints."""
    handles, view, hits, blocks = small
    _, expanded, _, longer = large
    base = Reading(blocks, view["total_guard_tokens"])
    wide = Reading(longer, expanded["total_guard_tokens"])
    fixed = view["history_l0"][0]["guard_tokens"]
    if (base.guard > wide.guard or view["system_l_pin"] or view["ephemeral_post_turn_tail"]
            or fixed + sum(costs[b] for b in blocks) != base.guard):
        raise ValueError("unexpected base view")
    sources, _, rank = rank_windows(query, blocks, handles, hits, pools, wide.guard - base.guard)
    winners = {h: max(pool, key=rank) for h, pool, _ in sources}

    def quote(start, passage):
        if passage is None:
            return start
        total = start.guard + costs[passage.text]
        if total > wide.guard or passage.cost != costs[passage.text]:
            raise ValueError("incorrect quote charge")
        return Reading(start.blocks + [passage.text], total, quote=passage.cost)

    direct = quote(base, max(winners.values(), key=rank, default=None))
    append = {h: quote(base, winners.get(h)) for h in handles}
    # Rebuild only the archive portion. A source without a search hit
    # gets no quote. The complete latest user turn remains fixed.
    isolated, native, anchored, windows = {}, {}, {}, {}
    empty = Reading([], fixed)
    for handle, label, hit, pool in zip(handles, labels(handles), hits, pools, strict=True):
        scoped, _, score = rank_windows(query, [], [handle], [hit], [pool], wide.guard - fixed)
        options = scoped[0][1] if scoped else []
        windows[handle] = options
        best = max(options, key=score, default=None)
        isolated[handle] = quote(empty, best)
        # Keep the native excerpt whole when affordable. Only its containing
        # intervals can then compete to add detail without dropping qualifiers.
        initial = None
        if hit:
            text = label + hit.strip()
            if text not in costs:
                raise ValueError("search hit is not a labeled whole-line interval")
            initial = next((p for p in options if p.text == text), None)
        native[handle] = quote(empty, initial)
        if initial:
            snippet = "\n" + hit.strip() + "\n"
            extensions = (p for p in options if snippet in "\n" + p.text[len(label):] + "\n")
            best = max(extensions, key=score)
        anchored[handle] = quote(empty, best)
    return Alternatives(wide, direct, append, isolated, native, anchored, windows)


def route(options, handles, edition, versions):
    arrival = Versions(*handles).resolve(handles, edition)
    if versions is None:
        selected = None
        # Unrelated sources are deliberately mislabeled as successive drafts.
        wrong = arrival
    else:
        selected = versions.resolve(handles, edition)
        wrong = next(h for h in handles if h != selected)
    return {
        "wide": options.wide,
        "direct": options.direct,
        "arrival": options.append[arrival],
        "linked": options.append.get(selected, options.direct),
        "isolated": options.isolated.get(selected, options.direct),
        "native": options.native.get(selected, options.direct),
        "anchored": options.anchored.get(selected, options.direct),
        "wrong_link": options.append[wrong],
        "wrong_isolated": options.isolated[wrong],
    }


def trial(args, drafts, queries, reverse, linked):
    """Both requests share the identical question, drafts and candidate windows."""
    with offline_session(args.library) as call:
        paths = ("draft", "draft" if linked else "other")
        sources = [(write(call, path, body), body) for path, body in zip(paths, drafts, strict=True)]
        permitted = {rev for rev, _ in sources if rev.path == "draft"}
        expected = {"previous": sources[0], "current": sources[1 if linked else 0]}
        if reverse:
            sources.reverse()
            drafts = drafts[::-1]
        receipts = deliver(call, sources)
        handles = list(receipts)
        views = list(indexed_views(call, handles, drafts, queries, [LIMITS] * len(queries), verify_hits=True))
        head = call("commit_head")
        resolved = resolve(call, head, "draft", handles, receipts)
        other = resolve(call, head, "other", handles, receipts).get("current", {}).get("checked")
        documents = checkout(call, head, "draft", permitted)
    headers = dict(zip(handles, labels(handles), strict=True))
    quotes = price_quotes(args.runner, documents)
    pools, costs = price(args.runner, drafts, views)
    chronological = handles[::-1] if reverse else handles
    versions = Versions(*chronological) if linked else None
    editions = ("previous", "current") if linked else ("current",)
    remaining = [[] for _ in queries]
    runs = {}
    for i, question in enumerate(queries):
        for j, limit in enumerate(LIMITS[:-1]):
            at = i * len(LIMITS) + j
            options = choices(question, views[at], views[at + 1], pools, costs)
            blank = Reading([], views[at][1]["history_l0"][0]["guard_tokens"])
            for edition in editions:
                results = route(options, handles, edition, versions)
                for policy in ("checked", "content", "agreement"):
                    handle = resolved.get(edition, {}).get(policy)
                    view = options.isolated[handle] if handle is not None else blank
                    results[policy] = RoutedReading(view.blocks, view.guard, quote=view.quote, source=handle)
                cited = choose(question, quotes.get(edition, ()), blank.guard, options.wide.guard)
                cited.verify(expected[edition])
                results["revision"] = cited
                handle = resolved.get(edition, {}).get("checked")
                gated = handle is not None and views[at][2][handles.index(handle)]
                results["revision_gated"] = cited if gated else CitedReading([], blank.guard)
                preserved = cited.preserve(options.wide, costs, headers.get(handle), headers.get(other))
                preserved.verify(expected[edition])
                results["revision_preserve"] = preserved
                for policy, protect in (("revision_joint", False), ("revision_guarded", True)):
                    joint = joint_choice(question, cited, options.wide.guard, preserved.prior,
                                         preserved.independent, protect=protect)
                    joint.verify(expected[edition])
                    results[policy] = joint
                if cited.selected:
                    remaining[i].append(options.wide.guard - cited.quote)
                runs[i, limit, edition] = results, options.windows
    contexts = matched_views(args.library, drafts, queries, handles, remaining)
    caps = [[] for _ in queries]
    for (i, _, edition), (results, _) in runs.items():
        cited, cap = results["revision"], results["wide"].guard
        refill = cited.refill(contexts[i, cap - cited.quote], cap) if cited.selected else cited
        refill.verify(expected[edition])
        results["revision_refill"] = refill
        caps[i].extend(r.guard for r in results.values())
    controls = matched_views(args.library, drafts, queries, handles, caps)
    for (i, limit, edition), (results, windows) in runs.items():
        yield i, limit, edition, handles, results, controls, windows


def grade(reading, label, need, opposing):
    """Only the requested handle or its verified revision quote earns primary credit."""
    if isinstance(reading, CitedReading):
        quoted = reading.selected.rows if reading.selected else frozenset()
        visible = quoted | retained(reading.blocks[:-1])
        if reading.extra:
            visible |= reading.extra.rows
    else:
        quoted = retained([b for b in reading.blocks if b.startswith(label)])
        visible = retained(reading.blocks)
    hit = bool(need) and need <= quoted
    conflict = bool(opposing & visible)
    return dict(hit=hit, conflict=conflict, clean=hit and not conflict, opposite_only=conflict and not hit)


def displacement(reading, wide, requested, neighbor, others, adjacent):
    """Grader only. Count distinct complete support sets on their own sources."""
    counts = {}
    for prefix, label, sets in (("other", requested, others), ("neighbor", neighbor, adjacent)):
        before = retained([b for b in wide.blocks if b.startswith(label)])
        after = retained([b for b in reading.blocks if b.startswith(label)])
        if label == requested and isinstance(reading, CitedReading) and reading.selected:
            after.update(reading.selected.rows)
            if reading.extra:
                after.update(reading.extra.rows)
        counts[prefix + "_wide"] = sum(s <= before for s in sets)
        counts[prefix + "_lost"] = sum(s <= before and not s <= after for s in sets)
        counts[prefix + "_added"] = sum(s <= after and not s <= before for s in sets)
    return counts


def required_rows(wide, label, sets):
    visible = retained([b for b in wide.blocks if b.startswith(label)])
    return set().union(*(s for s in sets if s <= visible))


def experiments(args, drafts, targets, linked, neighbor=(), *, audit=None, observer=None):
    if not targets:
        return
    queries = [t.question for t in targets]
    # No target handle or review key enters either trial.
    forward, backward = (trial(args, drafts, queries, reverse, linked) for reverse in (False, True))
    bundles = defaultdict(list)
    batch = object()
    for pair in zip(forward, backward, strict=True):
        if pair[0][:3] != pair[1][:3]:
            raise ValueError("unpaired requests")
        i, limit, edition = pair[0][:3]
        target = targets[i]
        earlier = target.previous_required
        available = bool(target.required) and (not linked or bool(earlier))
        changed = linked and available and bool(target.previous_only)
        historical = edition == "previous"
        need = earlier if historical else target.required
        others = {t.previous_required if historical else t.required for t in targets} - {need, frozenset(), None}
        adjacent = {t.required for t in neighbor if t.required}
        opposing = set()
        if changed:
            opposing = (target.required - {s.strip() for s in drafts[0].splitlines()} if historical
                        else target.previous_only)
        category = "unrelated" if not linked else "changed" if changed else "revision_rest"
        # The unrelated panel always asks about the first original draft.
        requested = 1 if linked and edition == "current" else 0
        for reverse, (_, _, _, handles, results, controls, windows) in enumerate(pair):
            index = 1 - requested if reverse else requested
            label = labels(handles)[index]
            pool = windows[handles[index]]
            for policy, reading in results.items():
                eligible = reading.eligible if isinstance(reading, CitedReading) else pool
                possible = bool(need) and any(need <= p.rows for p in eligible)
                control = controls[i, reading.guard]
                a = grade(reading, label, need, opposing)
                b = grade(control, label, need, opposing)
                counts = dict(views=1, available=bool(need), guard=reading.guard,
                              control_guard=control.guard, no_quote=not reading.blocks, **a,
                              possible=possible, matched=b["hit"], gains=a["hit"] and not b["hit"],
                              losses=b["hit"] and not a["hit"])
                if isinstance(reading, RoutedReading):
                    counts.update(abstain=reading.source is None,
                                  wrong_source=reading.source is not None and reading.source != handles[index])
                if isinstance(reading, CitedReading) or policy == "checked":
                    counts.update(displacement(reading, results["wide"], label, labels(handles)[1 - index],
                                               others, adjacent))
                    counts["intact"] = a["clean"] and not (counts["other_lost"] or counts["neighbor_lost"])
                if isinstance(reading, CitedReading):
                    quotes = [w for w in (reading.selected, reading.extra) if w]
                    counts.update(citation=sum(w.cost - w.body_cost for w in quotes),
                                  quote_guard=sum(w.cost for w in quotes), extra=bool(reading.extra))
                if policy == "revision_preserve":
                    wide = results["wide"]
                    primary = results["revision"]
                    required = required_rows(wide, label, others)
                    nearby = required_rows(wide, labels(handles)[1 - index], adjacent)
                    cost = None
                    if grade(primary, label, need, opposing)["clean"]:
                        cost = minimum_refill(reading, required, nearby, opposing)
                    counts.update(coverable=cost is not None,
                                  affordable=cost is not None and primary.guard + cost <= wide.guard)
                    if counts["intact"] and not counts["affordable"]:
                        raise ValueError("observed preservation exceeds grader bound")
                    if audit is not None and available:
                        room = wide.guard - (primary.guard - primary.quote)
                        request = Request(queries[i], edition, room, reading.prior,
                                          reading.eligible, reading.independent)
                        demand = Demand(need, frozenset(required), frozenset(nearby), frozenset(opposing))
                        outputs = tuple(tuple(results[name].blocks) for name in
                                        ("revision_preserve", "revision_joint", "revision_guarded"))
                        audit.check_outputs(request, outputs)
                        audit.add((batch, i, limit), category, request, demand, counts["intact"],
                                  clean=counts["clean"])
                        if observer is not None:
                            observer.record((batch, i, limit), request, target, historical)
                bundles[policy, category, i, limit, available].append(dict(counts, matched_clean=b["clean"]))
                for key in (category, f"{category}/{edition}", f"{category}/{limit}"):
                    yield f"{policy}/{key}", counts
    for (policy, category, i, limit, available), rows in bundles.items():
        if len(rows) != (4 if linked else 2):
            raise ValueError("missing order or edition")

        hit = all(r["hit"] for r in rows)
        matched = all(r["matched"] for r in rows)
        counts = dict(groups=1, available=available, possible=all(r["possible"] for r in rows),
                      hit=hit, matched=matched, clean=all(r["clean"] for r in rows),
                      matched_clean=all(r["matched_clean"] for r in rows),
                      gains=hit and not matched, losses=matched and not hit)
        if "intact" in rows[0]:
            counts["intact"] = all(r["intact"] for r in rows)
        if "affordable" in rows[0]:
            for key in ("affordable", "coverable"):
                counts[key] = all(r[key] for r in rows)
        if policy.startswith("revision"):
            archive = bundles["checked", category, i, limit, available]
            previous = all(r["hit"] for r in archive)
            counts.update(archive_gains=hit and not previous, archive_losses=previous and not hit)
        if policy in ("revision_joint", "revision_guarded"):
            original = bundles["revision_preserve", category, i, limit, available]
            for metric in ("clean", "intact"):
                before = all(r[metric] for r in original)
                counts[metric + "_gains"] = counts[metric] and not before
                counts[metric + "_losses"] = before and not counts[metric]
        for key in (category, f"{category}/{limit}"):
            yield f"{policy}/{key}/joint", counts


async def collect(args, *, observer=None):
    sys.path.insert(0, str(BINDINGS))
    groups = defaultdict(list)
    async for name, history in histories(bind=observer.bind if observer is not None else None):
        groups[name].append(history)
    totals = defaultdict(Counter)
    audit = JointBound()
    for group in groups.values():
        for i, history in enumerate(group):
            for (old, _), (new, targets) in zip(history, history[1:]):
                pairs = [t for t in targets if t.previous_required is not None]
                for key, counts in experiments(args, [old, new], pairs, True, audit=audit, observer=observer):
                    totals[key].update(counts)
            neighbor = group[(i + 1) % len(group)]
            for (draft, targets), (other, secondary) in zip(history, neighbor, strict=True):
                for key, counts in experiments(args, [draft, other], targets, False, secondary,
                                               audit=audit, observer=observer):
                    totals[key].update(counts)
    return totals, audit, groups


async def run(args):
    totals, audit, _ = await collect(args)
    totals["joint_bound"] = audit.report()
    print(json.dumps(totals, sort_keys=True, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--runner", required=True, type=Path)
    sys.addaudithook(offline)
    asyncio.run(run(parser.parse_args()))
