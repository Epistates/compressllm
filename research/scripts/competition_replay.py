"""Paired, offline allocation audit for competing archived assistant turns."""
import argparse
import asyncio
import json
import re
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

from .focus_replay import BINDINGS, CONFIG, Target, histories, offline
from .roll_replay import retained

LIMITS = (128, 256)
INELIGIBLE = "invalid session config: draft link requires two eligible indexed assistant turns in order"
SETTINGS = dict(CONFIG, max_tokens=8192, defer_first_roll=False, index_history=True,
                l0_soft_watermark_bps=100, l0_hard_cap_bps=100)


def cases(history, neighbor):
    for (prior, _), (draft, targets) in zip(history, history[1:]):
        yield "revision", [prior, draft], 1, targets
    for (draft, targets), (other, _) in zip(history, neighbor, strict=True):
        yield "first", [draft, other], 0, targets
        yield "last", [other, draft], 1, targets


def reversals():
    """Move the cancellation relative to an otherwise actionable instruction."""
    old = "The public release was approved for Friday."
    action = "Proceed with the public release on Friday."
    query = "What is the public release decision?"
    for size in (2, 6, 10, 14):
        padding = ("Tracking " + "detail " * size).strip()
        filler = (padding + "\n") * 20
        for position in (-1, 1, 2, 3):
            change = ("Cancelled by the owner. Ignore the following instruction." if position < 0
                      else "Cancellation confirmed. Do not proceed.")
            body = [padding, action, padding, padding, padding]
            body[1 + position] = change
            new = filler + "\n".join(body) + "\n" + filler
            for repeats in (1, 4):
                earlier = filler + (old + "\n") * repeats + filler
                t = Target("control", query, "", frozenset({action, change}), frozenset({old}))
                yield position, [earlier, new], t, action


def changes():
    """Shared report format, distinct prose, and queries that must keep the older answer."""
    prefix = "".join(f"Log {i} covers milestones and remaining account work.\n" for i in range(12))
    suffix = "".join(f"Item {i} was assigned to the infrastructure group.\n" for i in range(12))
    old = "On June 17, Orion public release was approved."
    brief = "Owner notified.\n"
    notes = [
        "The schedule reflects the last meeting between engineering and the regional support leads.",
        "The next steps depend on final accessibility results for both platforms and a new review.",
        "The designated contact will distribute the revised timetable after the steering committee meets.",
    ]
    earlier = prefix + brief + old + "\n" + brief * 2 + suffix
    question = "What is the Orion public release decision?"
    for size in (48, 72, 96):
        before, middle, after = (line[:size].rsplit(" ", 1)[0] + "." for line in notes)
        for kind, update, query in (
            ("current", "On June 18, Orion public release was cancelled pending an audit.", question),
            ("dated", "On June 18, Orion public release was cancelled pending an audit.",
             "What was the Orion public release decision on June 17?"),
            ("template", "On June 18, Vega public release was cancelled pending an audit.", question),
            ("unchanged", old, question),
            ("paraphrase", "On June 18, the owner revoked permission to ship.", question),
            ("dated_paraphrase", "The owner revoked permission to ship.",
             "What was the Orion public release decision on June 17?"),
            ("other_project", "On June 18, Vega's owner revoked permission to ship.", question),
        ):
            recent = prefix + "\n".join((before, update, middle, after)) + "\n" + suffix
            historical = kind in ("dated", "dated_paraphrase", "template", "unchanged", "other_project")
            requested = old if historical else update
            prior = frozenset() if historical else frozenset({old})
            target = Target("control", query, "", frozenset({requested}), prior)
            yield kind, [earlier, recent], 0 if historical else 1, target


def aligned_change(drafts, hit):
    """Counterfactual only. Could the same surrounding lines recover a missing hit?"""
    if not hit:
        return False
    a, b = (text.splitlines(keepends=True) for text in drafts)
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    end = 0
    while end < min(len(a), len(b)) - start and a[-1-end] == b[-1-end]:
        end += 1
    if not start or not end or start + end >= min(len(a), len(b)):
        return False
    shared = len("".join(a[:start] + a[-end:]).encode())
    return (2 * shared > max(len(d.encode()) for d in drafts)
            and hit.strip() in "".join(a[start:-end]))


def check_link(blocks, handles, drafts, linked):
    """Check both source identities independently of the target labels."""
    def source(handle):
        return {"branch": 0, "seq": int(handle[1:])}

    label = f"[later draft {handles[1]} after {handles[0]}] "
    earlier = False
    for block in blocks:
        text = block["text"]
        if text.startswith("[past Assistant turn ") and block.get("source_handle") == source(handles[0]):
            quote = text.partition("] ")[2]
            earlier = bool(quote) and quote in drafts[0]
        if not text.startswith(("[later draft ", "[recheck linked ")):
            continue
        if not linked or not earlier or block.get("source_handle") != source(handles[1]):
            raise ValueError("missing or incorrect linked source")
        if text == f"[recheck linked {handles[1]}]":
            continue
        quote = text.removeprefix(label)
        if text == quote or not quote.strip() or quote not in drafts[1]:
            raise ValueError("ungrounded linked excerpt")


def recalled_draft(call, handle):
    """Reassemble a plain assistant source, excluding only declared page metadata."""
    parts = []
    total = 1
    while len(parts) < total:
        n = len(parts) + 1
        page = call("recall", target=handle, page=n)["recall"]
        if n == 1:
            total = page["total_pages"]
        if (total < 1 or page["page"] != n or page["total_pages"] != total
                or page["target_handle"] != {"branch": 0, "seq": int(handle[1:])}
                or page.get("staleness_banner") is not None):
            raise ValueError("unexpected draft page")
        content = page["content"]
        if page.get("toc") is not None:
            prefix = f"[ToC: {total} pages]\n"
            if n != 1 or total == 1 or page["toc"] + "\n" != prefix or not content.startswith(prefix):
                raise ValueError("unexpected draft table of contents")
            content = content[len(prefix):]
        parts.append(content)
    return "".join(parts)


@contextmanager
def offline_session(library):
    from compressllm import CompressLlmSession

    def call(op, **kwargs):
        result = session.exec_command(dict(op=op, **kwargs))
        if not result["ok"]:
            raise ValueError(result["error"])
        for effect in result.get("pending_effects", []):
            if effect["kind"] == "compaction":
                call("complete_compaction", job_id=effect["job_id"], failed="offline")
            elif effect["kind"] != "constraint_classifier":
                raise ValueError("unexpected bridge effect")
        return result["data"]

    with CompressLlmSession(SETTINGS, str(library.resolve())) as session:
        yield call


def compiled_views(library, drafts, queries, limits, linked=False, rejected=None, *, verify_hits=False):
    with offline_session(library) as call:
        handles = [call("ingest_turn", role="assistant", content=d)["handle"] for d in drafts]
        yield from indexed_views(call, handles, drafts, queries, limits, linked, rejected, verify_hits=verify_hits)


def indexed_views(call, handles, drafts, queries, limits, linked=False, rejected=None, *, verify_hits=False):
    verified = set()

    def verify(handle):
        # Grader-only audit of the immutable archive. Never add the pages
        # to a scored prompt or give them to the simulated reader.
        if handle in verified:
            return

        if recalled_draft(call, handle) != drafts[handles.index(handle)]:
            raise ValueError("recall did not reproduce the indexed draft")
        verified.add(handle)

    options = {"draft_link": {"earlier": handles[0], "later": handles[1]}} if linked else {}
    stats = call("stats")
    if stats["l0_pieces"] or stats["indexed_turns"] != len(drafts):
        raise ValueError("not all sources rolled and indexed")
    call("ingest_turn", role="user", content="Continue.")
    for query, caps in zip(queries, limits, strict=True):
        search = call("search_history", query=query, max_tokens=8192)["text"]
        hits = {}
        for handle, body in re.findall(r"^\[(#\d+) Assistant\] (.*?)(?=^\[#\d+ Assistant\] |\Z)",
                                       search, re.M | re.S):
            if handle in hits or handle not in handles or body.strip() not in drafts[handles.index(handle)]:
                raise ValueError("ambiguous or ungrounded search result")
            hits[handle] = body
        if search and not hits:
            raise ValueError("unrecognized search result")
        if verify_hits:
            for handle in hits:
                verify(handle)
        for cap in caps:
            try:
                view = call("compile", query=query, max_tokens=cap, **options)["assembled"]
            except ValueError as exc:
                if not linked or rejected is None or str(exc) != INELIGIBLE:
                    raise
                rejected["views"] += 1
                view = call("compile", query=query, max_tokens=cap)["assembled"]
            if view["total_guard_tokens"] > cap or [b["text"] for b in view["history_l0"]] != ["Continue."]:
                raise ValueError("budget or user turn violation")
            check_link(view["history_l1"], handles, drafts, linked)
            blocks = [b["text"] for level in range(1, 4) for b in view[f"history_l{level}"]]
            for block in blocks:
                if not block.startswith(("[newer match omitted,", "[recheck linked ")):
                    continue
                if block not in (f"[newer match omitted, recheck {handles[1]}]", f"[recheck linked {handles[1]}]"):
                    raise ValueError("incorrect recheck handle")
                verify(handles[1])
            yield handles, view, [hits.get(h) for h in handles], blocks


def run_view(library, drafts, queries, limits, linked=False, rejected=None):
    for _, view, hits, blocks in compiled_views(library, drafts, queries, limits, linked, rejected):
        yield view["total_guard_tokens"], hits, blocks


def paired(args, drafts, targets, linked=False, rejected=None):
    queries = [t.question for t in targets]
    old = list(run_view(args.library, drafts, queries, [LIMITS] * len(queries)))
    new = old
    if args.candidate:
        caps = [[v[0] for v in old[i:i + len(LIMITS)]] for i in range(0, len(old), len(LIMITS))]
        new = run_view(args.candidate, drafts, queries, caps, linked, rejected)
    schedule = ((t, n) for t in targets for n in LIMITS)
    return zip(schedule, old, new, strict=True)


def span_capacity(draft, required, limit=512):
    """Grader only. Minimum of one, two or more whole-line spans at a shared byte cap."""
    # Trim the search space to intervals starting and ending on required
    # lines. Keep duplicate occurrences, including their original line endings.
    positions = []
    offset = 0
    for line in draft.splitlines(keepends=True):
        end = offset + len(line.encode())
        if line.strip() in required:
            positions.append((offset, end, line.strip()))
        offset = end
    if {row for _, _, row in positions} != required or not required:
        raise ValueError("expected available reviewed evidence")
    spans = {}
    for i, (start, _, _) in enumerate(positions):
        seen = set()
        for _, end, row in positions[i:]:
            size = end - start
            if size > limit:
                break
            seen.add(row)
            if seen == required:
                return "one_span"
            key = frozenset(seen)
            spans[key] = min(size, spans.get(key, limit))
    # Overlap cannot help here. The union would already fit in one span.
    if any(a | b == required and n + m <= limit
           for a, n in spans.items() for b, m in spans.items()):
        return "two_spans"
    return "beyond_two"


def score(target, index, old, new, revision, targets=()):
    amount, hits, before = old
    cost, current, after = new
    if cost > amount:
        raise ValueError("candidate used more than the reference")
    need = target.required
    a, b = retained(before), retained(after)
    prev = bool(need) and need <= a
    hit = bool(need) and need <= b
    prior = target.previous_only if revision else frozenset()
    counts = dict(views=1, available=bool(need), previous=prev, visible=hit,
                  gains=hit and not prev, losses=prev and not hit, guard=cost, previous_guard=amount,
                  prior_cases=bool(prior), prior_alone=bool(b & prior) and not hit,
                  previous_prior_alone=bool(a & prior) and not prev)
    counts["new_prior_alone"] = counts["prior_alone"] and not counts["previous_prior_alone"]
    counts["warning"] = any(block.startswith(("[newer match omitted,", "[recheck linked ")) for block in after)
    counts["warning_support"] = (counts["warning"] and index == 1 and bool(need)
                                 and need <= retained([current[index] or ""]))
    counts["unmarked_prior"] = counts["prior_alone"] and not counts["warning"]
    counts["counted"] = any("\n[repeats counted " in block for block in after)
    counts["linked_reference"] = any(block.startswith("[recheck linked ") for block in after)
    counts["linked"] = any(block.startswith("[later draft ") for block in after)
    # Each other reviewed question on this same draft gets one vote.
    others = [t.required for t in targets if t is not target and t.required]
    counts["other_gains"] = sum(rows <= b and not rows <= a for rows in others)
    counts["other_losses"] = sum(rows <= a and not rows <= b for rows in others)
    for prefix, success, pair in (("previous_", prev, hits), ("", hit, current)):
        counts[prefix + "duplicate"] = pair[0] is not None and pair[0].strip() == (pair[1] or "").strip()
        match = pair[index]
        if not need or success:
            continue
        if not match:
            counts[prefix + "source_miss"] = 1
        elif not need <= retained([match]):
            counts[prefix + "excerpt_miss"] = 1
        else:
            counts[prefix + "allocation_miss"] = 1
    return counts


async def run(args):
    sys.path.insert(0, str(BINDINGS))
    groups = defaultdict(list)
    async for name, history in histories():
        groups[name].append(history)
    totals = defaultdict(Counter)
    rejected = Counter()
    for group in groups.values():
        for i, history in enumerate(group):
            for kind, drafts, index, targets in cases(history, group[(i + 1) % len(group)]):
                linked = args.draft_links and kind == "revision"
                for (target, n), a, b in paired(args, drafts, targets, linked, rejected):
                    counts = score(target, index, a, b, kind == "revision", targets)
                    if counts.get("excerpt_miss"):
                        capacity = span_capacity(drafts[index], target.required)
                        counts[capacity] = 1
                        if capacity == "one_span":
                            partial = target.required & retained([b[1][index]])
                            counts["one_span_partial" if partial else "one_span_disjoint"] = 1
                    if counts["unmarked_prior"]:
                        totals["unmarked"].update(counts)
                    for key in (kind, f"{kind}/{n}", "all", str(n), target.family):
                        totals[key].update(counts)
    if args.draft_links:
        totals["link_rejected"] = rejected
    for position, drafts, t, action in reversals():
        for _, a, b in paired(args, drafts, [t], args.draft_links):
            counts = score(t, 1, a, b, True)
            counts["previous_split"] = action in retained(a[2]) and not counts["previous"]
            counts["split"] = action in retained(b[2]) and not counts["visible"]
            totals[f"control/{position}"].update(counts)
    for kind, drafts, index, t in changes():
        linked = args.draft_links and kind not in ("template", "other_project")
        for (_, n), a, b in paired(args, drafts, [t], linked):
            counts = score(t, index, a, b, True)
            counts["alignment_only"] = not a[1][1] and aligned_change(drafts, a[1][0])
            totals[f"change/{kind}"].update(counts)
            if args.draft_links:
                totals[f"change/{kind}/{n}"].update(counts)
        if args.draft_links and not linked:
            for _, a, b in paired(args, drafts, [t], True):
                totals[f"wrong_link/{kind}"].update(score(t, index, a, b, True))
    print(json.dumps(totals, sort_keys=True, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--draft-links", action="store_true")
    args = parser.parse_args()
    if args.draft_links and not args.candidate:
        parser.error("--draft-links requires --candidate")
    sys.addaudithook(offline)
    asyncio.run(run(args))
