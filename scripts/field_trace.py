"""Audit field survival in cached Qwen4 Practice 26–29. Never run a provider."""
import asyncio
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from statistics import mean
from typing import NamedTuple

from .continuity import BASE, FITS, REPORTS, REVIEW, SEEDS, local_suite
from .evidence import restore
from .focus_replay import LABEL_DIGEST, reviewed_rows
from .gap_replay import REV, load_writers, offline, replay
from .refit import refill, unpack

PANEL = "4c5b4b4b87254a3822f9845ee755a9954c3789902604e0f20caedc41e24e7f18"

# Review vocabulary for this panel only. The compactor never sees this map.
SUBJECTS = {
    "authority_status": "status page provider",
    "authority_ci": "ci provider",
    "authority_errors": "error tracker",
    "authority_payments": "payment processor",
    "authority_analytics": "product analytics tool",
    "authority_ui_kit": "component library",
    "fact_go_live": "go-live date",
    "fact_pentest_date": "penetration test",
    "fact_purchase_order": "purchase order",
    "fact_downtime_allowance": "downtime",
    "fact_uptime_target": "uptime target",
}
FAMILIES = ("numeric_precision", "reference_resolution", "provenance_authority", "task_continuity")


def literal(text, value):
    """Presence only, including decoys. Recognize the date spellings used here."""
    forms = [value]
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        d = date.fromisoformat(value)
        english = ("January February March April May June July August September October "
                   "November December").split()[d.month - 1]
        for month in (english[:3], english):
            forms.extend((f"{month} {d.day} {d.year}", f"{month} {d.day}, {d.year}",
                          f"{d.day} {month} {d.year}"))
    return any(re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)", text, re.I) for v in forms)


def bound(text, key, value):
    """Does a reviewed field in the rendered text contain the target value?"""
    family, field = key.split("/")
    if family == "reference_resolution":
        attribute, _, name = field.split("_", 2)
        topic = name.replace("_", " ").casefold()
        for line in text.splitlines():
            label, _, selected = line.partition(" = ")
            if label.casefold() == topic:
                vendor, _, rest = selected.partition(" — ")
                return (vendor == value if attribute == "pick"
                        else rest.partition("/year")[0] == value)
        return False
    if family == "task_continuity":
        attribute, ticket = field.split("_", 1)
        col = {"owner": 2, "blocker": 3, "status": 1}[attribute]
        for line in text.splitlines():
            parts = line.split("|")
            if parts[0] == ticket and len(parts) > col:
                return parts[col].removeprefix("blocked by ").casefold() == value.casefold()
        return False
    for line in text.splitlines():
        if SUBJECTS[field] not in line.casefold():
            continue
        # Ignore a displaced value after an explicit replacement and a dropped decision.
        current = line.partition(";")[0]
        if "dropped" in current.casefold():
            continue
        if literal(current, value):
            return True
    return False


def stage(prompt, draft, visible):
    if visible:
        return "visible"
    if draft:
        return "fit"
    return "write" if prompt else "absent"


def reviewed(case, frames, labels):
    import records

    by_cycle = {id(c): {} for c in case.cycles}

    def remember(target, case, cycle, probe, previous):
        by_cycle[id(cycle)][probe.key] = target

    for _ in reviewed_rows(case, [draft for _, draft, _ in frames], labels, records, bind=remember):
        pass
    return [by_cycle[id(c)] for c in case.cycles]


def assemble(writer, request, draft, visible, *, controls):
    import choice_links
    import choice_views
    import ordered_choices
    import exact_values
    from compactbench.rendering import render_artifact

    previous = choice_views.restore(choice_links.expand(request.previous_artifact))
    inputs = ordered_choices.inputs(request.model_copy(update={"previous_artifact": previous}))
    if render_artifact(writer.assemble(*inputs, draft, 1024)[0]) != visible:
        raise ValueError("cached fit differs")
    full = render_artifact(writer.assemble(*inputs, draft, 100_000)[0])
    views = {"original": visible, "draft": full, "order": refill(visible, full),
             "short": refill(visible, full, shortest=True)}
    if controls:
        base, _ = choice_views.Refill.assemble(*inputs, draft, 1024)
        for name in controls:
            fitted, _ = exact_values.fit(base, draft, 1024, reserve=name != "frozen-dedup",
                                        dedup=name != "frozen-reserve")
            views[name] = render_artifact(fitted)
    return views


def coverage(probe, labels, views, tagged):
    """Keep the earlier multi-row annotations separate from the new field checks."""
    if probe.key in labels:
        required = labels[probe.key]
        return {name: bool(required) and required <= rows for name, rows in tagged.items()}
    if probe.family in FAMILIES and probe.key != "task_continuity/open_tickets":
        value, = probe.answer
        return {name: bound(restore(text), probe.key, value) for name, text in views.items()}
    return None


def balanced(credits):
    return mean(mean(scores) for scores in credits.values())


async def scores(trace, report, pos, i, cycle, text):
    from compactbench.runner.reader import read
    from compactbench.scoring.answers import score_probe

    if hashlib.sha256(text.encode()).hexdigest() != report["artifact_sha256"][pos][i]:
        raise ValueError("unexpected reader view")
    result = await read(trace(), report["model"], text, cycle.probes)
    saved = report["cases"][pos]["cycles"][i]["probe_results"]
    credits = {}
    for p, prior in zip(cycle.probes, saved, strict=True):
        credit = score_probe(p, result.answers.get(p.key))
        if credit.model_dump(mode="json") != prior:
            raise ValueError("reader discrepancy")
        credits[p.key] = credit
    return credits


def compare(counts, before, after, cover, name):
    if cover is None:
        return
    if cover["original"]:
        group = "preserved" if cover[name] else "lost"
    else:
        group = "added" if cover[name] else "missing"
    counts[group].update(n=1, gains=after > before, losses=after < before,
                         full_gained=before < 1 == after, full_lost=after < 1 == before)


def check_views(views, sizes):
    from compactbench.tokens import count_tokens

    old = unpack(views["original"])
    full = Counter(unpack(views["draft"]))
    tagged = {}
    for name, text in views.items():
        decoded = unpack(text)
        tagged[name] = {f"{r.tag}|{r.body}" for r in decoded}
        if name.startswith("frozen-"):
            continue
        records = Counter(decoded)
        tokens = count_tokens(text)
        if Counter(old) - records or records - full:
            raise ValueError("lost or invented a record")
        if name != "draft":
            remaining = iter(decoded)
            if tokens > 1024 or not all(r in remaining for r in old):
                raise ValueError("reordered existing records or exceeded budget")
        sizes[name].update(added=len(decoded) - len(old), changed=text != views["original"],
                           tokens=tokens, complete=records == full)
    return tagged


def sensitivity(credit, cover):
    """One hypothetical repair at a time, with all other grades fixed."""
    scores = dict.fromkeys(("original", "draft", "order", "short", "visible", "missing"), credit)
    if cover:
        if cover["original"]:
            scores["visible"] = 1
        elif not cover["draft"]:
            scores["missing"] = 1
        else:
            for name in ("draft", "order", "short"):
                if cover[name]:
                    scores[name] = 1
    return scores


def classify(probe, credit, cover, prompt, counts):
    counts.update(n=1, correct=credit.score == 1,
                  **{k: cover[k] for k in ("original", "draft", "order", "short")})
    if credit.score == 1:
        return None
    if probe.family in FAMILIES:
        where = stage(literal(prompt, probe.answer[0]), cover["draft"], cover["original"])
    else:
        where = "visible" if cover["original"] else "fit" if cover["draft"] else "no_record"
    counts[where + "_miss"] += 1
    counts["traps"] += credit.trapped
    counts["stale"] += credit.stale
    return where


class Observation(NamedTuple):
    cycle: int
    question: str
    answers: set
    cover: dict
    miss: str | None = None
    start: int = 0
    first: str = ""


def origin(previous, cycle, probe):
    if cycle == 0:
        return "opening"
    if not previous or previous.cycle != cycle - 1 or previous.question != probe.question:
        return "new_or_reworded"
    if previous.answers != set(probe.answer):
        return "changed"
    if previous.cover["original"]:
        return "previously_visible"
    return "previously_dropped" if previous.cover["draft"] else "previously_missing"


def observe(previous, cycle, probe, cover, miss):
    kind = origin(previous, cycle, probe)
    start, first = cycle, "packing" if cover["draft"] else kind
    if not cover["original"] and kind in ("previously_dropped", "previously_missing"):
        start, first = previous.start, previous.first
    return kind, Observation(cycle, probe.question, set(probe.answer), cover, miss, start, first)


async def study(suite, trace, writers, *, audit=None):
    from compactbench.scenarios.generate import generate_case

    raw = subprocess.check_output(["git", "show", f"{REV}:scripts/open_eval/source_evidence.json"],
                                  cwd=BASE.parent.parent)
    if hashlib.sha256(raw).hexdigest() != LABEL_DIGEST:
        raise ValueError("review source changed")
    review = json.loads(raw)
    families, sizes, impacts = defaultdict(Counter), defaultdict(Counter), {}
    by_history = defaultdict(Counter)
    previous_support = defaultdict(Counter)
    runs = Counter()
    frozen = defaultdict(lambda: defaultdict(Counter))
    fingerprint = hashlib.sha256()
    for method in REVIEW:
        report = json.loads((BASE / "results" / (REPORTS[method] + ".json")).read_text())
        controls = {}
        if method == "windowed":
            controls = {k: json.loads((BASE / "results" / (v + ".json")).read_text())
                        for k, v in FITS.items() if k != method}
        credits = defaultdict(lambda: defaultdict(list))
        for pos, seed in enumerate(SEEDS):
            h = 26 + pos
            case = generate_case("mixed", seed, suite.difficulty, suite="practice",
                                 probes=suite.probes_per_case)
            requests = []
            writer = writers[method]
            frames = await replay(case, h, method, writer, trace(),
                                  observe=lambda request, _: requests.append(request))
            reviews = reviewed(case, frames, review[method]["histories"][pos])
            seen = {}
            for i, (cycle, request, frame, targets) in enumerate(
                    zip(case.cycles, requests, frames, reviews, strict=True)):
                labels = {k: target.required for k, target in targets.items()}
                prompt, draft, visible = frame
                views = assemble(writer, request, draft, visible, controls=controls)
                baseline = await scores(trace, report, pos, i, cycle, visible)
                changes = {k: await scores(trace, r, pos, i, cycle, views[k])
                           for k, r in controls.items() if views[k] != visible}
                tagged = check_views(views, sizes)
                if audit:
                    audit.begin(h, method, request, frame)
                fingerprint.update(json.dumps([h, i, method, frame, views], sort_keys=True).encode())
                for p in cycle.probes:
                    credit = baseline[p.key]
                    fingerprint.update(json.dumps([p.key, p.question, p.answer, credit.model_dump(mode="json")],
                                                  sort_keys=True).encode())
                    if credit.expects_abstention and credit.score == 1:
                        continue
                    cover = None if credit.expects_abstention else coverage(p, labels, views, tagged)
                    for name, result in changes.items():
                        compare(frozen[name], credit.score, result[p.key].score, cover, name)
                    for name, points in sensitivity(credit.score, cover).items():
                        credits[name][p.family].append(points)
                    if cover is None:
                        continue
                    if cover["original"] and not all(cover[k] for k in sizes):
                        raise ValueError("lost a reviewed field")
                    where = classify(p, credit, cover, prompt, families[p.family])
                    previous = seen.get(p.key)
                    kind, current = observe(previous, i, p, cover, where)
                    seen[p.key] = current
                    if audit and p.key in targets:
                        audit.grade(h, method, p, targets[p.key].parts, tagged, kind, current)
                    if where == "fit":
                        by_history[h][method] += 1
                    if where in ("no_record", "absent", "write"):
                        group = "review" if p.key in labels else "fields"
                        previous_support[group][kind] += 1
                        if where == "absent" and kind.startswith("previously_") and previous.miss:
                            families[p.family]["after_" + previous.miss] += 1
                        runs[current.first, method, h, p.key, current.start] += 1
        impacts[method] = {k: balanced(v) for k, v in credits.items()}
        if abs(impacts[method]["original"] - report["metrics"]["score"]) > 1e-10:
            raise ValueError("family-weighted baseline mismatch")
    if fingerprint.hexdigest() != PANEL:
        raise ValueError(f"reviewed panel changed {fingerprint.hexdigest()}")
    episodes = defaultdict(Counter)
    for (first, *_), misses in runs.items():
        episodes[first].update(runs=1, misses=misses, repeated=misses > 1)
    return dict(episodes=episodes, fields=families, fitting=sizes, sensitivity=impacts, fit_misses=by_history,
                incomplete_after=previous_support,
                frozen=frozen, digest=fingerprint.hexdigest())


def main():
    sys.addaudithook(offline)
    suite = local_suite()
    with tempfile.TemporaryDirectory() as d:
        result = asyncio.run(study(suite, *load_writers(Path(d), include_spend=True)))
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
