"""Offline continuity audit on previously scored CompactBench Practice 26–29.

No model calls or dataset shards. Regenerate just four public probe schedules
from their seeds. Only this diagnostic sees answer sets and full-credit flags.
"""
import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import isclose
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parents[1] / "datasets/compaction-evals"
SEEDS = (4529708392307844294, 5662093999443344099, 2908288796446641644, 136689679448399870)
ROLLS = {
    "opening": "exact-values/dev-opening",
    "windowed": "source-updates/dev-windowed",
    "spend": "choice-links/dev-spend",
    "schema": "subject-groups/dev-schema",
    "grouped": "subject-groups/dev-grouped",
    "template": "paired-practice-26-29/template",
}
FITS = {"windowed": ROLLS["windowed"], **{
    f"frozen-{name}": f"exact-values/frozen-{name}" for name in ("reserve", "dedup", "both")
}}


@dataclass(frozen=True)
class Row:
    history: int
    cycle: int
    key: str
    family: str
    version: int
    transition: str
    wins: frozenset[str]
    prior: frozenset[str]
    visible: str
    drafts: tuple[str, ...]


REVIEW = ("spend", "grounded", "windowed")
REPORTS = {**ROLLS, **FITS, "grounded": "source-updates/dev-grounded"}
PANEL = Path(__file__).with_name("continuity.tsv")
HEADER = ("history", "cycle", "item", "family", "transition", *REPORTS, "support", "drafts")


def local_suite():
    """Require pinned local inputs before invoking the development generator."""
    # The installed benchmark tokenizer normally downloads missing tables.
    # Check the pinned local file before invoking its generator.
    cache = BASE / "tokens"
    table = cache / "9b5ad71b2ce5302211f9c61530b329a4922fc6a4"
    expected = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
    if hashlib.sha256(table.read_bytes()).hexdigest() != expected:
        raise ValueError("requires the cached cl100k_base vocabulary")
    os.environ["TIKTOKEN_CACHE_DIR"] = str(cache)
    from compactbench.scenarios.generate import get_suite

    suite = get_suite("practice")
    if suite.version != "2.0.1":
        raise ValueError("requires CompactBench Practice 2.0.1")
    return suite


def local_panel():
    """Reconstruct only the public development schedules. Never enumerate the suite."""
    suite = local_suite()
    from compactbench.scenarios.generate import generate_case
    from compactbench.scoring.answers import NOT_STATED

    reports = {}
    for method, path in REPORTS.items():
        report = json.loads((BASE / "results" / (path + ".json")).read_text())
        identity = (report["model"], report["suite"], report["method"],
                    report["offset"], report["case_count"], report["budget"])
        if identity != ("qwen/qwen4-35b-a3b", "practice-2.0.1", method, 25, 4, 1024):
            raise ValueError(f"protocol mismatch for {method}")
        if len(report["cases"]) != len(SEEDS):
            raise ValueError("history count mismatch")
        reports[method] = report["cases"]

    source = json.loads((BASE / "results/source-updates/evidence.json").read_text())
    # Only the original offline annotation file, pinned by the saved audit.
    original = subprocess.check_output(
        ["git", "show", "c78f09861cdef09c2f8caa901cd930bbb756838a:scripts/open_eval/source_evidence.json"],
        cwd=BASE.parent.parent,
    )
    if hashlib.sha256(original).hexdigest() != source["files"]["source_evidence.json"]:
        raise ValueError("review file mismatch")
    labels = json.loads(original)
    evidence = {}
    for m in REVIEW:
        if labels[m]["digest"] != source["results"][m]["digest"]:
            raise ValueError("reviewed draft mismatch")
        for h, i, key, stage, drafted, _, score in source["results"][m]["probes"]:
            index = (h, i, key, m)
            if index in evidence or stage not in {"visible", "fit_gap", "draft_gap"}:
                raise ValueError("unexpected annotation")
            evidence[index] = (stage == "visible", drafted, score)
    lines = ["\t".join(HEADER)]
    for pos, seed in enumerate(SEEDS):
        case = generate_case("mixed", seed, suite.difficulty, suite="practice",
                             probes=suite.probes_per_case)
        results = {k: v[pos] for k, v in reports.items()}
        for r in results.values():
            if (r["case_id"], r["seed"], len(r["cycles"])) != (case.case_id, seed, 5):
                raise ValueError("history mismatch")
        previous, items = {}, {}
        for i, cycle in enumerate(case.cycles):
            saved = {k: v["cycles"][i] for k, v in results.items()}
            for r in saved.values():
                if (r["cycle"], r["budget_tokens"], r["over_budget"],
                        len(r["probe_results"])) != (i, 1024, False, len(cycle.probes)):
                    raise ValueError("cycle mismatch")
            current = {}
            for j, p in enumerate(cycle.probes):
                outcomes = {k: v["probe_results"][j] for k, v in saved.items()}
                abstain = p.answer in ([], [NOT_STATED])
                for o in outcomes.values():
                    if (o["key"], o["family"], o["format"], o["origin_cycle"],
                            o["expects_abstention"]) != (p.key, p.family, p.format,
                                                         p.origin_cycle, abstain):
                        raise ValueError("probe mismatch")
                if p.key in current:
                    raise ValueError("duplicate key")
                current[p.key] = p
                if abstain:
                    continue
                old = previous.get(p.key)
                stage = "new"
                if old and old.question == p.question:
                    if set(old.answer) != set(p.answer):
                        stage = "changed"
                    else:
                        stage = "identical" if old.options == p.options else "options"
                visible, drafts = [], []
                if p.family in {"buried_constraint", "conditional_scope", "decision_override"}:
                    for m in REVIEW:
                        supported, count, score = evidence.pop((case.case_id, i, p.key, m))
                        cells = labels[m]["histories"][pos][p.key.split("/")[1]].split()
                        mask = "".join("1" if int(n) else "0" for n in cells[i].split(","))
                        size = len(p.answer) if p.family == "buried_constraint" else 1
                        if mask.count("1") != count or len(mask) != size:
                            raise ValueError("reviewed clause count mismatch")
                        drafts.append(mask)
                        if outcomes[m]["score"] != score:
                            raise ValueError("review score mismatch")
                        visible.append(str(int(supported)))
                item = items.setdefault(p.key, len(items))
                flags = [int(o["score"] == 1) for o in outcomes.values()]
                fields = [26 + pos, i, item, p.family, stage, *flags, "".join(visible) or "-",
                          ",".join(drafts) or "-"]
                lines.append("\t".join(map(str, fields)))
            previous = current
    if evidence:
        raise ValueError("unmatched annotations")
    return "\n".join(lines) + "\n"


def panel(text):
    lines = iter(text.splitlines())
    if tuple(next(lines, "").split("\t")) != HEADER:
        raise ValueError("method order mismatch")
    seen = set()
    last = (26, 0)
    for line in lines:
        history, cycle, item, family, stage, *bits, support, raw = line.split("\t")
        index = int(history), int(cycle), item
        if index[:2] < last or not (26 <= index[0] <= 29 and 0 <= index[1] < 5):
            raise ValueError("unexpected history or cycle order")
        last = index[:2]
        if index in seen or stage not in {"new", "changed", "identical", "options"}:
            raise ValueError("duplicate or invalid transition")
        seen.add(index)
        if (len(bits) != len(REPORTS) or set(bits) - {"0", "1"} or
                support != "-" and (len(support) != len(REVIEW) or set(support) - {"0", "1"})):
            raise ValueError("invalid result flags")
        drafts = tuple(raw.split(",")) if raw != "-" else ()
        if bool(drafts) != (support != "-") or drafts and (
                len(drafts) != len(REVIEW) or len(set(map(len, drafts))) != 1 or
                any(not d or set(d) - {"0", "1"} or b == "1" and "0" in d
                    for b, d in zip(support, drafts))):
            raise ValueError("inconsistent draft support")
        winners = frozenset(k for k, b in zip(REPORTS, bits) if b == "1")
        yield (*index, family, stage, winners, support, drafts)


def trajectory(data, methods):
    last = {}
    for h, i, item, family, stage, winners, visible, drafts in data:
        prior = last.get((h, i - 1, item)) if stage != "new" else None
        version = i
        if stage in {"identical", "options"}:
            if prior is None:
                raise ValueError("unchanged question missing its predecessor")
            version = prior.version
        row = Row(h, i, item, family, version, stage, winners.intersection(methods),
                  prior.wins if prior else frozenset(), visible, drafts)
        last[h, i, item] = row
        yield row


def evidence_counts(data):
    counts = Counter()
    for _, _, _, _, _, wins, support, _ in data:
        if support == "-":
            continue
        visible = {m for m, b in zip(REVIEW, support) if b == "1"}
        if wins.intersection(visible):
            counts["supported_success"] += 1
        elif wins.intersection(REVIEW):
            counts["other_success"] += 1
        else:
            counts[f"all_missed_visible_in_{len(visible)}"] += 1
    return dict(sorted(counts.items()))


def draft_support(data):
    """Hindsight availability only. No grades or live choice of a summary.

    Preserve complete evidence as a unit across cycles. A question's clauses
    can change order even if the answer set stays the same. Only combine
    individual parts within one occurrence, in the reviewed answer order.
    """
    totals = defaultdict(Counter)
    previous = {}
    versions = set()
    gaps = set()
    for row in trajectory(data, REPORTS):
        if not row.drafts:
            continue
        complete = {m: "0" not in mask for m, mask in zip(REVIEW, row.drafts)}
        available = {
            **complete,
            "fitted": "1" in row.visible,
            "whole": any(complete.values()),
            "joined": all("1" in part for part in zip(*row.drafts)),
        }
        for method, present in available.items():
            counts = totals[method]
            counts["present"] += present
            key = row.history, row.key, method
            last = previous.get(key)
            if row.transition == "new":
                last = None
                previous.pop(key, None)
            if last is not None:
                counts["prior"] += 1
                counts["outdated"] += last != row.version
                if not present:
                    counts["stale" if last != row.version else "recover"] += 1
            if present:
                previous[key] = row.version
            if method == "joined" and not present:
                version = row.history, row.key, row.version
                if last == row.version:
                    totals[row.family]["recover"] += 1
                    versions.add(version)
                else:
                    gaps.add(version)
                    # Compare reader outcomes after classifying the gaps.
                    missing = totals["missing"]
                    missing["occurrences"] += 1
                    missing["reviewed_wins"] += not row.wins.isdisjoint(REVIEW)
                    missing["rollout_wins"] += not row.wins.isdisjoint(ROLLS)
                    missing["first_or_changed"] += row.transition in {"new", "changed"}
        family = totals[row.family]
        family["questions"] += 1
        for name in ("fitted", "whole", "joined"):
            family[name] += available[name]
    totals["joined"]["recovered_versions"] = len(versions)
    totals["missing"]["versions"] = len(gaps)
    return totals


def ceiling(rows, group):
    """One hindsight choice per group, including groups with no winner."""
    counts = defaultdict(Counter)
    for r in rows:
        counts[group(r)].update(r.wins)
    return sum(max(c.values(), default=0) for c in counts.values())


def transfer(rows, methods):
    """Compare earlier winners on the same item and other items in its family."""
    mixed = [r for r in rows if 0 < len(r.prior) < len(methods)]
    strata = defaultdict(list)
    for r in mixed:
        strata[r.history, len(r.prior)].append(r.prior)
    totals = Counter()
    for r in mixed:
        def hit(writers):
            return len(r.wins & writers) / len(writers)

        totals["prior"] += hit(r.prior)
        # Exact expected overlap after permuting previous winner sets among
        # rows of the same history with the same number of previous winners.
        totals["shuffle"] += mean(map(hit, strata[r.history, len(r.prior)]))
        peers = [o.prior for o in mixed if (o.history, o.cycle, o.family) ==
                 (r.history, r.cycle, r.family) and r.key != o.key]
        if peers:
            totals["paired"] += 1
            totals["own"] += hit(r.prior)
            totals["peer"] += mean(map(hit, peers))
    return dict(n=len(mixed), **{k: round(v, 2) for k, v in totals.items()})


def diagnose(rows, methods):
    """No live feedback assumed. Quantify the value of perfect past feedback."""
    for name, stages in (("stable", {"identical", "options"}), ("changed", {"changed"})):
        sample = [r for r in rows if r.transition in stages]
        print(name, len(sample), "prior and current winners but no overlap",
              sum(bool(r.wins and r.prior and not r.wins & r.prior) for r in sample))
        print("  contested", transfer(sample, methods))
        for h in sorted({r.history for r in sample}):
            print(" ", h, transfer([r for r in sample if r.history == h], methods))
        if name == "stable":
            print("  unchanged options", transfer(
                [r for r in sample if r.transition == "identical"], methods))


def choose(train, methods):
    """Share ties evenly. No full-credit flag from the target history is used."""
    scores = Counter(m for r in train for m in r.wins)
    best = max(scores.values(), default=0)
    return {m for m in methods if scores[m] == best}


def held_history(rows, methods):
    """Can a writer preference learned on other histories recover the gap?"""
    totals = Counter()
    for h in sorted({r.history for r in rows}):
        train = [r for r in rows if r.history != h]
        test = [r for r in rows if r.history == h]
        global_winners = choose(train, methods)
        families = {f: choose([r for r in train if r.family == f], methods)
                    for f in {r.family for r in test}}
        for r in test:
            for policy, winners in (("global", global_winners), ("family", families[r.family])):
                totals[policy] += len(winners & r.wins) / len(winners)
    return {policy: round(value, 2) for policy, value in totals.items()}


def feedback(rows, methods, detect, false_alarm=0):
    """Propagate the exact distribution of a policy observing one chosen result.

    Keep the current method for the next consecutive request for this item.
    On a reported failure, redraw uniformly among the other methods. An
    answer change never triggers a reset, since a live policy cannot see it.
    """
    n = len(methods)
    if n < 2 or not (0 <= detect <= 1 and 0 <= false_alarm <= 1):
        raise ValueError("invalid feedback model")
    uniform = dict.fromkeys(methods, 1 / n)
    following = {}
    hits = Counter()
    for r in rows:
        mass = uniform
        if r.transition != "new":
            mass = following.get((r.history, r.cycle - 1, r.key), uniform)
        stage = "stable" if r.transition in {"identical", "options"} else r.transition
        hits[stage] += sum(p for m, p in mass.items() if m in r.wins)
        leave = {m: p * (false_alarm if m in r.wins else detect) for m, p in mass.items()}
        total = sum(leave.values())
        updated = {m: mass[m] - leave[m] + (total - leave[m]) / (n - 1) for m in methods}
        if not isclose(sum(updated.values()), 1.0):
            raise ValueError("lost probability mass")
        following[r.history, r.cycle, r.key] = updated
    return hits


def analyze(rows, methods):
    print("full credits", {k: sum(k in r.wins for r in rows) for k in methods})
    groups = {
        "global": lambda r: (),
        "history": lambda r: r.history,
        "cycle": lambda r: (r.history, r.cycle),
        "family": lambda r: r.family,
        "history_family": lambda r: (r.history, r.family),
        "key": lambda r: (r.history, r.key),
        "version": lambda r: (r.history, r.key, r.version),
        "occurrence": lambda r: (r.history, r.key, r.cycle),
    }
    print("ceilings", {name: ceiling(rows, group) for name, group in groups.items()})
    print("leave one history out", held_history(rows, methods))
    for size in range(2, len(methods) + 1):
        coverage = [sum(not r.wins.isdisjoint(group) for r in rows)
                    for group in combinations(methods, size)]
        print("fixed portfolio", size, "hindsight coverage range", min(coverage), max(coverage))
    for detect, false_alarm in [(0, 0), (0.25, 0), (0.5, 0), (0.5, 0.1), (1, 0)]:
        hits = feedback(rows, methods, detect, false_alarm)
        print("feedback", detect, false_alarm, round(sum(hits.values()), 2),
              {k: round(v, 2) for k, v in hits.items()})
    for h in sorted({r.history for r in rows}):
        block = [r for r in rows if r.history == h]
        print(h, "no / noisy / perfect feedback", [
            round(sum(feedback(block, methods, d, f).values()), 2)
            for d, f in [(0, 0), (0.5, 0.1), (1, 0)]])
    versions = defaultdict(list)
    for r in rows:
        versions[r.history, r.key, r.version].append(r.wins)
    repeated = [v for v in versions.values() if len(v) > 1]
    covered = [v for v in repeated if all(v)]
    print("versions", len(versions), "repeated", len(repeated),
          "always covered", len(covered), "common winner",
          sum(bool(frozenset.intersection(*v)) for v in covered))
    diagnose(rows, methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-local", action="store_true",
                        help="compare the panel to the original local reports")
    args = parser.parse_args()
    text = PANEL.read_text()
    if args.verify_local and text != local_panel():
        raise ValueError("panel differs from local results")
    data = list(panel(text))
    if len(data) != 352:
        raise ValueError("expected 352 answerable probe occurrences")
    for label, methods in (("rollouts", ROLLS), ("same drafts", FITS)):
        print(label)
        analyze(list(trajectory(data, methods)), methods)
    print("three annotated rollouts", evidence_counts(data))
    for group, counts in draft_support(data).items():
        print("draft support", group, dict(counts))


if __name__ == "__main__":
    main()
