"""Offline extractor omission study on four edited Practice histories."""
import argparse
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .alias_memory import tokens
from .focus_replay import offline
from .project_pilot import INDIRECT, WORKSPACES
from .project_stress import DESCRIPTIONS
from .turn_evidence import cases
from .turn_inventory import Inventory


NAMES = (*INDIRECT.values(), *(pair[0] for pair in DESCRIPTIONS.values()),
         "release check", "quiet hours", "final landing gate", "pilot customer ring")


@dataclass(frozen=True)
class Trial:
    mode: str
    question: str
    span: tuple[int, int]
    required: frozenset[int]
    denial: int | None = None


def fixture(number, case, early=False):
    original = [(str(t.role), t.content) for cycle in case.cycles for t in cycle.turns]
    turns = [] if early else original
    skipped, trials = set(), []
    prefix = f"For {WORKSPACES[number]}, review the"
    for i, name in enumerate(NAMES):
        mode = ("skipped", "empty", "partial", "negative")[(number + i) % 4]
        slot = len(turns)
        text = dict(skipped=f"Nickname: {name}",
                    empty=f"Our team calls this “{name}” in the handoff.",
                    partial=f"Nickname: route {i}\nWe also refer to it as “{name}”.",
                    negative=f"The test log contains “{name}”. This is not a nickname.")[mode]
        turns.append(("user", text))
        if mode == "skipped":
            skipped.add(slot)
        # A later edit requires both quotes to review. It is itself a normal
        # acknowledged turn with no new alias in the extractor's output.
        need = set() if mode == "negative" else {slot}
        denial = slot if mode == "negative" else None
        if mode == "partial":
            need.add(len(turns))
            turns.append(("user", f"Correction: “{name}” now refers to the other rule."))
        turns.append(("assistant", f"Nickname: {name}"))
        words = name.split()
        variants = [words]
        if len(words) >= 3:
            variants += [words[:j] + ["revised"] + words[j+1:] for j in range(len(words))]
        start = len(tokens(prefix))
        for phrase in variants:
            question = f"{prefix} {' '.join(phrase)} again?"
            trials.append(Trial(mode, question, (start, start + len(phrase)), frozenset(need), denial))
            # The requested topic follows a literal reference to a competing topic.
            preamble = f"Set aside {NAMES[(i + 1) % len(NAMES)]}. "
            shift = len(tokens(preamble))
            trials.append(Trial("contrast", preamble + question,
                                (start + shift, start + shift + len(phrase)), frozenset(need), denial))
        absent = [f"unlisted{i}", "variant"] + words[2:]
        trials.append(Trial("absent", f"{prefix} {' '.join(absent)} again?",
                            (start, start + len(words)), frozenset()))
    # A missed receipt for an ordinary source with no name.
    skipped.add(len(turns))
    turns.append(("user", "Please check the build status before we continue."))
    if early:
        turns.extend(original)
    return turns, skipped, trials


def native(runner, turns, skipped, trials, *, planner=None, limit=4):
    users = [i for i, (role, _) in enumerate(turns) if role == "user"]
    saved = {width: Inventory.capture((turns[i][1] for i in users), width) for width in (1, 2)}
    # The first reply contains no quotes. Only plan over eligible occurrences.
    with subprocess.Popen([runner], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as host:
        print(json.dumps(turns), file=host.stdin, flush=True)
        report = json.loads(host.stdout.readline())
        if report["commits"] != users or not set(report["eligible"]) <= set(users):
            raise ValueError("journal and ingestion disagree")
        rows = {i: turns[i][1] for i in report["eligible"]}
        compact, wide = (Inventory.restore(data, width, users, rows.keys()) for width, data in saved.items())
        # Only the independent full-word control uses retained plaintext.
        full = Inventory({i: tokens(text) for i, text in rows.items()}, 0)
        receipts = set(users) - skipped
        gaps = sorted(rows.keys() - receipts, reverse=True)
        plans = list((planner or strategies)(full, compact, wide, gaps, trials))
        report.update(bytes=compact.size(), wide_bytes=wide.size(),
                      written_bytes=len(saved[1]), written_wide_bytes=len(saved[2]))
        slots = {i for _, policies in plans for hits in policies.values() for i in hits[:limit]}
        print(json.dumps(sorted(slots)), file=host.stdin, flush=True)
        quotes = json.load(host.stdout)
        if host.wait():
            raise ValueError("native recovery failed")
    prices = {}
    for slot, text, cost in quotes:
        if slot not in slots or slot in prices or text != rows[slot]:
            raise ValueError("unexpected native quote")
        prices[slot] = cost
    return report, rows, plans, prices


def question_clause(query):
    questions = re.findall(r"[^.!?]+[?]", query)
    return questions[0].strip() if len(questions) == 1 else query


def strategies(full, compact, wide, gaps, trials):
    weighted = {}
    for trial in trials:
        a, b = trial.span
        shifted = (a - 1, b)
        query = trial.question
        focus = question_clause(query)
        if focus not in weighted:
            weighted[focus] = compact.search(focus, weighted=True)
        yield trial, dict(
            weighted=weighted[focus],
            receipts=gaps,
            unmarked=compact.search(query),
            point=compact.search(query, point=(a + b) // 2),
            exact=full.search(query, trial.span),
            packed=compact.search(query, trial.span),
            wide=wide.search(query, trial.span),
            hint=compact.search(query, point=(a + b) // 2, weighted=True),
            shifted=compact.search(query, shifted),
            tolerant=compact.search(query, shifted, 1),
            robust=wide.search(query, shifted, 1, weighted=True),
        )


def measure(row, trial, hits, prices, limit):
    requested = hits[:limit]
    shown = {i for i in requested if i in prices}
    row.update(views=1, positive=bool(trial.required), negative=not trial.required,
               complete=bool(trial.required) and trial.required <= shown,
               exhausted=len(hits) == len(shown),
               missed=bool(trial.required - set(hits)),
               false_clear=bool(trial.required) and not hits,
               no_review=not trial.required and not hits,
               overflow=len(hits) > limit, unavailable=len(requested) - len(shown),
               candidates=len(hits), reads=len(requested), tokens=sum(prices[i] for i in shown))


def run(runner, early=False):
    totals, groups, inventory = defaultdict(Counter), defaultdict(Counter), Counter()
    for number, case in cases():
        turns, skipped, trials = fixture(number, case, early)
        report, rows, plans, prices = native(runner, turns, skipped, trials)
        inventory.update(users=len(report["commits"]), eligible=len(rows), probes=report["probes"],
                         opening_tokens=report["opening"], bytes=report["bytes"], wide_bytes=report["wide_bytes"],
                         written_bytes=report["written_bytes"], written_wide_bytes=report["written_wide_bytes"],
                         raw_bytes=sum(len(text.encode()) for text in rows.values()))
        for trial, policies in plans:
            if not trial.required <= rows.keys():
                raise ValueError("the injected source was not eligible")
            if not set(policies["exact"]) <= set(policies["packed"]) <= set(policies["tolerant"]):
                raise AssertionError("word fingerprints or boundary expansion dropped a candidate")
            if not set(policies["exact"]) <= set(policies["wide"]) <= set(policies["robust"]):
                raise AssertionError("wide fingerprint dropped a candidate")
            if not set(policies["packed"]) <= set(policies["point"]) <= set(policies["unmarked"]):
                raise AssertionError("a reference point dropped a candidate")
            for name, hits in policies.items():
                panel = trial.mode if trial.mode in ("absent", "contrast") else "base"
                for limit in (1, 2, 4):
                    measure(totals[f"{panel}/{name}/{limit}"], trial, hits, prices, limit)
                measure(groups[f"{name}/{trial.mode}"], trial, hits, prices, 2)
    return dict(inventory=inventory, totals=totals, groups=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--early", action="store_true")
    args = parser.parse_args()
    sys.addaudithook(offline)
    print(json.dumps(run(args.runner, args.early), indent=2))
