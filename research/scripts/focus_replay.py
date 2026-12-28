"""Offline retention of previously reviewed Qwen4 rows on Practice 26–29.

One cached draft becomes the newest assistant message. Only the query and
budget go to compile. Labels, options and scores stay outside the session.
"""
import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from .check_replay import BINDINGS
from .continuity import REVIEW, SEEDS, local_suite
from .gap_replay import REV, load_writers, offline, replay

LABEL_DIGEST = "b6dd2d12f6adc92f7fc1e16ce360fcad6f1fbffc2da0f43c9c941c4906a70616"
BUDGETS = (128, 256, 512, 1024)
CONFIG = dict(tenant_hex="95" * 32, estimator="heuristic", max_tokens=65536,
              safety_margin_tokens=0, safety_margin_bps=0, externalize_above_tokens=65536, defer_first_roll=True)


@dataclass(frozen=True)
class Target:
    family: str
    question: str
    shifted: str
    required: frozenset[str]
    previous_only: frozenset[str] = frozenset()
    # Same review key and identical question in the immediately preceding
    # cycle. None means no comparable question. An empty set means a miss.
    previous_required: frozenset[str] | None = None
    # Preserve the position of each absent row on multi-answer questions.
    parts: tuple[str | None, ...] = ()

    def query(self, mode):
        if mode == "partial":
            words = self.question.split()
            return " ".join(words[:(len(words) + 1) // 2])
        return {"full": self.question, "shifted": self.shifted, "none": None}[mode]


def reviewed_rows(case, drafts, annotation, records, *, bind=None):
    # Match the original numbering in source_review.catalog. A zero denotes
    # evidence the writer never produced, which no view can recover.
    numbers = {}
    previous = {}
    cells = {key: row.split() for key, row in annotation.items()}
    if any(len(row) != len(case.cycles) for row in cells.values()):
        raise ValueError("wrong cycle count")
    for i, (cycle, draft) in enumerate(zip(case.cycles, drafts, strict=True)):
        expected_keys = {key for key, row in cells.items() if row[i] != "-"}
        used = set()
        rows = {}
        for tag, bodies in records.sections(draft).items():
            if tag in ("RULE", "DECISION", "FACT"):
                for body in bodies:
                    number = numbers.setdefault((tag, body), len(numbers) + 1)
                    rows[number] = (tag, body)
        lines = {}
        for line in draft.splitlines():
            match = records.TAG.fullmatch(line.strip())
            if match:
                lines[match[1].upper(), match[2].strip()] = line.strip()
        targets = []
        current = {}
        for j, p in enumerate(cycle.probes):
            key = p.key.split("/")[1]
            if key not in expected_keys:
                continue
            if key in used:
                raise ValueError("ambiguous review key")
            used.add(key)
            ids = list(map(int, cells[key][i].split(",")))
            expected = len(p.answer) if p.family == "buried_constraint" else 1
            if len(ids) != expected or any(n and n not in rows for n in ids):
                raise ValueError("invalid review reference")
            other = cycle.probes[(j + 1) % len(cycle.probes)].question
            parts = tuple(lines[rows[n]] if n else None for n in ids)
            required = frozenset(parts) if all(ids) else frozenset()
            # Only compare the same question across adjacent cycles. An earlier
            # reviewed line can remain true even if the answer set changed.
            prior = frozenset()
            previous_required = None
            if key in previous:
                old, evidence = previous[key]
                if old.question == p.question:
                    previous_required = evidence
                    if set(old.answer) != set(p.answer):
                        prior = evidence.difference(lines.values())
            current[key] = (p, required)
            targets.append(Target(p.family, p.question, other, required, prior, previous_required, parts))
            if bind is not None:
                bind(targets[-1], case, cycle, p, previous[key][0] if previous_required is not None else None)
        previous = current
        if used != expected_keys:
            raise ValueError("unmatched review key")
        yield draft, targets


async def histories(*, bind=None):
    suite = local_suite()
    from compactbench.scenarios.generate import generate_case

    raw = subprocess.check_output(["git", "show", f"{REV}:scripts/open_eval/source_evidence.json"],
                                  cwd=Path(__file__).resolve().parents[2])
    if hashlib.sha256(raw).hexdigest() != LABEL_DIGEST:
        raise ValueError("different review file")
    labels = json.loads(raw)
    cases = [generate_case("mixed", seed, suite.difficulty, suite="practice",
                           probes=suite.probes_per_case) for seed in SEEDS]
    probes = [[[(p.key, p.question, p.answer) for p in c.probes] for c in case.cycles]
              for case in cases]
    with tempfile.TemporaryDirectory() as tmp:
        trace, writers = load_writers(Path(tmp), include_spend=True)
        import records
        for name in REVIEW:
            drafts = []
            for h, case in enumerate(cases, 26):
                frames = await replay(case, h, name, writers[name], trace())
                drafts.append([d for _, d, _ in frames])
            digest = hashlib.sha256(json.dumps([probes, drafts], separators=(",", ":")).encode())
            if digest.hexdigest() != labels[name]["digest"]:
                raise ValueError("unreviewed questions or drafts")
            for case, history, annotation in zip(cases, drafts, labels[name]["histories"], strict=True):
                yield name, list(reviewed_rows(case, history, annotation, records, bind=bind))


async def panel():
    async for name, history in histories():
        for draft, targets in history:
            yield name, draft, targets


def compile_view(session, budget, query):
    result = session.exec_command(dict(op="compile", max_tokens=budget, query=query))
    if not result["ok"]:
        raise ValueError(result["error"])
    view = result["data"]["assembled"]
    if view["total_guard_tokens"] > budget:
        raise ValueError("budget exceeded")
    block, = view["history_l0"]
    return block["text"]


def compare(draft, targets, before, after, modes):
    lines = frozenset(line.strip() for line in draft.splitlines() if line.strip())

    def retained(text):
        return lines.intersection(line.strip() for line in text.splitlines())

    for budget in BUDGETS:
        plain = compile_view(after, budget, None)
        baseline = compile_view(before, budget, None) if before else plain
        prefix = retained(plain)
        # Compile the full questions in reverse order too. Score the
        # displaced evidence against these views only after both passes.
        refocused = {}
        if "full" in modes:
            for t in reversed(targets):
                refocused[t.question] = compile_view(after, budget, t.question)
        for mode in modes:
            for target in targets:
                query = target.query(mode)
                old = compile_view(before, budget, query) if before and query else baseline
                new = compile_view(after, budget, query) if query else plain
                a, b = retained(old), retained(new)
                need = target.required
                prev = bool(need) and need <= a
                hit = bool(need) and need <= b
                others = [t for t in targets if t.question != target.question and t.required]
                lost = [t for t in others if t.required <= a and not t.required <= b]
                counts = dict(
                    views=1, available=bool(need), previous=prev, visible=hit,
                    gains=hit and not prev, losses=prev and not hit,
                    previous_split=bool(need & a) and not prev, split=bool(need & b) and not hit,
                    other_available=len(others), other_previous=sum(t.required <= a for t in others),
                    other_gains=sum(t.required <= b and not t.required <= a for t in others),
                    other_losses=len(lost), restored_by_prefix=sum(t.required <= prefix for t in lost),
                    background_lost=len(a - b - need), background_added=len(b - a - need),
                    previous_changed=old != baseline, changed=new != plain, different=old != new)
                if mode == "full":
                    if refocused[query] != new:
                        raise ValueError("view changed across question order")
                    counts["restored_by_question"] = sum(
                        t.required <= retained(refocused[t.question]) for t in lost)
                yield mode, target.family, budget, counts


async def run(args):
    sys.path.insert(0, str(BINDINGS))
    from compressllm import CompressLlmSession
    totals = defaultdict(Counter)
    async for name, draft, targets in panel():
        with ExitStack() as stack:
            def open_session(lib):
                session = stack.enter_context(CompressLlmSession(CONFIG, str(lib.resolve())))
                result = session.exec_command(dict(op="ingest_turn", role="assistant", content=draft))
                if not result["ok"] or compile_view(session, CONFIG["max_tokens"], None) != draft:
                    raise ValueError("draft was not ingested verbatim")
                return session

            before = open_session(args.compare_to) if args.compare_to else None
            after = open_session(args.library)
            for mode, family, budget, counts in compare(draft, targets, before, after, args.query):
                totals[mode].update(counts)
                if args.details:
                    for key in (name, family, budget):
                        totals[f"{mode}/{key}"].update(counts)
    print(json.dumps(totals, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--compare-to", type=Path, help="default reference is the unfocused view")
    parser.add_argument("--query", nargs="+", choices=("full", "partial", "shifted", "none"),
                        default=["full"])
    parser.add_argument("--details", action="store_true")
    sys.addaudithook(offline)
    args = parser.parse_args()
    if len(set(args.query)) != len(args.query):
        parser.error("duplicate query mode")
    asyncio.run(run(args))
