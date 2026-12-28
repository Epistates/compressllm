"""Measure complete evidence after a forced roll, snapshot and runtime restart."""
import argparse
import asyncio
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .focus_replay import BINDINGS, BUDGETS, CONFIG, offline, panel


def retained(blocks):
    """Ignore only the native historical label and source citations."""
    rows = set()
    for block in blocks:
        text = re.sub(r"^\[(?:past Assistant (?:excerpt|turn \d+) #\d+|later draft #\d+ after #\d+)\] ", "", block)
        for line in text.splitlines():
            rows.add(re.sub(r"(?: \[#\d+\])+$", "", line.strip()))
    return rows


def replay(path, draft, targets):
    payload = dict(draft=draft, questions=[t.question for t in targets], budgets=BUDGETS)
    out = subprocess.check_output([path], input=json.dumps(payload).encode())
    return json.loads(out)


def previous_recent(library, draft, targets):
    """The same two unrolled turns through the earlier native bridge."""
    from compressllm import CompressLlmSession

    def call(op, **kwargs):
        result = session.exec_command(dict(op=op, **kwargs))
        effects = result.get("pending_effects", [])
        if not result["ok"] or any(e["kind"] != "constraint_classifier" for e in effects):
            raise ValueError("unexpected bridge response")
        return result["data"]

    with CompressLlmSession(CONFIG, str(library.resolve())) as session:
        call("ingest_turn", role="assistant", content=draft)
        call("ingest_turn", role="user", content="Continue.")
        for budget in BUDGETS:
            for target in targets:
                view = call("compile", max_tokens=budget, query=target.question)["assembled"]
                if view["total_guard_tokens"] > budget or view["history_l0"][-1]["text"] != "Continue.":
                    raise ValueError("invalid previous view")
                yield retained(b["text"] for i in range(4) for b in view[f"history_l{i}"])


def score(draft, targets, views, previous=None):
    source = {line.strip() for line in draft.splitlines() if line.strip()}
    (fresh, _), (recent, _), (cold, reopened), (indexed, widened) = views
    schedule = ((budget, target) for budget in BUDGETS for target in targets)
    stages = dict(fresh=fresh, recent=recent, cold=cold, reopened=reopened,
                  indexed=indexed, widened=widened)
    for (budget, target), *row in zip(schedule, *stages.values(), strict=True):
        if any(view["guard"] > budget for view in row):
            raise ValueError("budget exceeded")
        by_stage = dict(zip(stages, row, strict=True))
        lines = {key: source & retained(view["blocks"]) for key, view in by_stage.items()}
        need = target.required
        hits = {key: bool(need) and need <= visible for key, visible in lines.items()}
        read = by_stage["reopened"]["read"]
        counts = dict(views=1, available=bool(need), reads=read,
                      read_bytes=len(draft.encode()) if read else 0, **hits)
        for key, view in by_stage.items():
            counts[f"{key}_guard"] = view["guard"]
        for name, left, right in (("cold", "fresh", "cold"), ("indexed", "fresh", "indexed"),
                                  ("roll", "recent", "cold"), ("vs_cold", "cold", "indexed"),
                                  ("reopened", "cold", "reopened"), ("widened", "indexed", "widened")):
            counts[f"{name}_losses"] = hits[left] and not hits[right]
            counts[f"{name}_gains"] = hits[right] and not hits[left]
        for left, right in (("cold", "reopened"), ("indexed", "widened")):
            counts[f"{left}_rows_lost"] = len(lines[left] - lines[right])
            counts[f"{left}_changed"] = by_stage[left]["blocks"] != by_stage[right]["blocks"]
        if previous is not None:
            earlier = next(previous)
            before = bool(need) and need <= earlier
            counts.update(previous_recent=before, recent_gains=hits["recent"] and not before,
                          recent_losses=before and not hits["recent"])
        yield budget, target.family, counts


async def run(args):
    sys.path.insert(0, str(BINDINGS))
    totals = defaultdict(Counter)
    async for name, draft, targets in panel():
        views = replay(args.runner, draft, targets)
        previous = previous_recent(args.previous_library, draft, targets) if args.previous_library else None
        for budget, family, counts in score(draft, targets, views, previous):
            for key in ("all", str(budget), family, name):
                totals[key].update(counts)
    print(json.dumps(totals, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--previous-library", type=Path, help="compare recent unrolled turns with a prior bridge")
    sys.addaudithook(offline)
    asyncio.run(run(parser.parse_args()))
