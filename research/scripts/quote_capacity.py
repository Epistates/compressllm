"""Price one pending report beside every ordinary row from each archived writer."""
import asyncio
import sys
import tempfile
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path

from .continuity import REVIEW
from .gap_replay import load_writers, offline, replay
from .quote_authority import FORMS, VERDICTS, interpret, minutes, reports, serialize
from .quote_memory import pack, score, unpack as read_lists
from .quote_replay import background
from .quote_study import cases
from .refit import unpack


POLICIES = ("linked", "wide", "fallback", "document")


def price(report, blocks, cost, results):
    @lru_cache(maxsize=None)
    def fit(limit, topic):
        fitted = pack(report.scope, report.before, limit, "answers", cost, protect=topic)
        _, rows = read_lists(fitted)
        lost = sum(score(old.quotes, False)[0] - score(new.quotes, False)[0]
                   for old, new in zip(report.before, rows, strict=True))
        return fitted, lost

    for form, near, vote, reverse in product(FORMS, *[(False, True)] * 3):
        layout = dict(form=form, near_scope=near, near_vote=vote, reverse=reverse)
        for project, ruling in product((report.scope, "Juniper"), VERDICTS):
            lines, k = minutes(report, project, ruling, **layout)
            for policy in POLICIES:
                first = "linked" if policy == "fallback" else policy
                text = serialize(report, lines, k, first)
                _, _, op, (_, owner), (_, verdict) = interpret(text)
                if policy == "fallback" and (owner is None or verdict is None):
                    text = serialize(report, lines, k, "wide")
                    _, _, op, (_, owner), (_, verdict) = interpret(text)
                bound = owner == project and verdict == ruling
                for block in blocks:
                    used = cost(block + text)
                    stats = results[policy]
                    stats.update(trials=1, fits=used <= 1024, supported=used <= 1024 and bound,
                                 tokens=used, overflow=max(0, used - 1024))
                    stats["peak"] = max(stats["peak"], used)
                    if policy not in ("wide", "fallback"):
                        continue
                    _, evidence = text.split("\nEvidence ")
                    suffix = "Evidence " + evidence
                    lists, lost = fit(1024 - cost(block) - cost(suffix), op[0])
                    compact = lists + suffix
                    size = cost(block + compact)
                    _, _, actual, (_, who), (_, status) = interpret(compact)
                    if size > 1024 or (actual, who, status) != (op, project, ruling):
                        raise ValueError("pending evidence failed to survive")
                    stats.update(refit=1, charged=size, lost=lost, intact=lost == 0)
                    stats["worst_loss"] = max(stats["worst_loss"], lost)


async def run():
    panel = list(cases())
    from compactbench.tokens import count_tokens

    results = {p: Counter() for p in POLICIES}
    with tempfile.TemporaryDirectory() as root:
        trace, writers = load_writers(Path(root), include_spend=True)
        for h, case in enumerate(panel, 26):
            blocks = [[] for _ in case.cycles]
            for method in REVIEW:
                frames = await replay(case, h, method, writers[method], trace())
                for group, (_, _, text) in zip(blocks, frames, strict=True):
                    rows = [r for r in unpack(text) if r.tag != "OPTIONS"]
                    group.append(background(rows, count_tokens))
            for report in reports(case):
                cycle = int(report.source[1:].split(".")[0])
                price(report, blocks[cycle], count_tokens, results)
    for policy, stats in results.items():
        print(policy, dict(stats))


if __name__ == "__main__":
    sys.addaudithook(offline)
    asyncio.run(run())
