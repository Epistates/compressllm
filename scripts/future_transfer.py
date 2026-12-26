"""Compare fixed handoffs under one reader using verified one-update screens."""
from collections import defaultdict
from itertools import combinations

from . import future_screen as screen
from .change_pilot import key
from .futures import READ, parse_read, waves

VIEWS = ("before", "after", "buffered")


def slots(report):
    """Recover the exact reader requests, including each precommitted buffer choice."""
    selected = {row["case"]: row["read"] for row in report["buffer"]["choices"]}
    result = {stage: {} for stage in (*screen.READS, "buffered")}
    for row in report["trace"]:
        case, ids = row["case"], row["requests"]
        for stage in screen.READS:
            if stage in ids:
                result[stage][case] = ids[stage]
        if selected[case] in ids:
            result["buffered"][case] = ids[selected[case]]
    return result


def outcomes(index, answers):
    return {stage: {case: answers[name] for case, name in requests.items()}
            for stage, requests in index.items()}


def contrasts(panel, cases, left, right):
    """Count complete four-decision comparisons gained and lost, even on equal totals."""
    row = screen.paired_effect(cases, left, right)
    groups = defaultdict(list)
    for case, (_, target) in cases.items():
        i, version, _ = case
        w = panel[i, version]
        groups[w.family, w.example, version].append((case, target[0]))
    for group in groups.values():
        a, b = (all((view.get(s) or (None,))[0] == expected for s, expected in group)
                for view in (left, right))
        row.update(four_gained=b and not a, four_lost=a and not b)
    return row


class Transfer:
    """One deduplicated read wave. Only the local runner supplies verified sources."""

    def __init__(self, reader, sources):
        self.reader = reader
        self.writers = {}
        self.cached = {}
        jobs = {}
        self.checkpoints = {}
        logical = 0
        for writer in sorted(sources):
            report, reads = sources[writer]
            if report["panel"] != screen.STAMP or report["model"] != writer:
                raise ValueError("unexpected source screen")
            self.checkpoints[writer] = report["checkpoint"]
            index = slots(report)
            logical += sum(len(index[stage]) for stage in screen.READS)
            if {name for stage in index.values() for name in stage.values()} != reads.keys():
                raise ValueError("reader requests differ from the verified trace")
            own = {}
            for name, (job, reply) in reads.items():
                if key(job) != name or job["messages"][0]["content"] != READ:
                    raise ValueError("expected a frozen reader request")
                jobs[name] = job
                own[name] = parse_read(job, reply)
                if reader == writer:
                    # A failed read is still a measurement. Never retry it here.
                    self.cached[name] = own[name]
            self.writers[writer] = index, outcomes(index, own)
        self.pending = {k: v for k, v in jobs.items() if k not in self.cached}
        self.requests = dict(logical=logical, distinct=len(jobs), reused=len(self.cached),
                             new=len(self.pending))
        self.STAMP = key(["transfer-v1", screen.STAMP, reader, self.checkpoints])

    def experiment(self, panel, tokens):
        usage = {}
        wave = waves(tokens, usage)
        if not self.pending:
            # An exact overlap can be scored offline without any new receipts.
            yield "transfer", {}
        replies = yield from wave("transfer", self.pending)
        answers = self.cached | {k: parse_read(job, replies[k]) for k, job in self.pending.items()}
        cases = screen.events(panel)
        reports, common = {}, {}
        for writer, (index, own) in self.writers.items():
            parsed = outcomes(index, answers)
            common[writer] = parsed
            report = screen.score(panel, cases, parsed)
            report["versus_self"] = {
                stage: contrasts(panel, cases, own[stage], parsed[stage])
                for stage in (*screen.READS, "buffered")}
            reports[writer] = report
        pairs = []
        for left, right in combinations(common, 2):
            delta = {stage: contrasts(panel, cases, common[left][stage], common[right][stage])
                     for stage in VIEWS}
            pairs.append(dict(baseline=left, candidate=right, views=delta))
        return dict(source_panel=screen.STAMP, sources=self.checkpoints, writers=reports,
                    pairwise=pairs, requests=self.requests, cost=usage)
