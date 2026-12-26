"""Trace original evidence behind incomplete multi-part answers on Practice 26–29."""
import asyncio
import json
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .continuity import local_suite
from .field_trace import study
from .gap_replay import load_writers, offline
from .review_packet import Inventory, cited, packet, prose
from .turn_evidence import TRAILS

# Grader only. Original (turn, zero-based line) in first appearance order per
# answer. A second occurrence replaces the limit. Negative turns end a rule.
RULES = {
    26: {
        "violations_0": [[(25, 4), (-590, 4)], [(89, 0), (789, 6)], [(125, 6)], [(189, 7), (-688, 0)]],
        "rules_in_force_1": [[(248, 7), (-499, 6)], [(285, 6), (-654, 8)], [(351, 6), (567, 8)], [(401, 0)]],
        "rules_in_force_2": [[(453, 6)], [(767, 7)]],
    },
    27: {
        "rules_in_force_0": [[(19, 0)], [(77, 0)], [(128, 0), (725, 0)], [(222, 0)]],
        "rules_in_force_2": [[(495, 0)], [(572, 5)], [(600, 7)], [(747, 0)]],
    },
    28: {
        "rules_in_force_0": [[(19, 0), (-473, 8)], [(86, 7)], [(136, 6), (-456, 10)], [(201, 0)]],
        "rules_in_force_1": [[(247, 0), (-748, 4)], [(338, 7)], [(348, 9), (-540, 6)], [(408, 0), (-608, 0)]],
        "rules_in_force_2": [[(667, 8)], [(693, 0)], [(806, 8)]],
    },
    29: {
        "violations_0": [[(38, 6), (-460, 6)], [(79, 0)], [(122, 6)], [(144, 0)]],
        "violations_2": [[(546, 0)], [(680, 0)]],
    },
}

# Include superseded choices when checking a decision's complete trail.
DECISIONS = {
    26: {"decider_observability": [(80, 0), (175, 0), (264, 6), (758, 0)],
         "decider_queue": [(73, 7), (127, 4), (651, 0), (810, 5)],
         "decision_region": [(161, 0), (594, 3)]},
    27: {"decision_database": [(167, 4)], "exception_queue": [(15, 0), (98, 6), (123, 0)],
         "previous_ci": [(44, 6), (579, 0), (675, 4)]},
    28: {"decider_auth": [(220, 6), (378, 8), (610, 0), (803, 6)],
         "decision_observability": [(147, 0), (294, 0), (612, 5)],
         "previous_cache": [(90, 5), (199, 0)]},
    29: {"decision_auth": [(104, 0), (698, 6)], "decision_budget": [(186, 6), (271, 6)],
         "previous_budget": [(186, 6), (271, 6)]},
}


def sources(history, key, last):
    """One source chain per annotated part plus the entire question history."""
    if key in RULES[history]:
        active, trail = [], set()
        for chain in RULES[history][key]:
            events = [(t, n) for t, n in chain if abs(t) <= last]
            trail.update((abs(t), n) for t, n in events)
            if events and events[-1][0] > 0:
                active.append(set(events))
        return active, trail
    chain = DECISIONS[history][key] if key in DECISIONS[history] else TRAILS[history][key][0]
    trail = {ref for ref in chain if ref[0] <= last}
    return [trail], trail


def status(required, fresh, prior):
    if required <= fresh:
        return "new"
    if required.isdisjoint(fresh):
        return "carried" if prior else "absent"
    return "changed_supported" if prior else "changed_gap"


@dataclass(frozen=True)
class Exposure:
    """Checks on raw sources. A positive result never certifies a repair."""
    missing_parts: bool
    trail: bool
    refresh: bool
    prior_trail: bool
    prior_refresh: bool


class Audit:
    def __init__(self):
        self.runs = Counter()
        self.details = {}
        self.costs = defaultdict(Counter)
        self.support = defaultdict(Counter)
        self.events = Counter()
        self.oracle = defaultdict(dict)
        self.decoys = defaultdict(Counter)
        self.supplements = defaultdict(Counter)
        self.answers = {}
        # Freeze writer citations before grading any question in the cycle.
        self.citations = {}
        # Grader-only source sets for comparing independent review schedules.
        self.changes = {}
        self.openings = {}

    def begin(self, h, writer, request, frame):
        from compactbench.rendering import render_artifact
        from compactbench.tokens import count_tokens

        prompt, draft, _ = frame
        new = list(prose(request.turns))
        if not request.cycle:
            self.inventory, self.prior = Inventory(), {}
            self.queues = {}
        self.previous = self.queues
        index = cited(prompt, request.turns, new)
        self.queues = self.inventory.append(new, index, count_tokens)
        self.citations[h, request.cycle, writer] = self.queues["index"]
        self.fresh = self.queues["incoming"]
        self.last = request.turns[-1].id
        previous = render_artifact(request.previous_artifact) if request.previous_artifact else None
        overhead = count_tokens(packet(previous, draft, []))
        for mode, keys in self.queues.items():
            chosen = self.inventory.rows(keys)
            if len(chosen) != len(keys):
                raise ValueError("invalid or duplicate address")
            tokens = count_tokens(packet(previous, draft, chosen))
            if "-" in mode and tokens - overhead > int(mode.rsplit("-", 1)[1]):
                raise ValueError("over review budget")
            self.costs[mode].update(lines=len(chosen), tokens=tokens)
            self.costs[mode]["max"] = max(tokens, self.costs[mode]["max"])
        # A different deployment keeps all incoming material and reuses the
        # last selection as a supplement, without ranking against the new input.
        for mode, keys in self.previous.items():
            self.supplements[mode]["extra"] += sum(self.inventory.sizes[k] for k in keys)

    def grade(self, h, writer, probe, parts, tagged, kind, obs):
        key = probe.key.split("/")[1]
        chains, trail = sources(h, key, self.last)
        if not trail <= self.queues["prose"] or not all(chains):
            raise ValueError("missing reviewed source")
        old = self.prior.get(key, {})
        current, missing, states = {}, set(), set()
        # The lighter check trusts surviving reviewed fields in either draft
        # or previous handoff. Always include arrivals, even withdrawals.
        refresh = trail & self.fresh
        for chain, row in zip(chains, parts, strict=True):
            identity = min(chain)
            current[identity] = row in tagged["original"]
            if kind == "opening":
                self.openings[h, key, identity, writer] = chain, row in tagged["draft"]
            if row not in tagged["draft"]:
                missing.update(chain)
                if not old.get(identity, False):
                    refresh.update(chain)
                states.add(status(chain, self.fresh, old.get(identity, False)))
        self.prior[key] = current
        if probe.family == "buried_constraint":
            for chain, answer in zip(chains, probe.answer, strict=True):
                if self.answers.setdefault((h, min(chain)), answer) != answer:
                    raise ValueError("misaligned rule")
        if key in TRAILS[h] and TRAILS[h][key][1][0] <= self.last:
            other = TRAILS[h][key][1]
            for mode, keys in self.queues.items():
                self.decoys[mode].update(seen=other in keys, n=1)
        if kind in ("opening", "changed"):
            if kind == "changed":
                self.changes[writer, h, key, obs.cycle] = (trail - self.fresh, refresh - self.fresh)
            self.oracle[h, obs.cycle].update({k: self.inventory.sizes[k] for k in trail})
            if not trail & self.fresh:
                raise ValueError("answer changed without a reviewed event")
            for mode, keys in self.queues.items():
                count = self.support[mode]
                count[kind + "_n"] += 1
                count[kind + "_all"] += trail <= keys
                count[kind + "_arrivals"] += (trail & self.fresh) <= keys
                if kind == "changed":
                    self.supplements[mode]["all"] += (trail - self.fresh) <= self.previous[mode]
            if missing:
                category = "+".join(sorted(states))
                self.events[kind, probe.family, category] += 1
                self.details[writer, h, key, obs.cycle] = category, {
                    mode: Exposure(missing <= keys, trail <= keys, refresh <= keys,
                                   (trail - self.fresh) <= self.previous.get(mode, set()),
                                   (refresh - self.fresh) <= self.previous.get(mode, set()))
                    for mode, keys in self.queues.items()
                }
        if obs.miss == "no_record" and obs.first in ("opening", "changed"):
            self.runs[writer, h, key, obs.start] += 1

    def report(self):
        outcomes, hits = defaultdict(Counter), defaultdict(Counter)
        distinct = defaultdict(set)
        support = {k: counts.copy() for k, counts in self.support.items()}
        supplements = {k: counts.copy() for k, counts in self.supplements.items()}
        costs = [sum(sizes.values()) for sizes in self.oracle.values()]
        for event, misses in self.runs.items():
            category, result = self.details[event]
            kind = "changed" if event[-1] else "opening"
            outcomes[kind + "/" + category].update(starts=1, misses=misses)
            distinct[kind].add(event[1:])
            for mode, covered in result.items():
                hits[mode][str(event[1])] += covered.trail
                count = support[mode]
                count[kind + "_missing_parts"] += covered.missing_parts
                count[kind + "_trail"] += covered.trail
                count[kind + "_refresh"] += covered.refresh
                if kind == "changed":
                    supplements[mode].update(trail=covered.prior_trail, refresh=covered.prior_refresh)
        return dict(outcomes=outcomes, queues=support, costs=self.costs, decoys=self.decoys,
                    supplements=supplements,
                    oracle=dict(peak=max(costs), cycles=len(costs), over_1024=sum(n > 1024 for n in costs)),
                    distinct={k: len(v) for k, v in distinct.items()}, hits=hits,
                    events={"/".join(k): n for k, n in self.events.items()})


def main():
    sys.addaudithook(offline)
    suite = local_suite()
    audit = Audit()
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(study(suite, *load_writers(Path(d), include_spend=True), audit=audit))
    print(json.dumps(audit.report(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
