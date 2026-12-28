"""Replay saved readings as independent, amendable facts in rolling quote chains."""
import sys
from collections import Counter
from dataclasses import replace
from itertools import product

from . import quote_pilot, quote_transfer
from .gap_replay import offline
from .quote_authority import VERDICTS, reports
from .quote_chain import Binding, Chain, advance, render
from .quote_chain_study import annotations, replay_path
from .quote_review import mentions
from .quote_study import cases

EDITS = ({}, {"project": "local"}, {"ruling": "approved"})


def bind(example, reply, registry):
    name = reply["project"]
    if not name or name == "unknown" or not mentions(example.evidence, name):
        return Binding("unknown", reply["ruling"])
    if registry and name not in registry:
        return Binding("unknown", reply["ruling"])
    return Binding("local" if name == example.active else "foreign", reply["ruling"])


def readings(examples, replies, registry):
    result = {}
    stats = Counter()
    for key, example in examples.items():
        reply = replies["source-" + key]
        observation = bind(example, reply, registry)
        local = example.project == example.active
        expected = Binding("local" if local else "foreign", example.ruling)
        result[example.group, local, example.ruling] = observation, expected
        stats["unknown_project"] += observation.project == "unknown"
        exact = True
        for name, change in zip(("now", "moved", "approved"), EDITS, strict=True):
            actual = replace(observation, **change).eligible()
            wanted = replace(expected, **change).eligible()
            stats[name] += actual == wanted
            stats[name + "_open"] += actual is None
            stats[name + "_wrong"] += actual is not None and actual != wanted
            exact &= actual == wanted
        stats["complete"] += exact
    print("registry" if registry else "mention", dict(stats))
    return result


def score(chains, paths, expected, guarded, stats):
    resolved = {a: b.eligible() for a, b in expected.items()}
    # Pasted meetings are supplied as operative to isolate the tool readings.
    actual = [c.outcomes({}, guarded=guarded) for c in chains]
    wanted = [replay_path(paths[c.row.topic], resolved, guarded) for c in chains]
    bad = sum(y not in choices for choices, y in zip(actual, wanted, strict=True))
    open_count = sum(len(choices) > 1 for choices in actual)
    stats.update(frames=1, exact=not bad and not open_count, wrong=bool(bad),
                 unresolved=not bad and open_count > 0, wrong_topics=bad, open_topics=open_count)


def simulate(case, groups, table, offset, results):
    # Stagger the six controlled readings by source so several disputes coexist.
    settings = list(product((True, False), VERDICTS))
    previous = ""
    expected = {}
    for i, (cycle, paths) in enumerate(zip(case.cycles, annotations(case), strict=True)):
        scope, chains = advance(previous, i, cycle.turns)
        for k, chain in enumerate(chains):
            for step in chain.steps:
                if not step.reported or not step.source.startswith((f"t{i}.", f"u{i}.")):
                    continue
                if step.carrier == "sync":
                    observed = truth = Binding("local", "approved")
                else:
                    group = groups[step.address]
                    observed, truth = table[(group,) + settings[(offset + group) % len(settings)]]
                expected[step.address] = truth
                chain = chain.amend(step.address, project=observed.project, ruling=observed.ruling)
            chains[k] = chain
        previous = render(scope, chains)
        decoded = [Chain.parse(line) for line in previous.splitlines()[1:]]
        if decoded != chains:
            raise ValueError("lost a binding")
        for guarded in (False, True):
            score(decoded, paths, expected, guarded, results[guarded, "now"])
            for k, chain in enumerate(decoded):
                for step in chain.steps:
                    if not step.source.startswith("t"):
                        continue
                    for change in EDITS[1:]:
                        edited = chain.amend(step.address, **change)
                        restored = Chain.parse(edited.render())
                        if restored != edited:
                            raise ValueError("lost an amendment")
                        target = {**expected, step.address: replace(expected[step.address], **change)}
                        score(decoded[:k] + [restored] + decoded[k+1:], paths, target,
                              guarded, results[guarded, "amended"])


def run():
    panel = list(cases())
    examples = quote_pilot.panel()
    replies = quote_transfer.load(quote_pilot, examples, "authority")
    # A supplied project registry is an additional input, independent of a trial's ruling.
    projects = {next(iter(reports(case))).scope for case in panel}
    for registry in (None, projects):
        table = readings(examples, replies, registry)
        results = {(g, name): Counter() for g in (False, True) for name in ("now", "amended")}
        index = 0
        for case in panel:
            groups = {(r.source, r.focus): j for j, r in enumerate(reports(case), index)}
            index += len(groups)
            for offset in range(6):
                simulate(case, groups, table, offset, results)
        for key, stats in results.items():
            print(key, dict(stats))


if __name__ == "__main__":
    sys.addaudithook(offline)
    run()
