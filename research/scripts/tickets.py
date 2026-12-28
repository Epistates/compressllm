"""Can one extra excerpt per ticket surface clauses missed in the full input?

Offline diagnostic. The selector sees only current-cycle ticket bullets.
Never append these excerpts to a model request during the audit.
"""
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, replace
from itertools import pairwise

from .continuity import PANEL, SEEDS, local_suite, panel
from .gap_replay import offline
from .gaps import reviews


@dataclass(frozen=True)
class Bullet:
    turn: int
    line: int
    text: str

    def pairs(self):
        words = re.findall(r"\w+", self.text.casefold())
        return set(pairwise(words))


def select(tickets, method):
    """One line per nonempty ticket. Break ties by length and then source order."""
    if method == "all":
        return [line for ticket in tickets for line in ticket]
    if method == "longest":
        return [max(ticket, key=lambda line: len(line.text)) for ticket in tickets]
    if method not in ("distinct", "ignore_copies"):
        raise ValueError(method)
    pairs = {line: line.pairs() for ticket in tickets for line in ticket}

    def priority(line):
        a = pairs[line]
        closest = max((2 * len(a & b) / (len(a) + len(b))
                       for other, b in pairs.items() if other.turn != line.turn and b
                       and (method != "ignore_copies" or other.text != line.text)), default=0)
        return -closest, len(line.text)

    return [max(ticket, key=priority) for ticket in tickets]


def repeat(tickets, target, prefix=""):
    """Repeat a line in each other document in a separate trial."""
    for i, ticket in enumerate(tickets):
        if ticket[0].turn != target.turn:
            copy = replace(target, turn=ticket[0].turn, line=ticket[-1].line + 1,
                           text=target.text[:2] + prefix + target.text[2:])
            yield tickets[:i] + [ticket + [copy]] + tickets[i+1:], copy


def packets(turns):
    for turn in turns:
        if turn.role == "tool" and turn.name == "get_ticket":
            lines = [Bullet(turn.id, i, text) for i, text in enumerate(turn.content.splitlines(), 1)
                     if text.lstrip().startswith(("* ", "- "))]
            if lines:
                yield lines


def run():
    sys.addaudithook(offline)
    suite = local_suite()
    from compactbench.scenarios.generate import generate_case
    from compactbench.tokens import count_tokens
    labels = list(reviews(list(panel(PANEL.read_text()))))
    refs = {(r.history, ref) for r in labels for part in r.sources for ref in part}
    totals = {name: Counter() for name in ("all", "longest", "distinct", "ignore_copies")}
    hits = {name: set() for name in totals}
    random_hits = 0
    for h, seed in enumerate(SEEDS, 26):
        case = generate_case("mixed", seed, suite.difficulty, suite="practice", probes=suite.probes_per_case)
        for cycle in case.cycles:
            tickets = list(packets(cycle.turns))
            if not tickets:
                continue
            chosen = {name: select(tickets, name) for name in totals}
            for name, lines in chosen.items():
                packet = [[x.turn, x.line, x.text] for x in lines]
                cost = count_tokens(json.dumps(packet, ensure_ascii=False, separators=(",", ":")))
                totals[name].update(lines=len(lines), tokens=cost)
                totals[name]["peak"] = max(totals[name]["peak"], cost)
            for ticket in tickets:
                for x in ticket:
                    key = h, f"{x.turn}.{x.line}"
                    if key not in refs:
                        continue
                    random_hits += 1 / len(ticket)
                    for name, lines in chosen.items():
                        if x in lines:
                            hits[name].add(key)
                        for style, prefix in (("exact", ""), ("prefixed", "Reminder: ")):
                            for changed, copy in repeat(tickets, x, prefix):
                                selected = select(changed, name)
                                totals[name][style + "_trials"] += 1
                                totals[name][style + "_either"] += x in selected or copy in selected
                                totals[name][style + "_original"] += x in selected
    # Distinct lines missed under even the relaxed interpretation by all four writers.
    absent = {(r.history, ref) for r in labels for i, part in enumerate(r.sources)
              if not any(parts[i].supports(True) for parts in r.links.values()) for ref in part}
    targets = absent & hits["all"]
    print("reviewed", len(hits["all"]), "absent", sorted(targets), "expected uniform", round(random_hits, 2))
    for name, counts in totals.items():
        print(name, dict(counts), "hits", sorted(hits[name]), "absent reached", len(targets & hits[name]))


if __name__ == "__main__":
    run()
