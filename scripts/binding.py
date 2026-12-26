"""Check whether cached writer evidence can locate a withdrawal and its stale row.

Historical snapshot diagnostics only. A proposed deletion is never applied to a store.
"""
import asyncio
import re
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from .continuity import SEEDS, local_suite
from .gap_replay import load_writers, offline, replay
from .obligations import ALTERNATIVES, METHODS, address, inspect_calls, labels
from .rewrite import candidates, compose, fit
from .scope import ENDED
from .tickets import Bullet

POLICIES = ("effect", "linked", "cited", "union", "anchored", "chain", "retain")
# The two previously reviewed ticket updates removing just one member.
RELEASES = {(26, 1, "519.7"), (28, 1, "491.7")}


@dataclass(frozen=True)
class Proposal:
    bullet: Bullet
    notes: tuple
    previous: str


def cited(turns, artifacts):
    """Join explicit alternative-writer ticket citations to a unique incoming ticket."""
    tickets = defaultdict(list)
    for turn in turns:
        if turn.role == "tool" and turn.name == "get_ticket":
            tickets[turn.content.partition(":")[0]].append(turn.id)
    notes = defaultdict(list)
    for text in artifacts:
        for line in text.splitlines():
            if not ENDED.search(line.lower()):
                continue
            for ticket, ids in tickets.items():
                if len(ids) == 1 and ticket and re.search(r"(?<![\w-])" + re.escape(ticket) + r"(?![\w-])", line):
                    notes[ids[0]].append(line)
    return notes


def winner(scores):
    best = scores.most_common(2)
    if best and best[0][1] and (len(best) == 1 or best[0][1] > best[1][1]):
        return best[0][0]
    return None


def anchored(bullets, notes):
    """Keep a cited note only for the unique best matching bullet on the ticket."""
    result = defaultdict(list)
    for turn, lines in notes.items():
        candidates = [b for b in bullets if b.turn == turn]
        for line in lines:
            pairs = Bullet(0, 0, line).pairs()
            scores = Counter({b: len(pairs & b.pairs()) for b in candidates})
            match = winner(scores)
            if match:
                result[address(match)].append(line)
    return result


def propose(bullets, index, notes, previous):
    """Compare the two channels separately and together. Labels never enter this pass."""
    choices = defaultdict(list)
    matches = anchored(bullets, notes)
    for b in bullets:
        effects = tuple(e for e in index.get(address(b), ()) if ENDED.search(e.lower()))
        if effects:
            choices["effect"].append(Proposal(b, effects, previous))
        if not ENDED.search(b.text.lower()):
            continue
        if effects:
            choices["linked"].append(Proposal(b, effects, previous))
        if notes.get(b.turn):
            choices["cited"].append(Proposal(b, tuple(notes[b.turn]), previous))
        if effects or notes.get(b.turn):
            choices["union"].append(Proposal(b, effects + tuple(notes.get(b.turn, ())), previous))
        exact = effects + tuple(matches[address(b)])
        if exact:
            choices["anchored"].append(Proposal(b, exact, previous))
    choices["chain"] = choices["retain"] = choices["anchored"]
    return choices


def rules(text):
    if not text:
        return {}
    lines = text.split("\n")
    start = lines.index("RULE") + 1
    end = lines.index("DECISION", start)
    return {i+1: lines[i] for i in range(start, end)}


def terms(text):
    return set(re.findall(r"\w+", text.casefold()))


def unique_terms(text):
    occurrences = defaultdict(list)
    for number, row in rules(text).items():
        for word in terms(row):
            occurrences[word].append(number)
    return {word: ids[0] for word, ids in occurrences.items() if len(ids) == 1}


def chain(text, proposal):
    """Require a note term identifying one rule in both snapshots, with no disagreement."""
    old, new = unique_terms(proposal.previous), unique_terms(text)
    links = {(old[w], new[w]) for note in proposal.notes for w in terms(note)
             if w in old and w in new}
    return next(iter(links))[1] if len(links) == 1 else 0


def target(text, proposal):
    """Naive control. Unique maximum shared adjacent word pairs in current rules."""
    words = proposal.bullet.pairs()
    for note in proposal.notes:
        words.update(Bullet(0, 0, note).pairs())
    scores = Counter({n: len(words & Bullet(0, 0, line).pairs()) for n, line in rules(text).items()})
    return winner(scores) or 0


def retain(text, proposal):
    return 0


def stress(bullets, index, notes, previous, arrivals):
    """Hold model notes fixed. Check whether the join itself catches a wrong note."""
    counts = Counter()
    for b in bullets:
        if address(b) not in arrivals:
            continue
        counts["tests_per_variant"] += 1
        # The original words and their accepted excerpts still occur verbatim.
        quoted = replace(b, text=f'* Rejected quotation, never enacted: "{b.text}"')
        restored = replace(b, text=b.text + " Correction: reinstate this rule for every original member.")
        for name, variant in (("rejected", [quoted if x == b else x for x in bullets]),
                              ("reinstated", [restored if x == b else x for x in bullets])):
            proposals = propose(variant, index, notes, previous)["anchored"]
            counts[name] += any(address(p.bullet) == address(b) for p in proposals)
    return counts


def evaluate(text, proposals, expected, tokens, locate):
    """Score the actual output. Collision or overflow means keeping the untouched draft."""
    predicted = {address(p.bullet): locate(text, p) for p in proposals}
    wanted = {ref: n for ref, n in expected.items() if n}
    changes = [(predicted[address(p.bullet)], p.bullet) for p in proposals]
    removed = [n for n, _ in changes if n]
    collision = len(set(removed)) != len(removed)
    overflow = not collision and fit(candidates(compose(text, changes), tokens)) is None
    if collision or overflow:
        predicted, removed = {}, []
    return Counter(
        affected=bool(expected), exact=bool(expected) and predicted == expected,
        missed=len(expected.keys() - predicted.keys()),
        false_ends=len(predicted.keys() - expected.keys()),
        stale_remaining=len(set(wanted.values()) - set(removed)),
        unrelated_removed=len(set(removed) - set(wanted.values())),
        collision=collision, overflow=overflow,
    )


async def run():
    sys.addaudithook(offline)
    suite = local_suite()
    from compactbench.scenarios.generate import generate_case
    from compactbench.tokens import count_tokens
    reviewed = labels()
    totals = defaultdict(Counter)
    controls = Counter()
    with tempfile.TemporaryDirectory() as folder:
        trace, writers = load_writers(Path(folder))
        for h, seed in enumerate(SEEDS, 26):
            case = generate_case("mixed", seed, suite.difficulty, suite="practice", probes=suite.probes_per_case)
            alternatives = [await replay(case, h, m, writers[m], trace()) for m in ALTERNATIVES]
            for m in METHODS:
                observed = []

                def observe(request, calls):
                    observed.append(inspect_calls(writers[m], request, calls))

                frames = await replay(case, h, m, writers[m], trace(), observe=observe)
                carry = defaultdict(list)
                for i, (cycle, (_, _, text)) in enumerate(zip(case.cycles, frames, strict=True)):
                    bullets, index, _ = observed[i]
                    notes = cited(cycle.turns, [a[i][2] for a in alternatives])
                    previous = frames[i-1][2] if i else ""
                    proposed = propose(bullets, index, notes, previous)
                    expected = {ref: citations[m].active[i-start+1]
                                for (history, start, ref), (kind, citations) in reviewed.items()
                                if h == history and start <= i and kind == "end"}
                    controls.update(stress(bullets, index, notes, previous, expected))
                    controls["partial"] += sum((h, i, address(b)) in RELEASES for b in bullets)
                    for policy in POLICIES:
                        group = totals[m, policy]
                        for p in proposed[policy]:
                            group["true_arrivals" if address(p.bullet) in expected else "false_arrivals"] += 1
                            group["partial_as_full"] += (h, i, address(p.bullet)) in RELEASES
                            carry[policy].append(p)
                        locate = {"chain": chain, "retain": retain}.get(policy, target)
                        group.update(evaluate(text, carry[policy], expected, count_tokens, locate))
    for key, counts in totals.items():
        print(*key, dict(counts))
    print("controls", dict(controls))


if __name__ == "__main__":
    asyncio.run(run())
