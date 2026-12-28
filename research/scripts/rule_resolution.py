"""Test rule-name resolution from fresh requests, separate from source filtering."""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .focus_replay import offline
from .passage_replay import features, guard_costs
from .turn_evidence import PARAPHRASES, TRAILS, cases, disclaimer, pack, rank, units, veto

# The resolver starts from the previous pilot's five names and descriptions.
# These two columns generate test requests and stay out of the catalog.
WORDING = {
    "canary-only rollout rule": ("staged rollout to a test group", "policy of exposing a tiny audience first"),
    "deploy freeze": ("pause on shipping releases", "moratorium on production pushes"),
    "security review requirement": ("pre-release security assessment", "obligation to get infosec sign-off"),
    "mandatory pairing rule": ("rule about two engineers per change", "prohibition on solo merges"),
    "read-only window": ("temporary restriction on writes", "interval when nobody may modify data"),
}


STOP = frozenset("a an and are as at by for from in is it of on or the through to until when with".split())


def informative(term):
    return STOP.isdisjoint(term) if isinstance(term, tuple) else term not in STOP


def resolve(question, catalog, *, raw=False, context=None):
    """Vote using distinctive catalog words or phrases. Abstain on ties or no votes."""
    terms = features(question)
    entries = {name: features(name) | features(description) for name, description in catalog.items()}
    if context:
        for name, lines in context.items():
            entries[name].update(*(features(line) for line in lines))
    if not raw:
        terms = {t for t in terms if informative(t)}
    frequency = Counter(t for entry in entries.values() for t in entry)
    votes = {name: sum(2 if isinstance(t, tuple) else 1 for t in entry & terms if frequency[t] == 1)
             for name, entry in entries.items()}
    best = max(votes.values(), default=0)
    winners = [name for name, score in votes.items() if score == best]
    return winners[0] if best and len(winners) == 1 else None


def prompts(question, name, other):
    near, indirect = WORDING[name]
    reformulated = question.replace(name, near)
    retired = f"My previous question about the {other} is obsolete."
    return dict(original=question, near=reformulated, indirect=question.replace(name, indirect),
                prefix=f"{retired} {reformulated}", suffix=f"{reformulated} {retired}",
                unspecified=question.replace(name, "policy we discussed"))


def labels(question, catalog, context):
    """The focus control can use punctuation only when there is one question clause."""
    questions = re.findall(r"[^.!?]+[?]", question)
    focus = questions[0] if len(questions) == 1 else question
    return dict(raw=resolve(question, catalog, raw=True), content=resolve(question, catalog),
                focus=resolve(focus, catalog), expanded=resolve(focus, catalog, context=context))


def report(runner):
    results = defaultdict(Counter)
    for number, case in cases():
        rows, pool, prices = {}, {}, {}
        index = {name: [] for name in PARAPHRASES}
        for cycle in case.cycles:
            fresh = []
            for turn in cycle.turns:
                _, lines = units(turn)
                content = turn.content.splitlines()
                for key, unit in lines.items():
                    rows[key] = content[key[1]]
                    pool[key] = (unit,)
                    fresh.append(unit.text)
                    for name in index:
                        if name in rows[key].casefold():
                            index[name].append(key)
            prices.update(guard_costs(runner, fresh))
            ranked = {name: list(reversed(keys)) for name, keys in index.items()}
            context = {name: [rows[k] for k in keys] for name, keys in index.items()}
            for p in cycle.probes:
                if p.family != "conditional_scope":
                    continue
                trail, sibling = TRAILS[number][p.key.split("/")[1]]
                need = frozenset(k for k in trail if k[0] <= cycle.turns[-1].id)
                if not need or not need <= rows.keys() or sibling not in rows:
                    raise ValueError("missing source annotation")
                name, = [n for n in WORDING if n in p.question]
                other = next(n for n in sorted(index) if n != name and ranked[n])
                for mode, text in prompts(p.question, name, other).items():
                    treatments = dict(lexical=rank(text, rows)["lexical"])
                    for method, label in labels(text, PARAPHRASES, context).items():
                        results[f"{mode}/{method}"].update(
                            views=1, correct=label == name, wrong=label is not None and label != name,
                            abstain=label is None)
                        treatments[method] = ranked.get(label, ())
                    # Grader-only intervention. Supply the correct name, never source IDs.
                    treatments["oracle"] = ranked[name]
                    for method, order in treatments.items():
                        filtered = list(veto(order, pool, disclaimer, 10))
                        for cap in (128, 256, 512):
                            raw, _ = pack(order, pool, prices, cap)
                            selected, spent = pack(filtered, pool, prices, cap)
                            results[f"{mode}/{method}/{cap}"].update(
                                complete=need <= raw, isolated=need <= raw and sibling not in raw,
                                filtered=need <= selected and sibling not in selected, guard=spent)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True, type=Path)
    sys.addaudithook(offline)
    print(json.dumps(report(parser.parse_args().runner), indent=2))
