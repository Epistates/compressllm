"""Offline, supervised routing controls. Read visible JSONL, emit choice sets."""
import argparse
import json
import re
import sys

from .alias_memory import bindings
from .project_route import Address, Policy, Read, Request, candidates, linked, mentions


# Hand-supplied semantic features. Each rule requires both attributes within
# the active clause. These are development controls, not learned definitions.
FEATURES = {
    "deploy freeze": ("freeze halt pause ban blackout moratorium", "shipping deploy deployment pushes releases versions"),
    "mandatory pairing rule": ("ban prohibited prohibition forbidden", "alone solo unpaired"),
    "canary-only rollout rule": ("limited few small subset tiny", "customers audience users group"),
    "read-only window": ("blocked block disabled forbidden restriction", "writes database updates data"),
}
ATTRIBUTES = {name: tuple(set(group.split()) for group in pair) for name, pair in FEATURES.items()}
POLICIES = ("joint", "verify", "scope", "meaning", "agree", "guard")


def focus(text, projects, rules):
    """Recognize a narrow grammar of asides and reporting teams."""
    questions = re.findall(r"[^.!?]+\?", text)
    if len(questions) == 1:
        text = questions[0]
    if re.search(r"\b(?:or|not|rather than)\b", text):
        return text
    aside = re.search(r"\b(?:setting|leaving)\b[^,.!?]+\baside\b", text)
    if aside:
        text = text[:aside.start()] + " " + text[aside.end():]
    reporter = re.search(r"\b(?:flagged|reported|raised|filed) by [^.!?]*?\bteam[.!?\s]*$", text)
    if reporter:
        main, tail = text[:reporter.start()], reporter.group()
        if (len(mentions(main, projects)) == 1 and mentions(main, rules)
                and not mentions(tail, rules)
                and all(re.search(rf"\b{re.escape(p)}['’]s team\b", tail) for p in mentions(tail, projects))):
            text = main
    return text


def descriptions(clause, rules):
    if re.search(r"\b(?:not|rather than|instead of|except)\b", clause):
        return set()
    words = set(re.findall(r"\w+", clause))
    return {r for r in rules if r in ATTRIBUTES and all(words & group for group in ATTRIBUTES[r])}


def interpret(request, choices, projects, rules, semantic):
    """Interpret the request without access to earlier alias bindings."""
    text = focus(request.question.casefold(), projects, rules)
    base = candidates(Request(text, request.history), projects, rules, Policy.VERIFY)
    # A correction may replace a name with an unfamiliar description or
    # restate that same name. The discarded name alone proves neither.
    parts = re.split(r"\b(?:sorry|i mean)\b", text)
    clause = parts[-1]
    if len(parts) > 1 and clause.strip(" ,.?!") in projects:
        return base  # A bare replacement project leaves the rule intact.
    corrected = len(parts) > 1 and mentions(parts[-2], rules) and not mentions(clause, rules)
    branches = re.split(r"\bor\b", clause)
    if not corrected and all(mentions(b, rules) for b in branches):
        return linked(base, text)

    # Preserve the project's scope while reopening the rule dimension.
    named = {a.project for a in base}
    if not corrected and len(branches) == 1 and len({a.rule for a in base}) == 1:
        return base  # Explicit resume or transfer.
    possible = set()
    for branch in branches:
        literal = mentions(branch, rules, corrections=True, adjacent=True)
        if literal:
            possible.update(literal)
            continue
        evidence = descriptions(branch, rules) if semantic else set()
        possible.update(evidence if len(evidence) == 1 else rules)
    return frozenset(a for a in choices if a.project in named and a.rule in possible)


def reopen(options, choices):
    """A warning can only widen the set, never license a new singleton."""
    projects = {a.project for a in options}
    return frozenset(a for a in choices if a.project in projects)


def resolve(request, choices, policy):
    """Project onto the offered addresses. No IDs, trial types or labels."""
    projects = {a.project for a in choices}
    rules = {a.rule for a in choices}
    if policy not in POLICIES:
        raise ValueError("unknown policy")
    if policy in ("joint", "verify"):
        mode = Policy.JOINT if policy == "joint" else Policy.VERIFY
        options = candidates(request, projects, rules, mode)
        return linked(options, request.question) if mode == Policy.VERIFY else options

    stripped = Request(request.question, tuple(Read(r.address) for r in request.history))
    options = interpret(stripped, choices, projects, rules, policy != "scope")
    if policy in ("agree", "guard"):
        matches = set(bindings(request))
        if matches and (policy == "guard" or matches != {a.rule for a in options}):
            return reopen(options, choices)
    return options


def decode(row):
    choices = [Address(**choice) for choice in row["choices"]]
    data = row["request"]
    history = tuple(Read(Address(**read["address"]), read["alias"]) for read in data["history"])
    return Request(data["question"], history), choices


def predict(row, policy):
    request, choices = decode(row)
    options = resolve(request, choices, policy)
    indices = [i for i, a in enumerate(choices) if a in options]
    if not indices:
        raise ValueError("no matching choices")
    return dict(id=row["id"], indices=indices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=POLICIES)
    args = parser.parse_args()
    for line in sys.stdin:
        print(json.dumps(predict(json.loads(line), args.policy)))
