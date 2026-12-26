"""Cross two active project histories with two shared rules, offline."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import combinations, product
from pathlib import Path

from .focus_replay import offline
from .passage_replay import guard_costs
from .project_route import Address, Read, Request, Source, clarify, policies, retrieval
from .turn_evidence import TRAILS, cases, pack, units

WORKSPACES = {26: "ember", 27: "granite", 28: "quartz", 29: "halcyon"}
NAMES = dict(canary_only="canary-only rollout rule", freeze="deploy freeze",
             pairing="mandatory pairing rule", read_only="read-only window",
             extra_review="security review requirement")
# The earlier audit stopped after the final question for each rule.
# These three subsequent cancellations matter at the end of the history.
LATE = {(27, "read_only"): (609, 0), (28, "read_only"): (653, 5), (29, "canary_only"): (473, 8)}
INDIRECT = {
    "canary-only rollout rule": "practice of letting a few customers try the build first",
    "deploy freeze": "blackout on pushing new versions",
    "mandatory pairing rule": "ban on landing changes alone",
    "read-only window": "period when updates to the database are blocked",
}


def panel_keys():
    for a, b in combinations(WORKSPACES, 2):
        shared = sorted(set(review(a)) & set(review(b)))
        for rules in combinations(shared, 2):
            yield (a, b), (WORKSPACES[a], WORKSPACES[b]), rules


def review(number):
    result = {}
    for key, (trail, sibling) in TRAILS[number].items():
        short = key.split("_", 1)[1]
        late = LATE.get((number, short))
        result[NAMES[short]] = (tuple(trail) + ((late,) if late else ()), sibling)
    return result


def questions(projects, rules):
    """Exchange projects and rules, without making positions a cue to the answer."""
    for p, r in product(projects, rules):
        q, = set(projects) - {p}
        s, = set(rules) - {r}
        target, other = Address(p, r), Address(q, s)
        topic = INDIRECT[r]
        back = (Read(target), Read(other))
        carry = (Read(Address(p, s)), Read(Address(q, r)))
        forms = dict(
            direct=Request(f"What changed in the {r} for {p}?"),
            correction=Request(f"On {q}, sorry, {p}, can you check the {r} rather than the {s}?"),
            reversed=Request(f"For {p}, not {q}, can you check the {s}, I mean the {r}?"),
            intervening=Request(f"For {p}, could you trace the {r} flagged by our team, sorry, {q}'s team?"),
            contrast=Request(f"Could you trace the {r} for {p} while leaving the {s} on {q} aside?"),
            paired=Request("Which one did we mean to review, " + " or ".join(
                f"the {a.rule} for {a.project}" for a in sorted((target, other))) + "?"),
            resume=Request(f"Back to {p}, where did we leave that rule?", back),
            transfer=Request(f"Could you check the same rule for {p} too?", carry),
            unmarked=Request(f"Could you check that rule for {p}?", back),
            unmarked_other=Request(f"Could you check that rule for {p}?", carry),
            missing_project=Request(f"Can I see the history of the {r}?"),
            missing_rule=Request(f"Can I see the history of that policy on {p}?"),
            missing_both=Request("Can I see the history of that policy?"),
            indirect=Request(f"How has the {topic} changed for {p}?"),
            confirmed=Request(f"How has the {topic} changed for {p}?", (Read(target, topic), Read(other))),
            repaired_alias=Request(f"For {p}, can we trace the {s}, sorry, the {topic}?",
                                   (Read(target, topic), Read(other))),
            collision=Request(f"On {p}, can we review the release check?",
                              (Read(target, "release check"), Read(other, "release check"))),
            lone=Request(f"On {p}, can we review the release check?", (Read(target, "release check"),)),
            conflicting=Request(f"On {p}, can we review the release check?",
                                tuple(Read(Address(p, name), "release check") for name in rules)),
        )
        for mode, request in forms.items():
            yield mode.removesuffix("_other"), request, target
        # Identical visible history, but the alias no longer identifies the same rule.
        yield "misbound", forms["collision"], Address(p, s)
        yield "stale", forms["lone"], Address(p, s)


def record(row, actual, target, checks=()):
    row.update(views=1, correct=actual == target, abstain=actual is None,
               wrong=actual is not None and actual != target, checks=len(checks))
    row.update(project_error=bool(actual and actual.project != target.project),
               rule_error=bool(actual and actual.rule != target.rule))


def routing(projects, rules, scores, inputs):
    cache = {}
    for mode, request, target in questions(projects, rules):
        if request not in cache:
            cache[request] = policies(request, projects, rules)
        choices = cache[request]
        selected = {}
        inputs[mode, projects, rules, request][target] += 1
        inputs["mixed", projects, rules, request][target] += 1
        for name, options in choices.items():
            actual, _ = clarify(options, None, 0)
            record(scores[mode + "/" + name], actual, target)
            if name in ("joint", "verify"):
                selected[name] = actual
        for name in ("joint", "checked", "linked", "verify"):
            for limit in (1, 2):
                actual, checks = clarify(choices[name], lambda field: getattr(target, field), limit)
                record(scores[f"{mode}/{name}+{limit}"], actual, target, checks)
                if name == "verify":
                    selected[f"{name}+{limit}"] = actual
        yield target, selected


def ceilings(inputs):
    """Best possible on observed requests, counting a single project or rule per check."""
    result = defaultdict(Counter)
    for (mode, *_), counts in inputs.items():
        n = sum(counts.values())
        # When two targets still share a field value, every instance in
        # that bucket needs a second check to guarantee an exact answer.
        def unresolved(field):
            buckets = defaultdict(list)
            for address, count in counts.items():
                buckets[getattr(address, field)].append(count)
            return sum(sum(bucket) for bucket in buckets.values() if len(bucket) > 1)

        second = min(unresolved("project"), unresolved("rule"))
        result[mode].update(inputs=1, views=n, forced=max(counts.values()),
                            unanimous=n if len(counts) == 1 else 0, one_check=n - second,
                            min_checks=n + second if len(counts) > 1 else 0)
    return result


def note(subject, recipient, text, style):
    if style == "single":
        return f"{subject.title()} — {text}"
    if style == "first":
        return f"For {subject.title()}, copied to {recipient.title()} — {text}"
    if style == "last":
        return f"Copied to {recipient.title()}, for {subject.title()} — {text}"
    raise ValueError("unknown note layout")


def sources(histories, numbers, projects, rules, style):
    """Create derived workspaces. Price byte ranges against the edited turns."""
    documents, pool, wanted, rivals = {}, {}, {}, {}
    for number in numbers:
        owner = WORKSPACES[number]
        peer, = set(projects) - {owner}
        edits = {}
        for rule in rules:
            trail, sibling = review(number)[rule]
            address = Address(owner, rule)
            wanted[address] = frozenset((owner, *key) for key in trail)
            rivals[address] = owner, *sibling
            edits[sibling] = peer, owner, f"Add the export queue to the {rule}."
            if style != "single":
                edits[trail[0]] = owner, peer, None
        rows = []
        for turn in histories[number]:
            if not any(rule in turn.content.casefold() for rule in rules):
                continue
            lines = turn.content.splitlines(keepends=True)
            for i, line in enumerate(lines):
                edit = edits.get((turn.id, i))
                if edit is not None:
                    subject, recipient, replacement = edit
                    original = line.rstrip("\r\n")
                    text = note(subject, recipient, replacement or original, style)
                    lines[i] = text + line[len(original):]
            _, offers = units(turn.model_copy(update={"content": "".join(lines)}))
            for (tid, i), u in offers.items():
                text = lines[i].rstrip("\r\n")
                for rule in rules:
                    if rule not in text.casefold():
                        continue
                    if "not ours" in text.casefold():
                        raise ValueError("legacy disclaimer in source candidates")
                    source = Source(owner, rule, tid, i, text, str(turn.role))
                    if source.key in pool:
                        raise ValueError("expected a single rule per source line")
                    rows.append(source)
                    pool[source.key] = (replace(u, keys=frozenset([source.key]), text=f"[{owner}] {u.text}"),)
        documents[owner] = rows
    for address, need in wanted.items():
        if not need <= pool.keys() or rivals[address] not in pool:
            raise ValueError("missing reviewed occurrences")
    return documents, pool, wanted, rivals


def evidence(scores, label, chosen, target, wanted, rivals, spent):
    complete = wanted[target] <= chosen
    foreign = rivals[target] in chosen or any(k[0] != target.project for k in chosen)
    scores[label].update(views=1, complete=complete, foreign=foreign, isolated=complete and not foreign,
                         empty=not chosen, guard=spent)


def source_trial(runner, histories, numbers, projects, rules, requests, scores):
    for style in ("single", "first", "last"):
        docs, pool, wanted, rivals = sources(histories, numbers, projects, rules, style)
        prices = guard_costs(runner, [unit.text for offer in pool.values() for unit in offer])
        for order in (projects, projects[::-1]):
            rows = [s for project in order for s in docs[project]]
            for cap in (256, 512):
                label = f"{style}/{cap}"
                selected = {}
                for target in wanted:
                    orders = retrieval(target, rows, projects)
                    # Grader-only availability check, never an input to the blind policies.
                    orders["oracle"] = sorted(wanted[target], reverse=True)
                    for name, keys in orders.items():
                        chosen, spent = pack(keys, pool, prices, cap)
                        evidence(scores, f"{label}/{name}", chosen, target, wanted, rivals, spent)
                        selected[target, name] = chosen, spent
                for target, routes in requests:
                    for policy, actual in routes.items():
                        chosen, spent = selected[actual, "addressed"] if actual else (frozenset(), 0)
                        evidence(scores, f"combined/{label}/{policy}", chosen, target, wanted, rivals, spent)


def report(runner):
    histories = {number: [turn for c in case.cycles for turn in c.turns] for number, case in cases()}
    routes, sources_report, inputs = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for numbers, projects, rules in panel_keys():
        requests = list(routing(projects, rules, routes, inputs))
        source_trial(runner, histories, numbers, projects, rules, requests, sources_report)
    totals = defaultdict(Counter)
    for key, counts in routes.items():
        totals[key.split("/")[1]].update(counts)
    return dict(ceilings=ceilings(inputs), totals=totals, routing=routes, evidence=sources_report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    sys.addaudithook(offline)
    print(json.dumps(report(parser.parse_args().runner), indent=2))
