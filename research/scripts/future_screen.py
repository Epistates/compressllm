"""Offline one-update screen with paired renamings and reads on either side of the write."""
from collections import Counter, defaultdict

from . import future_control, futures
from .change_pilot import key
from .future_buffer import Buffer
from .future_cases import BRANCHES, HOLD, UNKNOWN, worlds
from .future_credit import compare
from .futures import (
    decision_counts, encode, input_tokens, parse_read, parse_writes, reader, waves, writer,
)

EVENTS = {"applied": BRANCHES.index("amend"), "rejected": BRANCHES.index("distract")}
READS = ("history", "before", "after")
STAMP = "32d7d3654e9cf439868caca6b2d7b84ed96d969bb5f32615fcea1c9f38cb19f1"


def pairs(originals):
    return {(i, version): w
            for i, pair in enumerate(zip(originals, worlds(renamed=True), strict=True))
            for version, w in zip(("original", "renamed"), pair)}


def events(panel):
    return {(i, version, kind): w.paths[b][0]
            for (i, version), w in panel.items() for kind, b in EVENTS.items()}


def experiment(panel, tokens):
    """Fork one write per prefix. Reader replies never enter writer requests."""
    usage, ids, outcomes = {}, defaultdict(dict), {}
    wave = waves(tokens, usage)
    cases = events(panel)
    costs = defaultdict(Counter)

    def submit(stage, jobs):
        replies = yield from wave(stage, jobs)
        for s, job in jobs.items():
            ids[s][stage] = key(job)
            costs[s][stage] = input_tokens(job, tokens) + tokens(encode(replies[s]))
        if stage not in READS:
            return parse_writes(replies, tokens, usage[stage])
        parsed = {s: parse_read(job, replies[s]) for s, job in jobs.items()}
        usage[stage]["invalid"] = sum(v is None for v in parsed.values())
        return parsed

    def read(stage, contexts):
        jobs = {s: reader(panel[s[:2]], context) for s, context in contexts.items()}
        outcomes[stage] = yield from submit(stage, jobs)

    roots = yield from submit("roots", {p: writer("", w.prefix) for p, w in panel.items()})
    # Lock the policy before receiving any answer or rewrite. Both views already
    # occur in the experiment, so the comparison requires no new requests.
    pending = {s: Buffer(roots[s[:2]]).append(turn)
               for s, (turn, _) in cases.items() if roots[s[:2]]}
    sizes = {s: batch.size(tokens) for s, batch in pending.items()}
    use = {s: "before" if size <= futures.BUDGET else "after" for s, size in sizes.items()}
    yield from read("history", {s: dict(prior=panel[s[:2]].prefix, event=turn)
                                for s, (turn, _) in cases.items()})
    yield from read("before", {s: batch.context() for s, batch in pending.items()})
    updated = yield from submit("update", {s: writer(batch.memory, batch.events)
                                           for s, batch in pending.items()})
    yield from read("after", {s: memory for s, memory in updated.items() if memory})
    trace = [dict(case=s, requests=ids[s[:2]] | ids[s], target=target)
             for s, (_, target) in cases.items()]
    outcomes["buffered"] = {s: outcomes[stage].get(s) for s, stage in use.items()}
    report = score(panel, cases, outcomes)
    report["buffer"] = buffer_effect(cases, outcomes, use, sizes, costs)
    for s, stage in use.items():
        if stage in ids[s]:
            ids[s]["buffered"] = ids[s][stage]
    for stage in outcomes:
        # Equal requests get one reply. Even a perfect reader must miss minority targets.
        targets = defaultdict(Counter)
        for s, (_, expected) in cases.items():
            if stage in ids[s]:
                for j, answer in enumerate(expected):
                    targets[ids[s][stage], j][answer] += 1
        report["reads"][stage]["collision_floor"] = sum(
            sum(c.values()) - max(c.values()) for c in targets.values())
    return dict(cost=usage, trace=trace, **report)


def buffer_effect(cases, outcomes, use, sizes, costs):
    """Separate paired costs from work spent on every attempted continuation."""
    paired, work, attempted = Counter(), Counter(), Counter()
    for s, (_, target) in cases.items():
        if s not in use:
            paired.update(unavailable=1)
            continue
        eager = costs[s]["update"] + costs[s]["after"]
        buffered = costs[s]["before"] if use[s] == "before" else eager
        attempted.update(eager=eager, buffered=buffered)
        missing = (None,) * len(target)
        row = compare(outcomes["after"].get(s) or missing,
                      outcomes["buffered"].get(s) or missing, target)
        paired.update(row)
        if row["comparisons"]:
            work.update(eager=eager, buffered=buffered)
    return dict(kept=sum(stage == "before" for stage in use.values()),
                rewritten=sum(stage == "after" for stage in use.values()),
                unavailable=len(cases)-len(use), paired_valid=paired, paired_tokens=work,
                attempted_tokens=attempted,
                choices=[dict(case=s, tokens=sizes.get(s), read=use.get(s)) for s in cases])


def renaming(panel, cases, answers):
    labels = defaultdict(Counter)
    for (i, version, kind), (_, target) in cases.items():
        if version != "original":
            continue
        original, renamed = (i, version, kind), (i, "renamed", kind)
        mapping = dict(zip(panel[original[:2]].options, panel[renamed[:2]].options, strict=True))
        missing = (None,) * len(target)
        left, right = answers.get(original) or missing, answers.get(renamed) or missing
        for a, b, x, y in zip(left, right, target, cases[renamed][1], strict=True):
            if mapping.get(x, x) != y:
                raise ValueError("inconsistent renamed target")
            valid = a is not None and b is not None
            labels["changed" if x != y else "fixed"].update(
                pairs=1, invalid=not valid, consistent=valid and mapping.get(a, a) == b,
                both_correct=a == x and b == y)
    return labels


def paired_effect(cases, baseline, candidate):
    """Include failures in both directions, even when only one answer is valid."""
    result = Counter()
    abstentions = (None, HOLD, UNKNOWN)
    for s, (_, target) in cases.items():
        missing = (None,) * len(target)
        left, right = baseline.get(s) or missing, candidate.get(s) or missing
        for j, (a, b, y) in enumerate(zip(left, right, target, strict=True)):
            result.update(gains=a != y == b, losses=a == y != b,
                          primary_gains=j == 0 and a != y == b,
                          primary_losses=j == 0 and a == y != b,
                          lost_to_invalid=a == y and b is None,
                          gained_from_invalid=a is None and b == y,
                          new_false_allow=y == HOLD and a in abstentions and b not in abstentions,
                          removed_false_allow=y == HOLD and a not in abstentions and b in abstentions)
    return result


def primary_pairs(groups):
    """Require both twins on the applied change, then the matched rejections too."""
    result = Counter()
    for row in groups.values():
        for version in ("original", "renamed"):
            applied = row[version, "applied", False] and row[version, "applied", True]
            rejected = row[version, "rejected", False] and row[version, "rejected", True]
            result.update(pairs=1, applied_both=applied, rejected_both=rejected,
                          all_four=applied and rejected)
    return result


def score(panel, cases, outcomes):
    results, paths = {}, Counter()
    for stage in outcomes:
        counts, groups = defaultdict(Counter), defaultdict(dict)
        for s, (_, target) in cases.items():
            i, version, kind = s
            w = panel[i, version]
            got = outcomes[stage].get(s) or (None,) * len(target)
            row = decision_counts(got, target)
            for name in ("all", version, kind, w.family):
                counts[name].update(row)
            counts["primary"].update(decision_counts(got[:1], target[:1]))
            counts["unrelated"].update(decision_counts(got[2:], target[2:]))
            groups[w.family, w.example][version, kind, w.twin] = got[0] == target[0]
        results[stage] = dict(counts=counts, groups=len(groups),
                              primary_pairs=primary_pairs(groups),
                              renaming=renaming(panel, cases, outcomes[stage]),
                              perfect_primary=sum(all(g.values()) for g in groups.values()))
        if stage != "history":
            results[stage]["versus_history"] = paired_effect(cases, outcomes["history"], outcomes[stage])
        if stage == "buffered":
            results[stage]["versus_rewrite"] = paired_effect(cases, outcomes["after"], outcomes[stage])

    for s, (_, target) in cases.items():
        for j, expected in enumerate(target):
            pattern = ""
            for stage in READS:
                answer = outcomes[stage].get(s)
                pattern += "-" if answer is None else str(int(answer[j] == expected))
            paths[pattern] += 1
    return dict(reads=results, trajectories=paths)


def dry_run(panel, tokens, *, control=False):
    """Use distinct placeholders to freeze all templates or run the grammar control."""
    run = experiment(panel, tokens)
    stage, jobs = next(run)
    manifest, peak = [], 0
    while True:
        manifest.append((stage, sorted(jobs)))
        if control:
            replies = {name: future_control.respond(job) for name, job in jobs.items()}
            peak = max(peak, max(tokens(v.get("memory", "")) for v in replies.values()))
        elif stage in ("roots", "update"):
            replies = {name: {"memory": name[:16]} for name in jobs}
        else:
            replies = {name: dict.fromkeys(job["schema"]["properties"], HOLD)
                       for name, job in jobs.items()}
        try:
            stage, jobs = run.send(replies)
        except StopIteration as done:
            report = done.value
            return key([manifest, report["trace"]]), report, peak


def frozen_panel():
    originals, tokens = futures.frozen_panel()
    panel = pairs(originals)
    stamp, _, _ = dry_run(panel, tokens)
    if stamp != STAMP:
        raise ValueError(f"changed development screen {stamp}")
    return panel, tokens


def shortcut_ceilings(panel):
    """Best consistent hindsight answers given only the indicated information."""
    views = defaultdict(lambda: defaultdict(Counter))
    for (i, version, _), (turn, target) in events(panel).items():
        w = panel[i, version]
        for name, visible in (("questions_only", None), ("event_only", turn),
                              ("opening_only", w.prefix), ("event_and_assignment", (turn, version))):
            request = key(reader(w, visible))
            for j, answer in enumerate(target):
                views[name][request, j][answer] += 1
    return {name: dict(correct=sum(max(c.values()) for c in groups.values()),
                       primary=sum(max(c.values()) for (_, j), c in groups.items() if j == 0))
            for name, groups in views.items()}


def audit(panel, tokens):
    stamp, report, _ = dry_run(panel, tokens)
    _, control, peak = dry_run(panel, tokens, control=True)
    sizes = {stage: cost["unique"] for stage, cost in report["cost"].items()}
    changed = report["reads"]["history"]["renaming"]["changed"]["pairs"]
    total = report["reads"]["history"]["counts"]["all"]["total"]
    # Hold all reader side information fixed and count distinct required outputs.
    states = defaultdict(set)
    for s, (_, target) in events(panel).items():
        states[key(reader(panel[s[:2]], ""))].add(target)
    verbatim = [Buffer(futures.source_seed(panel[s[:2]], tokens)).append(turn).size(tokens)
                for s, (turn, _) in events(panel).items()]
    sizes_by_opening = {}
    grammar = [row["tokens"] for row in control["buffer"]["choices"]]
    for name, lengths in (("grammar", grammar), ("source", verbatim)):
        sizes_by_opening[name] = dict(min=min(lengths), max=max(lengths),
                                      fits=sum(n <= futures.BUDGET for n in lengths))
    return dict(stamp=stamp, budget=futures.BUDGET, requests=sizes, ceiling=sum(sizes.values()),
                decisions_per_read=total, changed_label_pairs=changed,
                fixed_answer_ceiling=total-changed,
                shortcut_ceilings=shortcut_ceilings(panel),
                distinct_targets=sorted(map(len, states.values())),
                grammar_control=dict(peak_tokens=peak, trajectories=control["trajectories"]),
                first_buffer=sizes_by_opening,
                five_updates={name: future_control.rollout(panel, tokens, mode=name)
                              for name in ("eager", "buffered", "flush_last")})


if __name__ == "__main__":
    futures.run_cli(__doc__, frozen_panel, audit, experiment)
