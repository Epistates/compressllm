"""Prepare or score a blinded development comparison. No model client."""
import argparse
import asyncio
import hashlib
import json
import re
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .gap_replay import load_writers, offline
from .continuity import local_suite
from .scope import classify, clauses, collect, prepare

FINGERPRINTS = {
    "primary": "38c2611cc390b322ca1464b2f8c4b4e17efe9bf2e8c1869b50c400ac4640b9b8",
    "additional": "9e1e4dcd22f1badde94f93f9489c401269b888c5a226b9ed59dcf5740c86dde8",
}


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def exchange(text, a, b):
    """Move two exact spans without changing their spelling or any other bytes."""
    hits = [list(re.finditer(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.I))
            for name in (a, b)]
    if any(len(group) != 1 for group in hits):
        return None
    x, y = sorted((group[0] for group in hits), key=lambda m: m.start())
    if x.end() > y.start():
        return None
    return text[:x.start()] + y[0] + text[x.end():y.start()] + x[0] + text[y.end():]


@dataclass(frozen=True)
class Trial:
    payload: dict
    active: int
    mention: int
    expected: frozenset
    width: int

    @property
    def key(self):
        return digest(encode(self.payload))


def variants(e, probe, names, tokens, render):
    q = e.q
    if q.fmt != "multi" or e.state != "exact":
        return
    if (not 1 <= len(q.options) <= 26 or len(set(q.options)) != len(q.options)
            or not q.expected <= set(q.options) or tuple(x.lower() for x in probe.options) != q.options):
        raise ValueError("unexpected choice set")
    for i, role in enumerate(e.roles):
        if role != "other":
            continue
        for j, second in enumerate(e.roles):
            if second != "mention":
                continue
            alt = exchange(e.artifact, q.options[i], q.options[j])
            if alt is None or tokens(alt) != tokens(e.artifact):
                continue
            check = classify(q, alt, list(clauses(alt, names)))
            roles = list(e.roles)
            roles[i], roles[j] = roles[j], roles[i]
            if (check.target, check.roles, check.state) != (e.target, tuple(roles), e.state):
                continue
            expected = frozenset(k for k, opt in enumerate(q.options) if opt in q.expected)
            if i in expected or j in expected or not expected:
                raise ValueError("can only exchange distractors")
            group = []
            for reverse in (False, True):
                options = list(probe.options)
                if reverse:
                    options[i], options[j] = options[j], options[i]
                for swap, text in ((False, e.artifact), (True, alt)):
                    a, b = (j, i) if reverse != swap else (i, j)
                    group.append(Trial(render(probe, text, options), a, b, expected, len(options)))
            if len({tokens(t.payload["messages"][1]["content"]) for t in group}) == 1:
                yield tuple(group)


def render(probe, text, options):
    from compactbench.runner.reader import READER_SYSTEM, answer_schema, context_prefix, questions_prompt
    batch = [("Q1", probe.model_copy(update={"options": options}))]
    return {"messages": [{"role": "system", "content": READER_SYSTEM},
                         {"role": "user", "content": context_prefix(text) + questions_prompt(batch)}],
            "schema": answer_schema(batch)}


def panels(choices):
    """One comparison per version, then one per remaining eligible active name."""
    primary, additional = {}, {}
    seen = set()
    for key in sorted(choices, key=lambda k: (k[0], choices[k][0], k[1])):
        version, _ = key
        target = additional if version in seen else primary
        target[key] = choices[key][1]
        seen.add(version)
    return {"primary": primary, "additional": additional}


def design(batches):
    from compactbench.tokens import count_tokens
    names = {o for *_, panel in batches for e in panel if e.q.fmt == "multi" for o in e.q.options}
    choices = {}
    versions = set()
    for _, _, _, probes, panel in batches:
        for e in panel:
            q = e.q
            if q.fmt != "multi":
                continue
            version = q.history, q.key, q.version
            versions.add(version)
            probe = next(p for p in probes if p.key == q.key)
            for group in variants(e, probe, names, count_tokens, render):
                # One eligible observation per answer version. No scores or
                # preference for a particular writer or predicted error.
                rank = (q.cycle, group[0].key, group[0].active, group[0].mention)
                key = version, q.options[group[0].active]
                if key not in choices or rank < choices[key][0]:
                    choices[key] = rank, group
    result = panels(choices)
    trials = {}
    for label, groups in result.items():
        fingerprint = digest(encode([[(t.key, t.active, t.mention, sorted(t.expected), t.width)
                                      for t in group] for group in groups.values()]))
        if fingerprint != FINGERPRINTS[label]:
            raise ValueError(f"changed {label} scope pilot {fingerprint}")
        for group in groups.values():
            if len({t.key for t in group}) != 4:
                raise ValueError("duplicate within comparison")
            for trial in group:
                # Two different swaps may share the unmodified control.
                if trials.setdefault(trial.key, trial).expected != trial.expected:
                    raise ValueError("inconsistent answer key")
        print(label, len(groups), "histories", dict(Counter(v[0] for v, _ in groups)),
              "digest", fingerprint, file=sys.stderr)
    print("versions", len(versions), "unique requests", len(trials), file=sys.stderr)
    return result, trials


def coverage(result, rows):
    """Join *after* design. The historical responses came from different batches."""
    extras = []
    for row in rows:
        if row.evidence.state == "exact" and row.valid:
            q = row.evidence.q
            extras.extend(((q.history, q.key, q.version), name) for name in row.selected - q.expected)
    pairs = set()
    for label, groups in result.items():
        pairs.update(groups)
        versions = {v for v, _ in pairs}
        print("through", label, "total extras", len(extras),
              "same version", sum(v in versions for v, _ in extras),
              "same version and name", sum(key in pairs for key in extras))


def parse(lines, trials):
    answers = {}
    for line in lines:
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != {"id", "response"}:
            raise ValueError("expected an id and response")
        key, body = row["id"], row["response"]
        if not isinstance(key, str) or key not in trials or key in answers:
            raise ValueError("unknown or duplicate id")
        if not isinstance(body, dict) or set(body) != {"Q1"}:
            raise ValueError("expected a Q1 response")
        picks = body["Q1"]
        if (not isinstance(picks, list) or any(not isinstance(x, str) or
                not re.fullmatch("[A-Z]", x) or ord(x) - ord("A") >= trials[key].width
                for x in picks) or len(set(picks)) != len(picks)):
            raise ValueError("expected distinct uppercase option letters")
        answers[key] = frozenset(ord(x) - ord("A") for x in picks)
    if answers.keys() != trials.keys():
        raise ValueError("missing replies")
    return answers


def score(groups, answers):
    counts = Counter()
    for group in groups:
        effects = Counter()
        for i, t in enumerate(group):
            picks = answers[t.key]
            counts["requests"] += 1
            counts["correct"] += picks == t.expected
            counts["missed_members"] += len(t.expected - picks)
            counts["other_extras"] += len(picks - t.expected - {t.active, t.mention})
            counts["active_picks"] += t.active in picks
            counts["mention_picks"] += t.mention in picks
            delta = (t.active in picks) - (t.mention in picks)
            effects["role"] += delta
            # The first name and position are those on the original active list.
            effects["name"] += delta if i in (0, 2) else -delta
            effects["position"] += delta if t.active == group[0].active else -delta
        for axis, value in effects.items():
            direction = "first" if value > 0 else "second" if value < 0 else "tie"
            counts[f"{axis}_{direction}"] += 1
    return counts


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export", action="store_true")
    mode.add_argument("--coverage", action="store_true")
    mode.add_argument("--score", type=Path)
    args = parser.parse_args()
    sys.addaudithook(offline)
    suite = local_suite()
    with tempfile.TemporaryDirectory() as folder:
        trace, writers = load_writers(Path(folder), include_spend=True)
        batches = await prepare(suite, trace, writers)
        result, trials = design(batches)
        if args.coverage:
            coverage(result, await collect(batches, trace))
    if args.export:
        for key in sorted(trials):
            print(encode({"id": key, **trials[key].payload}))
    if args.score:
        with args.score.open() as replies:
            answers = parse(replies, trials)
            print(encode({label: score(groups.values(), answers) for label, groups in result.items()}))


if __name__ == "__main__":
    asyncio.run(main())
