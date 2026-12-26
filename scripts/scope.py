"""Scope evidence in saved Qwen4 artifacts. This is a retrospective diagnostic."""
import asyncio
import re
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from statistics import mean

from .continuity import SEEDS, local_suite
from .gap_replay import load_writers, offline, replay

# Reviewed expressions in these drafts only. Do not use as a general rule parser.
RULES = {
    "freeze": "deploy freeze",
    "canary_only": "canary-only",
    "extra_review": "security review",
    "pairing": r"mandatory pairing|pairing required",
    "read_only": "read-only window",
    "logging": "verbose logging",
}
ENDED = re.compile(r"\b(lifted|retired|expired|no longer applies|over)\b")
RELEASE = re.compile(r"\b(removed from|released|exempted|out of the)\b")


@dataclass(frozen=True)
class Clause:
    rule: str
    members: frozenset
    excluded: frozenset
    ended: bool
    text: str


def clauses(text, names):
    """Describe the lists using a shared component vocabulary, without reader choices."""
    for raw in text.splitlines():
        line = raw.lower().replace("*", "").strip("- ")
        if "vendor" in line or line.startswith(("beacon:", "orchid:")):
            continue
        for rule, pattern in RULES.items():
            if not re.search(pattern, line):
                continue
            if rule == "extra_review" and "release" not in line:
                continue
            if rule == "pairing" and "production database" in line:
                continue
            # A release after a list applies to the named exception, not
            # to the other names in the preceding clause.
            members, excluded = set(), set()
            for part in re.split(r";|\. |\(", line):
                bucket = excluded if RELEASE.search(part) else members
                bucket.update(n for n in names if n in part)
            ended = bool(ENDED.search(line))
            if ended:
                excluded.update(members)
                members.clear()
            yield Clause(rule, frozenset(members), frozenset(excluded), ended, line)


def status(rows, fmt, expected):
    if fmt == "single":
        if any(r.ended for r in rows):
            return "conflict" if any(r.members for r in rows) else "withdrawn"
        return "still_listed" if any(r.members for r in rows) else "silent"
    if fmt == "value":
        day = date.fromisoformat(next(iter(expected)))
        forms = [day.isoformat(), day.strftime("%B %d, %Y"), day.strftime("%b %d %Y"),
                 day.strftime("%B %d %Y"), day.strftime("%d %B %Y")]
        variants = {re.sub(r"\b0([1-9])\b", r"\1", f.lower()) for f in forms[1:]}
        variants.update(f.lower() for f in forms)
        match = any(re.search(r"\b" + re.escape(f) + r"\b", r.text)
                    for f in variants for r in rows if not r.ended)
        return "date_present" if match else "date_missing"
    if fmt != "multi":
        raise ValueError(fmt)
    active = [r for r in rows if r.members]
    if not active:
        return "missing"
    if len(active) > 1 or any(r.ended and not r.excluded for r in rows):
        return "multiple"
    if active[0].members == expected and not any(r.excluded & expected for r in rows):
        return "exact"
    return "different"


def location(option, rule, rows, text):
    """One role per option. Explicit target evidence takes precedence."""
    if any(r.rule == rule and option in r.members for r in rows):
        return "target"
    if any(r.rule == rule and option in r.excluded for r in rows):
        return "excluded"
    if any(option in r.members for r in rows):
        return "other"
    if any(option in r.excluded for r in rows):
        return "retired"
    return "mention" if option in text.lower() else "absent"


@dataclass(frozen=True)
class Question:
    history: int
    cycle: int
    key: str
    fmt: str
    stage: str
    version: int
    options: tuple
    expected: frozenset

    @property
    def identity(self):
        return self.history, self.cycle, self.key


def schedule(h, case):
    last = {}
    for i, cycle in enumerate(case.cycles):
        for p in cycle.probes:
            if p.family != "conditional_scope":
                continue
            expected = frozenset(x.lower() for x in p.answer)
            prior = last.get(p.key)
            if not prior or prior.cycle != i - 1:
                stage = "new"
            elif prior.expected != expected:
                stage = "changed"
            else:
                stage = "stable"
            row = Question(h, i, p.key, str(p.format), stage, prior.version if stage == "stable" else i,
                           tuple(x.lower() for x in p.options), expected)
            last[p.key] = row
            yield row


@dataclass(frozen=True)
class Evidence:
    q: Question
    state: str
    roles: tuple
    artifact: str
    target: tuple


def classify(q, text, rows):
    rule = q.key.split("/", 1)[1].split("_", 1)[1]
    if rule not in RULES:
        raise ValueError(q.key)
    target = [r for r in rows if r.rule == rule]
    roles = tuple(location(opt, rule, rows, text) for opt in q.options) if q.fmt == "multi" else ()
    return Evidence(q, status(target, q.fmt, q.expected), roles, text, tuple(r.text for r in target))


@dataclass(frozen=True)
class Answer:
    evidence: Evidence
    correct: bool
    selected: frozenset
    valid: bool
    example: str

    def distractors(self):
        q = self.evidence.q
        for pos, (name, role) in enumerate(zip(q.options, self.evidence.roles, strict=True)):
            if name not in q.expected:
                yield pos, role, name in self.selected


def verify_support(cases, batches):
    """Compare positive support to two prior reviews, excluding reader results."""
    from .continuity import PANEL, REVIEW, panel
    from .gap_replay import questions
    from .gaps import reviews
    data = list(panel(PANEL.read_text()))
    probes = {h: questions(case) for h, case in cases.items()}
    labels = {(h, i, probes[h][i, item].key, m): bit == "1"
              for h, i, item, family, _, _, bits, _ in data if family == "conditional_scope"
              for m, bit in zip(REVIEW, bits, strict=True)}
    for r in reviews(data):
        if r.family == "conditional_scope":
            key = probes[r.history][r.cycle, r.item].key
            for method, parts in r.links.items():
                labels[r.history, r.cycle, key, method] = all(p.supports() for p in parts)
    actual = {(h, i, e.q.key, m): e.state in {"exact", "withdrawn", "date_present"}
              for h, m, i, _, items in batches for e in items}
    if any(actual.get(key) != value for key, value in labels.items()):
        raise ValueError("classification disagrees with reviewed evidence")
    print("positive support checks", len(labels))


async def prepare(suite, trace, writers, *, verify=False):
    """Freeze evidence across the entire panel before opening any reader reply."""
    from compactbench.scenarios.generate import generate_case
    cases = {h: generate_case("mixed", seed, suite.difficulty, suite="practice",
                              probes=suite.probes_per_case) for h, seed in enumerate(SEEDS, 26)}
    questions = {h: list(schedule(h, case)) for h, case in cases.items()}
    names = {o for qs in questions.values() for q in qs if q.fmt == "multi" for o in q.options}
    batches = []
    for h, case in cases.items():
        for m, writer in writers.items():
            for i, (_, _, text) in enumerate(await replay(case, h, m, writer, trace())):
                rows = list(clauses(text, names))
                panel = [classify(q, text, rows) for q in questions[h] if q.cycle == i]
                batches.append((h, m, i, case.cycles[i].probes, panel))
    if verify:
        verify_support(cases, batches)
    return batches


def example_in(prompt, index):
    example = prompt.splitlines()[-1]
    if f'"Q{index + 1}": ["A", "D"]' in example:
        return "own"
    return "another" if '["A", "D"]' in example else "none"


async def collect(batches, trace):
    import json
    from compactbench.runner.reader import DEFAULT_CHUNK_SIZE, questions_prompt, read
    from compactbench.scoring.answers import score_probe, option_letter
    from .continuity import BASE, REPORTS
    reports = {m: json.loads((BASE / "results" / (REPORTS[m] + ".json")).read_text())
               for m in {b[1] for b in batches}}
    distinct = {}
    total = 0
    for h, m, i, probes, panel in batches:
        report = reports[m]
        result = await read(trace(), report["model"], panel[0].artifact, probes)
        saved = report["cases"][h-26]["cycles"][i]["probe_results"]
        actual = {p.key: (j, p) for j, p in enumerate(probes)}
        for evidence in panel:
            q = evidence.q
            raw = result.answers.get(q.key)
            j, probe = actual[q.key]
            score = score_probe(probe, raw)
            if score.model_dump(mode="json") != next(r for r in saved if r["key"] == q.key):
                raise ValueError("cached answer differs from scored run")
            selected = frozenset()
            example = ""
            if q.fmt == "multi" and score.answered:
                slot = j % DEFAULT_CHUNK_SIZE
                batch = probes[j-slot:j-slot+DEFAULT_CHUNK_SIZE]
                prompt = questions_prompt([(f"Q{k+1}", p) for k, p in enumerate(batch)])
                example = example_in(prompt, slot)
                options = {option_letter(j): option for j, option in enumerate(q.options)}
                if not isinstance(raw, list) or not set(raw) <= options.keys():
                    raise ValueError("unexpected multi-select encoding")
                selected = frozenset(options[letter] for letter in raw)
            row = Answer(evidence, score.score == 1, selected, score.answered, example)
            key = q.identity, evidence.artifact
            if distinct.setdefault(key, row) != row:
                raise ValueError("identical reader requests disagree")
            total += 1
    print("artifacts", len(batches), "distinct", len({p[0].artifact for *_, p in batches}),
          "responses", total, "distinct", len(distinct))
    return list(distinct.values())


def contrasts(rows, baseline, *, identical_target=False):
    """Compare the same distractor in the same question, cycle and position.

    Each switchable option gets one vote, regardless of how many writers
    produced either context. Restrict to complete target evidence upstream.
    """
    blocks = defaultdict(lambda: defaultdict(list))
    for r in rows:
        e = r.evidence
        for pos, role, picked in r.distractors():
            key = (e.q.identity, pos, e.target if identical_target else ())
            if role == "other" or role in baseline:
                blocks[key][role == "other"].append(picked)
    return [(key, mean(values[True]), mean(values[False]))
            for key, values in blocks.items() if len(values) == 2]


def report_group(label, rows):
    exposures, picked = Counter(), Counter()
    for r in rows:
        for _, role, chosen in r.distractors():
            exposures[role] += 1
            picked[role] += chosen
    print(label, len(rows), "correct", sum(r.correct for r in rows),
          "extra", sum(picked.values()), "omitted", sum(len(r.evidence.q.expected - r.selected) for r in rows),
          {k: (picked[k], n) for k, n in sorted(exposures.items())})


def matched(rows):
    for baseline, same in [(("mention", "absent"), False), (("mention",), False),
                           (("mention",), True)]:
        pairs = contrasts(rows, baseline, identical_target=same)
        if pairs:
            print(" vs", baseline, "same target", same, "switches", len(pairs),
                  "questions", len({k[0] for k, _, _ in pairs}),
                  "informative", sum(a != b for _, a, b in pairs),
                  "rates", round(mean(a for _, a, _ in pairs), 4), round(mean(b for _, _, b in pairs), 4))


def concentration(rows):
    """Hold extra count fixed per reply and redistribute uniformly among wrong options."""
    positions, names, versions = Counter(), Counter(), Counter()
    uniform = 0
    for row in rows:
        q = row.evidence.q
        choices = list(row.distractors())
        count = sum(picked for _, _, picked in choices)
        if count:
            uniform += count * sum(role == "other" for _, role, _ in choices) / len(choices)
        version = q.history, q.key, q.version
        versions[version] += count
        for pos, _, picked in choices:
            if picked:
                positions[pos+1] += 1
                names[q.options[pos]] += 1
    return dict(extra_positions=dict(sorted(positions.items())), top_component=max(names.values(), default=0),
                versions=len(versions), with_extra=sum(n > 0 for n in versions.values()),
                uniform_expected=round(uniform, 2))


def position_d(rows):
    for example in ("own", "another", "none"):
        options = [(role, picked) for r in rows if r.example == example
                   for pos, role, picked in r.distractors() if pos == 3]
        active = [picked for role, picked in options if role == "other"]
        print("D example", example, "picked", sum(p for _, p in options), "of", len(options),
              "on another list", sum(active), "of", len(active))


def former_members(multi):
    """Compare other-list distractors with earlier probed target memberships."""
    by_rule = defaultdict(set)
    prior = {}
    for row in sorted(multi, key=lambda r: r.evidence.q.cycle):
        q = row.evidence.q
        if q.identity not in prior:
            members = by_rule[q.history, q.key]
            prior[q.identity] = frozenset(members)
            members.update(q.expected)
    totals = Counter()
    for row in multi:
        if row.evidence.state == "exact":
            q = row.evidence.q
            for pos, role, picked in row.distractors():
                if role == "other":
                    totals[q.options[pos] in prior[q.identity], picked] += 1
    return totals


def analyze(rows):
    for fmt in ("multi", "single", "value"):
        part = [r for r in rows if r.evidence.q.fmt == fmt]
        print(fmt, "questions", len({r.evidence.q.identity for r in part}),
              "distinct", len(part), "correct", sum(r.correct for r in part))
    for state in sorted({r.evidence.state for r in rows}):
        group = [r for r in rows if r.evidence.state == state]
        print(state, len(group), "correct", sum(r.correct for r in group), "invalid", sum(not r.valid for r in group))
    multi = [r for r in rows if r.evidence.q.fmt == "multi" and r.valid]
    exact = [r for r in multi if r.evidence.state == "exact"]
    report_group("all multi", multi)
    report_group("exact", exact)
    matched(exact)
    print(concentration(exact))
    position_d(exact)
    print("formerly required, selected", dict(former_members(multi)))
    for h in range(26, 30):
        report_group(h, [r for r in exact if r.evidence.q.history == h])
    report_group("outside 29", [r for r in exact if r.evidence.q.history != 29])
    for stage in ("new", "changed", "stable"):
        report_group(stage, [r for r in exact if r.evidence.q.stage == stage])


async def run():
    sys.addaudithook(offline)
    suite = local_suite()
    with tempfile.TemporaryDirectory() as folder:
        trace, writers = load_writers(Path(folder), include_spend=True)
        batches = await prepare(suite, trace, writers, verify=True)
        analyze(await collect(batches, trace))


if __name__ == "__main__":
    asyncio.run(run())
