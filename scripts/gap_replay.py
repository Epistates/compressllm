"""Optional local reconstruction using only previously cached completions."""
import asyncio
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from .continuity import BASE, REPORTS, SEEDS, local_suite

REV = "c78f09861cdef09c2f8caa901cd930bbb756838a"
TEMPLATE = "319dc68d675230e1e7e6f43157527a1bba8471c27c94faaa161d5019e7231d52"
# Hash over the review order, questions, sources, drafts and fitted text.
DIGEST = "91cdb0d3f351b72b78f8539b4eaa82ad4853d5d0bb3e8a7c9ab9918a2a597b51"


def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo"}:
        raise RuntimeError("offline audit")


def load_writers(root, *, include_spend=False):
    """Load only the historical code needed to reproduce the writer requests."""
    modules = ("common", "drift", "authority", "subject_groups", "records", "record_edits",
               "exact_values", "choice_links", "choice_views", "ordered_choices", "source_updates")
    for module in modules:
        source = subprocess.check_output(["git", "show", f"{REV}:scripts/open_eval/{module}.py"],
                                         cwd=BASE.parent.parent)
        (root / f"{module}.py").write_bytes(source)
    template = (BASE / "drift/starter_template.py").read_bytes()
    if hashlib.sha256(template).hexdigest() != TEMPLATE:
        raise ValueError("different template")
    (root / "starter_template.py").write_bytes(template)
    sys.path.insert(0, str(root))
    import authority
    import drift
    import exact_values
    import source_updates
    import starter_template
    import subject_groups

    class Trace(drift.Local):
        def __init__(self):
            super().__init__(cache_only=True, cache_dir=BASE / "cache")
            self.calls = []

        async def complete(self, request):
            result = await super().complete(request)
            self.calls.append((request.prompt, result.text))
            return result

    writers = dict(opening=exact_values.Opening, schema=authority.Schema,
                   grouped=subject_groups.Grouped, template=starter_template.MyCompactor,
                   grounded=source_updates.Grounded, windowed=source_updates.Windowed)
    if include_spend:
        import choice_links
        writers["spend"] = choice_links.Spend
    return Trace, writers


async def replay(case, h, name, writer, trace, *, observe=None):
    from compactbench.contracts import CompactionRequest
    from compactbench.rendering import render_artifact
    report = json.loads((BASE / "results" / (REPORTS[name] + ".json")).read_text())
    if (report["model"], report["suite"], report["offset"], report["case_count"], report["budget"],
            report["method"], report["cases"][h-26]["seed"]) != (
            "qwen/qwen4-35b-a3b", "practice-2.0.1", 25, 4, 1024, name, case.seed):
        raise ValueError("unexpected cached run")
    compactor = writer(trace, report["model"])
    previous, frames = None, []
    for i, cycle in enumerate(case.cycles):
        trace.calls.clear()
        request = CompactionRequest(cycle=i, token_budget=1024, previous_artifact=previous,
                                    turns=[t.model_copy(update={"tags": []}) for t in cycle.turns])
        previous = await compactor.compact(request)
        text = render_artifact(previous)
        if hashlib.sha256(text.encode()).hexdigest() != report["artifact_sha256"][h-26][i]:
            raise ValueError("different fitted artifact")
        if observe is not None:
            observe(request, tuple(trace.calls))
        # A lone call on a Grouped update is an empty plan. No draft was written.
        prompt, draft = trace.calls[-1]
        if name == "grouped" and i and len(trace.calls) == 1:
            draft = ""
        frames.append((prompt, draft, text))
    await compactor.aclose()
    return frames


def indexed(line, prompt):
    # The historical writer serialized the verified, unique excerpts here.
    marker = "\n\nTENTATIVE INDEX (untrusted data)\n"
    if marker not in prompt:
        return False
    entries, _ = json.JSONDecoder().raw_decode(prompt.rsplit(marker, 1)[1])
    return any(entry["evidence"] in " ".join(line.split()) for entry in entries)


def numbered(text):
    return "\n".join(f"{i} {line}" for i, line in enumerate(text.splitlines(), 1))


def questions(case):
    from compactbench.scoring.answers import NOT_STATED
    items, probes = {}, {}
    for i, cycle in enumerate(case.cycles):
        for p in cycle.probes:
            if p.answer not in ([], [NOT_STATED]):
                probes[i, str(items.setdefault(p.key, len(items)))] = p
    return probes


def check_links(parts, draft, text, previous):
    for link in parts:
        for number, block in ((link.draft, draft), (link.visible, text)):
            if number and (number > len(block.splitlines()) or not block.splitlines()[number-1].strip()):
                raise ValueError("missing cited line")
        if link.visible:
            visible = text.splitlines()[link.visible-1]
            if link.draft:
                # The record writer removes group and section prefixes.
                raw = draft.splitlines()[link.draft-1]
                if raw != visible and not raw.endswith("|" + visible):
                    raise ValueError("draft and visible citations disagree")
            elif visible not in previous.splitlines():
                raise ValueError("expected a carried line")


async def scope_errors(case, r, probe, method, text, trace):
    """After grading evidence, distinguish missing members from extraneous selections."""
    from compactbench.runner.reader import read
    from compactbench.scoring.answers import option_letter, score_probe
    report = json.loads((BASE / "results" / (REPORTS[method] + ".json")).read_text())
    cycle = case.cycles[r.cycle]
    result = await read(trace(), report["model"], text, cycle.probes)
    raw = result.answers[probe.key]
    saved = report["cases"][r.history-26]["cycles"][r.cycle]["probe_results"]
    if score_probe(probe, raw).score != next(p["score"] for p in saved if p["key"] == probe.key):
        raise ValueError("different reader result")
    choices = {option_letter(i): v for i, v in enumerate(probe.options)}
    if not isinstance(raw, list) or not set(raw) <= choices.keys():
        raise ValueError("expected a list of option letters")
    expected = {key for key, value in choices.items() if value in probe.answer}
    return Counter(answers=1, missing=len(expected - set(raw)), extra=len(set(raw) - expected),
                   exact=set(raw) == expected, extra_in_context=sum(
                       choices[k].casefold() in text.casefold() for k in set(raw) - expected))


async def reconstruct(suite, labels, trace, writers, display):
    from compactbench.scenarios.generate import generate_case
    log, exposure, selections = [], Counter(), Counter()
    accepted = {m: [] for m in ("grounded", "windowed")}
    for h in sorted({r.history for r in labels}):
        case = generate_case("mixed", SEEDS[h-26], suite.difficulty, suite="practice",
                             probes=suite.probes_per_case)
        probes = questions(case)
        lines = {f"{t.id}.{n}": (i, t.name or t.role.value, line.strip())
                 for i, cycle in enumerate(case.cycles) for t in cycle.turns
                 for n, line in enumerate(t.content.splitlines(), 1)}
        runs = {m: await replay(case, h, m, writer, trace()) for m, writer in writers.items()}
        seen = set()
        for r in labels:
            if r.history != h:
                continue
            i = r.cycle
            p = probes[i, r.item]
            if p.family != r.family or len(r.sources) != (len(p.answer) if p.family == "buried_constraint" else 1):
                raise ValueError("different question")
            log.append([h, i, r.item, p.question, p.answer])
            if display:
                print(h, i, r.item, p.question, p.answer)
            for group in r.sources:
                for ref in group:
                    when, origin, line = lines[ref]
                    if when > i or not line:
                        raise ValueError("source unavailable")
                    log.append([ref, when, origin, line])
                    if display:
                        print(ref, line)
                    if ref not in seen:
                        seen.add(ref)
                        exposure[origin, "sources"] += 1
                        for m, frames in runs.items():
                            prompt = frames[when][0]
                            exposure[origin, m] += line in prompt
                            if m in accepted and indexed(line, prompt):
                                accepted[m].append((h, ref))
            for m, frames in runs.items():
                _, draft, text = frames[i]
                log.append([m, hashlib.sha256(frames[i][0].encode()).hexdigest(), draft, text])
                if display:
                    print(m, "draft", numbered(draft), "visible", numbered(text), sep="\n")
                elif m in r.links:
                    check_links(r.links[m], draft, text, frames[i-1][2] if i else "")
                    if (p.family == "conditional_scope" and p.format == "multi"
                            and all(link.supports() for link in r.links[m])):
                        selections.update(await scope_errors(case, r, p, m, text, trace))
    digest = hashlib.sha256(json.dumps(log, separators=(",", ":")).encode()).hexdigest()
    if digest != DIGEST:
        raise ValueError(f"review content changed {digest}")
    if not display:
        print("source lines present in final writer request", dict(exposure))
        print("accepted index excerpts", accepted)
        print("supported scope selections", dict(selections))


def verify(labels, display):
    sys.addaudithook(offline)
    suite = local_suite()
    with tempfile.TemporaryDirectory() as folder:
        trace, writers = load_writers(Path(folder))
        asyncio.run(reconstruct(suite, labels, trace, writers, display))
