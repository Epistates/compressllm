"""Offline paired replay. How stable is an untouched ticket in a changed packet?"""
import json
import sys
from collections import Counter
from dataclasses import dataclass

from . import second_read as first
from .futures_local import MODEL, output_dir, replay
from .gap_replay import offline
from .scope_pilot import encode

CHECKPOINT = "bb5878325c2baf490990ba58fb7673d739a39c83d2530afd65bf2b4d8d90eb79"


def ticket(ref):
    history, cycle, position = ref
    return history, cycle, int(position.split(".")[0])


def source_projects():
    """Read project labels from the ticket titles. No component inheritance."""
    for h, case in first.cases():
        for cycle, step in enumerate(case.cycles):
            for turn in step.turns:
                if turn.role == "tool" and turn.name == "get_ticket":
                    header = turn.content.splitlines()[0]
                    _, colon, title = header.partition(": ")
                    project, dash, _ = title.partition(" — ")
                    if not (colon and project and dash):
                        raise ValueError("missing ticket project")
                    yield (h, cycle, turn.id), project


def untouched(batch):
    """Keep whole tickets whose bullets are identical in both requests."""
    changed = {ticket(ref) for ref, a, b in zip(batch.refs, batch.bullets, batch.foreign(), strict=True)
               if a != b}
    if not changed:
        return set()
    return {ref for ref in batch.refs if ticket(ref) not in changed}


@dataclass(frozen=True)
class Read:
    selected: dict
    tokens: int


def saved(batches, truth):
    """Validate raw receipts, request IDs, checkpoint chain and saved response waves."""
    if first.manifest(batches, truth)[0] != first.STAMP:
        raise ValueError("unrecognized development panel")
    out = output_dir(first, MODEL)
    report = replay(out, batches, truth, pilot=first)
    if not report or report["checkpoint"] != CHECKPOINT:
        raise ValueError("missing or different reading study")
    for arm in first.ARMS:
        wave = (out / (arm + ".jsonl")).read_text().splitlines()
        for line in wave:
            row = json.loads(line)
            name = row["id"].removeprefix(arm + "-")
            selected = first.decode(row["response"], batches[name].refs)
            if selected is None:
                raise ValueError("invalid reading")
            raw = json.loads((out / "raw" / (row["id"] + ".json")).read_text())["raw"]
            usage = raw["usage"]
            yield (arm, name), Read(selected, usage["prompt_tokens"] + usage["completion_tokens"])


def drift(refs, a, b, truth):
    counts = Counter()
    for r in refs:
        expected = truth.get(r, (None,))[0]
        left, right = a.get(r), b.get(r)
        counts.update(rows=1, changed=left != right, added=left is None and right is not None,
                      removed=left is not None and right is None,
                      changed_kind=bool(left and right and left != right),
                      targets=expected is not None, changed_target=expected is not None and left != right,
                      gained=expected is not None and left != expected and right == expected,
                      lost=expected is not None and left == expected and right != expected)
    return counts


def additions(refs, initial, reads):
    """Propose source addresses only. A conflict never supplies an action."""
    for r in refs:
        if r in initial:
            continue
        kinds = {read.get(r) for read in reads}
        if None not in kinds:
            yield r, next(iter(kinds)) if len(kinds) == 1 else None


def spend(stats, proposals, reads, truth):
    stats.update(calls=len(reads), tokens=sum(r.tokens for r in reads))
    for ref, kind in proposals:
        target = ref in truth
        stats.update(recovered=target, extras=not target, conflict=kind is None,
                     classified=target and kind == truth[ref][0],
                     wrong=target and kind is not None and kind != truth[ref][0])


def cascade(common, primary, first_pass, confirm):
    """Spend the second full packet only when a new address was nominated."""
    proposals = dict(additions(common, primary, [first_pass.selected]))
    if not proposals:
        return [], [first_pass]
    second = confirm()
    return additions(proposals, primary, [proposals, second.selected]), [first_pass, second]


def summarize(batches, waves, truth, *, count):
    compared = {}
    policies = {arm: Counter(recovered=0, extras=0, classified=0, wrong=0, conflict=0)
                for arm in ("repeat", "contrast", "foreign_direct", "foreign_contrast", "cascade")}
    totals = Counter()
    retained = {mode: Counter() for mode in ("all", "direct", "cascade")}
    for name, batch in batches.items():
        primary = waves["direct", name].selected
        common = untouched(batch)
        totals.update(bullets=len(batch.refs), tickets=len(set(map(ticket, batch.refs))),
                      direct_tokens=waves["direct", name].tokens, direct_flags=len(primary),
                      direct_targets=sum(r in truth for r in primary),
                      unchanged_tickets=len(set(map(ticket, common))), matched_packets=bool(common))
        extra = {}
        if common:
            for arm, other in (("direct", "repeat"), ("direct", "contrast"),
                               ("direct", "foreign_direct"), ("contrast", "foreign_contrast")):
                counts = drift(common, waves[arm, name].selected, waves[other, name].selected, truth)
                compared.setdefault(arm + "/" + other, Counter()).update(counts)
            for arm in ("repeat", "contrast", "foreign_direct", "foreign_contrast"):
                read = waves[arm, name]
                spend(policies[arm], additions(common, primary, [read.selected]), [read], truth)
            addresses, reads = cascade(common, primary, waves["foreign_direct", name],
                                       lambda: waves["foreign_contrast", name])
            extra = dict(addresses)
            spend(policies["cascade"], extra.items(), reads, truth)
        for r, text in zip(batch.refs, batch.bullets, strict=True):
            charge = count(encode([batch.project, r[2], text]) + "\n")
            retained["all"][r[0]] += charge
            if r in primary:
                retained["direct"][r[0]] += charge
            if r in primary or r in extra:
                retained["cascade"][r[0]] += charge
    return dict(panel=totals, comparisons=compared, additions=policies, retained=retained)


def main():
    sys.addaudithook(offline)
    batches, truth = first.panel(), first.labels()
    from compactbench.tokens import count_tokens

    waves = dict(saved(batches, truth))
    report = summarize(batches, waves, truth, count=count_tokens)
    projects = dict(source_projects())
    if set(projects) != {ticket(r) for batch in batches.values() for r in batch.refs}:
        raise ValueError("ticket inventory mismatch")
    report["panel"]["matching_headers"] = sum(
        project == first.WORKSPACES[h].title() for (h, _, _), project in projects.items())
    print(encode(report))


if __name__ == "__main__":
    main()
