"""Offline routing by document edits in the native first-parent journal."""
import argparse
import json
import sys
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

from .competition_replay import offline_session, recalled_draft
from .focus_replay import BINDINGS, offline

EDITIONS = ("previous", "current")


@dataclass(frozen=True)
class Revision:
    # IDs are unique only inside the live session. One batch can edit multiple documents.
    path: str
    commit: int


def revisions(call, head, path):
    """Read a complete delta at one head. Never promote a prefix to current."""
    recent = deque(maxlen=2)
    cursor = 0
    while True:
        page = call("workspace_delta", branch_id=head["branch"], after=cursor, max_tokens=8192)
        through = page["through"]
        if page["head"] != head or not cursor < through <= head["id"]:
            return {}
        for line in page["text"].split("\n"):
            if not line:
                continue
            row = json.loads(line)
            if not cursor < row["id"] <= through:
                return {}
            cursor = row["id"]
            touched = False
            for edit in row["edits"]:
                # Stable document keys only. Do not infer continuity through
                # a rename, or bridge a deletion and reuse of the same key.
                if edit["op"] == "rename" and path in (edit["from"], edit["to"]):
                    return {}
                if edit.get("path") != path:
                    continue
                if edit["op"] in ("create", "delete"):
                    recent.clear()
                touched = edit["op"] != "delete"
            if touched:
                recent.append(Revision(path, cursor))
        if page["stop"] is None:
            if through != head["id"]:
                return {}
            return dict(zip(reversed(EDITIONS), reversed(recent)))
        if page["stop"] not in ("budget", "page_limit") or not page["text"]:
            return {}
        cursor = through


def unique(handles):
    return handles[0] if len(handles) == 1 else None


def select(revision, expected, archive, receipts):
    """Separate what text equality and host occurrence records can establish."""
    by_text = [h for h, body in archive.items() if body == expected]
    by_id = [h for h in archive if receipts.get(h) == revision]
    handle, content = unique(by_id), unique(by_text)
    return dict(content=content, receipt=handle, checked=handle if handle in by_text else None,
                agreement=handle if handle == content else None)


def resolve(call, head, path, handles, receipts):
    """Read a session-local main-archive snapshot. No search fallback on abstention."""
    versions = revisions(call, head, path)
    if not versions:
        return {}
    archive = {h: recalled_draft(call, h) for h in handles}
    result = {}
    for edition, revision in versions.items():
        expected = call("workspace_file", branch_id=head["branch"], id=revision.commit, path=path)
        result[edition] = select(revision, expected, archive, receipts)
    if call("commit_head", branch_id=head["branch"]) != head:
        return {}
    return result


def checkout(call, head, path, permitted):
    """Host-only replay. Grants name exact main-branch edits in this live session."""
    if head["branch"] != 0 or not any(r.path == path for r in permitted):
        return {}
    result = {}
    for edition, revision in revisions(call, head, path).items():
        if revision not in permitted:
            continue
        body = call("workspace_file", branch_id=0, id=revision.commit, path=path)
        if body is not None:
            result[edition] = revision, body
    if call("commit_head", branch_id=0) != head:
        return {}
    return result


def write(call, path, text, *, branch=0, merge=None):
    """The fixture records a complete observed write before archive delivery."""
    head = call("commit_head", branch_id=branch)
    old = call("workspace_file", branch_id=branch, id=head["id"], path=path)
    edit = (dict(op="create", path=path, text=text) if old is None else
            dict(op="replace", path=path, old=old, new=text, offset=0))
    batch = dict(expected=head, operation=head["id"] + 1, sensitivity="Internal", edits=[edit], merge=merge)
    return Revision(path, call("commit_edits", batch=batch)["id"])


def deliver(call, sources):
    """Capture bindings at ingestion, independently of a later request or answer."""
    receipts = {}
    for revision, body in sources:
        handle = call("ingest_turn", role="assistant", content=body)["handle"]
        if handle in receipts:
            raise ValueError("duplicate archive handle")
        receipts[handle] = revision
    return receipts


CASES = ("clean", "noise", "identical", "missing", "swapped", "duplicate", "different_document",
         "fork", "merged", "stale", "revert", "skipped", "head_moved", "swapped_identical",
         "legitimate_copy", "mislabeled_copy")


def scenario(call, case, reverse, observations):
    """Two physical deliveries. The grader tracks the actual occurrences independently."""
    permitted = set()

    def publish(body, **kwargs):
        revision = write(call, "draft", body, **kwargs)
        permitted.add(revision)
        return revision

    a = "Status: hold.\n" * 50
    b = a if case in ("identical", "swapped_identical") else "Status: approved.\n" * 50
    first = publish(a)
    if case in ("fork", "merged"):
        call("fork_branch", new_branch_id=1)
    last = publish(b)
    sources = [(first, a), (last, b)]
    if case == "noise":
        for n in range(33):
            write(call, "other", str(n))
    elif case in ("different_document", "legitimate_copy", "mislabeled_copy"):
        other = write(call, "other", b)
        if case != "legitimate_copy":
            sources[1] = (other, b)
    elif case == "duplicate":
        sources[0] = sources[1]
    elif case in ("fork", "merged"):
        sibling = write(call, "draft", b, branch=1)
        if case == "fork":
            sources[1] = (sibling, b)
        else:
            # The target adopts a resolution, not the intermediate sibling write.
            first = last
            last = publish(a, merge=call("commit_head", branch_id=1))
            sources = [(sibling, b), (last, a)]
    elif case in ("stale", "revert", "skipped"):
        first = last
        body = a if case == "revert" else "Status: deferred.\n" * 50
        last = publish(body)
        if case == "skipped":
            sources[1] = (last, body)
    if reverse:
        sources.reverse()
    delivered = deliver(call, sources)
    handles = list(delivered)
    receipts = delivered.copy()
    if case == "missing":
        receipts = {h: rev for h, rev in receipts.items() if rev != last}
    elif case in ("swapped", "swapped_identical"):
        receipts = dict(zip(handles, reversed(receipts.values()), strict=True))
    elif case == "mislabeled_copy":
        # The true current delivery is missing. The only byte match belongs
        # to another document but claims the missing delivery's identity.
        receipts = {h: last if rev.path == "other" else rev for h, rev in receipts.items()}
    head = call("commit_head")
    if case == "head_moved":
        first = last
        last = publish(a)
    # Record only information actually available to the resolver. The grader's
    # origin labels never enter the transcript or the routing policies.
    trace = [head, "draft", handles, receipts]

    def observe(op, **kwargs):
        result = call(op, **kwargs)
        trace.append((op, kwargs, result))
        return result

    resolved = resolve(observe, head, "draft", handles, receipts)
    observations[case, reverse] = trace
    documents = checkout(call, head, "draft", permitted)
    bodies = dict(zip(handles, (body for _, body in sources), strict=True))
    pair = all(resolved.get(e, {}).get("checked") for e in EDITIONS)
    for edition, truth, arrival in zip(EDITIONS, (first, last), handles, strict=True):
        # Independent grading against the actual latest state, including
        # the write racing with the original request in head_moved.
        expected = call("workspace_file", id=truth.commit, path=truth.path)
        revision, body = documents.get(edition, (None, None))
        yield "checkout", dict(requests=1, present=truth in permitted, abstain=revision is None,
                               correct=revision == truth, wrong=revision is not None and revision != truth,
                               different_bytes=revision is not None and body != expected)
        selected = resolved.get(edition, {})
        for policy in ("arrival", "content", "receipt", "checked", "pair", "agreement"):
            if policy == "arrival":
                handle = arrival
            elif policy == "pair":
                handle = selected["checked"] if pair else None
            else:
                handle = selected.get(policy)
            yield policy, dict(requests=1, present=truth in delivered.values(), abstain=handle is None,
                               correct=delivered.get(handle) == truth,
                               different_bytes=handle is not None and bodies[handle] != expected,
                               wrong=handle is not None and delivered[handle] != truth)


def stress(library):
    totals = defaultdict(Counter)
    observations = {}
    for case in CASES:
        for reverse in (False, True):
            with offline_session(library) as call:
                for policy, counts in scenario(call, case, reverse, observations):
                    totals[f"{policy}/{case}"].update(counts)
                    totals[policy].update(counts)
    for reverse in (False, True):
        if observations["identical", reverse] != observations["swapped_identical", not reverse]:
            raise ValueError("swapped identical deliveries became distinguishable")
        if observations["legitimate_copy", reverse] != observations["mislabeled_copy", reverse]:
            raise ValueError("copy origins became distinguishable")
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    sys.addaudithook(offline)
    sys.path.insert(0, str(BINDINGS))
    print(json.dumps(stress(parser.parse_args().library), sort_keys=True, indent=2))
