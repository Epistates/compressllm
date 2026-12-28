"""Replay test-result delivery through a local bridge without any inference."""
import argparse
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

BINDINGS = Path(__file__).resolve().parents[2] / "crates/compressllm-ffi/bindings/python"
CONFIG = dict(tenant_hex="87" * 32, auto_work=True,
              index_history=True, max_tokens=2048, safety_margin_tokens=0,
              safety_margin_bps=0, page_token_limit=128, defer_first_roll=False,
              l0_soft_watermark_bps=1000, l0_hard_cap_bps=1000, drain_fraction_bps=10000,
              max_l1_blocks=1, max_l2_episodes=1)
RULE = "Keep the amber route."
WARNING = "Do not deploy yet."
BUDGETS = (128, 256, 512, 2048)
EXPECTED = {"current": "failed", "edited": "stale", "late": None, "replaced": "passed"}


def replay(session, revision_op, case, depth, link, budgets, warning_at, prose=None, query=None):
    def call(op, **args):
        result = session.exec_command(dict(op=op, **args))
        if not result["ok"]:
            raise ValueError(result["error"])
        for effect in result.get("pending_effects", []):
            if effect["kind"] == "compaction":
                call("complete_compaction", job_id=effect["job_id"], failed="offline")
        return result["data"]

    def check(launch, code):
        envelope = json.dumps(dict(launch, exit_code=code), separators=(",", ":"))
        return call("ingest_turn", role="tool", tool_name="run_tests", content=envelope)["handle"]

    task = "When tests pass, keep the amber route." if link == "auto" else RULE
    role = "user" if link == "auto" else "assistant"
    instruction = call("ingest_turn", role=role, content=task)["handle"]
    key = "harness/pending/0-1" if link == "auto" else "route"
    if link == "host":
        call("record_work", key=key, source=instruction,
             kind={"obligation": {"after": "harness/tests"}})
    revision = call(revision_op)
    if case == "late":
        call("observe_entity", entity="src/auth.rs")
    source = check(revision, 791)
    latest = source
    if case == "edited":
        call("observe_entity", entity="src/auth.rs")
    if case == "replaced":
        latest = check(revision, 0)
    for i in range(depth):
        update = "progress " * 80
        if warning_at is not None and i == depth - 1:
            # Replace two filler words with the same number of bytes.
            offset = warning_at * len("progress ")
            update = update[:offset] + WARNING + update[offset + len(WARNING):]
        content = prose if prose is not None and i == depth - 1 else f"Step {i}. " + update
        call("ingest_turn", role="assistant", content=content)
    actual = {r["key"]: r["status"] for r in call("work_items")["items"]}
    expected = {"harness/tests": EXPECTED[case]} if EXPECTED[case] else {}
    if link != "none":
        expected[key] = "due" if case == "replaced" else "waiting"
    if actual != expected:
        raise ValueError((case, depth, actual))
    if '"exit_code":791' not in call("recall", target=source, page=1)["recall"]["content"]:
        raise ValueError("lost original result")
    for budget in budgets:
        view = call("compile", max_tokens=budget, query=query)["assembled"]
        text = "\n".join(b["text"] for level in range(4) for b in view[f"history_l{level}"])
        if view["total_guard_tokens"] > budget:
            raise ValueError("budget exceeded")
        row = dict(views=1, original_exit=int('"exit_code":791' in text),
                   current_failure=int("harness/tests failed" in text),
                   neighbor=int(task in text), guard_tokens=view["total_guard_tokens"])
        if depth:
            row["progress_tokens"] = sum(b["guard_tokens"] for b in view["history_l0"]
                                         if b["text"].startswith("Step "))
        if link != "none":
            # Count labels in working state only. A quote in older history can
            # supply instruction text but cannot establish a current verdict.
            labels = [b["text"].partition("]")[0] for b in view["history_l1"]
                      if "]" in b["text"]]
            reminder = any(label.startswith(f"[{key} {expected[key]} ")
                           and label.endswith(f" {instruction}") for label in labels)
            check_labels = [label for label in labels if label.startswith("[harness/tests ")]
            if case == "late":
                correct = not check_labels
            else:
                status = "stale, recheck" if case == "edited" else expected["harness/tests"]
                correct = check_labels == [f"[harness/tests {status} {latest}"]
            row.update(reminder=int(reminder), complete=int(reminder and correct and task in text))
        if warning_at is not None and depth:
            visible = int(any(WARNING in b["text"] for b in view["history_l0"]))
            row.update(warning_views=1, warning=visible, joint=visible * row.get("complete", row["neighbor"]))
        if prose is not None:
            row["latest"] = view["history_l0"][-1]["text"] if view["history_l0"] else ""
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true", help="use the 4331f62 bridge protocol")
    parser.add_argument("--link", choices=("none", "host", "auto"), default="none",
                        help="leave adjacent, register a dependency, or use a user reminder")
    parser.add_argument("--estimator", choices=("heuristic", "cl100k_base", "o200k_base"),
                        default="heuristic")
    parser.add_argument("--compare-to", type=Path, help="paired comparison with a second workspace_revision library")
    parser.add_argument("--sweep", action="store_true", help="test every budget from 1 to 500")
    parser.add_argument("--warning-at", type=int, metavar="N",
                        help="replace filler at word offset 0 to 78 in the last update with a warning")
    args = parser.parse_args()
    if args.warning_at is not None and not 0 <= args.warning_at <= 78:
        parser.error("--warning-at must be between 0 and 78")
    sys.path.insert(0, str(BINDINGS))
    from compressllm import CompressLlmSession

    budgets = range(1, 501) if args.sweep else BUDGETS
    config = dict(CONFIG, estimator=args.estimator)

    def run(library, op, case, depth):
        with CompressLlmSession(config, str(library.resolve())) as session:
            return list(replay(session, op, case, depth, args.link, budgets, args.warning_at))

    counts = {case: Counter() for case in EXPECTED}
    for case, depth in product(EXPECTED, (0, 1, 3, 9)):
        rows = run(args.library, "test_revision" if args.baseline else "workspace_revision", case, depth)
        for row in rows:
            counts[case].update(row)
        if args.compare_to:
            reference = run(args.compare_to, "workspace_revision", case, depth)
            metric = "neighbor" if args.link == "none" else "complete"
            for old, new in zip(reference, rows, strict=True):
                counts[case].update(previous=old[metric],
                                    gains=int(old[metric] < new[metric]),
                                    losses=int(old[metric] > new[metric]),
                                    previous_guard_tokens=old["guard_tokens"],
                                    previous_progress_tokens=old.get("progress_tokens", 0))
                if "warning" in old:
                    counts[case].update(previous_warning=old["warning"], previous_joint=old["joint"],
                                        warning_losses=int(old["warning"] > new["warning"]),
                                        joint_losses=int(old["joint"] > new["joint"]))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
