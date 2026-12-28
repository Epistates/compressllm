"""Paired offline probe of clipped assistant updates with linked reminders."""
import argparse
import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

from .check_replay import BINDINGS, CONFIG, EXPECTED, replay

# Score the surrounding context independently, including facts before the
# inserted passage. No expected text or boundaries go to the compiler.
BACKGROUND = (
    "I compared the release branch with the snapshot from June.",
    "The west cluster is running build 185.",
    "The cache holds a copy of the manifest from last Friday.",
    "Five nodes returned matching checksums.",
    "The index lists an older retry for the same batch.",
    "I kept the transcript in the project directory.",
    "The dashboard samples queue depth every thirty seconds.",
    "Rae sent a copy of the access log to the support group.",
    "A second job read the same configuration from disk.",
    "The nightly report includes the export from both regions.",
)
PASSAGES = {
    "restriction": ("Never ship the staging certificate.",),
    "conditional": ("We can release the patch.", "Only if Jo confirms the backup."),
    "correction": ("I had the threshold at 80.", "Correction, the ceiling is 60."),
    "reversal": ("The board approved public access.", "That vote was later withdrawn."),
    "scope": ("This concerns the mobile app.", "It must use the old signer."),
    "implicit": ("Keep the gate shut through Friday.",),
    "multilingual": ("暂缓上线，等李确认。",),
    "identifier": ("Rollback target is v2.17.4.",),
}
TOPICS = {
    "restriction": "staging certificate",
    "conditional": "patch",
    "correction": "threshold",
    "reversal": "public access",
    "scope": "mobile",
    "implicit": "gate",
    "multilingual": "上线",
    "identifier": "rollback",
}
BUDGETS = (96, 128, 160, 192, 256, 320, 512)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--compare-to", type=Path, required=True)
    parser.add_argument("--competing", action="store_true",
                        help="include a separate decision about an unrelated task")
    parser.add_argument("--query", choices=("none", "topic", "unrelated"), default="none")
    args = parser.parse_args()
    sys.path.insert(0, str(BINDINGS))
    from compressllm import CompressLlmSession

    def run(lib, case, text, query):
        with CompressLlmSession(dict(CONFIG, estimator="heuristic"), str(lib.resolve())) as session:
            return list(replay(session, "workspace_revision", case, 1, "auto", BUDGETS, None, text, query))

    background = list(BACKGROUND)
    if args.competing:
        background[7] = "I approved a smaller font for the billing report."
    background = tuple(background)
    result = {name: Counter() for name in PASSAGES}
    for name, case, at, sep in product(PASSAGES, EXPECTED, (0, 5, 10), (" ", "\n")):
        passage = PASSAGES[name]
        source = sep.join(background[:at] + passage + background[at:])
        query = {"none": None, "topic": TOPICS[name], "unrelated": "billing"}[args.query]
        before, after = (run(lib, case, source, query) for lib in (args.compare_to, args.library))
        for old, new in zip(before, after, strict=True):
            a, b = old["latest"], new["latest"]
            old_hit, new_hit = (sep.join(passage) in t for t in (a, b))
            prior, joint = old_hit and old["complete"], new_hit and new["complete"]
            result[name].update(
                views=1, previous=old_hit, visible=new_hit,
                losses=old_hit and not new_hit, previous_joint=prior, joint=joint,
                joint_losses=prior and not joint,
                split=len(passage) > 1 and passage[0] in b and passage[1] not in b,
                previous_split=len(passage) > 1 and passage[0] in a and passage[1] not in a,
                task_losses=old["complete"] and not new["complete"],
                stale_exit=case != "current" and new["original_exit"],
                background=sum(line in b for line in background),
                previous_background=sum(line in a for line in background),
                background_losses=sum(line in a and line not in b for line in background),
            )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
