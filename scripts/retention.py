"""Offline Compact-Bench E2 regression via the current standalone Rust handoff."""
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "datasets/compaction-evals"
BUDGETS = (1024, 4096)


def verify(path, expected):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"unexpected file digest for {path}")


def inputs(history, cb):
    # Slice the serialized transcript without parsing role markers inside tool output.
    remaining = cb.H_CAP
    parts = []
    for message in reversed(history):
        role = message.get("role", "user")
        content = cb.textify(message.get("content"))
        if not content.strip():
            continue
        line = f"[{role}] {content}"
        parts.append((role, line[-remaining:] if remaining else ""))
        remaining -= len(line) + 1
        if remaining < 0:
            break
    parts.reverse()
    transcript = cb.transcript(history)
    if "\n".join(line for _, line in parts) != transcript:
        raise ValueError("transcript mismatch")
    turns = [
        dict(role="tool" if role == "system" else role, content=line.removeprefix(f"[{role}] "))
        for role, line in parts
    ]
    return transcript, turns


def evaluate(session, history, cb, encoder):
    text, turns = inputs(history, cb)
    index = "\n".join(
        f"- {kind}: {value}"
        for kind, values in cb.atoms_in_text(text).items()
        for value in sorted(values)[:40]
    )

    def encode(s):
        return encoder.encode(s, disallowed_special=())

    def clipped(ids, size, tail=False):
        while size:
            piece = encoder.decode(ids[-size:] if tail else ids[:size])
            if len(encode(piece)) <= size:
                return piece
            size -= 1
        return ""

    ids, keys = encode(text), encode(index)
    outputs = {"transcript": text, "raw_index": cb.anchor_baseline(history)}
    for budget in BUDGETS:
        reply = session.handoff(turns, budget)
        if not reply["ok"]:
            raise ValueError("handoff failed")
        artifact = reply["data"]["text"]
        if len(encode(artifact)) > budget:
            raise ValueError("handoff exceeded its budget")
        outputs[f"handoff_{budget}"] = artifact
        outputs[f"index_{budget}"] = clipped(keys, budget)
        outputs[f"tail_{budget}"] = clipped(ids, budget, tail=True)
    return outputs


def score(sample, outputs):
    values = [atom["value"] for atom in sample["atoms"]]
    if not values or len(values) != sample["n_atoms"] or not all(values):
        raise ValueError("invalid E2 labels")
    hits = {k: [v in text for v in values] for k, text in outputs.items()}
    scores = {k: fmean(bits) for k, bits in hits.items()}
    for budget in BUDGETS:
        graph, index = hits[f"handoff_{budget}"], hits[f"index_{budget}"]
        # Diagnostic upper bound. Combining both outputs would exceed the budget.
        scores[f"union_{budget}"] = fmean(a or b for a, b in zip(graph, index, strict=True))
    return scores


def summarize(rows):
    result = {key: fmean(row[key] for row in rows) for key in rows[0]}
    for budget in BUDGETS:
        rng = random.Random(1729)
        delta = [row[f"handoff_{budget}"] - row[f"index_{budget}"] for row in rows]
        draws = sorted(fmean(rng.choices(delta, k=len(rows))) for _ in range(5000))
        result[f"vs_index_{budget}"] = [fmean(delta), draws[124], draws[4874]]
    return result


def main():
    data = BASE / "data/e2/sessions.jsonl"
    harness = BASE / "repairs/harness"
    verify(data, "5137e63af45513c1b8b7d40960735a8e545e887299ea422562443f58a97d4c09")
    verify(harness / "cb_common.py", "714c354cc6c95b6691d0332bd4a30ab392156b1ca3ad5ed008676997e5bfe113")
    verify(BASE / "tokens/9b5ad71b2ce5302211f9c61530b329a4922fc6a4",
           "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7")
    os.environ["TIKTOKEN_CACHE_DIR"] = str(BASE / "tokens")
    sys.path[:0] = [str(harness), str(ROOT / "crates/compressllm-ffi/bindings/python")]
    import cb_common as cb
    import tiktoken
    from compressllm import CompressLlmSession

    enc = tiktoken.get_encoding("cl100k_base")
    rows = []
    sizes = []
    config = {"tenant_hex": "09" * 32, "estimator": "cl100k_base"}
    with CompressLlmSession(config) as session, data.open(encoding="utf-8") as source:
        for line in source:
            sample = json.loads(line)
            outputs = evaluate(session, sample["H"], cb, enc)
            rows.append(score(sample, outputs))
            sizes.append({k: len(enc.encode(v, disallowed_special=())) for k, v in outputs.items()})
    if len(rows) != 146:
        raise ValueError("incomplete E2 run")
    tokens = {k: fmean(row[k] for row in sizes) for k in sizes[0]}
    print(json.dumps(dict(sessions=len(rows), scores=summarize(rows), tokens=tokens), indent=2))


if __name__ == "__main__":
    main()
