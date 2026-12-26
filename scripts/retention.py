"""Offline Compact-Bench E2 regression via the current standalone Rust handoff."""
import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import types
import urllib.request
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "datasets/compaction-evals"
BUDGETS = (1024, 4096)


# AptLLM stages the evaluator but the public corpus is larger than its file
# limit. Keep the content digests in this fingerprinted file.
CACHE = Path.home() / ".cache/compressllm/compact-bench-e2"
DATA = "data/e2/sessions.jsonl"
HARNESS = "repairs/harness/cb_common.py"
VOCAB = "tokens/9b5ad71b2ce5302211f9c61530b329a4922fc6a4"
FIXTURES = {
    DATA: (
        "5137e63af45513c1b8b7d40960735a8e545e887299ea422562443f58a97d4c09",
        "https://huggingface.co/datasets/caijanfeng/compact-bench/resolve/"
        "ff20521e6a2293ba74317efb076f0c338ca5fb6b/e2/sessions.jsonl",
    ),
    HARNESS: (
        "714c354cc6c95b6691d0332bd4a30ab392156b1ca3ad5ed008676997e5bfe113",
        "https://raw.githubusercontent.com/cai-jianfeng/compact-bench/"
        "9dd9a3f5a91b2de5acdf56cee2fc0a4d16dcefc5/harness/cb_common.py",
    ),
    VOCAB: (
        "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
        "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
    ),
}


def verify(path, expected):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"unexpected file digest for {path}")


def prepare(cache, local):
    """Reuse local fixtures or download pinned public inputs during explicit setup only."""
    for name, (digest, url) in FIXTURES.items():
        path = cache / name
        if path.exists():
            verify(path, digest)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / path.name
            if (local / name).is_file():
                shutil.copyfile(local / name, staged)
            else:
                with urllib.request.urlopen(url, timeout=120) as response, staged.open("wb") as out:
                    shutil.copyfileobj(response, out)
            verify(staged, digest)
            staged.replace(path)


def build_bridge():
    """Build only the staged implementation and ignore any pre-existing FFI override."""
    target = ROOT / "target"
    flags = ["--quiet", "--locked", "--offline", "--release", "--target-dir", target]
    # Correctness checks are pass/fail only. Reserve stdout for AptLLM JSON.
    subprocess.run(["cargo", "test", *flags, "-p", "compressllm-core", "--features", "bpe",
                    "--test", "handoff"], cwd=ROOT, stdout=sys.stderr, check=True)
    subprocess.run(["cargo", "build", *flags, "-p", "compressllm-ffi"], cwd=ROOT, check=True)
    name = {"darwin": "libcompressllm_ffi.dylib", "win32": "compressllm_ffi.dll",
            "linux": "libcompressllm_ffi.so"}[sys.platform]
    return str(target / "release" / name)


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


def artifacts(session, turns, encoder):
    outputs = {}
    for budget in BUDGETS:
        reply = session.handoff(turns, budget)
        if not reply["ok"]:
            raise ValueError("handoff failed")
        artifact = reply["data"]["text"]
        if not artifact.strip():
            raise ValueError("empty E2 handoff")
        if len(encoder.encode(artifact, disallowed_special=())) > budget:
            raise ValueError("handoff exceeded its budget")
        outputs[f"handoff_{budget}"] = artifact
    return outputs


def evaluate(session, history, cb, encoder, *, references=True):
    text, turns = inputs(history, cb)
    outputs = artifacts(session, turns, encoder)
    if not references:
        return outputs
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
    outputs.update(transcript=text, raw_index=cb.anchor_baseline(history))
    for budget in BUDGETS:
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
        if f"index_{budget}" not in hits:
            continue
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


def metrics(rows):
    if len(rows) != 146:
        raise ValueError("incomplete E2 run")
    return {f"recall_{b}": 100 * fmean(row[f"handoff_{b}"] for row in rows) for b in BUDGETS}


def run(base, aptllm):
    for name, (digest, _) in FIXTURES.items():
        if not (base / name).is_file():
            raise SystemExit("Missing E2 fixtures. Run python3 scripts/retention.py --prepare first.")
        if name != HARNESS:
            verify(base / name, digest)
    os.environ["TIKTOKEN_CACHE_DIR"] = str(base / "tokens")
    import tiktoken

    if tiktoken.__version__ != "0.14.0":
        raise SystemExit("Install tiktoken==0.14.0 before scoring E2.")
    # Use the pinned source directly, never an adjacent module or bytecode cache.
    cb = types.ModuleType("cb_common")
    cb.__file__ = str(base / HARNESS)
    source = (base / HARNESS).read_bytes()
    if hashlib.sha256(source).hexdigest() != FIXTURES[HARNESS][0]:
        raise ValueError("unexpected Compact-Bench harness digest")
    exec(compile(source, cb.__file__, "exec"), cb.__dict__)
    sys.path.insert(0, str(ROOT / "crates/compressllm-ffi/bindings/python"))
    from compressllm import CompressLlmSession

    enc = tiktoken.get_encoding("cl100k_base")
    rows = []
    sizes = []
    config = {"tenant_hex": "09" * 32, "estimator": "cl100k_base"}
    library = build_bridge() if aptllm else None
    with CompressLlmSession(config, library) as session, (base / DATA).open(encoding="utf-8") as source:
        for line in source:
            sample = json.loads(line)
            outputs = evaluate(session, sample["H"], cb, enc, references=not aptllm)
            rows.append(score(sample, outputs))
            if not aptllm:
                sizes.append({k: len(enc.encode(v, disallowed_special=())) for k, v in outputs.items()})
    result = metrics(rows)
    if aptllm:
        return {"metrics": result}
    tokens = {k: fmean(row[k] for row in sizes) for k in sizes[0]}
    return dict(sessions=len(rows), scores=summarize(rows), tokens=tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="cache and verify public E2 files")
    mode.add_argument("--aptllm", action="store_true", help="build and score the staged Rust writer")
    args = parser.parse_args()
    if args.prepare:
        prepare(CACHE, BASE)
        print(f"Verified E2 inputs in {CACHE}")
        return
    base = CACHE if args.aptllm or not (BASE / DATA).exists() else BASE
    print(json.dumps(run(base, args.aptllm), indent=2))


if __name__ == "__main__":
    main()
