"""Prepare Compact-Bench E1 inputs and export handoffs. Never runs a repair."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
from unittest.mock import patch
import urllib.request

from scripts import retention as e2

CACHE = e2.BASE / "preservation"
LOCK = json.loads(Path(__file__).with_name("e1.lock.json").read_text())
FILES = LOCK["files"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def staging(target):
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        yield staged
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)


def load_module(cache, name, relative):
    # Execute only verified source, ignoring any adjacent bytecode.
    path = f"repairs/{relative}"
    module = types.ModuleType(name)
    module.__file__ = str(cache / path)
    code = Path(module.__file__).read_bytes()
    if digest(code) != FILES[path]:
        raise ValueError(f"unexpected E1 harness digest for {path}")
    # Some harness modules prepend their cache directory to sys.path.
    with patch.object(sys, "path", sys.path[:]):
        exec(compile(code, module.__file__, "exec"), module.__dict__)
    return module


def prepare(cache, local):
    """Fetch pinned public objects only on explicit request. Never extract task code."""
    roots = {
        "repairs": f"https://raw.githubusercontent.com/cai-jianfeng/compact-bench/{LOCK['harness']}",
        "data": f"https://huggingface.co/datasets/caijanfeng/compact-bench/resolve/{LOCK['dataset']}",
    }
    for name, expected in {**FILES, e2.VOCAB: e2.FIXTURES[e2.VOCAB][0]}.items():
        target = cache / name
        if target.exists():
            e2.verify(target, expected)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with staging(target) as staged:
            if (local / name).is_file():
                shutil.copyfile(local / name, staged)
            else:
                group, path = name.split("/", 1)
                url = e2.FIXTURES[name][1] if group == "tokens" else f"{roots[group]}/{path}"
                with urllib.request.urlopen(url, timeout=120) as source, staged.open("wb") as out:
                    shutil.copyfileobj(source, out)
            e2.verify(staged, expected)


def verify_inputs(cache):
    for name, expected in FILES.items():
        e2.verify(cache / name, expected)
    tasks = json.loads((cache / "data/e1/instances.json").read_bytes())
    ids = [task["instance_id"] for task in tasks]
    if len(ids) != 35 or len(set(ids)) != len(ids):
        raise ValueError("incomplete E1 manifest")
    for iid in ids:
        if (f"data/e1/H3/{iid}.H3.json" not in FILES
                or f"data/e1/d3snap/{iid}.tar.gz" not in FILES):
            raise ValueError(f"unpaired E1 inputs for {iid}")
    return ids


def history(cache, iid):
    return json.loads((cache / f"data/e1/H3/{iid}.H3.json").read_bytes())["H"]


def history_id(messages):
    return digest(json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode())


def turns(messages, cb):
    """Preserve E1 serialization and block boundaries, even across a tail cut."""
    # Let the pinned serializer handle JSON, Unicode and the 2000/200 block caps.
    # A tool_result lives in a user envelope in the Messages protocol.
    rows = []
    for message in messages:
        role = message["role"]
        content = message["content"]
        blocks = content if isinstance(content, list) else [content]
        for block in blocks:
            item = block if isinstance(block, str) else [block]
            line = cb.build_transcript([{"role": role, "content": item}])
            if not line:
                continue
            owner = "tool" if isinstance(block, dict) and block["type"] == "tool_result" else role
            rows.append((owner, f"[{role}] ", line))
    text = "\n".join(line for _, _, line in rows)
    transcript = cb.build_transcript(messages)
    if text[-cb.H_CAP:] != transcript:
        raise ValueError("E1 serialization mismatch")
    skip = len(text) - len(transcript)
    out = []
    for role, prefix, line in rows:
        if skip < len(line):
            body = line[skip:] if skip else line.removeprefix(prefix)
            out.append({"role": role, "content": body})
        skip = max(0, skip - len(line) - 1)
    return out


def render(messages, cb, writer, encoder):
    # Never provide the solution patch, repository snapshot or tests to the writer.
    source = turns(messages, cb)
    summaries = {}
    for cap in e2.BUDGETS:
        response = writer.handoff(source, cap)
        if not response["ok"]:
            raise ValueError("E1 writer failed")
        text = response["data"]["text"]
        used = len(encoder.encode(text, disallowed_special=()))
        if not text.strip() or used > cap:
            raise ValueError(f"invalid E1 handoff at {cap} tokens")
        summaries[str(cap)] = {"text": text, "tokens": used}
    return {"history": history_id(messages), "summaries": summaries}


def tokenizer(cache):
    e2.verify(cache / e2.VOCAB, e2.FIXTURES[e2.VOCAB][0])
    os.environ["TIKTOKEN_CACHE_DIR"] = str(cache / "tokens")
    import tiktoken
    if tiktoken.__version__ != "0.14.0":
        raise ValueError("Install tiktoken==0.14.0")
    return tiktoken.get_encoding("cl100k_base")


def export(cache, library):
    ids = verify_inputs(cache)
    encoder = tokenizer(cache)
    bindings = str(e2.ROOT / "crates/compressllm-ffi/bindings/python")
    with patch.object(sys, "path", [bindings, *sys.path]):
        from compressllm import CompressLlmSession

    cb = load_module(cache, "cb_common", "harness/cb_common.py")
    config = {"tenant_hex": "09" * 32, "estimator": "cl100k_base"}
    with CompressLlmSession(config, str(library)) as writer:
        cases = {iid: render(history(cache, iid), cb, writer, encoder) for iid in ids}
    bundle = dict(harness=LOCK["harness"], dataset=LOCK["dataset"], estimator="cl100k_base",
                  library_sha256=digest(library.read_bytes()), cases=cases)
    data = json.dumps(bundle, sort_keys=True, ensure_ascii=False).encode()
    path = cache / f"handoffs-{digest(data)}.json"
    if path.exists():
        e2.verify(path, digest(data))
    else:
        with staging(path) as staged:
            staged.write_bytes(data)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="cache verified public inputs")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args()
    if args.prepare:
        prepare(args.cache, e2.BASE)
        print(f"Verified {len(verify_inputs(args.cache))} frozen E1 pairs in {args.cache}")
        return
    name = {"darwin": "libcompressllm_ffi.dylib", "win32": "compressllm_ffi.dll",
            "linux": "libcompressllm_ffi.so"}[sys.platform]
    target = Path(os.environ.get("CARGO_TARGET_DIR", e2.ROOT / "target"))
    library = Path(os.environ.get("CTX_FFI_LIB", target / "release" / name))
    path = export(args.cache, library.resolve(strict=True))
    print(json.dumps({"bundle": str(path), "tasks": 35, "caps": e2.BUDGETS,
                      "continuations_run": 0, "repair_score": None}, indent=2))


if __name__ == "__main__":
    main()
