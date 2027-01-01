"""Build only the fixed Cargo inputs in AptLLM's isolated checkout (Python 3.11+)."""
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = "crates/compressllm-core"
COMPACTORS = "crates/compressllm-compactors"
COMMANDS = {
    "coding": ["sh", "challenges/coding/check.sh"],
    "continuity": ["sh", "challenges/continuity/check.sh"],
    "recovery": ["sh", "challenges/recovery/check.sh"],
    "e2": [sys.executable, "-I", "-B", "scripts/retention.py", "--aptllm"],
}
# Cargo requires sources for every explicit target, even for packages we
# never build. Only these unrelated targets are absent in the staged tree.
EXAMPLES = {
    "alias_reads", "obligation_replay", "ordered_commits", "recovery",
    "review", "turn_inventory", "v04_comparator", "work_sync",
}


def omit_optional_targets(path, kind):
    """Remove reviewed unused targets from the scratch copy only."""
    text = path.read_text(encoding="utf-8")
    expected = tomllib.loads(text)
    entries = expected.pop(kind)
    if kind == "example":
        if len(entries) != len(EXAMPLES) or {x["name"] for x in entries} != EXAMPLES:
            raise ValueError("Review the core example list before scoring")
    elif entries != [{"name": "tier0_coding_trace", "required-features": ["ast"]}]:
        raise ValueError("Review the optional AST test before scoring")
    updated = re.sub(r"(?ms)^\[\[" + kind + r"\]\][^\n]*\n.*?(?=^\[|\Z)", "", text)
    if tomllib.loads(updated) != expected:
        raise ValueError("Unexpected Cargo manifest change")
    path.write_text(updated, encoding="utf-8")


def run(name):
    command = COMMANDS[name]
    # The scoring scripts, locked dependencies and required integration tests
    # run unchanged. Never rewrite a manifest in the developer's checkout.
    with tempfile.TemporaryDirectory(prefix="compressllm-") as directory:
        build = Path(directory)
        paths = ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml", command[-1]]
        if name == "e2":
            paths[-1] = "scripts/retention.py"
        for pattern in ("*/Cargo.toml", "*/src/**/*.rs", "*/examples/*.rs",
                        "*/tests/*.rs", "compressllm-ffi/bindings/python/compressllm.py"):
            paths.extend(p.relative_to(ROOT) for p in (ROOT / "crates").glob(pattern))
        for path in paths:
            dest = build / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, dest)
        omit_optional_targets(build / CORE / "Cargo.toml", "example")
        omit_optional_targets(build / COMPACTORS / "Cargo.toml", "test")
        subprocess.run(command, cwd=build, check=True)


if __name__ == "__main__":
    run(sys.argv[1])
