"""Check a clean release commit locally. Never publish, push or start inference."""
import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CRATES = {"compressllm-" + part for part in ("core", "store", "compactors", "runtime", "ffi")}
BRIDGE = ("include/ctx_ffi.h", "bindings/python/compressllm.py", "bindings/typescript/index.ts")


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def verify_archive(package, version, commit):
    prefix = package.stem + "/"
    with tarfile.open(package) as archive:
        def read(path):
            return archive.extractfile(prefix + path).read()

        for path in ("LICENSE-APACHE", "LICENSE-MIT", "README.md"):
            require(read(path) == (ROOT / path).read_bytes(), f"{package.name} has stale {path}")
        git = json.loads(read(".cargo_vcs_info.json"))["git"]
        require(git["sha1"] == commit and not git.get("dirty"), f"{package.name} has wrong revision")
        if package.stem == f"compressllm-ffi-{version}":
            for path in BRIDGE:
                require(read(path) == (ROOT / "crates/compressllm-ffi" / path).read_bytes(), path)
        for member in archive:
            require(member.name.startswith(prefix) and member.isfile(), member.name)
            parts = Path(member.name).parts
            require(not {"..", "target", "__pycache__", "datasets", ".strategy"} & set(parts),
                    member.name)
            require(not member.name.endswith((".pyc", ".key", ".pem", ".env")), member.name)


def smoke(target, version):
    readme = (ROOT / "README.md").read_text()
    rust, = re.findall(r"```rust\n(.*?)\n```", readme, re.S)
    python, = re.findall(r"```python\n(.*?)\n```", readme, re.S)
    core = target / "package" / f"compressllm-core-{version}"
    with tempfile.TemporaryDirectory() as temp:
        manifest = Path(temp) / "Cargo.toml"
        manifest.write_text('[package]\nname = "consumer"\nversion = "0.0.0"\nedition = "2024"\n'
                            '[[bin]]\nname = "consumer"\npath = "main.rs"\n[dependencies]\n'
                            f'compressllm-core = {{ path = {json.dumps(str(core))} }}\n')
        (manifest.parent / "main.rs").write_text(rust)
        subprocess.run(["cargo", "run", "--offline", "--manifest-path", manifest,
                        "--target-dir", target], check=True)
    library = {"darwin": "libcompressllm_ffi.dylib", "linux": "libcompressllm_ffi.so",
               "win32": "compressllm_ffi.dll"}[sys.platform]
    path = target / "debug" / library
    lib = ctypes.CDLL(str(path))
    lib.ctx_version.restype = ctypes.c_char_p
    require(lib.ctx_version().decode() == version, "stale FFI library")
    bindings = target / "package" / f"compressllm-ffi-{version}" / "bindings/python"
    subprocess.run([sys.executable, "-B", "-c", python], check=True,
                   env={**os.environ, "PYTHONPATH": str(bindings), "CTX_FFI_LIB": str(path),
                        "PYTHONOPTIMIZE": "0"})


def main():
    os.chdir(ROOT)
    require(not subprocess.check_output(["git", "status", "--porcelain"]), "Commit changes first")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]))
    target = Path(metadata["target_directory"])
    require({p["name"] for p in metadata["packages"]} == CRATES, "unexpected release members")
    version, = {p["version"] for p in metadata["packages"]}
    subprocess.run(["cargo", "package", "--workspace", "--locked", "--all-features"], check=True)
    for name in sorted(CRATES):
        verify_archive(target / "package" / f"{name}-{version}.crate", version, commit)
    subprocess.run(["cargo", "build", "--locked", "-p", "compressllm-ffi"], check=True)
    smoke(target, version)
    print(f"Verified {len(CRATES)} crates and README examples for {version} at {commit}")


if __name__ == "__main__":
    main()
