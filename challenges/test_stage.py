"""Guard the real challenge manifests and their Cargo build inputs without scoring."""
import json
import runpy
import tempfile
import tomllib
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CORE = "crates/compressllm-core"
COMPACTORS = "crates/compressllm-compactors"
TASKS = {
    "coding": ("handoff", "coding"),
    "continuity": ("handoff", "continuity"),
    "recovery": ("recovery", "recovery_rank"),
    "e2": ("handoff", None),
}


class BuildInputs(unittest.TestCase):
    def test_production_sources_and_tests_are_staged(self):
        # Kernel unit tests do not compile under these integration targets.
        modules = {
            p.relative_to(ROOT).as_posix()
            for p in (ROOT / CORE / "src").rglob("*.rs")
        } - {CORE + "/src/kernel/tests.rs"}
        self.assertIn(CORE + "/src/kernel/types.rs", modules)
        for name, (test, example) in TASKS.items():
            with self.subTest(challenge=name):
                spec = json.loads((HERE / name / "aptllm.json").read_bytes())
                files = set(spec["inputs"])
                self.assertLessEqual(len(spec["inputs"]), 64)
                self.assertEqual(len(files), len(spec["inputs"]))
                self.assertNotIn(spec["solution"], files)
                self.assertFalse(modules - files - {spec["solution"]},
                                 sorted(modules - files - {spec["solution"]}))
                self.assertIn(CORE + f"/tests/{test}.rs", files)
                if example:
                    self.assertIn(CORE + f"/examples/{example}.rs", files)
                    self.assertIn(f"challenges/{name}/check.sh", files)
                else:
                    self.assertIn("scripts/retention.py", files)
                    ffi = ROOT / "crates/compressllm-ffi"
                    for path in (ffi / "src").rglob("*.rs"):
                        self.assertIn(path.relative_to(ROOT).as_posix(), files)
                self.assertEqual(spec["evaluate"], [
                    "python3", "-I", "-B", "challenges/stage.py", name
                ])
                self.assertTrue({
                    "Cargo.toml", "Cargo.lock", "rust-toolchain.toml",
                    "challenges/stage.py",
                } <= files)
                for path in files | {spec["solution"]}:
                    self.assertTrue((ROOT / path).is_file(), path)

    def test_scratch_build_keeps_dependencies_and_features(self):
        stage = runpy.run_path(str(HERE / "stage.py"))
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "Cargo.toml"
            for crate, kind in [(CORE, "example"), (COMPACTORS, "test")]:
                source = (ROOT / crate / "Cargo.toml").read_bytes()
                dst.write_bytes(source)
                stage["omit_optional_targets"](dst, kind)
                expected = tomllib.loads(source.decode())
                del expected[kind]
                self.assertEqual(tomllib.loads(dst.read_text(encoding="utf-8")), expected)
                # An unfamiliar target needs a fresh review.
                extra = f'\n[[{kind}]]\nname = "new_target"\n'
                dst.write_bytes(source + extra.encode())
                with self.assertRaises(ValueError):
                    stage["omit_optional_targets"](dst, kind)
                self.assertEqual(dst.read_bytes(), source + extra.encode())


if __name__ == "__main__":
    unittest.main()
