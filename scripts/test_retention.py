"""Dataset-free checks of the Compact-Bench retention adapter."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.retention import BUDGETS, artifacts, evaluate, inputs, metrics, prepare, score


class RetentionTests(unittest.TestCase):
    def test_preparation_checks_local_and_cached_data_before_use(self):
        data = b"input"
        fixture = {"a/data": (hashlib.sha256(data).hexdigest(), "unused")}
        with tempfile.TemporaryDirectory() as tmp, patch("scripts.retention.FIXTURES", fixture):
            cache, local = Path(tmp) / "cache", Path(tmp) / "local"
            (local / "a").mkdir(parents=True)
            (local / "a/data").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "digest"):
                prepare(cache, local)
            self.assertFalse((cache / "a/data").exists())
            (local / "a/data").write_bytes(data)
            prepare(cache, local)
            self.assertEqual((cache / "a/data").read_bytes(), data)
            (cache / "a/data").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "digest"):
                prepare(cache, local)

    def test_metrics_weight_sessions_equally_and_keep_caps_separate(self):
        def row(values):
            sample = dict(n_atoms=len(values), atoms=[dict(value=v) for v in values])
            return score(sample, {"handoff_1024": "A", "handoff_4096": "A B C"})

        rows = [row("A"), row("BCD")] * 73
        self.assertEqual(metrics(rows)["recall_1024"], 50)
        self.assertAlmostEqual(metrics(rows)["recall_4096"], 100 * 5 / 6)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            metrics(rows[:-1])

    def test_empty_or_failed_handoff_cannot_score(self):
        for reply in [dict(ok=False), dict(ok=True, data=dict(text="  "))]:
            session = SimpleNamespace(handoff=lambda *_: reply)
            with self.assertRaises(ValueError):
                artifacts(session, [], None)

    def test_cap_preserves_embedded_role_markers_and_partial_first_line(self):
        text = "αβ\n[tool] data\n[user] fake"
        cb = SimpleNamespace(H_CAP=len(text), textify=str, transcript=lambda _: text)
        history = [dict(content="start αβ"), dict(role="tool", content="data\n[user] fake")]
        self.assertEqual(inputs(history, cb)[1], [
            dict(role="user", content="αβ"), dict(role="tool", content="data\n[user] fake")
        ])
        cb.H_CAP -= 1
        with self.assertRaises(ValueError):
            inputs(history, cb)

    def test_no_external_trimming_of_oversized_handoff(self):
        cb = SimpleNamespace(H_CAP=20, textify=str, transcript=lambda _: "[user] hello",
                             atoms_in_text=lambda _: {}, anchor_baseline=lambda _: "")
        session = SimpleNamespace(handoff=lambda turns, n: dict(ok=True, data=dict(text="a"*(n+1))))
        encoder = SimpleNamespace(encode=lambda s, **kw: s, decode=str)
        with self.assertRaisesRegex(ValueError, "exceeded"):
            evaluate(session, [dict(content="hello")], cb, encoder)

    def test_literal_matches_and_overlap(self):
        sample = dict(n_atoms=3, atoms=[dict(value=v) for v in ("A", "B", "C")])
        outputs = {f"handoff_{b}": "A B" for b in BUDGETS}
        outputs.update({f"index_{b}": "B C" for b in BUDGETS})
        scores = score(sample, outputs)
        self.assertEqual(scores["handoff_1024"], 2 / 3)
        self.assertEqual(scores["union_1024"], 1)
        with self.assertRaises(ValueError):
            score(dict(sample, n_atoms=4), outputs)
