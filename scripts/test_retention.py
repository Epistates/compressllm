"""Dataset-free checks of the Compact-Bench retention adapter."""
import unittest
from types import SimpleNamespace

from scripts.retention import BUDGETS, evaluate, inputs, score


class RetentionTests(unittest.TestCase):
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
