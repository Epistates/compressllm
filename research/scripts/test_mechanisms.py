"""Exercise the mechanism array with a deterministic stand-in for cl100k."""
import unittest
from collections import Counter
from itertools import combinations, product

from research.scripts import future_control, future_screen, mechanisms as m
from research.scripts.future_cases import worlds
from research.scripts.futures import parse_memory
from research.scripts.test_futures import units


class MechanismTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = future_screen.pairs(worlds())
        cls.results = m.audit(cls.panel, units)

    def test_balance_and_foldover(self):
        self.assertEqual(set(m.ARRAY + m.COMPLEMENT), set(product(range(2), repeat=4)))
        for n in (1, 2, 3):
            for columns in combinations(range(4), n):
                counts = Counter(tuple(row[i] for i in columns) for row in m.ARRAY)
                self.assertEqual(len(counts), 2**n)
                self.assertEqual(set(counts.values()), {8 // 2**n})
        # A three-way effect can look exactly like an edit effect.
        values = {row: row[0] ^ row[1] ^ row[3] for row in m.ARRAY + m.COMPLEMENT}
        self.assertEqual(m.effects(values, m.ARRAY)["C"], 1)
        self.assertEqual(m.effects(values, m.ARRAY + m.COMPLEMENT)["C"], 0)

    def test_edit_resolution_is_atomic_and_order_independent(self):
        prior = "A → B"
        swap = [dict(old="A", new="B"), dict(old="B", new="A")]
        for edits in (swap, swap[::-1]):
            self.assertEqual(m.apply_edits(prior, dict(edits=edits), len), "B → A")
        self.assertEqual(m.apply_edits(prior, dict(edits=[]), len), prior)
        for bad in [None, {}, {"memory": prior}, dict(edits=""),
                    dict(edits=[], extra=1), dict(edits=[dict(old="", new="X")]),
                    dict(edits=[dict(old="A", new=False)]),
                    dict(edits=[*swap, dict(old="missing", new="C")]),
                    dict(edits=[*swap, dict(old="→ B", new="C")]),
                    dict(edits=[dict(old=prior, new=" ")]),
                    dict(edits=[dict(old=prior, new="x" * 81)])]:
            self.assertIsNone(m.apply_edits(prior, bad, len))
        # The second match overlaps the first.
        self.assertIsNone(m.apply_edits("aaa", dict(edits=[dict(old="aa", new="b")]), len))

    def test_openings_and_update_transports_match_byte_for_byte(self):
        for w in self.panel.values():
            for a, b in product((0, 1), repeat=2):
                root = m.opening(w.prefix, a, b, units)
                self.assertEqual(m.decode(root)[0], future_control.bind(w.prefix))
                self.assertEqual(m.read(root), w.initial)
                for branch, d, fault in product(future_screen.EVENTS.values(), (0, 1), m.FAULTS):
                    turn, gold = w.paths[branch][0]
                    whole = m.update(root, turn, False, d, fault, units)
                    edits = m.update(root, turn, True, d, fault, units)
                    memory = parse_memory(whole, units)
                    self.assertIsNotNone(memory)
                    self.assertEqual(m.apply_edits(root, edits, units), memory)
                    if fault == "clean":
                        self.assertEqual(m.read(memory), gold)
                    if m.decode(memory)[2] is not None:
                        self.assertTrue(d)
                        self.assertEqual(tuple(m.decode(memory)[2]), turn)
                        self.assertEqual(m.read(memory, replay=True), gold)

    def test_denominators_and_shared_misinterpretations(self):
        for name, trial in self.results["trials"].items():
            self.assertEqual(len(trial["rows"]), 16)
            for row in trial["rows"].values():
                self.assertEqual(row["work"]["writes"] + row["work"]["kept"], 48)
                for view in ("snapshot", "replay", "shared"):
                    self.assertEqual(row[view]["total"], 144)
                    if name.startswith("clean"):
                        self.assertEqual(row[view]["correct"], 144)
                        self.assertEqual(row[view]["all_four"], 12)
                if not name.startswith("clean"):
                    self.assertEqual(row["shared"]["all_four"], 0)
                    self.assertEqual(row["shared"]["correct"], 116)
                if name.startswith("ignore_change"):
                    self.assertEqual(row["shared"]["false_allow"], 4)
            self.assertEqual(trial["effects"]["replay_all_four"]["full"]["C"], 0)
        for cap in self.results["capacity"].values():
            self.assertEqual(cap["subsets"], 24 * 32)
            self.assertLessEqual(cap["feasible"], 24)


if __name__ == "__main__":
    unittest.main()
