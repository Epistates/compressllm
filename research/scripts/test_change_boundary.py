"""Cross-check inferred exclusions against independent finite truth tables."""
import unittest
from itertools import product

from research.scripts import change_boundary as b


class BoundaryTests(unittest.TestCase):
    def test_every_partial_binary_history(self):
        # The six archived jobs can each be absent or one of four transitions.
        # A candidate is a truth table of matching jobs and a replacement value.
        candidates = []
        for pattern in product((0, 1, None), repeat=3):
            table = sum(1 << m for m in range(8)
                        if all(v is None or ((m >> i) & 1) == v for i, v in enumerate(pattern)))
            for action in (0, 1):
                candidates.append((table, action))
        for history in product([None, *product((0, 1), repeat=2)], repeat=6):
            obs = {m: pair for m, pair in enumerate(history, 1) if pair is not None}
            possible = 0
            for table, action in candidates:
                if all((action if table & (1 << m) else old) == new
                       for m, (old, new) in obs.items()):
                    possible |= table
            region = b.exclusions(obs)
            self.assertEqual(region is None, not possible, history)
            if possible:
                for m in range(8):
                    if m not in obs:
                        self.assertEqual(b.excluded(region, m), not (possible & (1 << m)), (obs, m))

    def test_conflicts_and_target_leaks(self):
        self.assertEqual(b.verdict({1: (0, 1), 3: (1, 0)}, 2), "conflict")
        self.assertEqual(b.verdict({1: (0, 1), 4: (0, 1), 5: (0, 0)}, 2), "conflict")
        with self.assertRaises(ValueError):
            b.verdict({3: (0, 1)}, 3)

    def test_incomparable_blockers_and_redundancy(self):
        obs = {0: (0, 1), 3: (0, 0), 5: (0, 0), 7: (0, 0)}
        self.assertEqual(b.exclusions(obs), ((3, 3), (5, 5)))
        self.assertEqual(b.verdict(obs, 1), "open")
        self.assertEqual(b.verdict({0: (0, 1), 1: (0, 0)}, 3, True), "open")

    def test_inseparable_even_with_all_other_jobs(self):
        # Signature alone and signature without tests agree everywhere except 5.
        def decision(m, narrow):
            return m == 7 or m == 4 or (not narrow and m == 5)
        obs = {m: (m == 7, decision(m, True)) for m in range(8) if m != 5}
        self.assertTrue(all(decision(m, False) == after for m, (_, after) in obs.items()))
        self.assertNotEqual(decision(5, False), decision(5, True))
        self.assertEqual(b.verdict(obs, 5), "open")

    def test_replay(self):
        rows = b.panel()
        cached = b.replay(rows, False, "five")
        self.assertEqual((cached["fixed"], cached["regressed"], cached["unsound"]), (3, 1, 1))
        for schedule in ("three", "five"):
            trusted = b.replay(rows, True, schedule)
            self.assertEqual((trusted["fixed"], trusted["unsound"]), (2, 0))

        ordered = b.replay(rows, False, "all_orders")
        self.assertEqual(ordered["correct"] + ordered["false_allow"] + ordered["missed"], 48*24)
        self.assertEqual((ordered["fixed"], ordered["regressed"]), (12, 2))
        conservative = b.replay(rows, False, "five", tolerate_one=True)
        self.assertEqual((conservative["fixed"], conservative["regressed"]), (1, 0))

    def test_executable_filters(self):
        checks = list(b.checks(3))
        self.assertEqual(len(set(checks)), 78)
        for check in checks:
            for m in range(8):
                self.assertEqual(b.rejection((check,), m) is None,
                                 all(m & flag == value for flag, value in check))
        for counts in b.trace_audit().values():
            self.assertEqual(counts["lost"] + counts["unsound"], 0)
            self.assertLessEqual(counts["read_set"], counts["logged"])
        alternatives = b.alternatives_audit()
        self.assertEqual(alternatives["logged_unsound"], 0)
        self.assertEqual(alternatives["first_unsound"], 18144)

    def test_rejection_requires_every_alternative(self):
        branches = (((1, 1),), ((2, 2),))
        failed, _ = b.rejection(branches, 0)
        self.assertEqual(failed, (3, 0))
        self.assertTrue(b.excluded([failed], 4))
        self.assertFalse(b.excluded([failed], 2))
        self.assertIsNone(b.rejection(branches, 2))


if __name__ == "__main__":
    unittest.main()
