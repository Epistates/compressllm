"""Joint success requires the same method or the same evidence across comparisons."""
import unittest
from itertools import combinations, product

from research.scripts.continuity import FITS, PANEL, ROLLS, panel
from research.scripts.inventory_local import reader_jobs
from research.scripts.inventory_replay import Trial
from research.scripts.robustness import contrasts, paths, shuffled_overlap


class RobustnessTests(unittest.TestCase):
    def test_shuffle_matches_enumeration(self):
        for sizes in ((1, 2, 1), (2, 3, 2), (3, 0), (3, 3)):
            worlds = list(product(*(combinations(range(3), k) for k in sizes)))
            passed = sum(bool(set.intersection(*map(set, world))) for world in worlds)
            self.assertAlmostEqual(shuffled_overlap(sizes, 3), passed / len(worlds))

    def test_need_one_winner_across_changes_and_all_five_cycles(self):
        rows = [(h, i, "k", "rules", "new" if i == 0 else "changed",
                 frozenset("a" if i == 0 or h == 27 else "b"), "-", ())
                for h in (26, 27, 28) for i in range(4 if h == 28 else 5)]
        counts = paths(rows, "ab")["with_change"]
        self.assertEqual(counts["keys"], 2)
        self.assertEqual(counts["per_occurrence"], 2)
        self.assertEqual(counts["per_key"], 1)
        self.assertEqual(counts["random_first_winner"], 1)

    def test_panel(self):
        rows = list(panel(PANEL.read_text()))
        result = paths(rows, ROLLS)
        full = result["all_five"]
        self.assertEqual((full["keys"], full["per_key"], full["per_occurrence"]), (65, 55, 56))
        self.assertEqual(full["leave_history_out"], {"global": 27, "family": 28.08})
        self.assertEqual(result["with_change"]["per_key"], 32)
        self.assertEqual(paths(rows, FITS)["all_five"]["per_occurrence"], 31)

    def readings(self, extra=2):
        def view(prefix, slot):
            t = Trial("contrast" if prefix else "negative", prefix + "Find blue?", (1, 2),
                      frozenset(), denial=0)
            return "early", t, dict(supplied=[0], weighted_wide=[slot, 0]), {0: ("deny", 1), slot: ("more", 2)}

        jobs, schedule = reader_jobs([view("", 2), view("Set aside red. ", extra)])
        responses = {job: {"status": "denied"} for job in jobs}
        responses[schedule[1][-1]["weighted_wide"]] = {"status": "unknown"}
        return schedule, responses

    def test_combination_can_fail_when_neither_single_change_does(self):
        schedule, answers = self.readings()
        scores = contrasts(schedule[::-1], answers)
        self.assertEqual(scores["early/denied/square"], {"1110": 1})
        self.assertEqual(scores["early/denied/wording"]["both"], 1)
        self.assertEqual(scores["early/extra"]["loss"], 1)

    def test_require_matching_occurrences_even_when_text_agrees(self):
        with self.assertRaisesRegex(ValueError, "unmatched"):
            contrasts(*self.readings(extra=3))
        schedule, answers = self.readings()
        with self.assertRaisesRegex(ValueError, "unmatched"):
            contrasts(schedule[:1], answers)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            contrasts(schedule * 2, answers)
