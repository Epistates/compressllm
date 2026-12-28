"""Offline checks for the archived decision replay and its controls."""
import unittest
from itertools import product

from research.scripts import amendments as a


class AmendmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = a.panel()
        cls.results = a.audit(cls.rows)

    def test_limits_cover_every_true_change_including_unobserved_jobs(self):
        for scene, limit in a.LIMITS.items():
            for world, mask in product(range(3), range(8)):
                before = a.expected(scene, world, mask, False)
                after = a.expected(scene, world, mask, True)
                if before != after:
                    self.assertTrue(a.matches(mask, limit), (scene, world, mask))

    def test_outside_scope_preserves_errors_too(self):
        self.assertEqual(a.decide(5, "A", "B", ["B"], "001"), "A")
        self.assertEqual(a.decide(5, "A", "B", ["B"], "001", review=True), "R")
        self.assertEqual(a.decide(5, "A", "A", [], "001", review=True), "A")
        self.assertEqual(a.decide(4, "B", "A", ["B"], "001"), "R")
        self.assertEqual(a.decide(4, "B", "B", [], "001"), "B")

    def test_paired_accounting(self):
        runs = self.results["array"]
        self.assertEqual(set(runs), {"".join(p) for p in product("01", repeat=4)})
        for r in runs.values():
            self.assertEqual(r["correct"] + r["false_allow"] + r["missed"] + r["review"], 48)
            self.assertEqual(r["correct"], runs["0000"]["correct"] + r["fixed"] - r["regressed"])
        self.assertEqual(self.results["primary"]["transitions"], {
            "changed_right_right": 12, "unchanged_right_right": 29,
            "unchanged_right_wrong": 5, "unchanged_wrong_wrong": 2,
        })
        self.assertEqual(runs["0011"], dict(correct=46, false_allow=2, missed=0, review=0,
                                            fixed=5, regressed=0, perfect=10))
        self.assertEqual(self.results["bounded"]["reverse"]["missed"], 1)
        self.assertEqual(self.results["bounded"]["review"]["review"], 5)
        self.assertEqual(self.results["cap"]["review"], 8)

    def test_unanimous_merge_errors_share_one_amendment(self):
        merge = [r for r in self.rows if r.scene == "merge"]
        self.assertEqual(a.score(merge, "1100")["false_allow"], 5)
        self.assertEqual(a.score(merge, "0011")["fixed"], 5)

    def test_wrong_scope_can_resurrect_a_permission(self):
        self.assertEqual(self.results["invert"]["manifest"]["false_allow"], 3)
        self.assertEqual(self.results["invert"]["receipt"]["missed"], 6)
        self.assertEqual(self.results["omit"]["review"]["fixed"], 3)
        primary = self.results["primary"]["placebos"]
        self.assertEqual(sum(primary.values()), 80)
        self.assertEqual(max(primary), 45)

    def test_supplemental_probes_are_disjoint_and_have_no_real_changes(self):
        for row in self.rows:
            self.assertCountEqual(a.jobs(row, False) + a.jobs(row, True), a.MASKS)
        with self.assertRaises(ValueError):
            a.score(self.rows, "1000", extra=True)
        self.assertEqual(self.results["extra"]["0011"]["correct"], 23)
        self.assertEqual(self.results["supplemental"]["placebos"][23], 17)
        self.assertTrue(all(k.startswith("unchanged_")
                            for k in self.results["supplemental"]["transitions"]))


if __name__ == "__main__":
    unittest.main()
