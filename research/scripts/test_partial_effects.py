"""Offline regressions for sparse effects, observation scope and exhaustive replay."""
import unittest
from collections import Counter

from research.scripts import effect_study as study
from research.scripts.partial_effects import State


class EffectTests(unittest.TestCase):
    def test_unseen_input_after_two_equal_results(self):
        initial = State.open(3, "session", 0, (0, 0), (0, 1))
        second = initial.advance("session", 1, 0, 1)
        seen = second.observe("session", 1, (0, 1), 1, 1)
        self.assertEqual(seen.advance("session", 2, 0, 0).consensus(), (0, 1))
        third = seen.advance("session", 2, 0, 2)
        self.assertEqual(third.consensus(), (2, None))
        changed = third.observe("session", 2, (0, 2), 1, 2)
        self.assertFalse(changed.static)
        self.assertEqual(changed.advance("session", 3, 0, 1).consensus(), (1, 1))
        self.assertEqual(third.consensus(), (2, None))

    def test_repeat_overrides_even_when_an_observation_is_missing(self):
        state = State.open(3, "s", 0, (0, 0), (0, 1)).advance("s", 1, 0, 1)
        self.assertEqual(state.consensus(), (1, None))
        state = state.observe("s", 1, (0, 1), 1, 2)
        self.assertEqual(state.advance("s", 2, 0, 0).consensus(), (0, 1))
        frozen = state.advance("s", 2, 1, 2)
        self.assertEqual(frozen.links, ())
        self.assertTrue(frozen.static)
        self.assertEqual(frozen.advance("s", 3, 0, 0).consensus(), (0, 2))

    def test_one_observation_eliminates_other_targets_but_keeps_possible_sources(self):
        state = State.open(3, "s", 0, (0, 0, 0), (0, 0, 0))
        state = state.advance("s", 1, 0, 1).advance("s", 2, 1, 1)
        state = state.observe("s", 2, (1, 1), 2, 1)
        self.assertEqual({(a.source, a.target) for a in state.links}, {(0, 2), (1, 2)})
        changed = state.advance("s", 3, 0, 0)
        self.assertEqual(changed.consensus(), (0, 1, None))
        self.assertEqual(changed.next_read(), 2)
        solved = changed.observe("s", 3, (0, 0), 2, 1)
        self.assertEqual([a.source for a in solved.links], [1])
        self.assertIsNone(solved.next_read())
        self.assertEqual(solved.advance("s", 4, 1, 0).consensus(), (0, 0, 0))

    def test_no_rebinding_to_a_different_operation(self):
        state = State.open(3, "s", 3, (0, 0), (0, 0))
        for bad in (("other", 4, 0, 1), ("s", 3, 0, 1), ("s", 5, 0, 1),
                    ("s", 4, -1, 1), ("s", 4, 0, 3), ("s", 4, True, 0)):
            with self.assertRaises(ValueError):
                state.advance(*bad)
        state = state.advance("s", 4, 0, 1)
        for bad in (("other", 4, (0, 1)), ("s", 3, (0, 1)), ("s", 4, (1, 1)),
                    ("s", 4, (0, 2)), ("s", 4, (False, 1))):
            with self.assertRaises(ValueError):
                state.observe(*bad, 1, 0)
        with self.assertRaises(ValueError):
            state.observe("s", 4, (0, 1), 0, 2)
        state = state.observe("s", 4, (0, 1), 1, 0)
        self.assertEqual(state, state.observe("s", 4, (0, 1), 1, 0))
        with self.assertRaises(ValueError):
            state.observe("s", 4, (0, 1), 1, 2)
        with self.assertRaises(ValueError):
            State.open(3, "s", 1, (0, 0), (1, 1))

    def test_large_domain_and_repeated_observations_do_not_expand_tables(self):
        state = State.open(10**6, "s", 0, (0, 0, 0), (0, 0, 1))
        for revision in range(1, 101):
            state = state.advance("s", revision, 0, 999999)
            state = state.observe("s", revision, (0, 999999), 2, 500000)
        self.assertEqual(len(state.links), 1)
        self.assertEqual(dict(state.links[0].samples), {0: 1, 999999: 500000})
        self.assertEqual(state.advance("s", 101, 0, 1).consensus(), (1, 0, None))

    def test_fixed_effect_requires_explicit_host_fact(self):
        args = (3, "s", 0, (0, 0), (0, 1))
        with self.assertRaises(ValueError):
            State.open(*args, certified_fixed="yes")
        self.assertEqual(State.open(*args).advance("s", 1, 0, 2).consensus(), (2, None))
        fixed = State.open(*args, certified_fixed=True).advance("s", 1, 0, 2)
        self.assertEqual(fixed.consensus(), (2, 1))
        with self.assertRaises(ValueError):
            fixed.observe("s", 1, (0, 2), 1, 2)


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = study.run()

    def test_changed_binary_matches_previous_check_but_ternary_does_not(self):
        binary, ternary = (sum(self.report["change"][n].values(), Counter()) for n in (2, 3))
        self.assertEqual(4 * binary["correct"], 416)
        self.assertEqual(4 * binary["snapshot_wrong"], 16)
        self.assertEqual(ternary["unknown"], 276)
        self.assertEqual(self.report["change"][3]["many_to_one"]["unknown"], 96)
        for rows in self.report["change"].values():
            self.assertTrue(all(row["wrong"] == 0 for row in rows.values()))

    def test_absent_certificate_is_not_a_live_rule_label(self):
        row = study.panel(2, 2, 2, "adaptive", certificates=True)
        self.assertEqual(row["questions"], 13 * 4**3)
        self.assertGreater(row["unknown"], 0)

    def test_false_fixed_marker_can_suppress_disambiguating_reads(self):
        row = self.report["false_fixed"]
        self.assertEqual(row["questions"], 144 * 9**3)
        self.assertEqual((row["wrong"], row["silent"]), (13608, 4104))

    def test_fixed_point_and_full_observation_bound(self):
        self.assertEqual(self.report["closure"]["states"], 7786)
        rows = self.report["three_fields"]
        full, adaptive = rows["full"], rows["adaptive"]
        for row in [*rows.values(), self.report["certified_fixed"]]:
            self.assertEqual(row["questions"], 217242)
            self.assertEqual(row["correct"] + row["unknown"], row["questions"])
        for key in ("correct", "complete"):
            self.assertEqual(adaptive[key], full[key])
        self.assertEqual(sum(full[k] for k in ("live", "target", "source", "mapping")), full["unknown"])
        self.assertLess(adaptive["reads"], full["reads"] / 3)
        self.assertLess(rows["one"]["reads"], rows["cyclic"]["reads"])
        self.assertGreater(rows["one"]["correct"], rows["cyclic"]["correct"])
        self.assertEqual(self.report["certified_fixed"]["correct"], 199122)


if __name__ == "__main__":
    unittest.main()
