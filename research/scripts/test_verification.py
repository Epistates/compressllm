"""Controls for causal check selection and budget matching."""
import unittest
from itertools import permutations

from research.scripts import verification as v
from research.scripts.counterexamples import Example, replay


class VerificationTests(unittest.TestCase):
    def test_first_correction_can_be_job_zero(self):
        events = [(Example(i, "B", "A"), Example(i, "B", "A")) for i in (0, 1, 2, 3)]
        picks = v.select(events, {0: "B", 1: "B", 2: "B"})
        self.assertEqual(picks, {"flip": 1, "neighbor": 1, "ready": 2, "contrast": 2})
        self.assertEqual(v.select(events[:1], {0: "B"}), {})
        self.assertEqual(v.select(events, {}), {})

    def test_feedback_on_unscored_jobs_and_transfer(self):
        miss = Example(1, "B", "A")
        hit = Example(0, "B", "A")
        target = Example(3, "B", "A")
        events = [(miss, None), (hit, None), (target, target)]
        self.assertEqual(v.select(events, {1: "B"}), dict.fromkeys(v.RULES, 3))
        self.assertEqual(v.select(events, {3: "B"}), {})
        events[-1] = target, Example(3, "A", "A")
        self.assertEqual(v.select(events, {1: "B"}), {})

    def test_same_sequence_and_equal_spend_differ(self):
        result = v.summarize([
            ("x", dict(flip=1, neighbor=1, ready=1, contrast=2), {2}),
            ("x", dict(flip=2, neighbor=2, ready=2), {2}),
        ])
        self.assertEqual(result["budget"], 1)
        self.assertEqual(result["counts"]["ready"]["expected_errors_at_budget"], 0.5)
        paired = result["same_sequence"]["ready"]
        self.assertEqual((paired["both"], paired["same_job"], paired["contrast_wins"]), (1, 0, 1))

    def test_matches_historical_check_triggers(self):
        rows = v.a.panel()
        for transfer in (False, True):
            historical = replay(rows, transfer=transfer)["feedback"]
            run = v.summarize(v.cached(rows, transfer=transfer))
            self.assertEqual(run["sequences"], historical["sequences"])
            for rule, calls, hits in (("flip", "flip_requests", "flip_gain"),
                                      ("contrast", "requests", "direct_gain")):
                self.assertEqual(run["counts"][rule]["checks"], historical[calls])
                self.assertEqual(run["counts"][rule]["errors"], historical[hits])
            self.assertEqual(set(run["contrast_by_scene"]), {"merge"})
        self.assertEqual(run["same_sequence"]["ready"]["other_wins"], 3)
        self.assertEqual(run["same_sequence"]["ready"]["contrast_wins"], 1)

    def test_synthetic_symmetry_preserves_choices(self):
        self.assertEqual(sorted(v.layouts().values()), [2, 6, 6, 8, 24, 24])
        def choices(order):
            events = [Example(i, "B", "A") for i in order]
            return v.select([(e, e) for e in events], {order[1]: "B"})

        original = (3, 0, 4, 7, 1, 6, 2, 5)
        before = choices(original)
        for axes in permutations(range(3)):
            for flip in range(8):
                ids = [sum(((m >> i) & 1) << j for j, i in enumerate(axes)) ^ flip
                       for m in range(8)]
                self.assertEqual(choices([ids[i] for i in original]),
                                 {rule: ids[m] for rule, m in before.items()})


if __name__ == "__main__":
    unittest.main()
