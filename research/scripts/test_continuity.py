"""Regression checks for the offline diagnostic. No datasets required."""
import unittest
from collections import Counter

from research.scripts.continuity import (
    FITS, PANEL, ROLLS, ceiling, draft_support, evidence_counts, feedback, held_history,
    panel, trajectory, transfer,
)


def sample(cycle, stage, winners, history=26, key="x"):
    return history, cycle, key, "rules", stage, frozenset(winners), "-", ()


class ContinuityTests(unittest.TestCase):
    def test_changed_answer_resets_the_oracle_version_but_not_the_policy(self):
        rows = list(trajectory([sample(0, "new", "a"), sample(1, "changed", "b"),
                                sample(2, "options", "b")], "ab"))
        self.assertEqual([r.version for r in rows], [0, 1, 1])
        self.assertEqual(ceiling(rows, lambda r: r.key), 2)
        self.assertEqual(ceiling(rows, lambda r: r.version), 3)
        # Both possible initial choices lead to a on the second turn.
        self.assertEqual(feedback(rows, "ab", 1), Counter(new=0.5, changed=0, stable=1))

    def test_missing_observation_and_different_history_reset_feedback(self):
        data = [sample(0, "new", "a"), sample(2, "changed", "b"),
                sample(3, "new", "b", history=27)]
        self.assertEqual(sum(feedback(trajectory(data, "ab"), "ab", 1).values()), 1.5)
        with self.assertRaises(ValueError):
            list(trajectory([sample(1, "identical", "a")], "ab"))

    def test_feedback_uses_only_chosen_outcome(self):
        rows = list(trajectory([sample(0, "new", "a"), sample(1, "identical", "a")], "abc"))
        # a stays with probability 0.9. From b and c switch with
        # probability 0.5, landing on a half the time.
        self.assertAlmostEqual(feedback(rows, "abc", 0.5, 0.1)["stable"], 1.4 / 3)
        self.assertAlmostEqual(feedback(rows, "abc", 0.5, 0.5)["stable"], 1 / 3)

    def test_peer_is_distinct_and_excluded_history_never_votes_for_itself(self):
        data = [sample(0, "new", "a"), sample(0, "new", "b", key="y"),
                sample(1, "identical", "a"), sample(1, "identical", "b", key="y")]
        rows = list(trajectory(data, "ab"))
        self.assertEqual(transfer(rows[2:], "ab"),
                         dict(n=2, prior=2, shuffle=1, paired=2, own=2, peer=0))
        rows = list(trajectory([sample(0, "new", "a"), sample(0, "new", "b", 27)], "ab"))
        self.assertEqual(held_history(rows, "ab"), {"global": 0, "family": 0})

    def test_combine_parts_within_an_occurrence_only_and_reset_on_gap(self):
        def reviewed(i, stage, masks):
            return (*sample(i, stage, "")[:-2], "000", masks)

        missing = ("00", "00", "00")
        rows = [
            reviewed(0, "new", ("10", "01", "00")),
            reviewed(1, "options", missing),
            reviewed(2, "changed", missing),
            reviewed(3, "new", ("10", "00", "00")),
            reviewed(4, "identical", ("00", "01", "00")),
        ]
        counts = draft_support(iter(rows))
        self.assertEqual(counts["whole"]["present"], 0)
        self.assertEqual(counts["joined"], Counter(
            present=1, prior=2, outdated=1, recover=1, stale=1, recovered_versions=1))

    def test_reject_inconsistent_annotation_masks(self):
        header, first, *_ = PANEL.read_text().splitlines()
        prefix = first.rsplit("\t", 2)[0]
        for flags in ("111\t10,10,10", "000\t10,0,01", "000\t-", "-\t1,1,1"):
            with self.assertRaises(ValueError):
                list(panel(f"{header}\n{prefix}\t{flags}"))

    def test_original_reports_and_review_align(self):
        data = list(panel(PANEL.read_text()))
        self.assertEqual(len(data), 352)
        self.assertEqual(sum(evidence_counts(data).values()), 152)
        counts = draft_support(data)
        self.assertEqual([counts[name]["present"] for name in ("fitted", "whole", "joined")],
                         [114, 117, 119])
        self.assertEqual(counts["joined"]["recover"], 13)
        self.assertEqual(counts["joined"]["recovered_versions"], 4)
        self.assertEqual(counts["windowed"]["stale"], 4)
        self.assertEqual(counts["missing"], Counter(
            occurrences=20, versions=13, first_or_changed=13, reviewed_wins=0, rollout_wins=11))
        rows = list(trajectory(data, ROLLS))
        self.assertEqual([sum(k in r.wins for r in rows) for k in ROLLS],
                         [227, 233, 213, 218, 227, 186])
        self.assertEqual(ceiling(rows, lambda r: (r.history, r.cycle)), 260)
        self.assertEqual(sum(bool(r.wins) for r in rows), 328)
        self.assertEqual(sum(bool(r.wins) for r in trajectory(data, FITS)), 242)
        raw = PANEL.read_text()
        with self.assertRaises(ValueError):
            list(panel(raw + raw.splitlines()[-1]))


if __name__ == "__main__":
    unittest.main()
