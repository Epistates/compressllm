"""Unseen-job, evidence-budget and revision controls for counterexample memory."""
import unittest
from itertools import permutations
from unittest.mock import patch

from research.scripts import counterexamples as c
from research.scripts.counterexamples import Example


class CounterexampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = c.a.panel()

    def test_two_records_with_no_resurrection(self):
        # Both contrasts are available to the archive. Only the retained miss
        # can support an exclusion without reopening a discarded observation.
        observations = (Example(1, "B", "B"), Example(2, "B", "B"), Example(5, "B", "A"))
        memory = ()
        for event in observations:
            memory = c.fold(memory, event)
            self.assertLessEqual(len(memory), 2)
        self.assertEqual(c.pair(observations)[1].job, 1)
        self.assertEqual(c.pair(memory)[1].job, 2)
        self.assertFalse(c.pair(memory, correction=True))

    def test_all_unseen_masks_match_two_observation_solver(self):
        for h, m in permutations(range(8), 2):
            for old, new in (("A", "B"), ("B", "A")):
                records = (Example(h, old, new), Example(m, old, old))
                region = c.exclusions({h: (old, new), m: (old, old)})
                for target in set(range(8)) - {h, m}:
                    self.assertEqual(c.veto(records, target), c.excluded(region, target))

    def test_minimum_distance_tie_and_mixed_differences(self):
        hit = Example(4, "B", "A")
        far, near, tie = (Example(m, "B", "B") for m in (1, 5, 6))
        self.assertEqual(c.pair((hit, far, near, tie)), (hit, near))
        self.assertFalse(c.veto((hit, far), 5))
        self.assertTrue(c.veto((hit, far), 3))

    def test_no_target_feedback_or_duplicate_queries(self):
        row = next(r for r in self.rows if r.scene == "merge" and r.world == "0")
        with patch.object(c, "observation", wraps=c.observation) as observe:
            run = c.sequence(row, row, (4, 5, 3, 1))
            seen = set()
            for job, answers, check, _ in run:
                self.assertTrue(all(call.args[1] in seen for call in observe.call_args_list))
                if job == 3:
                    self.assertTrue(check)
                    self.assertEqual(answers["checked"], "B")
                seen.add(job)
        with self.assertRaises(ValueError):
            list(c.sequence(row, row, (4, 4)))
        with self.assertRaises(ValueError):
            list(c.sequence(row, self.rows[0], (4, 5)))

    def test_fresh_replay_and_transfer(self):
        for transfer, requests, direct, checked in ((False, 24, 16, 16), (True, 50, 34, 30)):
            results = c.replay(self.rows, transfer=transfer)
            scores, feedback = results["scores"], results["feedback"]
            self.assertEqual(feedback["requests"], requests)
            self.assertEqual(feedback["direct_gain"], direct)
            self.assertEqual(scores["checked"]["fixed"], checked)
            self.assertEqual(scores["checked"]["regressed"], 0)
            self.assertGreater(scores["first_report"]["regressed"], 0)
            for score in scores.values():
                self.assertEqual(score["correct"] + score["missed"] + score["false_allow"],
                                 4 * feedback["sequences"])
                self.assertEqual(score["correct"] - scores["source"]["correct"],
                                 score["fixed"] - score["regressed"])
        self.assertEqual(scores["nearest"]["fixed"], 40)
        self.assertEqual(scores["archive"]["fixed"], 42)

    def test_reopen_on_widening(self):
        counts = c.revision_audit()
        self.assertEqual(counts["unsound"], 0)
        self.assertEqual(counts["stale_unsound"], 168)
        self.assertEqual(counts["refreshed"], 456)
        self.assertEqual(counts["refreshed_unsound"], 0)


if __name__ == "__main__":
    unittest.main()
