"""Small deterministic checks for the bounded retry experiment."""
import unittest
from collections import Counter
from itertools import product
from types import SimpleNamespace

from research.scripts.retry_review import (
    DONE, FLAGGED, NEW, POLICIES, READ, Reviewer, history_scores, opening_scores, warnings,
)
from research.scripts.review_packet import Line
from research.scripts.survivors import simulate


class RetryTests(unittest.TestCase):
    def test_immediate_retry_uses_only_delivered_addresses_and_charges_both_reads(self):
        reviewer = Reviewer("target", 20)
        packets = []

        def flag(keys):
            packets.append(keys)
            return set(keys) & {2}

        batch = reviewer.update([3, 2, 1, 0], [4] * 4, flag)
        self.assertEqual(packets, [(2, 3), (1,)])
        self.assertEqual(batch.keys, (2, 3, 1, 2))
        self.assertEqual((batch.tokens, batch.warnings), (19, 1))
        self.assertEqual(reviewer.state, {3: READ, 2: DONE, 1: READ, 0: NEW})

    def test_warning_carries_to_next_update_and_is_consumed_once(self):
        reviewer = Reviewer("target", 20)
        first = reviewer.update(range(4), [4] * 4, lambda keys: {3} & set(keys))
        self.assertEqual(first.keys.count(3), 1)
        self.assertEqual(reviewer.state[3], FLAGGED)
        self.assertEqual(reviewer.packed(), bytes([READ * 21 + FLAGGED * 64]))
        follow = reviewer.update(range(4), [4] * 4, self.fail)
        self.assertEqual(follow.keys, (3,))
        self.assertEqual(reviewer.state[3], DONE)
        self.assertFalse(reviewer.update(range(4), [4] * 4, self.fail).keys)

    def test_silent_and_overloaded_queues(self):
        sizes = [2] * 20
        quiet = Reviewer("target", 24).update(range(20), sizes, lambda _: ())
        mixed = Reviewer("mixed", 24).update(range(20), sizes, lambda _: ())
        busy = Reviewer("mixed", 24).update(range(20), sizes, set)
        self.assertEqual([len(set(r.keys)) for r in (quiet, mixed, busy)], [8, 7, 6])
        self.assertEqual(busy.keys.count(0), 2)
        self.assertEqual(busy.warnings, 6)

    def test_unknown_or_stale_warning_and_changed_inventory_rejected(self):
        reviewer = Reviewer("target", 20)
        with self.assertRaises(ValueError):
            reviewer.update([0, 1, 2], [4] * 3, lambda _: [2])
        self.assertTrue(all(v == NEW for v in reviewer.state.values()))
        reviewer.update(range(3), [4] * 3, lambda _: ())
        with self.assertRaises(ValueError):
            reviewer.update([0, 2], [4] * 3, lambda _: ())
        with self.assertRaises(ValueError):
            reviewer.update([0, 1, 2, 2], [4] * 3, lambda _: ())
        with self.assertRaises(ValueError):
            reviewer.update(range(3), [4, -1, 4], lambda _: ())
        for policy, cap in (("unknown", 8), ("mixed", 0), ("target", 3)):
            with self.assertRaises(ValueError):
                Reviewer(policy, cap)

    def test_no_third_read_or_overrun_even_when_every_row_is_flagged(self):
        for policy in POLICIES:
            for sizes in product((1, 3, 7, 12), repeat=3):
                reviewer = Reviewer(policy, 20)
                seen = Counter()
                for _ in range(4):
                    batch = reviewer.update(range(3), sizes, set)
                    seen.update(batch.keys)
                    self.assertLessEqual(batch.tokens, 20)
                    self.assertEqual(batch.tokens, sum(sizes[k] for k in batch.keys) + batch.warnings)
                    self.assertTrue(all(n <= 2 for n in seen.values()))

    def test_first_delivery_can_fail_and_recover_before_the_same_deadline(self):
        a, b = (0, 0), (1, 0)
        batch = Reviewer("target", 20).update([a, b], {a: 4, b: 4}, lambda keys: {a} & set(keys))
        result = list(simulate(a, b, True, [((2, 0), (3, 0))], [batch], "miss_review"))
        self.assertEqual(result, [(True, False)])

    def test_false_alarms_stay_fixed_when_a_true_warning_is_added(self):
        keys = [(i, 0) for i in range(100)]
        hidden = keys[0]
        decoys = warnings(keys, hidden, "distracted")
        self.assertNotIn(hidden, decoys)
        self.assertTrue(decoys)
        self.assertEqual(warnings(keys, hidden, "noisy"), decoys | {hidden})
        self.assertFalse(warnings(keys[1:], hidden, "warned"))

    def test_two_writers_one_opening_count_and_no_credit_from_later_citation(self):
        src = (4, 2)
        audit = SimpleNamespace(
            openings={(26, "k", src, m): ({src}, m == "grounded") for m in ("grounded", "windowed")},
            citations={(26, 0, "grounded"): set(), (26, 0, "windowed"): set(),
                       (26, 1, "windowed"): {src}},
        )
        counts = opening_scores(audit)
        self.assertEqual(counts["missing_one"], {"parts": 1, "either": 0, "disagree": 0})

    def test_replay_uses_only_prior_citations_and_keeps_one_copy_of_retried_rows(self):
        row = Line(1, 0, "user", None, "Keep the old rule.")
        audit = SimpleNamespace(citations={}, changes={}, runs=set())
        for cycle in (0, 1):
            audit.citations[26, cycle, "grounded"] = set()
            audit.citations[26, cycle, "windowed"] = {row.key} if cycle else set()
        histories = [(26, [(row,), (Line(2, 0, "user", None, "Update."),), ()])]
        stats = history_scores(audit, histories, lambda _: 10)
        target = stats["plain-1024-target-disagree"]
        self.assertEqual((target["tokens"], target["warnings"]), (22, 0))
        audit.citations[26, 0, "windowed"] = {row.key}
        target = history_scores(audit, histories, lambda _: 10)["plain-1024-target-disagree"]
        self.assertEqual((target["tokens"], target["warnings"]), (32, 1))
        self.assertEqual(target["peak_retained_tokens"], 20)


if __name__ == "__main__":
    unittest.main()
