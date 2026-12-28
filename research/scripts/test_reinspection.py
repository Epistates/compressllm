"""Small offline controls for repeated inspection and late evidence."""
import unittest
from collections import Counter
from itertools import permutations, product

from research.scripts.reinspection import Batch, choose, schedule
from research.scripts.review_packet import Line
from research.scripts.survivors import Effect, reconcile, score, simulate, twins


def row(i, text):
    return Line(i, 0, "user", None, text)


def batch(*addresses):
    return Batch(frozenset(addresses), len(addresses))


class ScheduleTests(unittest.TestCase):
    def test_review_cannot_peek_at_the_next_segment(self):
        def segments():
            yield [row(0, "Alpha software")]
            raise AssertionError("read ahead")

        for selected in next(schedule(segments(), len, caps=(100,))).values():
            self.assertEqual(selected.keys, {(0, 0)})
        with self.assertRaises(ValueError):
            list(schedule([[row(1, "first")], [row(1, "replaced")]], len))

    def test_first_read_and_rotation_priorities_are_independent(self):
        order = "abcd"
        sizes = dict.fromkeys(order, 10)
        for policy, expected in (("rotate", ["ab", "cd", "ab"]),
                                 ("top", ["ab", "ab", "ab"]),
                                 ("twice", ["ab", "ab", "cd"]),
                                 ("half", ["ab", "ac", "bd"])):
            counts = Counter()
            for keys in expected:
                selected = choose(order, sizes, counts, 20, policy)
                self.assertEqual(selected, set(keys))
                counts.update(selected)

    def test_single_offer_per_occurrence_and_whole_row_budget(self):
        for sizes in product((2, 5, 11), repeat=3):
            for policy in ("top", "rotate", "twice", "half", "quarter"):
                counts = Counter()
                for _ in range(4):
                    selected = choose(range(3), sizes, counts, 10, policy)
                    used = sum(sizes[i] for i in selected)
                    self.assertLessEqual(used, 10)
                    self.assertTrue(all(used + sizes[i] > 10 for i in set(range(3)) - selected))
                    counts.update(selected)


class SurvivorTests(unittest.TestCase):
    survivor = (0, 0)
    sibling = (1, 0)
    updates = [((i, 0), (i + 1, 0)) for i in (2, 4, 6, 8)]

    def test_only_the_opening_survivor_differs_and_the_rest_is_ordered(self):
        opening = (row(0, "Ember exports must stay encrypted."), row(1, "Get approval."))
        segments = [opening, *((row(i, "Other work"),) for i in range(2, 6))]
        for mode in ("original", "balanced", "project"):
            a, b = twins(segments, self.survivor, self.sibling, mode=mode, project="Ember")
            self.assertEqual(a[1:], b[1:])
            self.assertEqual(a[0][1:], b[0][1:])
            self.assertNotEqual(a[0][0], b[0][0])
            self.assertEqual([r.turn for part in a for r in part], list(range(10)))
            if mode == "project":
                self.assertEqual(a[0][0].text.replace("Ember", "Citadel"), b[0][0].text)

    def test_out_of_order_delivery_and_repeated_sources(self):
        a, b = self.survivor, self.sibling
        for decisions in product((True, False), repeat=3):
            changes = [Effect((2, i), b, value) for i, value in enumerate(decisions)]
            for order in permutations([Effect(a, a, False), *changes]):
                state = {}
                reconcile(state, [*order, order[0]])
                self.assertEqual(state[b], changes[-1])
                self.assertFalse(state[a].active)
        with self.assertRaises(ValueError):
            reconcile({}, [Effect(a, a, True), Effect(a, a, False)])

    def test_missing_is_distinct_from_explicitly_rejected(self):
        views = [batch(), batch(self.survivor), batch(), batch()]
        paths = [simulate(self.survivor, self.sibling, active, self.updates, views)
                 for active in (True, False)]
        counts = Counter()
        score(paths, None, counts)
        self.assertEqual((counts["unknown"], counts["paired"], counts["whole"]), (2, 3, 0))

    def test_recovered_old_rule_cannot_overturn_a_withdrawal(self):
        a, b = self.survivor, self.sibling
        first_edit = self.updates[0][1]
        batches = [batch(a), batch(b), batch(a, first_edit), batch()]

        def run(fault=None):
            return list(simulate(a, b, True, self.updates, batches, fault))

        self.assertEqual(run(), [(True, False), (True, False), (True, True), (True, False)])
        self.assertEqual(run("miss_review")[1:3], [(None, False), (True, True)])
        self.assertTrue(run("miss_edit")[0][1])
        self.assertTrue(run("foreign")[1][1])
        self.assertTrue(run("prepend")[1][1])
        self.assertTrue(run("erase")[1][1])
        self.assertFalse(run("arrival")[2][1])
        with self.assertRaises(ValueError):
            next(simulate(a, b, True, self.updates, [batch((2, 0))]))
