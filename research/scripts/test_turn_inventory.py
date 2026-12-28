"""Dataset-free tests for independent word coverage and occurrence attribution."""
from collections import Counter
from itertools import product
import unittest

from research.scripts.alias_memory import tokens
from research.scripts.inventory_replay import Trial, measure
from research.scripts.turn_inventory import Inventory, ranges


def saved(rows, width=1):
    if not width:
        return Inventory({i: tokens(s) for i, s in rows.items()}, 0)
    data = Inventory.capture(rows.values(), width)
    return Inventory.restore(data, width, list(rows), rows.keys())


class TurnInventoryTests(unittest.TestCase):
    def test_candidates_match_exhaustive_window_scan(self):
        rows = {i: " ".join(words) for i, words in enumerate(product("abc", repeat=4))}
        raw, packed = saved(rows, 0), saved(rows)
        for words in product("abd", repeat=4):
            question = " ".join(words)
            for length in range(1, 5):
                expected = {i for i, row in rows.items() if any(
                    sum(a != b for a, b in zip(words[:length], row.split()[j:j + length]))
                    <= int(length >= 3) for j in range(5 - length))}
                self.assertEqual(set(raw.search(question, (0, length))), expected)
                self.assertLessEqual(expected, set(packed.search(question, (0, length))))

    def test_boundary_error_and_point_preserve_candidates_within_contract(self):
        rows = {1: "a b c d", 2: "the first mention of a b x d", 3: "a b c d", 4: "a b"}
        query = "Check the A, B C–D tomorrow"
        for width in (0, 1, 2):
            index = saved(rows, width)
            exact = index.search(query, (2, 6))
            self.assertEqual(exact, [3, 1, 2])
            for start, end in product((1, 2, 3), (5, 6, 7)):
                self.assertLessEqual(set(exact), set(index.search(query, (start, end), 1)))
            for point in range(2, 6):
                self.assertLessEqual(set(exact), set(index.search(query, point=point)))
            self.assertEqual(set(exact), set(index.search(query, (2, 6), weighted=True)))

    def test_never_join_across_turns(self):
        rows = {1: "one two", 2: "three four"}
        self.assertEqual(saved(rows).search("one two three four", (0, 4)), [])

    def test_invalid_position_or_span(self):
        for args in ((3, (0, 4), 0, None), (3, (1, 1), 0, None), (3, None, 0, -1),
                     (3, (0, 1), 0, 2), (3, (0, 2), -1, None)):
            with self.assertRaises(ValueError):
                list(ranges(*args))

    def test_unavailable_or_unread_quotes_cannot_complete_an_edit(self):
        trial = Trial("partial", "test", (0, 1), frozenset((1, 2)))
        for prices, limit in (({1: 7}, 2), ({1: 7, 2: 8}, 1), ({1: 7, 2: 8}, 2)):
            row = Counter()
            measure(row, trial, [1, 2], prices, limit)
            self.assertEqual(row["complete"], len(prices) == limit == 2)
            self.assertEqual(row["tokens"], 15 if row["complete"] else 7)
            self.assertEqual(row["unavailable"], int(2 not in prices))

    def test_restore_never_loads_excluded_occurrences_or_a_partial_snapshot(self):
        for width in (1, 2):
            data = Inventory.capture(["Alpha", "Bravo", "Alpha"], width)
            index = Inventory.restore(data, width, [4, 5, 8], {4, 8})
            self.assertEqual(index.search("Alpha"), [8, 4])
            self.assertEqual(index.search("Bravo"), [])
            for broken in (data[:-1], data + b"x", b""):
                with self.assertRaises(ValueError):
                    Inventory.restore(broken, width, [4, 5, 8], {4, 8})
