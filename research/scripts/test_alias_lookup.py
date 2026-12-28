"""Check scoped reads against an independent full-phrase scan."""
import unittest
from collections import Counter
from itertools import combinations, product

from research.scripts.alias_lookup import WIDTH, Checkpoint, Index, clear, masks, possible
from research.scripts.alias_memory import tokens
from research.scripts.alias_sources import neighbors
from research.scripts.project_stress import panel


REV = ("main", 7)


class LookupTests(unittest.TestCase):
    def test_serialized_width_and_partition(self):
        for mode, width in WIDTH.items():
            for length in range(1, 256):
                parts = masks(length, mode)
                occupied = 0
                for mask in parts:
                    self.assertEqual(occupied & mask, 0)
                    occupied |= mask
                self.assertLessEqual(occupied.bit_length(), 8 * width)
                if mode == "packed":
                    self.assertEqual(occupied.bit_count(), 48)
                index = Index.build(REV, ["name " * length], mode)
                self.assertEqual(len(index.data), width + 1)

    def test_all_one_and_two_word_substitutions_across_piece_boundaries(self):
        for mode, length in product(WIDTH, range(1, 19)):
            words = [f"word{i}" for i in range(length)]
            alias = " ".join(words)
            index = Index.build(REV, [alias], mode)
            for changes in range(3):
                for positions in combinations(range(length), changes):
                    changed = ["other" if i in positions else word for i, word in enumerate(words)]
                    question = "Did " + " - ".join(changed).upper() + " change?"
                    plan = index.plan(REV, 1, question)
                    expected = changes <= int(length >= 3)
                    self.assertEqual(possible(tokens(question), alias), expected)
                    if expected:
                        self.assertFalse(clear(question, plan, 1, [alias].__getitem__))
                    if plan is not None:
                        self.assertEqual(clear(question, plan, 1, [alias].__getitem__), not expected)

    def test_competing_sources_cannot_be_skipped(self):
        question = "a b c d e f"
        for last in ("a y c d y f", "a y c d e f"):
            for names in (["x b c x e f", last], [last, "x b c x e f"]):
                index = Index.build(REV, names, "small")
                plan = index.plan(REV, len(names), question)
                self.assertEqual(plan, (0, 1))
                self.assertFalse(clear(question, plan, 1, lambda _: self.fail("not enough budget")))
                self.assertFalse(clear(question, plan, 2, lambda _: None))
                self.assertEqual(clear(question, plan, 2, names.__getitem__), last == "a y c d y f")

    def test_incomplete_or_foreign_inventory_cannot_clear_a_warning(self):
        index = Index.build(REV, ["private name"], "packed")
        for rev, count in ((REV, 2), (("main", 8), 1), (("sibling", 7), 1)):
            plan = index.plan(rev, count, "a different question")
            self.assertIsNone(plan)
            self.assertFalse(clear("ignored", plan, 1, lambda _: self.fail("foreign read")))

    def test_known_hole_can_be_checked_but_silent_loss_is_undetectable(self):
        query = "a b c d"
        index = Index.build(REV, ["other words", ""], "packed")
        plan = index.plan(REV, 2, query)
        self.assertEqual(plan, (1,))
        self.assertFalse(clear(query, plan, 1, lambda _: query))
        self.assertFalse(clear(query, plan, 1, lambda _: None))
        self.assertTrue(clear(query, plan, 1, lambda _: "unrelated name"))
        lost = Index.build(REV, ["other words"], "packed")
        self.assertEqual(lost.plan(REV, 1, query), ())

    def test_single_erasure_can_be_checked_without_guessing_the_lost_slot(self):
        aliases = ["a b c d", "duplicate", "duplicate", "a e f d", "another phrase"]
        intact = Index.build(REV, aliases, "packed")
        receipt = Checkpoint.capture(intact)
        self.assertEqual(len(receipt.data), 11)
        for i in range(len(aliases)):
            remaining = aliases[:i] + aliases[i + 1:]
            for order in (remaining, remaining[::-1]):
                lost = Index.build(REV, order, "packed")
                for query in (*aliases, "a b x d", "another question", "unrelated"):
                    self.assertEqual(receipt.can_clear(lost, query),
                                     intact.plan(REV, len(aliases), query) == ())

    def test_checkpoint_refuses_other_branches_and_multiple_erasures(self):
        aliases = ["a b c", "b c d", "d e f"]
        receipt = Checkpoint.capture(Index.build(REV, aliases, "packed"))
        for revision, count in ((("sibling", 7), 2), (("main", 8), 2), (REV, 1), (REV, 0)):
            self.assertFalse(receipt.can_clear(Index.build(revision, aliases[:count], "packed"), "else"))
        # Neither the receipt nor the index saw this name before compaction.
        early = Checkpoint.capture(Index.build(REV, aliases[:2], "packed"))
        self.assertTrue(early.can_clear(Index.build(REV, aliases[:1], "packed"), "d e f"))

    def test_neighbor_panel_respects_the_declared_ambiguity_contract(self):
        items, modes = panel(neighbors())
        self.assertEqual(Counter(modes.values()), {"near": 50, "far": 132, "pair": 32})
        for payload, labels in items.values():
            request = payload["request"]
            words = tokens(request["question"])
            near = any(possible(words, read["alias"]) for read in request["history"])
            self.assertEqual(len(labels), 4 if near else 1)
