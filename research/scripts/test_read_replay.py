"""Dataset-free tests for priced, source-specific follow-up reads."""
import unittest

from research.scripts.focus_replay import Target
from research.scripts.passage_replay import Passage, labels, position_pairs
from research.scripts.read_replay import (
    INSTRUCTION, Offer, Reading, choose, compare, entry, lookup, measures, plan, read, request,
)

HANDLES = ["#1", "#3"]
FIRST, LAST = labels(HANDLES)


def offer(i, text, cost=10):
    handle = HANDLES[i]
    p = Passage(labels(HANDLES)[i] + text, cost, frozenset([text]))
    return Offer(handle, entry(handle, text), p)


def prices(offers):
    costs = {INSTRUCTION: 3}
    for item in offers:
        costs[item.preview] = 4
        costs[request(item.handle)] = 2
        costs[item.passage.text] = item.passage.cost
    return costs


class ReadTests(unittest.TestCase):
    def test_charge_all_options_but_credit_only_one_returned_quote(self):
        base = Reading(["original"], 20)
        offers = [offer(0, "earlier"), offer(1, "later")]
        costs = prices(offers)
        result = read(base, offers, "#1", costs, 43)
        self.assertEqual((result.guard, result.menu, result.command, result.quote), (43, 11, 2, 10))
        self.assertEqual(result.blocks, ["original", FIRST + "earlier"])
        self.assertEqual(base.blocks, ["original"])
        with self.assertRaisesRegex(ValueError, "charge"):
            read(base, offers, "#1", costs, 42)

    def test_cost_reservation_can_remove_one_or_both_choices(self):
        offers = [offer(0, "alpha"), offer(1, "beta")]
        pools = [[o.passage] for o in offers]
        for room, count in [(23, 2), (22, 1), (19, 1), (18, 0)]:
            ranked = plan("alpha beta", [], HANDLES, ["a", "b"], pools, prices(offers), room)
            menu = ranked.offers
            self.assertEqual(len(menu), count)
            self.assertIsNotNone(ranked.direct)
            for o in menu:
                self.assertLessEqual(read(Reading([], 0), menu, o.handle, prices(offers), room).guard, room)

    def test_reject_duplicates_and_unknown_handles(self):
        a = offer(0, "a")
        for choices in ([], [offer(1, "different")], [a, a]):
            with self.assertRaises(ValueError):
                lookup(choices, "#1")
        for wrong in (Offer("#1", a.preview, offer(1, "a").passage),
                      Offer("#1", entry("#1", "b"), a.passage)):
            with self.assertRaisesRegex(ValueError, "disagree"):
                lookup([wrong], "#1")

    def test_position_control_needs_both_sources_correctly_identified(self):
        def row(attributed, cap=128):
            return "list", "rule", cap, dict(available=True, visible=True, attributed=attributed)

        result, = position_pairs([row(True)], [row(False)])
        self.assertTrue(result[1]["both_visible"])
        self.assertFalse(result[1]["both_attributed"])
        self.assertTrue(result[1]["one_attributed"])
        with self.assertRaises(ValueError):
            list(position_pairs([row(True)], [row(True, 256)]))

    def test_selector_sees_only_previews_and_breaks_ties_by_display_order(self):
        shared = "x" * 24
        previews = [entry("#1", shared + " hidden"), entry("#3", shared + " answer")]
        self.assertEqual(choose("answer", [], previews), "#1")
        self.assertEqual(choose("answer", [], previews[::-1]), "#3")
        self.assertEqual(choose("red blue", ["red"], [entry("#1", "red"), entry("#3", "blue")]), "#3")

    def test_ineligible_and_already_quoted_sources_cannot_be_reopened(self):
        offers = [offer(0, "alpha"), offer(1, "beta")]
        pools = [[o.passage] for o in offers]
        ranked = plan("alpha", [LAST + "beta"], HANDLES, [None, "beta"], pools, prices(offers), 90)
        self.assertIsNone(ranked.direct)
        self.assertFalse(ranked.offers)

    def test_order_is_controlled_and_local_selection_saves_only_the_protocol_cost(self):
        offers = [offer(0, "shared"), offer(1, "shared")]
        pools = [[o.passage] for o in offers]
        def view(guard):
            return HANDLES, {"total_guard_tokens": guard}, ["shared", "shared"], ["old"]
        readings, choices = compare("shared", view(20), view(43), pools, prices(offers))
        self.assertEqual(len(choices), 2)
        self.assertEqual(readings["first"].blocks[-1], FIRST + "shared")
        self.assertEqual(readings["last"].blocks[-1], LAST + "shared")
        self.assertEqual(readings["direct"].blocks, readings["first"].blocks)
        self.assertEqual(readings["direct_newer"].blocks, readings["last"].blocks)
        self.assertEqual(readings["local"].blocks, readings["last"].blocks)
        self.assertEqual(readings["local"].guard, 30)
        self.assertEqual(readings["last"].guard, 43)
        self.assertEqual(readings["base"].blocks, ["old"])

    def test_duplicate_words_do_not_prove_attribution_and_old_evidence_is_counted(self):
        t = Target("rule", "current?", "", frozenset({"new"}), frozenset({"old"}))
        base = Reading([], 1)
        wide = Reading([LAST + "new"], 20)
        def grade(text):
            return measures(t, 1, HANDLES, True, base, wide, Reading([FIRST + text], 20), None)
        self.assertTrue(grade("new")["visible"])
        self.assertTrue(grade("new")["source_losses"])
        self.assertFalse(grade("new")["attributed"])
        self.assertTrue(grade("old")["new_earlier_over_base"])
        self.assertTrue(grade("old")["losses"])
