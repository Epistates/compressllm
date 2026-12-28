"""Dataset-free checks for the budget-matched passage study."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from research.scripts.focus_replay import Target
from research.scripts.passage_replay import (
    Passage, check_sources, evaluate, fallback_prefix, intervals, keeps_quotes, labels, price, propose, shortlist,
)
from research.scripts.roll_replay import retained


FIRST, SECOND = labels(["#1", "#3"])


def passage(text, cost):
    return Passage(text, cost, frozenset(retained([text])))


def fixture(blocks):
    entries = [{"text": text, "guard_tokens": cost} for text, cost in blocks.items()]
    return dict(history_l0=[dict(text="Continue.", guard_tokens=5)], history_l1=entries,
                history_l2=[], history_l3=[], system_l_pin=[], ephemeral_post_turn_tail=[],
                total_guard_tokens=5 + sum(blocks.values()))


class PassageTests(unittest.TestCase):
    def test_windows_count_utf8_and_line_endings_before_trimming(self):
        full = "Δ" * 255
        windows = list(intervals(full + "\r\nshort\n\nlast", FIRST))
        self.assertEqual(windows, [FIRST + full, FIRST + "short", FIRST + "short\n\nlast", FIRST + "last"])
        self.assertFalse(list(intervals("Δ" * 257, FIRST)))

    def test_duplicate_text_cannot_substitute_for_a_source_or_partial_line(self):
        original = [FIRST + "go\nwait"]
        for wrong in (SECOND + "go\nwait", FIRST + "go\nwait longer", FIRST + "go\nother\nwait"):
            self.assertFalse(keeps_quotes(original, [wrong]))
        self.assertTrue(keeps_quotes(original, [FIRST + "now\ngo\nwait\nlater"]))

    def test_a_rendered_label_cannot_override_the_native_handle(self):
        view = fixture({FIRST + "same words": 10})
        block = view["history_l1"][0]
        block["source_handle"] = {"branch": 0, "seq": 1}
        check_sources(["#1", "#3"], view)
        for branch, seq in ((0, 3), (1, 1)):
            block["source_handle"] = {"branch": branch, "seq": seq}
            with self.assertRaisesRegex(ValueError, "source handle"):
                check_sources(["#1", "#3"], view)

    def test_a_tie_keeps_the_incumbent_even_when_the_alternative_is_cheaper(self):
        baseline = {FIRST + "green": 20}
        pools = [[], [passage(SECOND + "green", 5)]]
        _, menu, plans = propose("green", fixture(baseline), ["green", "green"],
                                 list(baseline), pools, baseline)
        self.assertTrue(menu["blind"])
        self.assertFalse(menu["anchored"])
        self.assertFalse(any(plans.values()))

    def test_fallback_keeps_the_header_and_complete_lines_together(self):
        self.assertEqual(fallback_prefix("heading\npartial..."), "")
        self.assertEqual(fallback_prefix("heading\nfull\npartial..."), "heading\nfull\n...")
        self.assertEqual(fallback_prefix("heading\nfull"), "heading\nfull")

    def test_selectors_see_only_search_hits_and_pay_for_both_sources(self):
        blocks = {"Turns...": 20}
        view = fixture(blocks)
        for cost, allowed in [(10, True), (11, False)]:
            pools = [[passage(FIRST + "alpha", 10)], [passage(SECOND + "beta", cost)]]
            _, menu, plans = propose("alpha beta", view, ["a", "b"], list(blocks), pools, blocks)
            self.assertEqual(any(len(texts) == 2 for _, texts in menu["blind"]), allowed)
            self.assertEqual(len(plans["blind"][2]) == 2, allowed)
            self.assertEqual(len(menu["single"]), 2)
            _, menu, _ = propose("alpha beta", view, [None, "b"], list(blocks), pools, blocks)
            self.assertEqual([texts for _, texts in menu["blind"]], [[SECOND + "beta"]])

    def test_preservation_reserves_fallback_cost_before_extension(self):
        old = FIRST + "retained"
        clipped = "Turns\nfull\ncut..."
        blocks = {clipped: 10, old: 10}
        view = fixture(blocks)
        costs = {**blocks, fallback_prefix(clipped): 6}
        for cost in (14, 15):
            pools = [[passage(old + "\nextra", cost)], []]
            _, _, plans = propose("extra", view, ["a", None], list(blocks), pools, costs)
            self.assertIsNotNone(plans["anchored"])
            for policy in ("preserve", "extend"):
                if cost == 14:
                    self.assertEqual(plans[policy][2], [fallback_prefix(clipped), old + "\nextra"])
                    self.assertEqual(plans[policy][0], view["total_guard_tokens"])
                else:
                    self.assertIsNone(plans[policy])

    def test_warnings_and_counted_reversals_freeze_the_view(self):
        for text in ("[newer match omitted, recheck #3]", SECOND + "go\n[repeats counted #3]"):
            pools = [[passage(FIRST + "release", 5)], []]
            _, menu, plans = propose("release", fixture({text: 10}), ["a", None], [text], pools, {})
            self.assertFalse(any(plans.values()) or any(menu.values()))

    def test_price_must_reproduce_the_actual_native_cost(self):
        views = [(["#1", "#3"], fixture({"old": 7}), [None, None], ["old"])]
        with patch("research.scripts.passage_replay.subprocess.check_output", return_value=b"[5,8]"):
            with self.assertRaisesRegex(ValueError, "costs differ"):
                price("runner", ["a", "b"], views)

    def test_grader_separates_identical_text_from_target_handle_credit(self):
        args = SimpleNamespace(library=None, runner=None)
        view = fixture({"Turns...": 20})
        hits = ["alpha", "alpha"]
        original = (["#1", "#3"], view, hits, ["Turns..."])
        a, b = FIRST + "alpha", SECOND + "alpha"
        pools = [[passage(a, 8)], [passage(b, 9)]]
        costs = {"Turns...": 20, a: 8, b: 9}
        target = Target("rule", "alpha", "", frozenset({"alpha"}))
        with patch("research.scripts.passage_replay.compiled_views", return_value=[original, original]), \
             patch("research.scripts.passage_replay.price", return_value=(pools, costs)):
            for index in (0, 1):
                results = list(evaluate(args, ["alpha", "alpha"], [target], index, False))
                for name, _, _, counts in results:
                    if name == "single":
                        self.assertTrue(counts["gains"] and counts["attributed_menu_gain"])
                        self.assertEqual(counts["attributed_gain"], index == 0)
                        self.assertEqual(counts["guard"], 13)

    def test_shortlist_never_exceeds_four_even_with_many_tied_windows(self):
        pool = [passage(FIRST + str(i), i) for i in range(1, 20)]
        picks = shortlist(pool, 10, len)
        self.assertLessEqual(len(picks), 4)
        self.assertEqual(picks, shortlist(pool, 10, len))
