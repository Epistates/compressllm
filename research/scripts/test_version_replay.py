"""Dataset-free controls for version-aware archive selection."""
import unittest
from unittest.mock import patch

from research.scripts.focus_replay import Target
from research.scripts.passage_replay import Passage, labels
from research.scripts.read_replay import Reading
from research.scripts.version_replay import Versions, choices, experiments, grade, route


HANDLES = ["#1", "#3"]
FIRST, LAST = labels(HANDLES)


def fixture(hits=("old", "new")):
    def view(limit):
        return HANDLES, {"history_l0": [{"guard_tokens": 5}], "total_guard_tokens": limit,
                         "system_l_pin": [], "ephemeral_post_turn_tail": []}, hits, [FIRST + "old"]
    costs = {FIRST + "old": 10, LAST + "new": 10}
    pools = [[Passage(text, cost, frozenset([text.split("] ")[1]]))] for text, cost in costs.items()]
    return choices("new", view(15), view(25), pools, costs)


class VersionTests(unittest.TestCase):
    def test_document_versions_can_arrive_out_of_order(self):
        options = fixture()
        versions = Versions("#3", "#1")
        current = route(options, HANDLES, "current", versions)
        previous = route(options, HANDLES, "previous", versions)
        self.assertEqual(current["isolated"].blocks, [FIRST + "old"])
        self.assertEqual(previous["isolated"].blocks, [LAST + "new"])
        self.assertEqual(current["wrong_isolated"], previous["isolated"])
        self.assertEqual(current["arrival"], previous["linked"])
        for policy in ("wide", "direct"):
            self.assertEqual(current[policy], previous[policy])

    def test_missing_or_duplicate_handles_cannot_select_an_edition(self):
        for pair in (Versions("#1", "#1"), Versions("#1", "#5")):
            with self.assertRaises(ValueError):
                pair.resolve(HANDLES, "current")

    def test_anchor_keeps_the_entire_native_quote_and_respects_the_cap(self):
        def view(limit):
            return HANDLES, {"history_l0": [{"guard_tokens": 5}], "total_guard_tokens": limit,
                             "system_l_pin": [], "ephemeral_post_turn_tail": []}, ["hold", None], [FIRST + "hold"]

        pool = [Passage(FIRST + row, cost, frozenset(row.splitlines()))
                for row, cost in [("hold", 10), ("release", 11), ("release\nhold", 21)]]
        costs = {p.text: p.cost for p in pool}
        narrow = choices("release", view(15), view(25), [pool, []], costs)
        self.assertEqual(narrow.isolated["#1"].blocks, [FIRST + "release"])
        self.assertEqual(narrow.anchored["#1"].blocks, [FIRST + "hold"])
        wide = choices("release", view(15), view(26), [pool, []], costs)
        self.assertEqual(wide.anchored["#1"].blocks, [FIRST + "release\nhold"])
        self.assertEqual(wide.anchored["#1"].guard, 26)

    def test_joint_score_requires_both_editions_and_both_orders(self):
        target = Target("rule", "same query", "", frozenset({"new"}), frozenset({"old"}),
                        frozenset({"old"}))

        def trial(args, drafts, queries, reverse, linked):
            self.assertEqual(queries, ["same query"])
            for edition, label, row in (("previous", FIRST, "old"), ("current", LAST, "new")):
                # This selector always trusts ingestion order.
                view = Reading([label + row], 10)
                yield 0, 128, edition, HANDLES, {"test": view}, {(0, 10): view}, dict.fromkeys(HANDLES, [])

        with patch("research.scripts.version_replay.trial", trial):
            rows = list(experiments(None, ["old", "new"], [target], True))
        self.assertEqual(sum(v["hit"] for k, v in rows if k == "test/changed"), 2)
        self.assertFalse(dict(rows)["test/changed/joint"]["hit"])

    def test_unlinked_drafts_use_open_search(self):
        result = route(fixture(), HANDLES, "current", None)
        self.assertEqual(result["direct"], result["linked"])
        self.assertEqual(result["direct"], result["isolated"])
        self.assertNotEqual(result["wrong_isolated"], result["direct"])

    def test_scope_cannot_grant_access_to_a_missing_search_result(self):
        result = route(fixture(("old", None)), HANDLES, "current", Versions(*HANDLES))
        self.assertEqual(result["isolated"].blocks, [])
        self.assertEqual(result["isolated"].guard, 5)

    def test_adding_the_right_source_can_still_leave_a_conflict(self):
        result = route(fixture(), HANDLES, "current", Versions(*HANDLES))
        def check(policy):
            return grade(result[policy], LAST, {"new"}, {"old"})
        self.assertEqual(result["linked"].guard, 25)
        self.assertTrue(check("linked")["hit"])
        self.assertTrue(check("linked")["conflict"])
        self.assertFalse(check("linked")["clean"])
        self.assertTrue(check("isolated")["clean"])
        self.assertTrue(check("wrong_isolated")["opposite_only"])
        self.assertFalse(grade(result["isolated"], FIRST, {"new"}, set())["hit"])
