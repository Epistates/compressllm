"""Small exhaustive controls for the read-time search experiment."""
import json
import unittest
from dataclasses import replace
from itertools import combinations
from unittest.mock import patch

from research.scripts.context_pilot import shortlist
from research.scripts.context_search import keeps_prior, proposals, select
from research.scripts.freeform_reads import CASES, panel
from research.scripts.joint_bound import Request
from research.scripts.revision_quotes import completions
from research.scripts.test_joint_bound import window


def policies(r, *details):
    return select(r, details, proposals(r), shortlist(r))


class SearchTests(unittest.TestCase):
    def test_context_can_reach_a_line_outside_the_question_shortlist(self):
        rows = tuple(window(f"route {i}") for i in range(6))
        r = Request("route", "current", 5, frozenset(), rows, ())
        result = policies(r, "route 5")
        self.assertEqual(result["guarded"].selected, rows[0])
        self.assertEqual(result["expand"].selected, rows[5])
        self.assertEqual(policies(r)["expand"], result["joint"])

    def test_high_scoring_directory_does_not_replace_a_matched_question_phrase(self):
        rows = (window("service owner Alice"), window("Alice Baker Bob Davis Chris Flynn"))
        r = Request("service owner", "current", 5, frozenset(), rows, ())
        result = policies(r, "Alice Baker", "Bob Davis", "Chris Flynn")
        self.assertEqual(result["all"].selected, rows[1])
        for key in ("guarded", "phrase", "expand"):
            self.assertEqual(result[key].selected, rows[0])

    def test_guard_does_not_certify_an_unmatched_condition(self):
        rows = (window("deploy\nexcept weekends"), window("deploy Phoenix"))
        r = Request("deploy", "current", 5, frozenset(), rows, ())
        result = policies(r, "Phoenix")
        self.assertEqual(result["joint"].selected, rows[0])
        self.assertEqual(result["guarded"].selected, rows[1])

    def test_prior_stays_on_its_source_even_with_identical_text(self):
        r = Request("alpha", "current", 10, frozenset({"alpha"}),
                    (window("alpha"), window("beta")), (("alpha", 5),))
        base = policies(r)["joint"]
        self.assertEqual(base.blocks[0], "alpha")
        self.assertFalse(keeps_prior(base, r)(replace(base, blocks=base.blocks[1:])))
        self.assertFalse(keeps_prior(base, r)(replace(base, selected=r.windows[1])))

    def test_supplement_index_agrees_with_full_scan_on_every_subset_and_cap(self):
        pool = (window("A", 4), window("B", 2), window("A\nC", 2),
                window("A", 2), window("B\nC", 3), window("D", 1))
        for size in range(4):
            for rows in combinations("ABC", size):
                prior = frozenset(rows)
                for room in range(1, 9):
                    plans = list(completions(pool, pool, room, prior, (), fixed=3))
                    self.assertEqual(len(plans), sum(w.cost <= room for w in pool))
                    for _, v in plans:
                        need = prior - v.selected.rows
                        candidates = (w for w in pool if w.cost + v.quote <= room and w.rows & need)
                        expected = max(candidates, key=lambda w: (len(w.rows & need), -w.cost), default=None)
                        self.assertIs(v.extra, expected)
                        self.assertEqual(v.guard, 3 + v.quote + (expected.cost if expected else 0))

    def test_freeform_pair_requires_both_requests_and_both_orders(self):
        def costs(command, *, input):
            return json.dumps([len(s.encode()) for s in json.loads(input)]).encode()

        with patch("research.scripts.passage_replay.subprocess.check_output", costs):
            rows = panel("guard_cost")
        for counts in rows.values():
            self.assertEqual(counts["views"], len(CASES) * 8)
            self.assertEqual(counts["pairs"], len(CASES) * 2)
            self.assertLessEqual(counts["both"] * 4, counts["intact"])
        self.assertEqual(rows["direct/joint"]["both"], 0)
        self.assertGreater(rows["direct/guarded"]["both"], 0)
