"""Dataset-free tests for the offline subject and attachment controls."""
import json
import unittest
from unittest.mock import patch

from research.scripts.context_pilot import shortlist
from research.scripts.context_search import proposals, select
from research.scripts.freeform_reads import CASES, fixtures, panel as control
from research.scripts.subject_pilot import Assignment, assigned, boundaries, mentions, panel, route, span


def byte_costs(command, *, input):
    return json.dumps([len(s.encode()) for s in json.loads(input)]).encode()


class SubjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("research.scripts.passage_replay.subprocess.check_output", byte_costs):
            cls.control = control("runner")
            cls.results = panel("runner")
            cls.board = next(fixtures("runner"))

    def test_intervals_follow_utf8_including_separator_after_multiline_unit(self):
        self.assertEqual(boundaries(["Ω\nX", "β", "Z"]), {(0, 4), (5, 7), (8, 9)})

    def test_assigned_name_cannot_bypass_turn_or_catalog(self):
        _, r, _, parts, subjects = self.board
        plans, pool = proposals(r), shortlist(r)
        catalog = {s.subject for s in subjects}
        text, turn = "Which one?", object()
        base = select(r, (text,), plans, pool)["guarded"]
        for signal in (None, Assignment(object(), subjects[1].subject), Assignment(turn, "unknown")):
            choices = assigned(r, text, plans, pool, base, boundaries(parts), catalog, turn, signal)
            self.assertTrue(all(p is base for p in choices.values()))
        self.assertIsNone(route(r, subjects[0].subject, plans, {(0, 9999)}))

    def test_wrong_current_assignment_can_select_an_exact_wrong_quote(self):
        _, r, source, parts, (left, right) = self.board
        plans, pool = proposals(r), shortlist(r)
        turn = object()
        text = "This is about the " + left.subject
        base = select(r, (text,), plans, pool)["guarded"]
        choices = assigned(r, text, plans, pool, base, boundaries(parts),
                           {left.subject, right.subject}, turn, Assignment(turn, right.subject))
        wrong = choices["units"]
        wrong.verify(source)
        self.assertIn(span(wrong), boundaries(parts))
        self.assertIn(right.rule, wrong.selected.rows)
        self.assertNotIn(left.rule, wrong.selected.rows)
        self.assertIs(choices["veto"], base)
        self.assertIs(choices["confirm"], base)

    def test_name_detection_distinguishes_missing_ambiguous_and_unique(self):
        names = {"mobile client", "browser client"}
        self.assertFalse(mentions(names, "phone app"))
        self.assertEqual(mentions(names, "MOBILE CLIENT?"), {"mobile client"})
        self.assertEqual(mentions(names, "browser client is obsolete. Use mobile client."), names)

    def test_reference_matches_original_panel_and_faults_are_paired(self):
        rows = self.results["subject"]
        for mode in ("direct", "paraphrase", "unrelated", "stale"):
            previous = self.control[mode + "/guarded"]
            current = rows["middle/" + mode + "/guarded"]
            self.assertEqual({k: current[k] for k in previous}, previous)
            for layout in ("prefix", "middle", "suffix"):
                key = layout + "/" + mode + "/"
                for status in ("missing", "expired"):
                    self.assertEqual(rows[key + status], rows[key + "guarded"])
                self.assertEqual(rows[key + "units/correct"]["both"], 2 * len(CASES))
                self.assertEqual(rows[key + "units/wrong"]["wrong"], 8 * len(CASES))

    def test_fixed_direction_and_wrong_edges_are_separate_controls(self):
        rows = self.results["attachment"]
        for mode, good, bad in (("after", "following", "preceding"), ("before", "preceding", "following")):
            counts = rows[mode + "/units"]
            self.assertEqual(counts["pairs"], len(CASES) * 3 * 2)
            self.assertEqual(counts["both"], counts["pairs"])
            self.assertEqual(rows[mode + "/" + good]["both"], counts["both"])
            self.assertEqual(rows[mode + "/" + bad]["both"], 0)
            self.assertEqual(rows[mode + "/shifted"]["both"], 0)
