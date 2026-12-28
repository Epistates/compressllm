"""Dataset-free checks for the two-source archive replay."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from research.scripts.competition_replay import (
    Target, aligned_change, cases, changes, check_link, paired, recalled_draft, reversals, score, span_capacity,
)


class CompetitionTests(unittest.TestCase):
    def test_recall_strips_only_the_declared_table_of_contents(self):
        toc = "[ToC: 2 pages]"
        pages = [dict(page=i, total_pages=2, target_handle=dict(branch=0, seq=3))
                 for i in (1, 2)]
        pages[0].update(toc=toc, content=f"{toc}\n{toc}\nΔ")
        pages[1].update(content="continued\n")

        def call(op, target, page):
            self.assertEqual((op, target), ("recall", "#3"))
            return {"recall": pages[page - 1]}

        self.assertEqual(recalled_draft(call, "#3"), f"{toc}\nΔcontinued\n")
        pages[0].update(toc=None)
        self.assertEqual(recalled_draft(call, "#3"), f"{toc}\n{toc}\nΔcontinued\n")
        pages[0].update(toc="wrong")
        with self.assertRaisesRegex(ValueError, "table of contents"):
            recalled_draft(call, "#3")
        pages[0].update(toc=toc)
        pages[1]["target_handle"]["seq"] = 1
        with self.assertRaisesRegex(ValueError, "draft page"):
            recalled_draft(call, "#3")

    def test_a_warning_does_not_count_as_recovered_evidence(self):
        t = Target("rule", "current?", "", frozenset({"new"}), frozenset({"old"}))
        before = (120, ["old", "new"], ["old"])
        after = (118, ["old", "new"], ["old", "[newer match omitted, recheck #3]"])
        counts = score(t, 1, before, after, True)
        self.assertTrue(counts["warning"] and counts["prior_alone"])
        self.assertFalse(counts["unmarked_prior"] or counts["visible"])

    def test_span_capacity_shares_bytes_and_uses_the_best_occurrences(self):
        rows = frozenset({"Δ", "b"})
        text = "Δ\r\nignored\nb\nΔ"
        self.assertEqual(span_capacity(text, rows, 4), "one_span")
        text = "Δ\r\nignored\nb\n"
        self.assertEqual(span_capacity(text, rows, 6), "two_spans")
        self.assertEqual(span_capacity(text, rows, 5), "beyond_two")
        with self.assertRaises(ValueError):
            span_capacity("b", rows)

    def test_links_need_both_handles_and_only_visible_quotes_count(self):
        handles = ["#1", "#3"]
        drafts = ["old", "new\nmore"]
        old = dict(text="[past Assistant turn 1 #1] old", source_handle=dict(branch=0, seq=1))
        quote = dict(text="[later draft #3 after #1] new\nmore", source_handle=dict(branch=0, seq=3))
        ref = dict(quote, text="[recheck linked #3]")
        for block in (quote, ref):
            check_link([old, block], handles, drafts, True)
        for blocks in ([quote], [old, dict(ref, source_handle=old["source_handle"])],
                       [old, dict(quote, text=quote["text"] + " fabricated")]):
            with self.assertRaises(ValueError):
                check_link(blocks, handles, drafts, True)
        t = Target("rule", "current?", "", frozenset({"new", "more"}), frozenset({"old"}))
        before = (120, ["old", None], ["old"])
        def grade(block):
            after = (120, ["old", None], [old["text"], block["text"]])
            return score(t, 1, before, after, True)
        self.assertTrue(grade(quote)["gains"])
        self.assertTrue(grade(ref)["linked_reference"])
        self.assertFalse(grade(ref)["visible"] or grade(ref)["unmarked_prior"])

    def test_aligned_templates_do_not_determine_which_answer_is_current(self):
        cases_by_kind = {kind: (drafts, index) for kind, drafts, index, _ in changes()}
        for kind, expected in (("paraphrase", 1), ("other_project", 0)):
            drafts, index = cases_by_kind[kind]
            self.assertEqual(index, expected)
            self.assertTrue(aligned_change(drafts, "On June 17, Orion public release was approved."))
            self.assertFalse(aligned_change(drafts, "Log 0 covers milestones"))

    def test_only_current_question_and_both_positions_are_used(self):
        history = [("old", ["a"]), ("new", ["b"])]
        other = [("x", ["c"]), ("y", ["d"])]
        self.assertEqual(list(cases(history, other)), [
            ("revision", ["old", "new"], 1, ["b"]),
            ("first", ["old", "x"], 0, ["a"]), ("last", ["x", "old"], 1, ["a"]),
            ("first", ["new", "y"], 0, ["b"]), ("last", ["y", "new"], 1, ["b"]),
        ])

    def test_misses_follow_the_target_source_and_each_side_has_its_own_diagnosis(self):
        t = Target("test", "?", "", frozenset({"A", "B"}), frozenset({"obsolete"}))
        complete = "A\nB"
        old = (101, [complete, None], ["obsolete", "A"])
        partial = (100, [complete, "A"], ["A"])
        full = (99, [complete, complete], ["A", "B..."])
        for new, reason in [(partial, "excerpt_miss"), (full, "allocation_miss")]:
            counts = score(t, 1, old, new, True)
            self.assertTrue(counts["previous_prior_alone"] and counts["previous_source_miss"])
            self.assertTrue(counts[reason])
            self.assertEqual(sum(v for k, v in counts.items() if k.endswith("_miss")), 2)
        other = Target("test", "another?", "", frozenset({"obsolete"}))
        counts = score(t, 1, old, (101, [None, None], ["A", "B [#3]"]), False, [t, other])
        self.assertTrue(counts["gains"])
        self.assertEqual((counts["other_gains"], counts["other_losses"]), (0, 1))
        self.assertFalse(counts["previous_prior_alone"])
        gap = score(Target("unknown", "?", "", frozenset()), 1, old, full, False)
        self.assertFalse(gap["available"] or any(k.endswith("_miss") for k in gap))
        with self.assertRaisesRegex(ValueError, "more than"):
            score(t, 1, full, old, False)

    def test_candidate_gets_the_actual_cost_of_each_reference_view(self):
        t = Target("test", "question", "", frozenset({"secret"}))
        args = SimpleNamespace(library="base", candidate="new")
        with patch("research.scripts.competition_replay.run_view", return_value=[(n, [], []) for n in (110, 240, 126, 220)]) as run:
            self.assertEqual(len(list(paired(args, ["a", "b"], [t, t]))), 4)
            run.assert_called_with("new", ["a", "b"], ["question", "question"], [[110, 240], [126, 220]], False, None)

    def test_cancellation_distances_are_measured_from_the_action(self):
        for offset, (old, new), t, action in reversals():
            lines = new.splitlines()
            change, = t.required - {action}
            self.assertEqual(lines.index(change) - lines.index(action), offset)
            self.assertTrue(t.previous_only <= set(old.splitlines()))
            self.assertFalse(t.previous_only & set(lines))
