"""Dataset-free checks for the paired question replay."""
import re
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from research.scripts import focus_replay as replay


class FocusTests(unittest.TestCase):
    def test_queries_use_only_the_question_or_its_fixed_neighbor(self):
        target = replay.Target("decision", "Who chose the new route?", "Next?", frozenset({"secret"}))
        self.assertEqual([target.query(mode) for mode in ("full", "partial", "shifted", "none")],
                         [target.question, "Who chose the", "Next?", None])

    def test_catalog_tracks_ids_across_cycles_and_rejects_bad_links(self):
        records = SimpleNamespace(TAG=re.compile(r"(RULE)[|](.+)"),
                                  sections=lambda draft: {"RULE": [draft.split("|")[1]]})
        item = SimpleNamespace(key="h/q", family="decision", question="Which?", answer=["x"])
        cycle = SimpleNamespace(probes=[item])
        case = SimpleNamespace(cycles=[cycle, cycle])

        def rows(**annotation):
            return list(replay.reviewed_rows(case, ["RULE|one", "RULE|two"], annotation, records))

        first, second = rows(q="0 2")
        self.assertFalse(first[1][0].required)
        self.assertIsNone(first[1][0].previous_required)
        self.assertEqual(second[1][0].previous_required, frozenset())
        self.assertEqual(second[1][0].required, {"RULE|two"})
        self.assertFalse(rows(q="1 2")[1][1][0].previous_only)
        changed = SimpleNamespace(**vars(item))
        case.cycles[1] = SimpleNamespace(probes=[changed])
        changed.answer = ["y"]
        self.assertEqual(rows(q="1 2")[1][1][0].previous_only, {"RULE|one"})
        self.assertEqual(rows(q="1 2")[1][1][0].previous_required, {"RULE|one"})
        changed.question = "Different?"
        self.assertFalse(rows(q="1 2")[1][1][0].previous_only)
        self.assertIsNone(rows(q="1 2")[1][1][0].previous_required)
        for invalid in [dict(q="1 1"), dict(q="1"), dict(q="1,2 -"), dict(missing="1 -")]:
            with self.assertRaises(ValueError):
                rows(**invalid)
        cycle.probes.append(item)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            rows(q="1 2")

    def test_complete_rows_and_displaced_evidence_are_scored_separately(self):
        targets = [
            replay.Target("rule", "First?", "", frozenset({"A", "B"})),
            replay.Target("scope", "Second?", "", frozenset({"C"})),
            replay.Target("gap", "Third?", "", frozenset()),
        ]
        with patch.object(replay, "compile_view", side_effect=lambda s, b, q: s):
            result = replay.compare("A\nB\nC", targets, "A\nB...\nC", "A\nB", ["full"])
            a, b, gap = [next(result)[-1] for _ in targets]
        self.assertTrue(a["previous_split"] and a["gains"])
        self.assertEqual((a["other_previous"], a["other_losses"], a["background_lost"]), (1, 1, 1))
        self.assertTrue(b["losses"] and b["other_gains"])
        self.assertFalse(gap["available"] or gap["previous"] or gap["visible"])

    def test_rejects_over_budget_results(self):
        session = Mock()
        session.exec_command.return_value = {"ok": True, "data": {"assembled": {"total_guard_tokens": 21}}}
        with self.assertRaisesRegex(ValueError, "budget exceeded"):
            replay.compile_view(session, 20, "query")

    def test_recovery_uses_the_other_question_and_rejects_order_effects(self):
        targets = [replay.Target("decision", q, "", frozenset({q})) for q in ("A", "B")]
        with patch.object(replay, "compile_view", side_effect=lambda s, b, q: q or "B"):
            counts = next(replay.compare("A\nB", targets, None, True, ["full"]))[-1]
        self.assertEqual(counts["other_losses"], 1)
        self.assertEqual(counts["restored_by_question"], 1)
        with patch.object(replay, "compile_view", side_effect=["B", "B", "A", "B"]):
            with self.assertRaisesRegex(ValueError, "order"):
                next(replay.compare("A\nB", targets, None, True, ["full"]))
