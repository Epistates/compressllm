"""Authority and reference controls. No dataset, model or provider needed."""
import unittest
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

from research.scripts import quote_authority as a, quote_gate, quote_pilot, quote_transfer
from research.scripts.quote_memory import ListState, Quote, pack, unpack
from research.scripts.quote_review import pending, references, review, scan


class ReviewTests(unittest.TestCase):
    def setUp(self):
        quotes = (Quote("Elm", 20, "EU", "Ana"), Quote("Bay", 10, "US", "Lee"),
                  Quote("Oak", 12, "EU", "Bo"), Quote("Ash", 21, "US", "Li"))
        row = ListState("storage", "t0.4", quotes, "u0.5", 1)
        other = replace(row, topic="logs", pick=4)
        self.report = a.Report("West", (row, other), (replace(row, decision="t1.7", pick=2), other),
                               "t1.7", ("# Notes", "For storage, use the second quote.", "End"), 1)

    def test_all_reference_types_and_competing_project_language(self):
        row = self.report.before[0]
        for wording, wanted in (
            ("the first quote", ("position", 1)),
            ("the most expensive quote", ("max", "")),
            ("the cheapest quote", ("min", "")),
            ("the cheaper of the two EU-hosted", ("region", "EU")),
            ("the one Lee recommended", ("owner", "Lee")),
            ("park it", ("park", "")),
        ):
            self.assertEqual(list(references(wording, row)), [wanted])
        self.assertEqual(list(references("the one Leela recommended", row)), [])
        # A quoted proposal and a real decision can yield identical reference evidence.
        turn = SimpleNamespace(role="tool", content="East rejected the second quote for storage.")
        hits, _ = scan({row.topic: ("West", row)}, 1, [turn])
        self.assertFalse(review(row, hits[row.topic], 1, 2))
        self.assertEqual(review(row, hits[row.topic], 1, 1), "disputed")
        self.assertEqual(review(row, [], 1, 2), "unsupported")
        self.assertEqual(review(row, [], 1, None), "missing")

    def test_disputed_change_persists_through_silence_only(self):
        flags = {"a": "", "b": "", "c": "missing"}
        self.assertEqual(pending({"a", "b"}, {"a": [], "b": [1], "c": []}, flags), {"a", "c"})

    def test_interventions_and_complete_groups(self):
        scores = a.study([self.report], len)
        for form in a.FORMS:
            self.assertEqual(scores["wide", form]["complete"], 8)
            self.assertEqual(scores["document", form]["complete"], 8)
            self.assertEqual(scores["line", form]["now"], 0)
        self.assertEqual(scores["direct", "docket"]["vote"], 48)
        self.assertEqual(scores["direct", "docket"]["scope"], 0)
        self.assertEqual(scores["direct", "docket"]["now"], 24)
        self.assertEqual(scores["linked", "docket"]["complete"], 8)
        self.assertEqual(scores["linked", "implicit"]["complete"], 0)

    def test_shared_docket_and_conflicting_votes_do_not_authorize(self):
        lines, k = a.minutes(self.report, "West", "approved", form="docket",
                             near_scope=False, near_vote=False, reverse=False)
        for conflict in ("M-29 was filed as D-43.", "The board rejected M-17."):
            text = a.serialize(self.report, lines + (conflict,), k, "linked")
            scope, rows, op, (_, project), (_, status) = a.interpret(text)
            self.assertEqual(project, "West")
            self.assertIsNone(status)
            self.assertIsNone(a.decide(scope, rows, op, project, status))
            self.assertEqual(a.decide(scope, rows, op, "East", status), rows)

    def test_protect_one_bound_subject(self):
        before = self.report.before
        text = pack("West", before, 300, "current", len, protect="storage")
        _, rows = unpack(text)
        self.assertEqual(rows[0], before[0])
        self.assertNotEqual(rows[1], before[1])
        self.assertEqual(rows[1].outcome(), before[1].outcome())
        with self.assertRaises(ValueError):
            pack("West", before, 300, "current", len, protect="unknown")
        with self.assertRaises(ValueError):
            pack("West", before, len(text)-1, "current", len, protect="storage")

    def test_correct_answer_can_hide_a_wrong_project(self):
        e = quote_pilot.Example(0, "motion", "West", "East", "rejected",
                                "West approved M-29. East rejected M-17.", (), 2, 0)
        reading = {"project": "West", "ruling": "rejected"}
        self.assertEqual(quote_pilot.answer("source", e, reading, Counter()), 0)
        self.assertIsNone(quote_pilot.answer("source", e, dict(reading, project="North"), Counter()))
        result = quote_transfer.audit({"a": e}, {"source-a": reading, "direct-a": {"pick": 0}},
                                      {"a": {"decision": "keep"}})
        self.assertEqual(result["breaks_after"], 1)
        self.assertEqual(result["complete"], 0)
        self.assertEqual(result["exact_groups"], 0)

    def test_unconditional_hold_cannot_pass_a_group(self):
        edited = list(quote_gate.edits("Choose B", "West", "East"))
        panel = {k: quote_gate.Trial("document", 0, k, text, adopt) for k, text, adopt in edited}
        self.assertEqual(len(panel), 6)
        stats = quote_gate.grade(panel, {k: {"decision": "keep"} for k in panel})["document"]
        self.assertEqual(stats["correct"], 3)
        self.assertEqual(stats["groups"], 0)
        self.assertEqual(stats["false_change"], 0)


if __name__ == "__main__":
    unittest.main()
