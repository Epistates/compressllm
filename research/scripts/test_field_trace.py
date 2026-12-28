"""Offline checks for the cached field audit. No model, datasets or historical imports."""
import unittest
from collections import Counter, defaultdict, namedtuple
from types import SimpleNamespace

from research.scripts.field_trace import (
    Observation, balanced, bound, compare, coverage, literal, observe, origin, sensitivity, stage,
)
from research.scripts.refit import select


class FieldTests(unittest.TestCase):
    def test_selected_value_is_scoped_to_the_topic(self):
        text = ("hosting = Vale — $1,000/year @EU by Li\n"
                "sms = Pine — $2,000/year @US by Ann\nsms|Vale 1000EU#Li|^")
        self.assertTrue(bound(text, "reference_resolution/pick_2_SMS", "Pine"))
        self.assertFalse(bound(text, "reference_resolution/pick_2_SMS", "Vale"))
        self.assertFalse(bound(text, "reference_resolution/price_2_SMS", "$1,000"))
        self.assertTrue(bound(text, "reference_resolution/price_2_SMS", "$2,000"))

    def test_ticket_references_are_not_owners_or_current_status(self):
        text = "WORK\nOPS-1|Blocked|Ann|blocked by OPS-2\nOPS-2|Done|Li"
        self.assertTrue(bound(text, "task_continuity/blocker_OPS-1", "OPS-2"))
        self.assertFalse(bound(text, "task_continuity/status_OPS-1", "Done"))
        self.assertFalse(bound(text, "task_continuity/owner_OPS-2", "Ann"))

    def test_numeric_and_decision_checks_are_local_to_the_row(self):
        text = "Go-live date|September 14, 2026\nCI provider = Vale; Pine replaced"
        self.assertTrue(bound(text, "numeric_precision/fact_go_live", "2026-09-14"))
        self.assertFalse(bound(text, "numeric_precision/fact_pentest_date", "2026-09-14"))
        self.assertFalse(literal("PO-555", "PO-55"))
        self.assertFalse(bound(text, "provenance_authority/authority_ci", "Pine"))
        self.assertTrue(bound(text, "provenance_authority/authority_ci", "Vale"))
        self.assertFalse(bound("error tracker: Pine dropped",
                               "provenance_authority/authority_errors", "Pine"))

    def test_missing_review_and_partial_row_sets_do_not_count(self):
        p = SimpleNamespace(key="decision_override/item")
        tagged = {"small": {"RULE|a"}, "large": {"RULE|a", "FACT|b"}}
        self.assertEqual(coverage(p, {p.key: set()}, {}, tagged), {"small": False, "large": False})
        self.assertEqual(coverage(p, {p.key: tagged["large"]}, {}, tagged),
                         {"small": False, "large": True})

    def test_only_adjacent_unchanged_prompts_can_inherit_a_gap(self):
        p = SimpleNamespace(question="Which?", answer=["B", "A"])
        previous = Observation(0, p.question, {"A", "B"}, dict(original=False, draft=True))
        self.assertEqual(origin(None, 0, p), "opening")
        self.assertEqual(origin(previous, 1, p), "previously_dropped")
        self.assertEqual(origin(previous, 2, p), "new_or_reworded")
        p.answer = ["B"]
        self.assertEqual(origin(previous, 1, p), "changed")
        p.question = "Who?"
        self.assertEqual(origin(previous, 1, p), "new_or_reworded")

    def test_uninterrupted_gap_starts_at_loss_even_with_a_lucky_correct_answer(self):
        p = SimpleNamespace(question="Which?", answer=["A"])
        absent = dict(original=False, draft=False)
        _, first = observe(None, 0, p, dict(original=False, draft=True), None)
        _, second = observe(first, 1, p, absent, "absent")
        _, third = observe(second, 2, p, absent, "absent")
        self.assertEqual((third.start, third.first), (0, "packing"))
        _, restored = observe(third, 3, p, dict(original=True, draft=True), "visible")
        _, lost = observe(restored, 4, p, absent, "write")
        self.assertEqual((lost.start, lost.first), (4, "previously_visible"))

    def test_credit_and_stage_counterfactuals_are_separate(self):
        self.assertEqual(stage(False, False, False), "absent")
        self.assertEqual(stage(True, False, False), "write")
        self.assertEqual(stage(True, True, False), "fit")
        self.assertEqual(stage(True, True, True), "visible")
        cover = dict(original=False, draft=True, order=True, short=False)
        self.assertEqual(sensitivity(.25, cover),
                         dict(original=.25, draft=1, order=1, short=.25, visible=.25, missing=.25))
        self.assertEqual(set(sensitivity(.25, None).values()), {.25})
        self.assertEqual(balanced({"a": [1], "b": [0, 0, 0]}), .5)
        counts = defaultdict(Counter)
        compare(counts, .25, .5, cover, "order")
        self.assertEqual(counts["added"]["gains"], 1)
        self.assertEqual(counts["added"]["full_gained"], 0)


Row = namedtuple("Row", "tag body")


class RefitTests(unittest.TestCase):
    def test_order_and_shortest_preserve_old_rows_even_when_new_rows_do_not_fit(self):
        a, b = Row("RULE", "a"), Row("WORK", "b")
        new = [Row("RULE", s) for s in ("oversize", "long", "x", "y")]

        def fit(rows):
            return rows if sum(len(r.body) for r in rows) <= 6 else None

        full = [*new, b, a]
        self.assertEqual(select(None, [a, b], full, fit), [a, new[1], b])
        self.assertEqual(select(None, [a, b], full, fit, len), [a, *new[2:], b])
        self.assertEqual(select("old", [a, b], full, lambda _: None), "old")
        self.assertEqual(select(None, [a, b], full, list), [a, *new, b])

    def test_missing_and_rewritten_rows_are_rejected(self):
        row = Row("WORK", "item")
        with self.assertRaises(ValueError):
            select(None, [row, row], [row], list)
        with self.assertRaises(ValueError):
            select(None, [row], [row, Row("OPTIONS", "other list")], list)
