"""Dataset-free tests of the reversible evidence experiment."""
import unittest
from dataclasses import replace

from research.scripts.binding import rules
from research.scripts.change_pilot import review, scenarios
from research.scripts.evidence import (
    DOTS, Ticket, audit, inputs, pack, pressure, projections, recover, render, restore,
    retention, survival,
)
from research.scripts.tickets import Bullet


def costly_pipes(text):
    return len(text) + 20 * text.count("|")


class EvidenceTests(unittest.TestCase):
    draft = ("RULE\nNo deploys\nUse .NET\nDECISION\nWORK\n"
             "OPS-001|In progress|李|OPS-222\nENG-3|Done|Ari|\nOPS-222|In progress|Zoë|\n")
    ticket = Ticket(Bullet(13, 1, "* Restore OPS-001|Done"), ("Apply.", "Undo."))

    def test_all_transforms_compose_with_leading_zeros_and_exceptions(self):
        options = list(projections(self.draft, costly_pipes))
        self.assertEqual(len(options), 8)
        for option in options:
            self.assertEqual(restore(option.draft), self.draft)
            self.assertIn("OPS-222\n", option.draft)
            self.assertIn("ENG-3", option.draft)
        packed = options[-1]
        self.assertIn("001..李.OPS-222", packed.draft)
        self.assertEqual((packed.ids, packed.cells, packed.dotted), (2, 2, 1))
        earlier = ("Deploy before noon",)
        view = render(packed.draft, (self.ticket,), earlier)
        self.assertEqual(recover(view), (self.draft, (self.ticket,), earlier))

    def test_skip_ambiguous_separators_and_mixed_id_syntax(self):
        for row in ("001", "OPS-x", "", "no-prefix"):
            text = f"WORK\nA-1|One\nA-2|Two\n{row}|Three"
            self.assertFalse(any(o.ids for o in projections(text, len)))
        for tail in ("3|Mr. X", "Notes end here."):
            text = "PEOPLE\n1|A\n2|B\n" + tail
            self.assertFalse(any(o.dotted for o in projections(text, costly_pipes)))
        for header in ("WORK [prefix bare IDs with FOO-]", "WORK" + DOTS):
            with self.assertRaises(ValueError):
                list(projections(header + "\n1|A", len))

    def test_atomic_overflow_never_splits_an_owner_correction(self):
        tickets = (self.ticket, Ticket(Bullet(14, 1, "* Next")))
        options = list(projections(self.draft, len))
        cap = min(len(render(o.draft, tickets)) for o in options)
        result = pack(self.draft, tickets, options, len, budget=cap)
        self.assertEqual(result.tokens, cap)
        self.assertEqual(recover(result.text), (self.draft, tickets, ()))
        self.assertIsNone(pack(self.draft, tickets, options, len, budget=cap-1))
        for invalid in (tickets[::-1], (self.ticket, self.ticket), (),
                        (replace(self.ticket, owners=("Yes\nOwner No",)),)):
            with self.assertRaises(ValueError):
                pack(self.draft, invalid, options, len)

    def test_estimates_cannot_change_the_ordered_records(self):
        items, fixtures = self.panel()
        restored, reapplied = items[2:4]
        altered = replace(restored, expected={"effect": "end", "draft": 2, "prior": 0})
        self.assertEqual(inputs([altered], fixtures), inputs([restored], fixtures))
        self.assertNotEqual(inputs([restored], fixtures), inputs([reapplied], fixtures))
        result = audit(items, fixtures, len)
        self.assertEqual(result["order"]["both_distinct"], 1)
        self.assertEqual(result["restored"]["robust"], 1)
        self.assertEqual(result["historical"]["stale"], 1)

    def panel(self):
        group = (1, "writer", 0, "13.1")
        blocks = {"prior": {1: "Deploy only on Friday", 2: "Audit logs"}, "draft": rules(self.draft)}
        items = [review(group, name, events, effect, "", blocks, {"prior": 1, "draft": 2})
                 for name, events, effect in scenarios(self.ticket.bullet.text, "end", True)]
        return items, {group: (self.draft, self.ticket.bullet)}

    def test_prior_hint_can_only_displace_an_optional_line(self):
        items, fixtures = self.panel()
        def cost(text):
            return 2000 if "Audit logs" in text and "Deploy only" in text else len(text)
        result = audit(items, fixtures, cost)["restored"]
        self.assertEqual((result["fits"], result["blind_complete"], result["oracle_complete"]), (1, 0, 1))

    def test_later_capacity_cannot_repair_a_broken_chain(self):
        items, fixtures = self.panel()
        drafts = {(1, "writer"): (self.draft, "x" * 1024, self.draft)}
        for row in retention(items, fixtures, drafts, len).values():
            self.assertEqual((row["snapshots"], row["fits"], row["continuous"]), (3, 2, 1))
            self.assertEqual(row["completed"], 0)

    def test_optimal_retention_cannot_resurrect_a_dropped_record(self):
        records = (Ticket(Bullet(1, 1, "a")), Ticket(Bullet(2, 1, "b" * 800)),
                   Ticket(Bullet(3, 1, "c")))
        drafts = ("ok", "x" * 500, "ok")
        result = survival(drafts, (records, (), ()), len)
        self.assertEqual(result, {"optimal": 7, "final": 2, "fifo": 5, "fifo_final": 1})
        with self.assertRaises(ValueError):
            survival(drafts, ((), records, ()), len)

    def test_pressure_separates_visible_rules_from_gaps(self):
        run = (1, "writer")
        records = {(run, 0): [(self.ticket, False)], (run, 1): [(Ticket(Bullet(20, 1, "b")), True)]}
        result = pressure({run: (self.draft, self.draft)}, records, len)
        self.assertEqual(result["all_persistent"]["tickets"], 3)
        self.assertEqual(result["gaps_persistent"]["tickets"], 1)
        self.assertEqual(result["gaps_survival"]["optimal"], 1)


if __name__ == "__main__":
    unittest.main()
