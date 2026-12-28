"""Offline checks for priced source reads, late edits and stale bindings."""
import unittest

from research.scripts.quote_chain import Binding, Chain, Clause
from research.scripts.quote_memory import ListState, Quote
from research.scripts.quote_reopen import bind_at_intake, packet, qualify, read, request, retain, stored_answer


class ReopenTests(unittest.TestCase):
    def setUp(self):
        row = ListState("storage", "u0.4", (Quote("Elm", 20), Quote("Bay", 10),
                        Quote("Oak", 12), Quote("Ash", 21)), "", None)
        self.step = Clause("t0.5", 2, "ticket", "position", 0, 1)
        self.chain = Chain(row, (self.step,))
        self.doc = "ENG-23: West — sync follow-ups\nDescription:\n" + self.step.text(row)

    def test_ordinary_choice_and_detached_override_share_a_line(self):
        def check(doc, expected):
            for whole in (True, False):
                page = packet(doc, self.step, whole)
                self.assertEqual(read(page, self.step, "West"), expected)
        check(self.doc, Binding("local", "approved"))
        check(qualify(self.doc, 2, "West", "rejected"), Binding("local", "rejected"))
        check(qualify(self.doc, 2, "East", "approved"), Binding("foreign", "approved"))
        conflict = qualify(self.doc, 2, "West", "rejected") + "\nThe board approved line 2."
        check(conflict, Binding("local", "unknown"))

    def test_lookup_charges_complete_packet_before_deciding(self):
        key = self.step.address
        page = packet(self.doc, self.step)
        self.assertEqual(retain({key: page}, len(page)-1, len), {})
        for extra, decisions, spent in ((-1, 2, 0), (0, 1, len(page))):
            result, used = request("West", self.chain, {key: page}, len(page)+extra,
                                   len, False, None, False)
            self.assertEqual((len(result), used), (decisions, spent))
        with self.assertRaises(ValueError):
            read(page.replace("t0.5", "t0.1"), self.step, "West")

    def test_amended_ruling_can_expose_a_hidden_scope_error(self):
        key = self.step.address
        pages = {key: packet(qualify(self.doc, 2, "West", "rejected"), self.step)}
        stale = bind_at_intake("West", self.chain, {}, pages, True)
        self.assertEqual(stale.outcomes({}, guarded=True), {None})
        edit = key, {"ruling": "approved"}
        self.assertEqual(stored_answer("West", stale, edit, True, None, 100, len), ({None}, 0))
        answer, used = stored_answer("West", stale, edit, True, pages, 100, len)
        self.assertNotIn(None, answer)
        self.assertEqual(used, len(pages[key]))
        self.assertEqual(len(stored_answer("West", stale, edit, True, pages, 0, len)[0]), 2)
