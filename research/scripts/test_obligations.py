"""Synthetic controls and checks on the source-address annotations."""
import json
import unittest
from collections import Counter
from types import SimpleNamespace

from research.scripts.obligations import (METHODS, Citation, labels, linked, queues,
                                 review_packet, withdrawal_budget)
from research.scripts.tickets import Bullet


class ReviewTests(unittest.TestCase):
    def test_only_unique_lines_in_the_resolved_turn_receive_a_link(self):
        turns = [SimpleNamespace(id=i, name="get_ticket") for i in (42, 77)]
        a = Bullet(42, 7, "* A previous   rule ended")
        b = Bullet(77, 6, "* A previous rule ended")
        entry = dict(turn=1, evidence="A previous rule ended", effect="new interpretation")
        self.assertEqual(linked([a, b], turns, [entry]), {"42.7": ["new interpretation"]})
        repeated = Bullet(42, 8, a.text)
        self.assertEqual(linked([a, repeated, b], turns, [entry]), {})
        self.assertEqual(linked([b], turns, [entry]), {})
        with self.assertRaises(ValueError):
            linked([a], turns, [dict(entry, turn=0)])

    def test_no_matching_across_bullets_and_no_effect_in_input(self):
        ended = Bullet(1, 6, "* Gate lifted")
        transfer = Bullet(1, 7, "* Changed owner")
        expired = Bullet(2, 6, "* An expired cert caused downtime")
        effects = {"1.7": ["previous owner handed over"]}
        flags = queues([ended, transfer, expired], effects)
        self.assertEqual(flags["source"], [ended, expired])
        self.assertEqual(flags["effect"], [transfer])
        self.assertFalse(flags["both"])
        self.assertEqual(flags["remaining"], [ended, expired])
        self.assertEqual(flags["linked"], [transfer])
        raw = review_packet(flags["linked"], "Original draft")
        packet = json.loads(raw.splitlines()[-1])
        self.assertEqual(packet, {"handoff": "Original draft", "bullets": [[1, 7, transfer.text]]})
        self.assertEqual(review_packet([], "Unnecessary"), "")

    def test_agreement_is_neither_authority_nor_necessary_for_a_real_end(self):
        quoted = Bullet(1, 2, '* Rejected suggestion: "the gate is lifted"')
        actual = Bullet(2, 3, "* Cancel the approval gate effective immediately.")
        flags = queues([quoted, actual], {"1.2": ["Gate lifted"], "2.3": ["Gate canceled"]})
        self.assertEqual(flags["both"], [quoted])
        self.assertNotIn(actual, flags["source"])

    def test_distinguish_fitting_losses_partial_claims_and_contradictions(self):
        for raw, expected in (("-", "silent"), ("!1/1", "stale"), ("?1/1", "partial"),
                              ("1/1+2/0", "fit_loss"), ("1/1+2/3", "visible")):
            self.assertEqual(Citation.parse(raw).state(), expected)

    def test_history_includes_the_previous_handoff_and_checks_every_active_row(self):
        frame = ("", "RULE|Review required", "Review required")
        frames = [frame, frame, ("", "Other work", "Other work")]
        Citation.parse("!1/1:1,1,0").check("end", 1, frames)
        for raw in ("!1/1", "!1/1:1,1", "!1/1:1,0,0", "!1/1:1,1,2", "!1/1:1,1,-1"):
            with self.assertRaises(ValueError):
                Citation.parse(raw).check("end", 1, frames)
        with self.assertRaises(ValueError):
            Citation.parse("!1/1:1,1,0").check("scope", 1, frames)

    def test_budget_oracle_removes_only_cited_rows_and_charges_concurrent_ends(self):
        a = Bullet(12, 8, "* Stop X")
        b = Bullet(80, 9, "* Stop Y")
        texts = []
        def count(text):
            texts.append(text)
            return len(text)
        endings = [(a, 2, ["X retired", "X over"]), (b, 0, ["Y over"])]
        room = withdrawal_budget("Keep\nX\nKeep\n", endings, count)
        prefix = "Keep\nKeep\n\nEnded rules\n"
        self.assertEqual(set(texts), {prefix + suffix for suffix in (
            "12.8\n80.9", "12.8 * Stop X\n80.9 * Stop Y", "12.8 X retired\n80.9 Y over",
            "12.8 X over\n80.9 Y over")})
        self.assertEqual(room["alternative"], 1024 - len(prefix + "12.8 X over\n80.9 Y over"))

    def test_review_panel_counts_separate_sources_and_observations(self):
        data = labels()
        self.assertEqual(Counter(k for k, _ in data.values()),
                         dict(standing=9, scope=7, end=6, limit=4))
        for method in METHODS:
            ends = [c[method] for kind, c in data.values() if kind == "end"]
            self.assertEqual(Counter(c.state() for c in ends), {"silent": 4, "stale": 2})
            self.assertEqual(sum(len(c.active) - 1 for c in ends), 18)


if __name__ == "__main__":
    unittest.main()
