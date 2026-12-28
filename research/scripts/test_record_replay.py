"""Dataset-free tests for the record and original-turn audits."""
import unittest
from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace

from research.scripts.joint_bound import Demand, Request
from research.scripts.lineage_replay import Revision
from research.scripts.record_replay import citation_count, joined, separate_rows
from research.scripts.revision_quotes import CitedReading, Quote, Window
from research.scripts.turn_evidence import pack, rank, units, veto


def window(body, cost):
    quote = Quote(Revision("draft", 1), 0, body)
    return Window(quote, frozenset(body.splitlines()), cost, cost - 1)


def request(*windows, room=10, offers=()):
    return Request("alpha", "current", room, frozenset(), windows, offers)


class CitationTests(unittest.TestCase):
    def test_minimum_count_against_exhaustive_subsets(self):
        windows = (window("a", 3), window("b", 4), window("c", 4),
                   window("a\nb", 6), window("b\nc", 8), window("a\nd\nc", 2))
        for budget in range(1, 15):
            for banned in (frozenset(), frozenset("d")):
                d = Demand(frozenset("ac"), other=frozenset("b"), opposing=banned)
                feasible = []
                for size in range(1, len(windows) + 1):
                    for subset in combinations(windows, size):
                        rows = set().union(*(w.rows for w in subset))
                        if rows & banned or sum(w.cost for w in subset) > budget:
                            continue
                        if d.primary | d.other <= rows:
                            feasible.append(size)
                self.assertEqual(citation_count(request(*windows, room=budget), d),
                                 min(feasible, default=None))

    def test_nearby_block_must_remain_on_its_own_source(self):
        r = request(window("a", 3), window("b", 4), window("c", 1))
        d = Demand(frozenset("ab"), adjacent=frozenset("c"))
        self.assertIsNone(citation_count(r, d))
        self.assertFalse(separate_rows(r, d))
        paid = replace(r, independent=(("c", 3),))
        self.assertEqual(citation_count(paid, d), 2)
        self.assertTrue(separate_rows(paid, d))
        self.assertIsNone(citation_count(replace(paid, room=9), d))
        self.assertFalse(separate_rows(replace(paid, room=9), d))

    def test_standalone_row_has_to_pay_its_own_citation(self):
        r = request(window("a", 6), window("b", 6), window("a\nb", 8))
        d = Demand(frozenset("a"), other=frozenset("b"))
        self.assertEqual(citation_count(r, d), 1)
        self.assertFalse(separate_rows(r, d))

    def test_joined_credit_excludes_conflicts_and_cross_source_matches(self):
        a, b = window("a", 2), window("b", 2)
        plan = CitedReading(["c", b.quote.render(), a.quote.render()], 6, selected=a, extra=b)
        self.assertTrue(joined(plan, Demand(frozenset("ab"), adjacent=frozenset("c"))))
        self.assertFalse(joined(plan, Demand(frozenset("ac"))))
        self.assertFalse(joined(plan, Demand(frozenset("ab"), opposing=frozenset("c"))))


class TurnTests(unittest.TestCase):
    def test_bytes_and_duplicates_belong_to_exact_occurrences(self):
        whole, rows = units(SimpleNamespace(id=7, role="tool", name="read", content="α\r\n\nβ\nβ"))
        self.assertEqual(rows[7, 2].text, "[7 tool read bytes=5..7] β")
        self.assertEqual(rows[7, 3].text, "[7 tool read bytes=8..10] β")
        self.assertEqual(whole.keys, {(7, 0), (7, 2), (7, 3)})

    def test_header_is_charged_once_and_not_partially_packed(self):
        _, rows = units(SimpleNamespace(id=4, role="user", name=None, content="title\nA\nB"))
        pool = {k: (rows[4, 0], u) for k, u in rows.items()}
        costs = {u.text: 3 for u in rows.values()}
        order = [(4, 1), (4, 2)]
        self.assertEqual(pack(order, pool, costs, 5), (set(), 0))
        self.assertEqual(pack(order, pool, costs, 9), (set(rows), 9))

    def test_oversize_turn_can_still_offer_an_eligible_line(self):
        whole, rows = units(SimpleNamespace(id=9, role="tool", name=None, content="Ω" * 256 + "\nA"))
        self.assertEqual(pack([(9, 1)], {(9, 1): (whole,)}, {}, 512), (set(), 0))
        a = rows[9, 1]
        self.assertEqual(pack([(9, 1)], {(9, 1): (a,)}, {a.text: 5}, 5), ({(9, 1)}, 5))

    def test_veto_depth_counts_offers_and_cannot_be_bypassed_by_another_line(self):
        u, _ = units(SimpleNamespace(id=1, role="user", name=None, content="x\ny"))
        v, _ = units(SimpleNamespace(id=2, role="user", name=None, content="z"))
        pool = {0: (u,), 1: (u,), 2: (v,)}
        self.assertEqual(list(veto([0, 2, 1], pool, lambda _: True, 1)), [2])
        self.assertEqual(list(veto([0, 1, 2], pool, lambda _: True, 2)), [])

    def test_ranking_does_not_fill_with_zero_overlap(self):
        rows = {(1, 0): "early rule", (2, 0): "noise", (3, 0): "early rule"}
        for order in rank("early rule", rows).values():
            self.assertEqual(order, [(3, 0), (1, 0)])
