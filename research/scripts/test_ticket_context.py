"""Dataset-free regression checks for review context and packet boundaries."""
import unittest
from collections import Counter
from itertools import product
from random import Random

from research.scripts import ticket_context as context, ticket_refresh as refresh
from research.scripts.second_read import Batch, jobs


class TicketTests(unittest.TestCase):
    def setUp(self):
        self.refs = ((26, 1, "42.5"), (26, 1, "42.6"), (26, 1, "51.5"), (26, 1, "51.6"))
        self.batch = Batch("Lake", ("Lake changed.", "Also changed.", "The hold ended.", "Status."), self.refs)
        self.projects = {(26, 1, n): "Lake" for n in (42, 51)}

    def test_exclude_entire_changed_ticket_and_identical_requests(self):
        self.assertEqual(context.untouched(self.batch), set(self.refs[2:]))
        self.assertFalse(context.untouched(Batch("Lake", self.batch.bullets[2:], self.refs[2:])))
        self.assertNotEqual(context.ticket(self.refs[0]), context.ticket((27, 1, "42.5")))

    def test_confirmation_never_replaces_an_old_verdict_or_silently_chooses_a_kind(self):
        a, b, c, d = self.refs
        proposed = context.Read({a: "end", b: "standing", c: "end", d: "limit"}, 32)
        confirmed = context.Read({a: "end", b: "standing", c: "scope"}, 41)
        additions, bill = context.cascade({b, c, d}, {b: "limit"}, proposed, lambda: confirmed)
        self.assertEqual(dict(additions), {c: None})
        self.assertEqual(bill, [proposed, confirmed])
        skipped = context.Read({a: "end", b: "limit"}, 29)
        additions, bill = context.cascade({b, c, d}, {b: "limit"}, skipped, self.fail)
        self.assertEqual(list(additions), [])
        self.assertEqual(bill, [skipped])

    def test_denominators_and_full_confirmation_packet_charge(self):
        a, b, c, d = self.refs
        waves = {(arm, "n"): context.Read({}, 3) for arm in context.first.ARMS}
        waves["foreign_direct", "n"] = context.Read({a: "end", b: "end", c: "end", d: "limit"}, 20)
        waves["foreign_contrast", "n"] = context.Read({c: "scope"}, 100)
        report = context.summarize({"n": self.batch}, waves, {c: ("scope", {})}, count=lambda _: 1)
        self.assertEqual(report["retained"]["cascade"][26], 1)
        self.assertEqual(report["retained"]["all"][26], 4)
        self.assertEqual(report["comparisons"]["direct/foreign_direct"]["rows"], 2)
        self.assertEqual(report["additions"]["cascade"], dict(calls=2, tokens=120, recovered=1,
                                                               classified=0, wrong=0, conflict=1, extras=0))
        self.assertEqual(report["additions"]["foreign_direct"]["wrong"], 1)

    def test_price_original_request_and_keep_whole_tickets_in_order(self):
        items = refresh.inventory(self.batch, self.projects)
        self.assertEqual(len(items), 2)
        self.assertEqual(refresh.packet("Lake", items), next(jobs({"n": self.batch}, "direct"))[1])
        later = refresh.packet("Lake", items[1:])
        self.assertEqual(later, next(jobs({"n": Batch("Lake", self.batch.bullets[2:], self.refs[2:])}, "direct"))[1])
        a, b, c, d = self.refs
        with self.assertRaises(ValueError):
            refresh.inventory(Batch("Lake", self.batch.bullets, (a, c, b, d)), self.projects)

    def test_header_edits_and_prompt_edits_have_different_dependencies(self):
        items = refresh.inventory(self.batch, self.projects)
        edits = {k: Counter() for k in ("project", "line", "both")}
        refresh.exercise(items, edits)
        self.assertEqual(edits["project"], dict(trials=2, invalidated=4, row_only=4, row_project=0, packet_only=4))
        self.assertEqual(edits["line"], dict(trials=2, invalidated=8, row_only=6, row_project=6, packet_only=0))
        self.assertEqual(edits["both"], dict(trials=2, invalidated=8, row_only=6, row_project=4, packet_only=0))
        self.assertEqual(items, refresh.inventory(self.batch, self.projects))

    def test_frontier_matches_every_cut_pattern_even_with_nonadditive_prices(self):
        rng = Random(42)
        for n in range(1, 9):
            prices = {(i, j): rng.randrange(40, 90) + (j-i)*10 for j in range(1, n+1) for i in range(j)}
            possibilities = []
            for cuts in product((False, True), repeat=n-1):
                ends = [0, *(i for i, cut in enumerate(cuts, 1) if cut), n]
                groups = list(zip(ends, ends[1:]))
                possibilities.append((sum(prices[g] for g in groups),
                                      sum(prices[a, b]*(b-a) for a, b in groups)))
            frontier = refresh.partitions(prices, n)
            for cap, _ in possibilities:
                self.assertEqual(min(v for cost, v in possibilities if cost <= cap),
                                 min(p.exposure for p in frontier if p.initial <= cap))
            for policy, ends in refresh.schedules(prices, n):
                self.assertEqual(ends[-1], n)
                if "_" in policy:
                    cap = int(policy.split("_")[-1])
                    cost = sum(prices[a, b] for a, b in zip((0, *ends[:-1]), ends, strict=True))
                    self.assertLessEqual(100 * cost, (100 + cap) * prices[0, n])


if __name__ == "__main__":
    unittest.main()
