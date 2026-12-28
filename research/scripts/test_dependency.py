import unittest
from collections import Counter
from dataclasses import replace
from itertools import product

from research.scripts import dependency as d, dependency_menu as menu, dependency_transfer as transfer
from research.scripts.dependency_cases import literal, relation


class DependencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = tuple(d.cases())
        cls.jobs, cls.slots = d.schedule(cls.panel)

    def test_frozen_and_blind(self):
        self.assertEqual(d.fingerprint(self.panel, self.jobs, self.slots), d.STAMP)
        self.assertEqual((len(self.panel), len(self.jobs)), (224, 498))
        erased = [replace(c, expected=(), events=(), direction=-1, reverse=False, kind="secret")
                  for c in self.panel]
        self.assertEqual(d.schedule(erased), (self.jobs, self.slots))
        for i, c in enumerate(self.panel):
            for k, turn in zip(self.slots[i, "local"], c.turns, strict=True):
                self.assertEqual(self.jobs[k], d.job(c.names, (turn,)))

    def test_worlds_and_independent_gold(self):
        for c in self.panel:
            result = d.resolve(c.names, c.events)
            self.assertEqual(result.answer, c.expected)
            self.assertEqual(len(result.worlds), {"multiple": 2, "missing": 2, "conflict": 0}.get(c.kind, 1))
            if c.kind in ("undo", "reject"):
                self.assertEqual(set(result.sources), {1, 2})
            if c.kind == "broken_cycle":
                self.assertEqual(result.sources[0], 3)
        self.assertEqual(sum(d.UNKNOWN in c.expected for c in self.panel), 24)

    def test_undo_restores_the_occurrence_and_live_link(self):
        names = ("Ada", "Pax")
        a, b, f = literal(0, 0), literal(0, 1), relation(1, 0)
        history = (a, f, a, b, "ignore")
        self.assertEqual(d.resolve(names, history).answer, ("Pax", "both"))
        restored = d.resolve(names, (*history, "undo"))
        self.assertEqual(restored.answer, ("Ada", "either"))
        self.assertEqual(restored.sources, (3, 2))
        self.assertEqual(d.resolve(names, (*history, "undo", "undo")).sources, (1, 2))
        self.assertIsNone(d.resolve(names, ("ignore", "undo")))
        self.assertEqual(d.resolve(names, (b,)).answer, ("Pax", d.UNKNOWN))

    def test_all_active_functions_are_joined_in_either_order(self):
        names = ("Ada", "Pax")
        for a, b, c, e in product(range(2), repeat=4):
            x, y = (0, a, b), (1, c, e)
            expected = {(names[p], d.RULES[q]) for p in range(2) for q in range(2)
                        if (a, b)[q] == p and (c, e)[p] == q}
            for edits in ((x, y), (y, x)):
                self.assertEqual(set(d.resolve(names, edits).worlds), expected)

    def test_visible_menu_round_trip_and_reversal(self):
        for case in self.panel:
            normal, labels = menu.menu(case.names, case.turns[0], "letters")
            reverse, inverted = menu.menu(case.names, case.turns[0], "reverse")
            self.assertEqual(list(labels.values()), list(inverted.values())[::-1])
            self.assertEqual(normal["schema"], reverse["schema"])
            self.assertNotEqual(normal["messages"], reverse["messages"])
            self.assertEqual(set(labels.values()), d.options(case.names).keys())
            choices = [menu.describe(case.names, e) for e in d.options(case.names).values()]
            self.assertEqual(len(set(choices)), 10)

    def test_target_changes_the_write_without_changing_allowed_pairs(self):
        for reverse in range(2):
            event = relation(0, reverse)
            other = menu.orient(event, "rule")
            self.assertEqual(other, relation(1, reverse))
            names = ("Ada", "Pax")
            self.assertEqual(d.resolve(names, [event]).worlds, d.resolve(names, [other]).worlds)
            anchor = literal(1, 0)
            self.assertNotEqual(d.resolve(names, [anchor, event]).answer,
                                d.resolve(names, [anchor, other]).answer)
            self.assertIsNone(menu.orient(event, d.UNKNOWN))
        for unchanged in ("undo", "ignore", literal(0, 1), literal(1, 1)):
            self.assertEqual(menu.orient(unchanged, "recipient"), unchanged)

    def test_target_schedule_uses_only_public_mentions(self):
        jobs, sources = menu.targets(self.panel, self.slots)
        self.assertEqual(len(jobs), 16)
        for i, case in enumerate(self.panel):
            for k, turn in zip(self.slots[i, "local"], case.turns, strict=True):
                if k in sources:
                    self.assertEqual(jobs[sources[k]]["messages"][1]["content"], turn)
                    self.assertTrue(all(n in turn for n in case.names))

    def test_transfer_uses_fresh_sources_and_inverts_codes_losslessly(self):
        panel, jobs, slots, routes, extra = transfer.plan()
        self.assertEqual((len(panel), len(extra)), (112, 50))
        previous = {text for c in self.panel for text in c.turns}
        self.assertTrue(previous.isdisjoint({text for c in panel for text in c.turns}))
        for batch, mapping in routes.values():
            expected = {}
            for i, case in enumerate(panel):
                labels = d.options(case.names)
                for old, gold in zip(slots[i, "local"], case.events, strict=True):
                    name, codes = mapping[old]
                    answer = next(k for k, v in codes.items() if labels[v] == gold)
                    self.assertEqual(expected.setdefault(name, {"m1": answer}), {"m1": answer})
            translated = menu.translate(batch, mapping, expected)
            counts, prices = menu.costs(panel, slots, mapping, translated, batch, expected, len)
            self.assertEqual(counts, {"distinct": 25, "exact": 25})
            self.assertLess(prices["shared"], prices["tokens"])
            for i, case in enumerate(panel):
                values, labels = d.decode(case.names, "local", slots[i, "local"], jobs, translated)
                self.assertEqual((values, labels), (case.expected, case.events))

    def test_oracle_replies_have_no_conflicting_labels_and_corruption_costs(self):
        replies = {}
        for (i, arm), ids in self.slots.items():
            case = self.panel[i]
            codes = {v: k for k, v in d.options(case.names).items()}
            if arm == "direct":
                expected = [dict(zip(("recipient", "rule"), case.expected, strict=True))]
            elif arm == "batch":
                expected = [{f"m{k}": codes[e] for k, e in enumerate(case.events, 1)}]
            else:
                expected = [dict(m1=codes[e]) for e in case.events]
            for k, v in zip(ids, expected, strict=True):
                self.assertEqual(replies.setdefault(k, v), v)
        report = d.score(self.panel, self.jobs, self.slots, replies, len)
        for result in report.values():
            self.assertEqual(result["totals"]["correct"], 224)
            self.assertEqual(result["pairs"]["all_five"], 32)
        self.assertEqual(report["local"]["totals"]["edits_exact"], 224)
        audit = d.audit(self.panel, self.jobs, self.slots, replies, len)
        self.assertEqual(audit["direct"]["shared_group_calls"], 160)
        self.assertEqual(audit["local"]["shared_group_calls"], 32*6)
        self.assertEqual(audit["batch"]["correct_if_supplied"]["all"], 224)
        k = self.slots[0, "local"][0]
        replies[k] = {"m1": "recipient Pax"}
        diagnostic = d.audit(self.panel, self.jobs, self.slots, replies, len)["local"]
        self.assertEqual(diagnostic["correct_if_supplied"]["literal"], 224)
        self.assertLess(diagnostic["correct_if_supplied"]["link"], 224)
        replies[k] = {"m1": []}
        actual = d.score(self.panel, self.jobs, self.slots, replies, len)["local"]["totals"]
        affected = Counter(k2 for (i, arm), ids in self.slots.items() if arm == "local" for k2 in set(ids))
        self.assertEqual(actual["invalid"], affected[k])
        self.assertEqual(actual["correct"], 224 - affected[k])


if __name__ == "__main__":
    unittest.main()
