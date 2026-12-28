"""No cache, dataset or model required."""
import unittest
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

from research.scripts.quote_memory import Edit, ListState, Quote, apply, pack, resolve, score, unpack, variants
from research.scripts.quote_replay import review
from research.scripts.quote_study import POLICIES, command


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.quotes = (Quote("A", 30, "EU", "Ana"), Quote("B", 10, "US", "Bo"),
                       Quote("C", 20, "EU", "Cal"))
        self.row = ListState("mail", "t1", self.quotes, "u2", 2)

    def test_same_initial_pick_different_lifetime_and_explicit_replacement(self):
        fixed, live = self.row, replace(self.row, live=True)
        self.assertEqual(fixed.outcome(), live.outcome())
        for row in (fixed, live):
            text = pack("dev", (row,), 200, "proof", len)
            scope, rows = unpack(text)
            self.assertEqual(rows, (row,))
            price = Edit(scope, "mail", "u3", "price", 2, 35)
            new, = apply(scope, rows, price)
            self.assertEqual(new.pick, 3 if row.live else 2)
            self.assertEqual(new.quotes[1].correction, "u3")
            pinned = apply(scope, rows, Edit(scope, "mail", "u4", "position", 2))
            self.assertEqual(apply(scope, pinned, price)[0].pick, 2)
            self.assertEqual(apply(scope, rows, replace(price, scope="prod")), rows)
            self.assertEqual(apply(scope, rows, replace(price, approved=False)), rows)
            self.assertEqual(apply(scope, rows, replace(price, topic="backup")), rows)

    def test_unknown_replacement_never_keeps_the_old_approval(self):
        _, rows = unpack(pack("dev", (self.row,), 200, "current", len))
        change = command("dev", "mail", "u8", "one Ana recommended")
        changed, = apply("dev", rows, change)
        self.assertIsNone(changed.outcome())
        self.assertEqual(changed.decision, "u8")
        self.assertIsNone(resolve(self.quotes + self.quotes, "owner", "Ana"))
        self.assertIsNone(resolve(self.quotes + self.quotes, "min"))
        self.assertEqual(resolve(self.quotes, "park"), 0)
        with self.assertRaises(ValueError):
            pack("dev", rows, 1, "proof", len)

    def test_review_matches_list_id_to_its_following_line(self):
        prompt = ("header\nLIST INDEX\nL1 mail (current 3)\n1. A | 2. B\n"
                  "L2 logs\n1. C | 2. D\n\nfooter")
        turns = [SimpleNamespace(role="tool", content="Updated mail.")]
        flags = review(prompt, "PICK|L2|logs|NONE", turns, False)
        self.assertEqual(flags, {"1. A | 2. B": ([], True), "1. C | 2. D": (["NONE"], False)})
        with self.assertRaises(ValueError):
            review(prompt.replace("1. C | 2. D", "1. A | 2. B"), "", turns, False)

    def test_missing_name_and_missing_region_have_distinct_consequences(self):
        _, second, third = self.quotes
        partial = (Quote(price=30), second, third)
        self.assertEqual(resolve(partial, "region", "EU"), 3)
        self.assertIsNone(resolve(partial, "max"))
        self.assertIsNone(resolve((Quote(price=12), second, third), "region", "EU"))
        self.assertIsNone(resolve((Quote(), second, third), "min"))
        live = replace(self.row, quotes=partial, live=True)
        unknown, = apply("dev", (live,), Edit("dev", "mail", "u3", "price", 1, 9))
        self.assertIsNone(unknown.outcome())
        restored, = apply("dev", (unknown,), Edit("dev", "mail", "u4", "price", 1, 30))
        self.assertEqual(restored.outcome(), live.outcome())

    def test_every_executable_projection_agrees_with_full_state(self):
        operations = [("min", ""), ("max", ""), ("region", "US"), ("region", "EU")]
        operations.extend(("owner", q.owner) for q in self.quotes)
        operations.extend(("position", i) for i in range(1, 4))
        for partial in product(*(variants(q, False, True) for q in self.quotes)):
            covered = 0
            for kind, arg in operations:
                hit = resolve(partial, kind, arg)
                if hit is not None:
                    self.assertEqual(hit, resolve(self.quotes, kind, arg))
                    covered += 1
            self.assertEqual(score(partial, False)[0], covered)
            for i, amount in product(range(3), (1, 40)):
                updated = list(partial)
                updated[i] = replace(updated[i], price=amount)
                hit = resolve(updated, "min")
                if hit is not None:
                    expected = min(range(3), key=lambda j: amount if j == i else self.quotes[j].price)
                    self.assertEqual(hit, expected + 1)
                    covered += 1
            self.assertEqual(score(partial, True)[0], covered)

    def test_cross_list_allocation_matches_exhaustive_search(self):
        a = replace(self.row, quotes=self.quotes[:2])
        b = replace(a, topic="logs", live=True)
        def options(row):
            for q1, q2 in product(variants(row.quotes[0], False, True),
                                  variants(row.quotes[1], True, True)):
                yield replace(row, quotes=(q1, q2))

        def utility(rows):
            return tuple(map(sum, zip(*(score(r.quotes, r.live) for r in rows))))

        possible = [(len("dev|USD/year\n" + x.render() + y.render()), utility((x, y)))
                    for x, y in product(options(a), options(b))]
        for cap in sorted({cost for cost, _ in possible}):
            text = pack("dev", (a, b), cap, "proof", len)
            _, rows = unpack(text)
            self.assertLessEqual(len(text), cap)
            self.assertEqual(utility(rows), max(v for cost, v in possible if cost <= cap))
        for policy in POLICIES:
            _, reduced = unpack(pack("dev", (a, b), 1000, policy, len))
            _, repeated = unpack(pack("dev", reduced, 1000, policy, len))
            self.assertEqual(repeated, reduced)


if __name__ == "__main__":
    unittest.main()
