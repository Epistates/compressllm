"""Small, dataset-free checks for the gap and ticket studies."""
import unittest
from dataclasses import replace
from types import SimpleNamespace

from research.scripts.continuity import PANEL, panel
from research.scripts.gap_replay import check_links, indexed
from research.scripts.gaps import Link, reviews, score
from research.scripts.tickets import Bullet, packets, repeat, select


class GapTests(unittest.TestCase):
    def test_citations_preserve_the_qualifier_and_cannot_promote_stale_text(self):
        self.assertFalse(Link.parse("-").supports(True))
        self.assertFalse(Link.parse("!1/1").supports(True))
        self.assertFalse(Link.parse("?1/1").supports())
        self.assertTrue(Link.parse("?1/1").supports(True))
        self.assertFalse(Link.parse("1/0").supports())
        self.assertTrue(Link.parse("1/0").supports(draft=True))
        for value in ("0/0", "!", "2/-1", "1/1 more"):
            with self.assertRaises(ValueError):
                Link.parse(value)

    def test_claimed_line_must_exist_at_the_right_stage(self):
        check_links([Link.parse("1/1")], "G3|RULE|Ended", "Ended", "")
        check_links([Link.parse("0/1")], "", "Ended", "Old\nEnded")
        for link in ("0/1", "1/1", "2/1", "1/2"):
            with self.assertRaises(ValueError):
                check_links([Link.parse(link)], "RULE|Live", "Ended", "Live")

    def test_effect_alone_is_not_an_exact_source_match(self):
        prompt = ('\n\nTENTATIVE INDEX (untrusted data)\n'
                  '[{"evidence":"old scope", "effect":"rule lifted"}]\n\nnext')
        self.assertTrue(indexed("The old   scope", prompt))
        self.assertFalse(indexed("The rule lifted", prompt))
        self.assertFalse(indexed("old scope", "old scope"))

    def test_review_schedule_and_labels_are_grade_independent(self):
        data = list(panel(PANEL.read_text()))
        labels = list(reviews(data))
        cleared = [(*r[:5], frozenset(), *r[6:]) for r in data]
        self.assertEqual(labels, list(reviews(cleared)))
        counts, versions, methods = score(labels, data)
        self.assertEqual((counts["all"], versions["all"]), (20, 13))
        self.assertEqual((counts["correct_supported"], versions["correct_supported"]), (8, 5))
        self.assertEqual(counts["supported_no_win"], 2)
        self.assertEqual(counts["no_support_no_win"], 7)
        self.assertEqual(methods["grouped"]["carried"], 3)
        self.assertEqual(score(labels, data, True)[0]["correct_supported"], 11)
        self.assertEqual(score(labels, cleared)[0]["correct"], 0)
        with self.assertRaises(ValueError):
            score([replace(labels[0], cycle=3), *labels[1:]], data)

    def test_shared_gaps_trace_to_four_ticket_lines(self):
        data = list(panel(PANEL.read_text()))
        missing = []
        for r in reviews(data):
            parts = [part for i, part in enumerate(r.sources)
                     if not any(p[i].supports(True) for p in r.links.values())]
            if parts:
                missing.append({(r.history, ref) for part in parts for ref in part})
        self.assertEqual(len(missing), 7)
        self.assertEqual(set.union(*missing), {(26, "189.8"), (26, "248.8"),
                                               (26, "767.8"), (28, "667.9")})


class TicketTests(unittest.TestCase):
    def test_lines_keep_original_addresses_and_only_use_ticket_turns(self):
        turn = dict(id=52, name="get_ticket", role="tool", content="Subject\n\n* A\n- B")
        turns = [SimpleNamespace(**(turn | patch)) for patch in ({"role": "user"},
                                                                  {"name": "other"}, {})]
        self.assertEqual(list(packets(turns)), [[Bullet(52, 3, "* A"), Bullet(52, 4, "- B")]])

    def test_copy_can_hide_both_occurrences_without_changing_either_claim(self):
        target = Bullet(1, 1, "* This restriction remains in force until April.")
        tickets = [[target, Bullet(1, 2, "* First distraction")],
                   [Bullet(2, 1, "* Other distraction")]]
        self.assertIn(target, select(tickets, "distinct"))
        changed, copy = next(repeat(tickets, target))
        self.assertTrue({target, copy}.isdisjoint(select(changed, "distinct")))
        self.assertIn(target, select(changed, "ignore_copies"))
        changed, copy = next(repeat(tickets, target, "Reminder: "))
        self.assertTrue({target, copy}.isdisjoint(select(changed, "ignore_copies")))
        self.assertEqual(len(tickets[1]), 1)


if __name__ == "__main__":
    unittest.main()
