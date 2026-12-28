"""Dataset-free checks for the reversible layout and withdrawal experiments."""
import unittest
from itertools import product
from types import SimpleNamespace

from research.scripts.binding import (Proposal, anchored, chain, cited, evaluate, propose,
                             retain, stress, target)
from research.scripts.rewrite import Fit, candidates, compose, defaults, expand, fit, layouts
from research.scripts.tickets import Bullet


class LayoutTests(unittest.TestCase):
    def test_each_view_preserves_every_byte_including_exceptions_and_newlines(self):
        first = "PEOPLE\nA|München|ops\nB|München|dev\nC|Elsewhere|dev"
        last = "WORK\n1|On hold|Unassigned\n2|On hold|A|blocked by 1\n"
        raw = first + "\n" + last
        options = candidates(raw, len)
        self.assertEqual([x.cells for x in options], [0, 2, 2, 4])
        self.assertEqual({expand(x.text) for x in options}, {raw})
        self.assertIn("C|Elsewhere|dev", options[-1].text)
        self.assertIn("2||A|blocked by 1", options[-1].text)
        self.assertIsNone(fit(options, 1))
        self.assertEqual(fit(options).text, raw)

    def test_ambiguous_columns_and_unrelated_blocks_are_opaque(self):
        for raw in ("PEOPLE\nA|X|1\nB|X|2\nC||3", "WORK\n1|X]\n2|X]",
                    "OTHER\nA|X\nB|X", "WORK\n1|X\n2|X\nWORK\n3|X\n4|X"):
            self.assertEqual(list(layouts(raw)), [(0, raw)])
        with self.assertRaises(ValueError):
            list(layouts("PEOPLE [blank column 2 = X]\nA||B"))

    def test_ragged_cells_and_existing_blanks_never_invent_values(self):
        for values in product(("", "A", "B", "work item", " A"), repeat=4):
            raw = "WORK\n" + "\n".join(f"{i}|{v}|note" for i, v in enumerate(values))
            for _, view in layouts(raw):
                self.assertEqual(expand(view), raw)

    def test_choose_fewest_substitutions_within_exact_budget(self):
        a, b, c = Fit("long", 31, 0), Fit("medium", 23, 1), Fit("tiny", 10, 2)
        self.assertEqual(fit([c, a, b], 23), b)
        self.assertEqual(fit([b, c, a], 31), a)
        self.assertIsNone(fit([c], 9))

    def test_frozen_default_does_not_follow_a_new_majority(self):
        text = "WORK\n1|Open\n2|Done\n3|Done\n4|Open\n5|Done"
        _, dynamic = list(layouts(text))[-1]
        _, pinned = list(layouts(text, {"WORK": "Open"}))[-1]
        self.assertEqual(defaults(dynamic), {"WORK": "Done"})
        self.assertEqual(defaults(pinned), {"WORK": "Open"})
        self.assertEqual(expand(pinned), text)
        self.assertEqual(list(layouts(text, {"WORK": "Blocked"})), [(0, text)])

    def test_compose_keeps_identical_text_outside_the_cited_row(self):
        a, b = Bullet(3, 7, "* Lifted"), Bullet(4, 7, "* Ended")
        text = "Keep\nRule\nRule\nKeep"
        self.assertEqual(compose(text, [(2, a), (0, b)]),
                         "Keep\nRule\nKeep\nEnded rules\n3.7 * Lifted\n4.7 * Ended")
        for invalid in ([(2, a), (2, b)], [(0, a), (2, a)], [(5, a)], [(-1, a)]):
            with self.assertRaises(ValueError):
                compose(text, invalid)


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.text = "RULE\nAlways review uploads\nLogs stay local\nDECISION"
        self.end = Bullet(7, 2, "* The upload rule is lifted")
        self.other = Bullet(7, 3, "* An expired cert broke staging")
        self.notes = {7: ["The upload rule is lifted per OPS-10"]}
        self.proposal = Proposal(self.end, ("Always review uploads lifted",), self.text)

    def test_ticket_id_is_a_whole_token_and_unique_to_one_incoming_turn(self):
        turn = SimpleNamespace(id=7, name="get_ticket", role="tool", content="OPS-10: case")
        artifacts = ["Rule lifted per OPS-100\nRule lifted per OPS-10"]
        self.assertEqual(cited([turn], artifacts), {7: ["Rule lifted per OPS-10"]})
        self.assertFalse(cited([turn, turn], artifacts))

    def test_ticket_level_link_is_insufficient_and_tied_bullets_abstain(self):
        bullets = [self.end, self.other]
        found = propose(bullets, {}, self.notes, self.text)
        self.assertEqual(len(found["union"]), 2)
        self.assertEqual([p.bullet for p in found["anchored"]], [self.end])
        self.assertFalse(anchored(bullets + [Bullet(7, 4, self.end.text)], self.notes))

    def test_partial_release_can_look_like_full_withdrawal_in_a_note(self):
        partial = Bullet(7, 2, "* Release the API from review")
        found = propose([partial], {"7.2": ["Review lifted for API"]}, {}, self.text)
        self.assertEqual(len(found["effect"]), 1)
        self.assertFalse(found["anchored"])

    def test_index_match_survives_rejection_and_later_reinstatement(self):
        self.assertEqual(stress([self.end], {}, self.notes, self.text, {"7.2"}),
                         {"tests_per_variant": 1, "rejected": 1, "reinstated": 1})

    def test_unrelated_and_missing_rows_are_counted_separately(self):
        self.assertEqual(target(self.text, self.proposal), 2)
        self.assertEqual(chain(self.text, self.proposal), 2)
        wrong = evaluate(self.text, [self.proposal], {"7.2": 3}, len, target)
        self.assertEqual((wrong["stale_remaining"], wrong["unrelated_removed"]), (1, 1))
        untouched = evaluate(self.text, [self.proposal], {"7.2": 3}, len, retain)
        self.assertEqual((untouched["stale_remaining"], untouched["unrelated_removed"]), (1, 0))

    def test_collision_or_overflow_preserves_original_rows(self):
        second = Proposal(self.other, self.proposal.notes, self.text)
        collision = evaluate(self.text, [self.proposal, second], {"7.2": 2}, len, target)
        overflow = evaluate(self.text, [self.proposal], {"7.2": 2}, lambda _: 1025, target)
        self.assertEqual((collision["collision"], overflow["overflow"]), (1, 1))
        for score in (collision, overflow):
            self.assertEqual((score["missed"], score["stale_remaining"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
