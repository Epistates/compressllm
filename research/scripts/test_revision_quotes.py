"""Dataset-free checks for metered native revision citations."""
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from research.scripts.focus_replay import Target
from research.scripts.lineage_replay import Revision, checkout
from research.scripts.passage_replay import labels, spans
from research.scripts.read_replay import Reading
from research.scripts.revision_quotes import Quote, Window, choose, minimum_refill, price_quotes
from research.scripts.version_replay import displacement, experiments, grade

OLD, CURRENT = Revision("draft", 3), Revision("draft", 5)
HEAD = dict(branch=0, id=9)
FIRST, SECOND = labels(["#1", "#3"])


def window(text, cost):
    return Window(Quote(CURRENT, 0, text), frozenset(text.splitlines()), cost, cost - 3)


class RevisionTests(unittest.TestCase):
    def test_grants_are_specific_to_the_document_branch_and_commit(self):
        call = Mock()
        for grants, head in ((set(), HEAD), ({Revision("other", 5)}, HEAD), ({CURRENT}, dict(branch=1, id=9))):
            self.assertEqual(checkout(call, head, "draft", grants), {})
        call.assert_not_called()
        with patch("research.scripts.lineage_replay.revisions", return_value={"previous": OLD, "current": CURRENT}):
            call.side_effect = ["approved", HEAD]
            docs = checkout(call, HEAD, "draft", {CURRENT})
            self.assertEqual(docs, {"current": (CURRENT, "approved")})
            self.assertEqual(call.call_args_list[0].kwargs, dict(path="draft", id=5, branch_id=0))
            call.side_effect = ["approved", dict(branch=0, id=10)]
            self.assertEqual(checkout(call, HEAD, "draft", {CURRENT}), {})

    def test_occurrence_and_half_open_utf8_range_are_verified(self):
        original = "  Ω\r\n  Ω\n"
        self.assertEqual(list(spans(original)), [(2, "Ω"), (2, "Ω\r\n  Ω"), (8, "Ω")])
        q = Quote(CURRENT, 8, "Ω")
        self.assertEqual(q.render(), "[draft@5 bytes=8..10] Ω")
        q.verify(CURRENT, original)
        for bad in (replace(q, start=7), replace(q, body=""), replace(q, revision=OLD)):
            with self.assertRaises(ValueError):
                bad.verify(CURRENT, original)
        with self.assertRaises(ValueError):
            Quote(Revision("private", 3), 0, "body").render()

    def test_cost_uses_rendered_block_and_counts_the_latest_turn_once(self):
        with patch("research.scripts.revision_quotes.guard_costs", side_effect=lambda _, texts: {s: len(s) for s in texts}):
            pool = price_quotes(None, {"current": (CURRENT, "hold")})["current"]
        cap = 5 + len("[draft@5 bytes=0..4] hold")
        self.assertEqual(pool[0].body_cost, 4)
        self.assertIsNone(choose("hold", pool, 5, cap - 1).selected)
        cited = choose("hold", pool, 5, cap)
        self.assertEqual(cited.guard, cap)
        cited.verify((CURRENT, "hold"))
        context = Reading([SECOND + "other"], 15)
        self.assertEqual(cited.refill(context, cap + 10).guard, cap + 10)
        with self.assertRaises(ValueError):
            cited.refill(context, cap)
        with self.assertRaises(ValueError):
            replace(cited, blocks=["altered"]).verify((CURRENT, "hold"))

    def test_ranker_has_no_archive_gate_or_answer_key(self):
        pool = [window("release", 8), window("release\nhold", 12), window("irrelevant", 7)]
        self.assertEqual(choose("release", pool, 5, 16).selected, pool[0])
        self.assertEqual(choose("release", pool, 5, 17).selected, pool[1])

    def test_refill_cannot_earn_primary_credit_or_hide_conflicts(self):
        quote = choose("new", [window("new", 9)], 5, 20)
        context = Reading([FIRST + "old", SECOND + "needed"], 16)
        filled = quote.refill(context, 25)
        self.assertTrue(grade(filled, SECOND, {"new"}, {"old"})["conflict"])
        self.assertFalse(grade(filled, SECOND, {"needed"}, set())["hit"])
        others = {frozenset({"new"}), frozenset({"needed"})}
        adjacent = {frozenset({"old"}), frozenset({"new"})}
        counts = displacement(quote, context, SECOND, FIRST, others, adjacent)
        self.assertEqual((counts["other_lost"], counts["other_added"]), (1, 1))
        self.assertEqual((counts["neighbor_lost"], counts["neighbor_added"]), (1, 0))
        counts = displacement(filled, context, SECOND, FIRST, others, adjacent)
        self.assertEqual((counts["other_lost"], counts["neighbor_lost"]), (0, 0))

    def test_preserve_never_copies_a_competing_edition(self):
        body = "new\nprior"
        prior = Window(Quote(CURRENT, 4, "prior"), frozenset({"prior"}), 7, 4)
        cited = choose("new", [window("new", 9), prior], 5, 30)
        wide = Reading([FIRST + "old", SECOND + "prior"], 30)
        costs = {FIRST + "old": 10, SECOND + "prior": 15}
        kept = cited.preserve(wide, costs, SECOND, None)
        kept.verify((CURRENT, body))
        self.assertEqual(kept.extra, prior)
        self.assertEqual(kept.guard, 21)
        self.assertEqual(kept.blocks, [prior.quote.render(), cited.blocks[0]])
        self.assertTrue(grade(kept, SECOND, {"new"}, {"old"})["clean"])
        self.assertFalse(grade(kept, SECOND, {"prior"}, set())["hit"])
        self.assertEqual(displacement(kept, wide, SECOND, FIRST, {prior.rows}, set())["other_lost"], 0)

        # With a verified independent document, reserve its whole quote first.
        independent = cited.preserve(wide, costs, SECOND, FIRST)
        self.assertEqual(independent.blocks, [FIRST + "old", cited.blocks[0]])
        self.assertEqual(independent.guard, 24)
        self.assertIsNone(independent.extra)
        self.assertEqual(cited.preserve(wide, costs, None, None), cited)

    def test_joint_retention_requires_all_other_evidence_in_both_orders(self):
        def trial(args, drafts, queries, reverse, linked):
            requested, neighbor = (SECOND, FIRST) if reverse else (FIRST, SECOND)
            cited = choose("new", [window("new", 9)], 5, 20)
            wide = Reading([requested + "new", neighbor + "other"], 20)
            kept = cited.preserve(wide, {neighbor + "other": 6}, requested, neighbor)
            results = dict(checked=Reading([requested + "new"], 14), wide=wide,
                           revision=cited, revision_preserve=kept)
            handles = ["#1", "#3"]
            yield 0, 128, "current", handles, results, {(0, 14): wide, (0, 20): wide}, dict.fromkeys(handles, [])

        target = Target("rule", "new", "", frozenset({"new"}))
        other = Target("rule", "other", "", frozenset({"other"}))
        with patch("research.scripts.version_replay.trial", trial):
            results = dict(experiments(None, ["new", "other"], [target], False, [other]))
        self.assertTrue(results["revision/unrelated/joint"]["clean"])
        self.assertFalse(results["revision/unrelated/joint"]["intact"])
        self.assertTrue(results["revision_preserve/unrelated/joint"]["intact"])

    def test_bound_cannot_split_a_supplement_or_use_opposing_lines(self):
        pool = [window("primary", 8), window("a", 5), window("b", 6),
                window("a\nb\nold", 9), window("a\nb", 11)]
        primary = choose("primary", pool, 5, 24)
        wide = Reading([SECOND + "other", SECOND + "other\nmore"], 24)
        kept = primary.preserve(wide, {wide.blocks[0]: 7, wide.blocks[1]: 12}, FIRST, SECOND)
        # The cheapest legal pair needs 18 tokens, more than the 11 available.
        self.assertEqual(minimum_refill(kept, {"a", "b"}, {"other"}, {"old"}), 18)
        self.assertEqual(minimum_refill(kept, {"primary"}, {"other"}, set()), 7)
        self.assertIsNone(minimum_refill(kept, {"a", "b"}, set(), {"b"}))
        split = replace(kept, eligible=kept.eligible[:3])
        self.assertIsNone(minimum_refill(split, {"a", "b"}, set(), set()))
        self.assertIsNone(minimum_refill(kept, set(), {"absent"}, set()))
