"""Dataset-free checks for reversible clauses and partial report corrections."""
import unittest
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

from research.scripts.quote_binding import bind
from research.scripts.quote_chain import (PROJECTS, RULINGS, Binding, Chain, Clause, advance, render)
from research.scripts.quote_chain_study import review_cost
from research.scripts.quote_memory import ListState, Quote


class ChainTests(unittest.TestCase):
    def setUp(self):
        quotes = (Quote("Elm", 20, "EU", "Ana"), Quote("Bay", 10, "US", "Lee"),
                  Quote("Oak", 12, "EU", "Bo"), Quote("Ash", 21, "US", "Li"))
        self.row = ListState("storage", "u0.4", quotes, "", None)
        self.first = Clause("t0.5", 3, "ticket", "owner", 0, 1)
        self.second = Clause("u1.3", 2, "sync", "min", 1, 2)
        self.path = Chain(self.row, (self.first, self.second))

    def test_binding_and_positions_roundtrip(self):
        for project, ruling, old, pick in product(PROJECTS, RULINGS, range(5), range(1, 5)):
            step = replace(self.first, old=old, pick=pick, binding=Binding(project, ruling))
            self.assertEqual(Clause.decode(step.encode()), step)
        for op, pick in (("position", 1), ("region", 3), ("max", 4), ("min", 2), ("park", 0)):
            chain = Chain(self.row, (replace(self.first, op=op, pick=pick),))
            self.assertEqual(Chain.parse(chain.render()), chain)

    def test_stale_predecessor_changes_answer_and_review_order(self):
        denied = {self.first.address: False, self.second.address: True}
        self.assertEqual(self.path.outcomes(denied, guarded=True), {None})
        self.assertEqual(self.path.outcomes(denied, guarded=False),
                         {(("u0.4", 2, "Bay", 10, "", "u1.3"), 2)})
        weights = {self.first.address: 1, self.second.address: 1}
        self.assertEqual(review_cost(self.path, True, weights), (6, 8, 6))
        self.assertEqual(review_cost(self.path, False, weights), (8, 6, 6))

    def test_same_offer_needs_distinct_attribution(self):
        step = replace(self.second, op="position", pick=1)
        chain = Chain(self.row, (self.first, step))
        self.assertEqual(len(chain.outcomes({}, guarded=False)), 3)
        self.assertEqual(len(chain.outcomes({}, guarded=True)), 3)

    def test_parked_and_unresolved_differ(self):
        chain = Chain(self.row, (replace(self.first, op="park", pick=0),))
        self.assertEqual(chain.outcomes({}, guarded=True), {None, (("parked", "t0.5"), 3)})

    def test_amendment_after_silence_preserves_other_fields(self):
        chain = self.path.amend(self.first.address, project="foreign", ruling="approved")
        chain = chain.amend(self.second.address, project="local", ruling="rejected")
        scope, (restored,) = advance(render("West", [chain]), 2, [])
        self.assertEqual(scope, "West")
        self.assertEqual(restored.outcomes({}, guarded=False), {None})
        changed = restored.amend(self.first.address, project="local")
        self.assertEqual(changed.steps[1], chain.steps[1])
        self.assertEqual(changed.steps[0].binding, Binding("local", "approved"))
        self.assertNotIn(None, changed.outcomes({}, guarded=True))
        with self.assertRaises(ValueError):
            restored.amend(("t0.5", 2), project="local")

    def test_pasted_report_remains_uncertain_and_exact(self):
        turn = SimpleNamespace(role="user", content=(
            "Pasting the notes from this morning's West sync:\n"
            "- Change on the storage vendor: drop Elm and go with the cheapest quote"
            " from the original shortlist instead."))
        frame = render("West", [Chain(self.row, (self.first,))])
        _, (chain,) = advance(frame, 1, [turn])
        self.assertEqual(chain.steps[-1].text(self.row), turn.content.splitlines()[1])
        self.assertEqual(chain.steps[-1].binding, Binding())
        for text in (turn.content.replace("West", "Other"), turn.content + " If approved."):
            with self.assertRaises(ValueError):
                advance(frame, 1, [SimpleNamespace(role="user", content=text)])

    def test_malformed_or_duplicate_evidence_is_rejected(self):
        for token in ("t1.1.1dn002", "u1.3.2dn101", "t3.1.1fn301"):
            with self.assertRaises(ValueError):
                Clause.decode(token)
        for steps in ((self.first, self.first), (replace(self.second, pick=3),)):
            with self.assertRaises(ValueError):
                Chain.parse(Chain(self.row, steps).render())

    def test_non_project_mention_cannot_settle_approval(self):
        e = SimpleNamespace(active="West", evidence="West approved the storage vendor.")
        reply = {"project": "storage vendor", "ruling": "approved"}
        self.assertIs(bind(e, reply, None).eligible(), False)
        self.assertIsNone(bind(e, reply, {"West", "East"}).eligible())
        self.assertIs(Binding("unknown", "rejected").eligible(), False)
        self.assertIs(Binding("foreign", "unknown").eligible(), False)
