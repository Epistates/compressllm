"""Small exhaustive and adversarial checks on the offline shared-request grader."""
import unittest
from dataclasses import replace
from itertools import product

from research.scripts.joint_bound import Demand, JointBound, Request, feasible
from research.scripts.lineage_replay import Revision
from research.scripts.revision_quotes import Quote, Window, choose, joint_choice
from research.scripts.semantic_grade import ceilings, outcome
from research.scripts.semantic_pilot import candidates


def window(body, cost=5):
    return Window(Quote(Revision("draft", 1), 0, body), frozenset(body.splitlines()), cost, cost - 1)


def demand(*rows):
    return Demand(frozenset(rows))


BASE = Request("alpha", "current", 10, frozenset(), (window("alpha"), window("beta")), ())


class JointTests(unittest.TestCase):
    def test_selector_shrinks_a_tied_primary_to_keep_both_sources(self):
        pool = (window("alpha\npadding", 9), window("alpha", 4), window("prior", 3))
        primary = choose("alpha", pool, 5, 18)
        self.assertEqual(primary.selected, pool[0])
        result = joint_choice("alpha", primary, 18, frozenset({"prior"}), (("secondary", 6),))
        self.assertEqual(result.selected, pool[1])
        self.assertEqual(result.extra, pool[2])
        self.assertEqual(result.blocks[0], "secondary")
        self.assertEqual(result.guard, 18)

    def test_selector_cannot_trade_question_coverage_for_prior_lines(self):
        pool = (window("alpha beta", 9), window("alpha", 4))
        primary = choose("alpha beta", pool, 5, 14)
        result = joint_choice("alpha beta", primary, 14, frozenset(), (("secondary", 4),))
        self.assertEqual(result.selected, pool[0])
        self.assertEqual(result.blocks, primary.blocks)

    def test_anchor_constrains_only_the_primary_and_cannot_override_protection(self):
        pool = (window("alpha"), window("beta"))
        args = ("alpha", choose("alpha", pool, 2, 12), 12, frozenset({"alpha"}), ())
        result = joint_choice(*args, anchor="beta")
        self.assertEqual((result.selected, result.extra, result.guard), (pool[1], pool[0], 12))
        protected = joint_choice(*args, anchor="beta", protect=True)
        self.assertEqual(protected, joint_choice(*args, protect=True))
        self.assertEqual(joint_choice(*args, anchor="absent"), joint_choice(*args))

    def test_semantic_shortlist_cannot_choose_per_hidden_review_key(self):
        scores = {("alpha", "alpha"): 0.1, ("alpha", "beta"): 0.9}
        options, _, pool = candidates(BASE, scores, scores)
        self.assertEqual(options["joint"].selected, BASE.windows[0])
        self.assertEqual(options["hybrid"].selected, BASE.windows[1])
        self.assertEqual(options["guard_hybrid"], options["guarded"])
        self.assertEqual(len(pool), 2)
        audit = JointBound()
        for group in ("alpha", "beta"):
            audit.add(group, "unrelated", BASE, demand(group), False)
        bounds = ceilings(audit, {BASE: pool}, {"alpha"}, {"alpha"})
        self.assertEqual(bounds, dict(shared=1, preserving=1))
        audit.add("repeat", "unrelated", BASE, demand("beta"), False)
        for protected in (set(), {"alpha"}):
            bounds = ceilings(audit, {BASE: pool}, {"alpha"}, protected)
            self.assertEqual(bounds, dict(shared=2, preserving=1))

    def test_semantic_grader_supplement_cannot_answer_or_replace_neighbor(self):
        plan = joint_choice("alpha", choose("alpha", BASE.windows, 0, 10), 10, {"beta"}, ())
        self.assertEqual(outcome(plan, demand("beta")), (False, False))
        for field, expected in [("opposing", (False, False)), ("adjacent", (True, False)),
                                ("other", (True, True))]:
            goal = replace(demand("alpha"), **{field: frozenset({"beta"})})
            self.assertEqual(outcome(plan, goal), expected)

    def test_protection_keeps_matched_lines_even_when_the_word_is_repeated(self):
        pool = (window("alpha\nalpha qualifier", 9), window("alpha", 4))
        primary = choose("Alpha?", pool, 5, 14)
        args = ("Alpha?", primary, 14, frozenset(), (("other", 4),))
        self.assertEqual(joint_choice(*args).selected, pool[1])
        self.assertEqual(joint_choice(*args, protect=True).selected, pool[0])

    def test_protection_cannot_identify_a_qualifier_without_query_words(self):
        pool = (window("alpha\nblocked", 9), window("alpha", 4))
        primary = choose("Alpha?", pool, 5, 14)
        guarded = joint_choice("Alpha?", primary, 14, frozenset(), (("other", 4),), protect=True)
        self.assertEqual(guarded.selected, pool[1])

    def test_duplicate_inputs_must_produce_the_same_prompt(self):
        audit = JointBound()
        audit.check_outputs(BASE, (("alpha",),))
        audit.check_outputs(replace(BASE), (("alpha",),))
        with self.assertRaisesRegex(ValueError, "identical requests"):
            audit.check_outputs(BASE, (("beta",),))

    def test_equivalent_requests_can_share_one_primary_covering_two_needs(self):
        shared = replace(BASE, windows=BASE.windows + (window("alpha\nbeta", 8),))
        goals = [demand("alpha"), demand("beta")]
        self.assertTrue(feasible(shared, goals, "joint"))
        self.assertFalse(feasible(replace(shared, room=7), goals, "joint"))

    def test_joint_plan_can_change_primary_but_not_split_its_answer(self):
        pool = (window("alpha", 7), window("alpha\nextra", 9), window("beta", 3))
        request = replace(BASE, windows=pool)
        goal = replace(demand("alpha"), other=frozenset({"beta"}))
        self.assertTrue(feasible(request, [goal], "joint"))
        self.assertFalse(feasible(replace(request, room=9), [goal], "joint"))
        self.assertFalse(feasible(request, [demand("alpha", "beta")], "joint"))
        self.assertFalse(feasible(request, [goal, demand("beta")], "joint"))
        self.assertFalse(feasible(request, [replace(goal, opposing={"beta"})], "joint"))

    def test_coverage_constraint_and_independent_blocks(self):
        goal = replace(demand("beta"), adjacent={"alpha"})
        self.assertFalse(feasible(BASE, [goal], "joint"))
        with_other = replace(BASE, independent=(("alpha", 5),))
        self.assertTrue(feasible(with_other, [goal], "joint"))
        self.assertFalse(feasible(with_other, [goal], "coverage"))
        self.assertFalse(feasible(replace(with_other, room=9), [goal], "joint"))

    def test_no_per_order_cherry_picking_and_no_regression_constraint(self):
        # A needs both requests, B and C can each pass one plus a private request.
        # A's claim conflicts with B on the left and C on the right.
        audit = JointBound()
        left = replace(BASE, query="left")
        right = replace(BASE, query="right")
        for group, a, b, row in [
            ("A", left, right, "alpha"),
            ("B", left, replace(BASE, query="only B"), "beta"),
            ("C", replace(BASE, query="only C"), right, "beta"),
        ]:
            for request in (a, b):
                audit.add(group, "unrelated", request, demand(row), group == "A")
        report = audit.report()
        self.assertEqual(report["joint_individual"], 3)
        self.assertEqual(report["joint_shared"], 2)
        self.assertEqual(report["joint_preserving"], 1)
        self.assertEqual(report["largest_component"], 3)

    def test_same_question_different_edition_can_select_different_quotes(self):
        audit = JointBound()
        question = replace(BASE, query="status")
        for _ in range(2):
            audit.add(1, "changed", question, demand("alpha"), True)
            audit.add(1, "changed", replace(question, edition="previous"), demand("beta"), True)
        self.assertEqual(audit.report()["joint_shared"], 1)

    def test_protects_a_clean_primary_that_already_lost_other_context(self):
        audit = JointBound()
        shared = replace(BASE, query="status")
        for _ in range(2):
            audit.add(1, "unrelated", shared, replace(demand("alpha"), other={"absent"}),
                      False, clean=True)
            audit.add(2, "unrelated", shared, demand("beta"), False)
        result = audit.report()
        self.assertEqual(result["joint_shared"], 1)
        self.assertEqual(result["joint_preserving"], 0)

    def test_compare_against_all_deterministic_choices(self):
        # Each request can cover alpha or beta. Exhaust the 8 possible mappings
        # for every labeling of a triangle of coupled two-view groups.
        requests = [replace(BASE, query=str(i)) for i in range(3)]
        for goals in product(("alpha", "beta"), repeat=6):
            audit = JointBound()
            for i in range(3):
                for j in range(2):
                    audit.add(i, "unrelated", requests[(i + j) % 3], demand(goals[2 * i + j]), False)
            optimum = max(sum(all(mapping[(i + j) % 3] == goals[2 * i + j] for j in range(2))
                              for i in range(3)) for mapping in product(("alpha", "beta"), repeat=3))
            self.assertEqual(audit.report()["joint_shared"], optimum)

    def test_missing_views_and_impossible_claims_fail_closed(self):
        audit = JointBound()
        audit.add(1, "unrelated", BASE, demand("alpha"), True)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            audit.report()
        audit.add(1, "unrelated", BASE, demand("beta"), True)
        with self.assertRaisesRegex(ValueError, "not feasible"):
            audit.report()
