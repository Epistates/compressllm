"""Dataset-free checks for project routing, abstention and source attribution."""
import json
import unittest
from collections import Counter, defaultdict
from itertools import combinations, product

from research.scripts.project_blind import score, trials
from research.scripts.project_pilot import ceilings, note, panel_keys, questions, routing
from research.scripts.project_route import Address, Read, Request, Source, clarify, linked, policies, retrieval


PROJECTS = ("red", "blue")
RULES = ("embargo", "audit")
TARGET = Address("red", "embargo")
OTHER = Address("blue", "audit")


class ProjectTests(unittest.TestCase):
    def test_revisit_and_transfer_use_different_reads(self):
        history = (Read(TARGET), Read(OTHER))
        for text, expected in (("Back to red, where were we?", {TARGET}),
                               ("And the same for red?", {Address("red", "audit")}),
                               ("And for red?", {TARGET, Address("red", "audit")})):
            options = policies(Request(text, history), PROJECTS, RULES)
            self.assertEqual(options["verify"], expected)

    def test_correction_can_replace_a_name_with_an_alias(self):
        request = Request("For red, audit, sorry, the brake?", (Read(TARGET, "brake"),))
        options = policies(request, PROJECTS, RULES)
        self.assertEqual(options["scoped"], {Address("red", "audit")})
        self.assertEqual(options["joint"], {TARGET})
        self.assertEqual(len(options["verify"]), 2)

    def test_ambiguous_correction_does_not_silently_replace_project(self):
        request = Request("For red, trace the embargo flagged by us, sorry, blue.")
        result = policies(request, PROJECTS, RULES)
        self.assertEqual(result["joint"], {Address("blue", "embargo")})
        self.assertEqual(result["verify"], {TARGET, Address("blue", "embargo")})

    def test_links_do_not_remove_unpaired_alternatives(self):
        options = frozenset(Address(*v) for v in product(PROJECTS, RULES))
        self.assertEqual(linked(options, "Embargo for red?"), options)
        edges = linked(options, "Embargo for red or audit on blue?")
        self.assertEqual(edges, {TARGET, OTHER})
        self.assertEqual(clarify(edges, lambda _: "unknown", 2), (None, ("project",)))

    def test_one_coordinate_then_the_other_if_needed(self):
        universe = tuple(Address(*v) for v in product(PROJECTS, RULES))
        for n in range(1, len(universe) + 1):
            for options in combinations(universe, n):
                for target in options:
                    for limit in range(3):
                        result, checks = clarify(options, lambda k: getattr(target, k), limit)
                        self.assertLessEqual(len(checks), limit)
                        self.assertEqual(len(set(checks)), len(checks))
                        surviving = [a for a in options if all(getattr(a, k) == getattr(target, k) for k in checks)]
                        self.assertEqual(result, target if len(surviving) == 1 else None)
                        if limit == 2:
                            self.assertEqual(result, target)

    def test_reference_bounds_do_not_count_trial_labels_as_input(self):
        scores, inputs = defaultdict(Counter), defaultdict(Counter)
        for _, projects, rules in panel_keys():
            list(routing(projects, rules, scores, inputs))
        bound = ceilings(inputs)["mixed"]
        self.assertEqual((bound["views"], bound["inputs"], bound["unanimous"]), (420, 305, 200))
        self.assertEqual(bound["min_checks"], 240)
        self.assertEqual(bound["one_check"], 400)
        self.assertEqual(scores["misbound/joint+2"]["wrong"], 20)
        self.assertEqual(scores["stale/checked+2"]["wrong"], 20)
        self.assertEqual(scores["paired/linked+1"]["correct"], 20)
        self.assertEqual(scores["paired/checked+1"]["abstain"], 20)

    def test_conservative_candidates_include_every_possible_fixture_target(self):
        for _, projects, rules in panel_keys():
            for mode, request, target in questions(projects, rules):
                options = policies(request, projects, rules)["verify"]
                self.assertIn(target, options, mode)
                self.assertEqual(options, policies(request, projects[::-1], rules[::-1])["verify"])


class SourceTests(unittest.TestCase):
    def test_foreign_workspace_and_recipient_order(self):
        for style in ("first", "last"):
            active = Source("red", "embargo", 1, 0, note("red", "blue", "Embargo.", style), "user")
            copy = Source("red", "embargo", 2, 0, note("blue", "red", "Embargo.", style), "user")
            other = Source("blue", "embargo", 1, 0, "Embargo.", "tool")
            echo = Source("red", "embargo", 3, 0, "Embargo confirmed.", "assistant")
            result = retrieval(TARGET, [active, copy, other, echo], PROJECTS)
            self.assertEqual(result["addressed"], [echo.key, active.key])
            self.assertEqual(result["veto"], [echo.key])
            self.assertEqual(result["nonassistant"], [active.key])
            self.assertIn(other.key, result["rule"])
            self.assertNotIn(other.key, result["workspace"])

    def test_role_like_prose_is_not_a_header(self):
        row = Source("red", "audit", 7, 0, "Notes — for red, copied to blue", "user")
        self.assertEqual(retrieval(Address("red", "audit"), [row], PROJECTS)["addressed"], [])


class BlindTests(unittest.TestCase):
    def test_one_prediction_must_cover_identical_inputs_with_opposite_labels(self):
        items = trials()
        self.assertEqual(len(items), 305)
        rows = []
        for key, (payload, counts) in items.items():
            self.assertEqual(set(payload), {"task", "choices", "request"})
            self.assertEqual(set(payload["request"]), {"question", "history"})
            indices = [i for i, a in enumerate(payload["choices"]) if Address(**a) in counts]
            rows.append(json.dumps(dict(id=key, indices=indices)))
        perfect = score(items, reversed(rows))
        self.assertEqual(perfect["exact_set"], 305)
        self.assertEqual(perfect["direct"]["correct"], 200)
        self.assertEqual(perfect["one_check"]["correct"], 400)
        self.assertEqual(perfect["two_checks"]["checks"], 240)
        self.assertEqual(perfect["two_checks"]["correct"], 420)

    def test_reject_invalid_indices_unknown_duplicate_or_incomplete_rows(self):
        key, item = next(iter(trials().items()))
        items = {key: item}
        valid = json.dumps(dict(id=key, indices=[0]))
        for indices in (None, "a", [], [True], [-1], [4], [0, 0], [0.0]):
            with self.assertRaises(ValueError):
                score(items, [json.dumps(dict(id=key, indices=indices))])
        for lines in ([], [valid, valid], [valid.replace(key, "unknown")]):
            with self.assertRaises(ValueError):
                score(items, lines)
