"""Checks for independent executions and intact competing interpretations."""
import json
import unittest
from dataclasses import replace
from itertools import product

from research.scripts.lifetime_state import State
from research.scripts import occurrence_order as order, occurrence_trace as e


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = tuple(e.direction.transfer_panel())
        cls.stamp, cls.parent, cls.jobs, cls.slots = e.plan(cls.cases)

    def test_frozen_requests_use_only_independent_observations(self):
        self.assertEqual(self.stamp, e.STAMP)
        self.assertEqual((len(self.parent[0]), len(self.jobs)), (286, 288))
        records = {}
        for i, c in enumerate(self.cases):
            if not c.tests:
                self.assertFalse(any(k[0] == i for k in self.slots))
                continue
            test = e.probe(c.tests)
            self.assertNotIn(test[0], [prior for prior, _ in c.tests])
            records[i] = e.record(c.names, test, e.o.expected(c, test))
            self.assertEqual(self.jobs[self.slots[i, "proxy"]], e.l.direct(c.names, c.message, *test))
            for j, question in enumerate(c.tests):
                body = json.loads(self.jobs[self.slots[i, j]]["messages"][1]["content"])
                self.assertEqual(body.pop("record"), records[i])
                direct = e.l.direct(c.names, c.message, *question)
                self.assertEqual(body, json.loads(direct["messages"][1]["content"]))
        erased = [replace(c, status=None, kind=None, edit=None) for c in self.cases]
        self.assertEqual(e.schedule(erased, records), (self.jobs, self.slots))
        with self.assertRaises(ValueError):
            e.probe([((0, 0), 0)] * 3)

    def test_record_position_is_the_only_change(self):
        stamp, _, jobs, refs = order.plan(self.cases)
        self.assertEqual(stamp, order.STAMP)
        self.assertEqual(len(jobs), 216)
        for slot, key in refs.items():
            old = self.jobs[self.slots[slot]]
            moved = jobs[key]
            self.assertEqual(old["messages"][0], moved["messages"][0])
            self.assertEqual(old["schema"], moved["schema"])
            one, two = [json.loads(j["messages"][1]["content"]) for j in (old, moved)]
            self.assertEqual(one, two)
            self.assertEqual(list(two), ["record", *(k for k in one if k != "record")])

    def test_closed_world_never_loses_truth(self):
        self.assertEqual((len(e.PROGRAMS), len(e.MAPPINGS)), (13, 9))
        tests = list(product(e.l.t.STATES, range(2)))
        for prior, field in tests:
            for edit, live in e.PROGRAMS:
                c = e.l.Case((), "", (), edit, live)
                trace = e.l.truth(c, prior, field)
                for length in (0, 1, 2):
                    kept = e.restrict(e.PROGRAMS, (prior, field), trace[:length])
                    self.assertIn((edit, live), kept)
                    for test, prediction in zip(tests, e.answers(kept, tests), strict=True):
                        for actual, expected in zip(prediction, e.l.truth(c, *test), strict=True):
                            self.assertIn(actual, (None, expected))

    def test_same_value_hides_live_rule_and_rejection(self):
        test = (0, 0), 0
        once, live, rejected = ((1, 0, 1), False), ((1, 0, 1), True), ("ignore", False)
        candidates = {once, live, rejected}
        initial = e.restrict(candidates, test, ((0, 0),))
        self.assertEqual(initial, candidates)
        self.assertEqual(e.answers(initial, [test]), [((0, 0), None)])
        self.assertEqual(e.restrict(initial, test, ((0, 0), (1, 1))), {live})
        self.assertEqual(e.restrict(initial, test, ((0, 0), (1, 0))), {once, rejected})
        empty = e.restrict(initial, test, ((1, 1),))
        self.assertEqual(e.answers(empty, [test]), [(None, None)])
        self.assertEqual(e.resolve(empty, "live", "rule", [1, 2], 3), (set(), []))

    def test_unresolved_layout_cannot_donate_one_branch(self):
        # Forward: opposite, opposite. Reverse: unknown, either.
        parts = [[dict(policy=a), dict(policy=b), dict(decision=code)]
                 for a, b, code in (("C", "C", "B"), ("A", "D", "C"))]
        self.assertEqual(e.readings(parts, "recipient"), (set(), "live"))
        parts[0][0] = dict(policy="A")
        parts[1][2] = None
        self.assertEqual(e.readings(parts, "recipient"), (set(), None))

    def test_same_branch_update_distinguishes_or_erases_dependency(self):
        # A write of the same value erases one dependency but need not expose the other.
        for pair in e.l.t.STATES:
            for field in (0, 1):
                states = {State(pair, target) for target in (None, 0, 1)}
                same = e.advance(states, field, pair[field], pair)
                self.assertEqual(same, {State(pair, None), State(pair, 1-field)})
                value = 1-pair[field]
                either = e.advance(states, field, value)
                self.assertEqual(len(either), 2)
                for state in either:
                    self.assertEqual(e.advance(states, field, value, state.pair), {state})
                conflict = e.advance(states, field, value, pair)
                self.assertFalse(conflict)
                self.assertFalse(e.advance(conflict, field, value))

    def test_continuation_uses_all_thirteen_programs_and_all_literal_writes(self):
        rows = e.continuation()
        for name, row in rows.items():
            self.assertEqual(row["histories"], len(e.PROGRAMS) * 4 * 2)
            self.assertEqual(row["excluded"], 0)
            self.assertEqual(row["correct"] + row["unknown"], 416)
            self.assertEqual(row["unknown"], 0 if name == "change_observed" else 80)

    def test_scoring_with_no_valid_model_response_does_not_grant_authority(self):
        jobs, index, refs = self.parent
        report = e.score(self.cases, (jobs, index, refs, dict.fromkeys(jobs)),
                         (self.jobs, self.slots, dict.fromkeys(self.jobs)), len)["results"]
        self.assertEqual(report["intact"]["unsupported"], 0)
        for name in ("reopen", "reopen_trace", "intact", "generated_adaptive"):
            self.assertEqual(report[name]["unknown"], 216)
        self.assertEqual(report["recipient_adaptive"]["final"], report["recipient_only"]["final"])
        self.assertEqual(report["recipient_adaptive"]["wrong"], 0)
        self.assertEqual(report["reopen_trace"]["records"], 216)
        self.assertEqual(report["intact_trace"]["records"], 72)

    def test_charge_only_requested_reads_even_if_invalid(self):
        test = (0, 0), 0
        kept = e.restrict(e.MAPPINGS, test, ((0, 0), (1, 0)))
        self.assertEqual(e.resolve(kept, "rejected", None, [1, 2], 3), ({("ignore", False)}, [1, 2]))
        self.assertEqual(e.resolve(kept, None, None, [1, 2], 3), (kept, [1, 2, 3]))
        self.assertEqual(e.resolve(kept, "once", "rule", [1, 2], 3), ({((1, 0, 1), False)}, [1, 2, 3]))
        self.assertEqual(e.resolve({("ignore", False)}, None, None, [1, 2], 3), ({("ignore", False)}, []))


if __name__ == "__main__":
    unittest.main()
