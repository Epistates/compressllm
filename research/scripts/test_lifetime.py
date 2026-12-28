"""Offline tests of lifetime interpretation, counterbalancing and scoring."""
import json
import unittest
from collections import Counter
from dataclasses import replace
from itertools import product

from research.scripts import lifetime as l, lifetime_clauses as clauses, lifetime_state as memory


def ideal(cases, slots):
    replies = {}
    for (i, arm, j), key in slots.items():
        c = cases[i]
        if arm == "direct":
            first, last = l.truth(c, *c.tests[j])
            reply = dict(first_recipient=c.names[first[0]], first_rule=l.RULES[first[1]],
                         recipient=c.names[last[0]], rule=l.RULES[last[1]])
        else:
            _, codes, times = l.options(c.names, arm == "split", j)
            target = (c.edit, False if times else c.live)
            letter, = [k for k, entry in codes.items() if entry == target]
            reply = dict(edit=letter)
            if times:
                timing, = [k for k, live in times.items() if live == c.live]
                reply["timing"] = timing
        replies[key] = reply
    return replies


class LifetimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = tuple(l.panel())
        cls.jobs, cls.slots = l.schedule(cls.cases)
        cls.replies = ideal(cls.cases, cls.slots)

    def test_blinding_and_request_manifest(self):
        self.assertEqual(l.fingerprint(self.cases, self.jobs, self.slots), l.STAMP)
        self.assertEqual((len(self.cases), len(self.jobs), len(self.slots)), (52, 572, 572))
        hidden = [replace(c, edit=None, live=None) for c in self.cases]
        self.assertEqual(l.schedule(hidden), (self.jobs, self.slots))
        for (i, arm, _), key in self.slots.items():
            body = json.loads(self.jobs[key]["messages"][1]["content"])
            self.assertEqual(body["instruction"], self.cases[i].message)
            if arm != "direct":
                self.assertFalse({"later", "start"} & body.keys())

    def test_positions(self):
        for layout in l.LAYOUTS:
            letters = Counter(self.replies[self.slots[i, "joint", layout]]["edit"]
                              for i in range(len(self.cases)))
            self.assertEqual(letters, dict.fromkeys("ABCDEFGHIJKLM", 4))
        for i, c in enumerate(self.cases):
            split = [self.replies[self.slots[i, "split", j]] for j in l.LAYOUTS]
            self.assertEqual(Counter(a["timing"] for a in split), {"X": 2, "Y": 2})
            for j in (0, 2):
                self.assertEqual(ord(split[j]["edit"]) + ord(split[j+1]["edit"]), ord("A") + ord("I"))

    def test_distinguishing_triples_and_replacements(self):
        triples = {c.tests for c in self.cases}
        self.assertEqual(len(triples), 4)
        for triple in triples:
            outcomes = {tuple(l.truth(c, *test) for test in triple) for c in self.cases}
            self.assertEqual(len(outcomes), 13)
        for i, c in enumerate(self.cases):
            for prior, field in product(l.t.STATES, range(2)):
                first, last = l.truth(c, prior, field)
                self.assertEqual(l.execute((c.edit, c.live), prior, field), (first, last))
                self.assertEqual(last[field], 1-prior[field])
                if c.live:
                    twin = self.cases[i-1]
                    self.assertEqual((twin.edit, twin.live, twin.tests), (c.edit, False, c.tests))
                    early, late = l.truth(twin, prior, field)
                    self.assertEqual(early, first)
                    self.assertEqual(late == last, field == c.edit[0])

    def test_perfect_reader_has_identical_behavior_in_all_layouts(self):
        report = l.score(self.cases, self.jobs, self.slots, self.replies, len)
        for arm, rows in report["results"].items():
            for row in rows:
                self.assertEqual((row["initial"], row["final"], row["complete"], row["twins"]),
                                 (156, 156, 52, 16))
                self.assertEqual((row["once"], row["live"], row["false_allow"]), (24, 24, 0))
                self.assertEqual(row["calls"], 156 if arm == "direct" else 52)
            stable = report["across_layouts"][arm]
            self.assertEqual((stable["complete"], stable["twins"]), (52, 16))

    def test_wrong_timing_and_invalid_answers_do_not_disappear(self):
        k = self.slots[0, "split", 1]
        bad = self.replies | {k: self.replies[k] | {"timing": "Y"},
                              self.slots[2, "joint", 0]: {"edit": []},
                              self.slots[3, "direct", 0]: None}
        report = l.score(self.cases, self.jobs, self.slots, bad, len)
        split = report["results"]["split"][1]
        self.assertEqual((split["initial"], split["final"], split["timing_only"]), (156, 155, 1))
        self.assertEqual(report["across_layouts"]["split"], dict(complete=51, twins=15, varied=1))
        self.assertEqual(report["results"]["joint"][0]["invalid"], 3)
        self.assertEqual(report["results"]["direct"][0]["invalid"], 1)

    def test_state_is_closed_under_arbitrary_literal_replacements(self):
        self.assertEqual(memory.distinguish(), dict(openings=52, reachable=12, immediate=4, distinct=12))
        for c, prior in product(self.cases, l.t.STATES):
            state = memory.materialize((c.edit, c.live), prior)
            for field, bit in product(range(2), repeat=2):
                # Reference retains the source mapping, including the branch currently unused.
                expected = list(l.t.apply(c.edit, prior))
                expected[field] = bit
                if c.live and c.edit[0] != field:
                    expected[c.edit[0]] = c.edit[1+bit]
                    target = c.edit[0]
                else:
                    target = None
                self.assertEqual(state.replace(field, bit), memory.State(tuple(expected), target))

    def test_same_value_overwrite_removes_the_dependency(self):
        state = memory.State((0, 0), 0)
        self.assertEqual(state.replace(1, 1).pair, (1, 1))
        self.assertEqual(state.replace(0, 0).replace(1, 1).pair, (0, 1))

    def test_correct_current_values_can_hide_a_missed_link(self):
        programs = [(c.edit, False) for c in self.cases]
        row = memory.compare(self.cases, programs)
        self.assertEqual((row["hidden"], row["snapshot"], row["snapshot_false"]), (24, 132, 6))
        self.assertEqual(row["anchored"], row["snapshot"])
        audit = memory.audit(self.cases, self.jobs, self.slots, self.replies)
        for rows in audit["results"].values():
            for perfect in rows:
                self.assertEqual((perfect["anchored"], perfect["hidden"], perfect["correct_target"]),
                                 (156, 0, 52))

    def test_clause_comparison_is_blind_and_holds_timing_fixed(self):
        jobs, slots = clauses.schedule(self.cases)
        self.assertEqual(clauses.fingerprint(self.cases, jobs, slots), clauses.STAMP)
        hidden = [replace(c, edit=None, live=None, tests=()) for c in self.cases]
        self.assertEqual(clauses.schedule(hidden), (jobs, slots))
        self.assertEqual((len(jobs), len(slots)), (144, 272))
        answers = {}
        for (i, mode, order), key in slots.items():
            c = self.cases[i]
            mapping, timing = clauses.clauses(c.names, c.message)
            self.assertEqual(bool(timing), l.conditional(c.edit))
            if c.live:
                self.assertEqual(mapping, clauses.clauses(c.names, self.cases[i-1].message)[0])
            field = "timing" if mode == "timing" else "edit"
            ideal_value = self.replies[self.slots[i, "split", 3*order]][field]
            self.assertEqual(answers.setdefault(key, {field: ideal_value}), {field: ideal_value})
        report = clauses.score(self.cases, jobs, slots, answers, len)
        coverage = clauses.coverage(self.cases, self.replies, answers)
        for row in coverage.values():
            self.assertEqual(row, dict(instructions=52, independent=16, shared=16, missing=[]))
        # Different layouts can cover each member while no single layout covers the pair.
        sparse = dict.fromkeys(self.replies)
        for i in (0, 1):
            key = self.slots[i, "joint", i]
            sparse[key] = self.replies[key]
        partial = clauses.coverage(self.cases, sparse, dict.fromkeys(answers))["combined"]
        self.assertEqual((partial["instructions"], partial["independent"], partial["shared"]), (2, 1, 0))
        for mode, row in report.items():
            self.assertEqual((row["complete"], row["twins"]), (52, 16))
            for layout in row["layouts"]:
                self.assertEqual((layout["effect"], layout["timing"], layout["final"]), (52, 32, 156))
                self.assertEqual(layout["calls"], 84)
                self.assertEqual(layout["distinct"], 56 if mode == "full" else 40)


if __name__ == "__main__":
    unittest.main()
