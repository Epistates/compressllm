"""Check the synthetic transition experiment without any model or dataset."""
import unittest
from dataclasses import replace
from itertools import combinations

from research.scripts import transition as t


class TransitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = tuple(t.examples())
        cls.jobs, cls.slots = t.schedule(cls.panel)

    def test_blind_plan_and_equal_inputs(self):
        self.assertEqual(t.fingerprint(self.panel, self.jobs, self.slots), t.STAMP)
        self.assertEqual((len(self.panel), len(self.jobs)), (40, 400))
        erased = [replace(x, expected=(), kind="hidden") for x in self.panel]
        self.assertEqual(t.schedule(erased), (self.jobs, self.slots))
        for i in range(len(self.panel)):
            for j in range(4):
                pair = self.jobs[self.slots[i, "direct", j]]
                single = self.jobs[self.slots[i, "delta", j]]
                self.assertEqual(pair["messages"][1], single["messages"][1])

    def test_minimal_separation_and_missing_data(self):
        self.assertEqual(t.coverage(), {"1": [3]*4, "2": [6, 6, 7, 7, 6, 6], "3": [9]*4, "4": [9]})
        for edit in t.EDITS:
            for indices in combinations(range(4), 3):
                probes = {i: t.signature(edit)[i] for i in indices}
                self.assertEqual(t.compatible(probes), (edit,))
        self.assertEqual(t.compatible({0: None}), t.EDITS)
        self.assertIsNone(t.consensus((), (0, 0)))
        self.assertFalse(t.compatible(dict(enumerate(["rule"] * 4))))

    def test_only_discriminating_states_can_reorient(self):
        for proposal in t.EDITS:
            if not isinstance(proposal, tuple) or proposal[1] == proposal[2]:
                self.assertEqual(t.check(proposal, {}), ((proposal,), ()))
                continue
            inverse = (1 - proposal[0], *proposal[1:])
            deltas = dict(enumerate(t.signature(inverse)))
            choices, probes = t.check(proposal, deltas)
            self.assertEqual(choices, (inverse,))
            self.assertEqual(len(probes), 2)
            choices, _ = t.check(proposal, deltas | {probes[0]: None})
            for j, prior in enumerate(t.STATES):
                expected = None if j in probes else prior
                self.assertEqual(t.consensus(choices, prior), expected)

    def test_unresolved_direction_can_be_disambiguated_by_an_overwrite(self):
        relation = ((0, 0, 1), (1, 0, 1))
        # Both assignments fit this snapshot but divergent later edits must remain unresolved.
        self.assertEqual(t.consensus(relation, (0, 0)), (0, 0))
        self.assertIsNone(t.follow(relation, (0, 0), 1))
        self.assertIsNone(t.consensus(relation, (0, 1)))
        self.assertEqual(t.follow(relation, (0, 1), 1), (0, 0))
        self.assertIsNone(t.follow((), (0, 1), 0))

    def test_live_and_one_time_edits_need_later_observations(self):
        design = t.design()
        self.assertEqual((design["behaviors"], design["immediate"]), (13, 9))
        self.assertEqual(design["sizes"], {
            1: dict(best=5, complete=0, total=8),
            2: dict(best=11, complete=0, total=28),
            3: dict(best=13, complete=24, total=56),
        })
        # Reconstruct the exhibited design from the independent fixture tables.
        signatures = set()
        for case in self.panel:
            for live in (False, True):
                observations = []
                for prior, name in design["example"]:
                    j, field = t.STATES.index(prior), t.FIELDS.index(name)
                    initial = t.STATES[case.expected[j]]
                    later = (t.reference(case, j, field) if live
                             else t.overwrite(initial, field, 1 - prior[field]))
                    observations.append((initial, later))
                signatures.add(tuple(observations))
        self.assertEqual(len(signatures), 13)

    def test_reference_outputs_and_unseen_prior(self):
        replies = {}
        for i, case in enumerate(self.panel):
            truth, = [e for e in t.EDITS if tuple(t.STATES.index(t.apply(e, s)) for s in t.STATES)
                      == case.expected]
            for j, index in enumerate(case.expected):
                x, y = t.STATES[index]
                replies[self.slots[i, "direct", j]] = dict(recipient=case.names[x], rule=t.RULES[y])
                replies[self.slots[i, "delta", j]] = dict(change=t.signature(truth)[j])
            for mode in ("letters", "reverse"):
                key, codes = self.slots[i, mode]
                code, = [k for k, value in codes.items() if t.d.options(case.names)[value] == truth]
                replies[key] = {"m1": code}
        audit = t.audit(self.panel, self.jobs, self.slots, replies, len)
        self.assertEqual(audit["reverse_checks"], dict(kept=16, reversed=0, unresolved=0))
        perfect = audit["future"]["perfect_snapshot"]
        self.assertEqual((perfect["correct"], perfect["stable"], perfect["satisfied_link"]), (256, 96, 0))
        for arm, row in audit["future"].items():
            if not arm.endswith("_snapshot"):
                self.assertEqual((row["correct"], row["stable"], row["satisfied_link"]), (320, 160, 32))
        metrics = t.score(self.panel, self.jobs, self.slots, replies, len)["results"]
        for row in metrics.values():
            self.assertEqual((row["complete"], row["inverse_pairs"]), (40, 8))
            self.assertEqual((row["changed"], row["satisfied"], row["rejected"]), (64, 64, 32))
        self.assertEqual(metrics["three"]["calls"], 120)
        self.assertEqual(metrics["reverse_checked"]["calls"], 72)
        for j in range(4):
            for bad in (None, {"change": []}, {"change": "UNKNOWN"}, {"change": "rule"}):
                damaged = replies | {self.slots[0, "delta", j]: bad}
                inputs = t.read(self.panel[0].names, 0, self.slots, self.jobs, damaged)
                value = t.predictions(*inputs)["unseen"][j]
                self.assertEqual(value, t.STATES[self.panel[0].expected[j]])


if __name__ == "__main__":
    unittest.main()
