"""Exercise source linking, unresolved cycles and scoring without inference."""
import json
import inspect
import unittest
from dataclasses import replace
from itertools import product

from research.scripts import occurrence as o, occurrence_direction as direction, occurrence_links as links
from research.scripts import occurrence_policy as policy


def ideal(cases, slots):
    answers = {}
    for i, c in enumerate(cases):
        labels = []
        for j, person in enumerate(o.PEOPLE):
            phrase, = [s for s in c.message.split(". ") if person in s]
            label = "opposite" if "opposite" in phrase else o.l.RULES[c.edit[1] ^ j]
            labels.append(label)
            for arm in ("focused", "local"):
                k = slots[i, arm, j]
                if answers.setdefault(k, dict(threshold=label))["threshold"] != label:
                    raise AssertionError("an identical source request has conflicting labels")
        if c.message.index(o.PEOPLE[0]) > c.message.index(o.PEOPLE[1]):
            labels.reverse()
        target = "rejected" if c.status == "rejected" else o.l.t.FIELDS[c.edit[0]]
        answers[slots[i, "joint"]] = dict(target=target, timing="live" if c.status == "live" else "once",
                                           first=labels[0], second=labels[1])
        for j, test in enumerate(c.tests):
            (p, r), (q, s) = o.expected(c, test)
            answers[slots[i, "direct", j]] = dict(first_recipient=o.PEOPLE[p], first_rule=o.l.RULES[r],
                                                  recipient=o.PEOPLE[q], rule=o.l.RULES[s])
    return answers


class OccurrenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = tuple(o.panel())
        cls.jobs, cls.slots = o.schedule(cls.cases)
        cls.answers = ideal(cls.cases, cls.slots)

    def test_blind_manifest(self):
        self.assertEqual(o.fingerprint(self.cases, self.jobs, self.slots), o.STAMP)
        self.assertEqual((len(self.cases), len(self.jobs)), (76, 456))
        erased = [replace(c, edit=None, status=None, kind=None) for c in self.cases]
        self.assertEqual(o.schedule(erased), (self.jobs, self.slots))

    def test_swapping_preserves_links_and_local_inputs(self):
        for i, c in enumerate(self.cases):
            other = self.cases[i ^ 1]
            self.assertEqual((c.edit, c.tests, c.status), (other.edit, other.tests, other.status))
            self.assertNotEqual(c.message, other.message)
            anchors = o.locate(o.PEOPLE, c.message)
            for j, (start, end, left, right) in enumerate(anchors):
                self.assertEqual(c.message[start:end], o.PEOPLE[j])
                key = self.slots[i, "local", j]
                self.assertEqual(key, self.slots[i ^ 1, "local", j])
                self.assertNotEqual(self.slots[i, "focused", j], self.slots[i ^ 1, "focused", j])
                body = json.loads(self.jobs[key]["messages"][1]["content"])
                self.assertEqual(body, dict(person=o.PEOPLE[j], text=c.message[left:right].strip()))

    def test_ambiguous_occurrences_and_labels(self):
        for message in ("Vera then Hugo.", "Vera. Vera. Hugo.", "Hugo.", "Vera. Hugos."):
            self.assertIsNone(o.locate(o.PEOPLE, message))
        for a, b in product(o.LABELS, repeat=2):
            answer = o.resolve((a, b))
            if a == b or "unknown" in (a, b):
                self.assertIsNone(answer)
            else:
                self.assertIn(answer, (0, 1))
                self.assertEqual(o.resolve((b, a)), 1-answer)

    def test_ideal_reader(self):
        report = o.score(self.cases, self.jobs, self.slots, self.answers, len)
        for arm, results in report["results"].items():
            row, pairs = results["metrics"], results["pairs"]
            self.assertEqual((row["initial"], row["final"], row["complete"]), (216, 216, 72))
            self.assertEqual((pairs["explicit"], pairs["relative"], pairs["rejected"]), (8, 16, 12))
            self.assertEqual((row["unsupported"], row["false_allow"], pairs["changed"]), (0, 0, 0))
            if arm != "direct":
                self.assertEqual((row["mapping"], row["unresolved"]), (72, 0))
        self.assertEqual(report["results"]["local"]["metrics"]["distinct"], 84)

    def test_one_sided_evidence_and_rejection(self):
        for i, c in enumerate(self.cases):
            damaged = self.answers | {self.slots[i, "local", 0]: None}
            bit, program = o.read(c, i, "local", self.slots, damaged)
            self.assertIsNone(bit)
            self.assertEqual(program, ("ignore", False) if c.status == "rejected" else None)
            damaged = self.answers | {self.slots[i, "joint"]: None}
            for arm in o.READERS:
                self.assertIsNone(o.read(c, i, arm, self.slots, damaged)[1])


class LinkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups = links.panels()
        cls.jobs, cls.slots = links.schedule(cls.groups)

    def test_frozen_and_blind(self):
        self.assertEqual(links.fingerprint(self.groups, self.jobs, self.slots), links.STAMP)
        self.assertEqual(len(self.jobs), 488)
        erased = {g: [replace(c, edit=None, status=None, kind=None) for c in cases]
                  for g, cases in self.groups.items()}
        self.assertEqual(links.schedule(erased), (self.jobs, self.slots))
        for group in ("fresh", "development"):
            for i, c in enumerate(self.groups[group]):
                other = self.groups[group][i ^ 1]
                self.assertEqual((c.edit, c.status, c.tests), (other.edit, other.status, other.tests))
                for order, j in product(range(2), range(3)):
                    self.assertEqual(self.slots[group, i, order, j], self.slots[group, i ^ 1, order, j])

    def test_single_separator_and_offsets(self):
        people = ("Omar", "Leah")
        text = "Approved. For Leah use both, otherwise send to Omar. Decide once."
        spans, rest = links.partitions(people, text)
        self.assertEqual([text[i:j].strip() for i, j in spans], ["otherwise send to Omar.", "For Leah use both"])
        self.assertEqual(rest, "Approved. Decide once.")
        for invalid in ("Omar and Leah.", "Omar, use both, Leah.", "Try, Omar or Leah.", "Omar, Omar or Leah."):
            self.assertIsNone(links.partitions(people, invalid))

    def test_control_does_not_create_an_assignment(self):
        decision = dict(decision="B")
        left = dict(policy="A", target="recipient")
        other = dict(policy="C", target="recipient")
        self.assertEqual(links.interpret((left, other, decision), 0)[2], ((0, 0, 1), True))
        for pair in ((left, left), (left, None), (other, other), (left, other | {"target": "rule"}),
                     (left, other | {"policy": "D"})):
            self.assertIsNone(links.interpret((*pair, decision), 0)[2])
        self.assertIsNone(links.interpret((left, other, None), 0)[2])
        self.assertEqual(links.interpret((None, None, dict(decision="C")), 0)[2], ("ignore", False))

    def test_shared_request_has_consistent_reference_label(self):
        replies = {}
        for (group, i, mode, j), key in self.slots.items():
            c = self.groups[group][i]
            if mode == "direct":
                (p, r), (q, s) = o.expected(c, c.tests[j])
                answer = dict(first_recipient=c.names[p], first_rule=o.l.RULES[r],
                              recipient=c.names[q], rule=o.l.RULES[s])
            elif j == 2:
                codes = links.choices(links.STATUS, mode)
                answer = dict(decision=next(k for k in codes if codes[k] == c.status))
            else:
                text = json.loads(self.jobs[key]["messages"][1]["content"])["source"]
                self.assertIn(c.names[j], text)
                self.assertNotIn(c.names[1-j], text)
                policy = o.l.RULES[c.edit[1] ^ j]
                target = o.l.t.FIELDS[c.edit[0]]
                if any(word in text for word in ("opposite", "remaining", "complementary", "otherwise")):
                    policy = "opposite"
                if text.startswith("No policy"):
                    policy, target = "unknown", "unknown"
                codes = links.choices(links.POLICY, mode)
                answer = dict(policy=next(k for k in codes if codes[k] == policy), target=target)
            self.assertEqual(answer, replies.setdefault(key, answer))
        results = links.score(self.groups, self.jobs, self.slots, replies, len)["results"]
        for group, result in results.items():
            self.assertEqual(result["missed"], [])
            if group in ("development", "fresh"):
                self.assertEqual(result["pairs"], dict(explicit=8, relative=16, rejected=12))
                for row in result["rows"]:
                    self.assertEqual((row["initial"], row["final"], row["unsupported"]), (216, 216, 0))

        jobs, slots = direction.schedule(self.groups)
        self.assertEqual(direction.fingerprint(self.groups, jobs, slots), direction.STAMP)
        self.assertEqual(len(jobs), 108)
        shared = {}
        for (group, i), key in slots.items():
            case = self.groups[group][i]
            answer = dict(target=o.l.t.FIELDS[case.edit[0]])
            self.assertEqual(shared.setdefault(key, answer), answer)
            spans, _ = links.partitions(case.names, case.message)
            self.assertEqual(json.loads(jobs[key]["messages"][1]["content"]),
                             [case.message[a:b].strip() for a, b in sorted(spans)])
        base = self.jobs, self.slots, replies
        extra = jobs, slots, shared
        report = direction.evaluate(self.groups, base, extra, len)
        for group, result in report["results"].items():
            self.assertEqual(result["stable"], results[group]["stable"])
            for row in result["rows"]:
                self.assertEqual(row["unsupported"], 0)
                self.assertGreater(row["tokens"], results[group]["rows"][0]["tokens"])

    def test_direction_never_supplies_missing_evidence(self):
        parts = [dict(policy="A", target="recipient"), dict(policy="B", target="rule"), dict(decision="A")]
        self.assertIsNone(links.interpret(parts, 0)[2])
        self.assertEqual(direction.combine(parts, 0, "rule")[2], ((1, 0, 1), False))
        self.assertIsNone(direction.combine(parts, 0, None)[2])
        self.assertIsNone(direction.combine([None, *parts[1:]], 0, "rule")[2])
        self.assertIsNone(direction.combine(parts[:2]+[None], 0, "rule")[2])

    def test_transfer_is_separate_and_reverses_only_the_branches(self):
        cases = tuple(direction.transfer_panel())
        groups = {"fresh": cases}
        jobs, index = links.schedule(groups)
        extra, refs = direction.schedule(groups)
        stamp = o.d.key([links.fingerprint(groups, jobs, index),
                         [o.d.key(o.payload(j)) for j in extra.values()], list(refs.items()),
                         inspect.getsource(direction.combine), inspect.getsource(direction.evaluate)])
        self.assertEqual(stamp, direction.TRANSFER)
        self.assertEqual((len(cases), len(jobs | extra)), (84, 286))
        self.assertFalse(jobs.keys() & self.jobs.keys())
        self.assertFalse(extra.keys() & direction.schedule(self.groups)[0].keys())
        self.assertEqual(sum(bool(c.tests) for c in cases), 72)
        for i, c in enumerate(cases):
            for order, j in product(range(2), range(3)):
                self.assertEqual(index["fresh", i, order, j], index["fresh", i ^ 1, order, j])
            spans, decision = links.partitions(c.names, c.message)
            first, second = sorted(spans)
            self.assertEqual(decision, c.message[first[1]:second[0]].strip())
            self.assertNotIn(decision, extra[refs["fresh", i]]["messages"][1]["content"])

    def test_identity_is_kept_outside_the_masked_request(self):
        groups = self.groups | {"transfer": tuple(direction.transfer_panel())}
        jobs, slots = policy.schedule(groups)
        self.assertEqual(policy.fingerprint(groups, jobs, slots), policy.STAMP)
        self.assertEqual(len(jobs), 360)
        for (g, i, j, view, order), key in slots.items():
            case = groups[g][i]
            body = jobs[key]["messages"][1]["content"]
            if view == "masked":
                original = jobs[slots[g, i, j, "named", order]]["messages"][1]["content"]
                self.assertEqual(body, original.replace(case.names[j], "Person"))
                self.assertTrue(all(person not in body for person in case.names))
            if case.tests:
                self.assertEqual(slots[g, i ^ 1, j, view, order], key)

    def test_policy_ablation_reuses_decisions_and_directions(self):
        groups = {"development": self.groups["development"]}
        jobs, slots = policy.schedule(groups)
        base, index = links.schedule(groups)
        extra, refs = direction.schedule(groups)
        original, labels = {}, {}
        for i, case in enumerate(groups["development"]):
            original[refs["development", i]] = dict(target=o.l.t.FIELDS[case.edit[0]])
            for order in range(2):
                codes = links.choices(links.STATUS, order)
                decision, = [k for k in codes if codes[k] == case.status]
                original[index["development", i, order, 2]] = dict(decision=decision)
                for view, j in product(policy.VIEWS, range(2)):
                    k = slots["development", i, j, view, order]
                    clause = jobs[k]["messages"][1]["content"]
                    label = "opposite" if "opposite" in clause else o.l.RULES[case.edit[1] ^ j]
                    self.assertEqual(labels.setdefault(k, dict(policy=label)), dict(policy=label))
        parent = {k: v for k, v in (base | extra).items() if k in original}, original, []
        result = policy.score(groups, parent, jobs, slots, labels, len)["results"]["development"]
        for view in policy.VIEWS:
            self.assertEqual(result[view]["stable"], 72)
            for row in result[view]["rows"]:
                self.assertEqual((row["final"], row["unsupported"]), (216, 0))

    def test_mixing_labels_can_manufacture_an_anchor(self):
        readings = (("opposite", "opposite"), ("unknown", "either"))
        self.assertIsNone(policy.agreement(readings, mix=False))
        self.assertEqual(policy.agreement(readings, mix=True), 1)
        for values in (readings, readings[::-1]):
            self.assertIsNone(policy.agreement(values, mix=False))
        self.assertIsNone(policy.agreement((("both", "either"), ("either", "both")), mix=False))
        self.assertEqual(policy.agreement((("opposite", "either"), ("both", "both")), mix=False), 1)


if __name__ == "__main__":
    unittest.main()
