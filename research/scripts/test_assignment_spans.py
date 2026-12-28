"""Offline contract and scoring checks for the source span experiment."""
import inspect
import json
import unittest
from collections import Counter
from dataclasses import replace

from research.scripts import assignment_names as names, assignment_spans as a


def perfect(cases, slots):
    replies = {}
    for (i, arm, j), key in slots.items():
        c = cases[i]
        target = a.l.t.FIELDS[c.edit[0]]
        timing = "live" if c.live else "once"
        if arm == "direct":
            (p, r), (q, s) = a.l.truth(c, *c.tests[j])
            answer = dict(first_recipient=c.names[p], first_rule=a.l.RULES[r],
                          recipient=c.names[q], rule=a.l.RULES[s])
        elif arm == "menu":
            _, codes, times = a.l.options(c.names, True, j*3)
            effect, = [k for k, (edit, _) in codes.items() if edit == c.edit]
            time, = [k for k, live in times.items() if live == c.live]
            answer = dict(edit=effect, timing=time)
        elif arm == "field":
            answer = dict(target=target, timing=timing)
        else:
            first, second = a.letters(j)
            if c.names in a.NAMES:
                position = 0 if c.message.startswith(("Designate", "Set")) else 1
                other = position
            else:
                position = int(c.message.startswith("Do this"))
                other = 1-position
            answer = dict(first=first[position], second=second[other], timing=timing)
        replies[key] = answer
    return replies


class AssignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = tuple(a.panel())
        cls.jobs, cls.slots = a.schedule(cls.cases)
        cls.replies = perfect(cls.cases, cls.slots)

    def test_manifest_and_blinding(self):
        self.assertEqual(a.fingerprint(self.cases, self.jobs, self.slots), a.STAMP)
        self.assertEqual((len(self.cases), len(self.jobs), len(self.slots)), (32, 288, 288))
        blind = [replace(c, edit=None, live=None) for c in self.cases]
        self.assertEqual(a.schedule(blind), (self.jobs, self.slots))
        for (i, arm, _), key in self.slots.items():
            body = json.loads(self.jobs[key]["messages"][1]["content"])
            if arm != "direct":
                self.assertFalse({"start", "later"} & body.keys())
            if arm in ("spans", "field"):
                text = body["instruction"]
                for code in "ABCD":
                    text = text.replace(f"[{code} ", "")
                self.assertEqual(text.replace("]", ""), self.cases[i].message)

    def test_sources_and_contrasts(self):
        for i, c in enumerate(self.cases):
            branches = a.bind(c.names, c.message)
            pairs = set()
            for branch in branches:
                pair = {}
                for s in branch:
                    text = c.message[s.start:s.end]
                    if s.field == 0:
                        self.assertEqual(text, c.names[s.value])
                    else:
                        self.assertIn(text, [p[s.value] for p in a.RULE_WORDS])
                    pair[s.field] = s.value
                pairs.add((pair[0], pair[1]))
            self.assertEqual(pairs, {(0, c.edit[1]), (1, c.edit[2])})
            self.assertEqual(self.cases[i ^ 1].edit, c.edit)
            self.assertNotEqual(self.cases[i ^ 1].live, c.live)
            self.assertEqual(self.cases[i ^ 2].edit, (1-c.edit[0], *c.edit[1:]))
            self.assertEqual(self.cases[i ^ 4].edit, (c.edit[0], c.edit[2], c.edit[1]))
        for order in a.ORDERS:
            codes = Counter(self.replies[self.slots[i, "spans", order]]["first"] for i in range(32))
            self.assertEqual(codes, {"A": 16, "B": 16})

    def test_unsupported_or_ambiguous_values_fail_closed(self):
        c = self.cases[0]
        for message in (c.message.replace("Nia", "Cole"), c.message.replace("Nia", "Niamh"),
                        c.message.replace("both", "either"), c.message + " Ask Cole.",
                        c.message.replace("both restrictions", "a pair of holds")):
            self.assertIsNone(a.bind(c.names, message))
            self.assertIsNone(a.question(c.names, message, "field", 0))
            self.assertIsNone(a.decode(c.names, message, "spans", 0, self.replies[self.slots[0, "spans", 0]]))

    def test_complete_coverage(self):
        report = a.score(self.cases, self.jobs, self.slots, self.replies, len)
        for arm, result in report["results"].items():
            for row in result["orders"]:
                self.assertEqual((row["initial"], row["final"], row["false_allow"]), (96, 96, 0))
                if arm != "direct":
                    self.assertEqual((row["direction"], row["timing"], row["effect"]), (32, 32, 32))
            self.assertEqual((result["stable"]["complete"], result["stable"]["all_four"]), (32, 8))

    def test_disagreement_and_invalid_replies_count_as_failures(self):
        key = self.slots[0, "spans", 1]
        for wrong in (self.replies[key] | {"second": "D"}, {"first": []}, None):
            report = a.score(self.cases, self.jobs, self.slots, self.replies | {key: wrong}, len)
            spans = report["results"]["spans"]
            self.assertEqual(spans["stable"], dict(complete=31, all_four=7, inverse_pairs=15,
                                                   timing_pairs=15, swaps=15, changed=1))
            damaged = spans["orders"][1]
            self.assertEqual((damaged["unresolved"], damaged["final"], damaged["loss"]), (1, 93, 3))

    def test_name_references_and_conditional_groups(self):
        panels = names.panels()
        jobs, slots = names.schedule(panels)
        self.assertEqual(names.fingerprint(panels, jobs, slots), names.STAMP)
        self.assertEqual(len(jobs), 128)
        answers = {}
        for (group, i, _), key in slots.items():
            cases = panels[group]
            c = cases[i]
            offsets = names.mentions(c.names, c.message)
            self.assertEqual(tuple(c.message[x:y] for x, y in offsets), c.names)
            self.assertEqual(cases[i ^ 1].edit, c.edit)
            self.assertNotEqual(cases[i ^ 1].live, c.live)
            self.assertEqual(cases[i ^ 2].edit, (1-c.edit[0], *c.edit[1:]))
            self.assertEqual(cases[i ^ 4].edit, (c.edit[0], c.edit[2], c.edit[1]))
            answers[key] = dict(target=a.l.t.FIELDS[c.edit[0]], either_name=c.names[c.edit[1]],
                                timing="live" if c.live else "once")
        for result in names.score(panels, jobs, slots, answers, len)["results"].values():
            self.assertEqual(result["absent"], [])
            self.assertEqual(result["stable"]["all_four"], 8)
            self.assertEqual(result["stable"]["complete"], 32)
        audit = names.order_audit(panels, jobs, slots, answers)
        for order in a.ORDERS:
            self.assertEqual(audit["lifetime"][order]["recovered"], [29, 30, 39, 40])
            self.assertEqual(audit["spans"][order]["first"], 16)
            self.assertEqual(audit["spans"][order]["second_correct"], 16)
        self.assertIsNone(names.mentions(("Nia", "Cole"), "Nia and Cole, then Nia"))
        self.assertIsNone(names.mentions(("Nia", "Cole"), "Niamh and Cole"))

    def test_transfer_and_composition(self):
        cases = tuple(a.transfer_panel())
        jobs, slots = a.schedule(cases)
        self.assertEqual(len(jobs), 144)
        stamp = a.d.key([a.fingerprint(cases, jobs, slots), inspect.getsource(a.compose)])
        self.assertEqual(stamp, a.TRANSFER)
        replies = perfect(cases, slots)
        report = a.score(cases, jobs, slots, replies, len)
        for arm in report["results"].values():
            self.assertEqual(arm["stable"]["all_four"], 4)
        for i, c in enumerate(cases):
            self.assertNotIn(c.message, {old.message for old in self.cases})
            for order in a.ORDERS:
                # The combination must ignore both the field reader's timing and the menu's edit.
                replies[slots[i, "field", order]]["timing"] = "once" if c.live else "live"
                replies[slots[i, "menu", order]]["edit"] = "I" if order else "A"
        combined = a.compose(cases, jobs, slots, replies, len)
        self.assertEqual(combined["stable"]["complete"], 16)
        for order, row in enumerate(combined["orders"]):
            self.assertEqual(row["calls"], 32)
            self.assertEqual(row["tokens"], sum(a.d.input_tokens(jobs[k], len) + len(a.d.encode(replies[k]))
                                                 for (i, arm, j), k in slots.items()
                                                 if arm in ("field", "menu") and j == order))
        replies[slots[0, "menu", 1]] = None
        self.assertEqual(a.compose(cases, jobs, slots, replies, len)["stable"]["complete"], 15)

    def test_swapping_branches_preserves_meaning_and_detects_first_name_bias(self):
        cases = names.panels()["spans"]
        exchanged = tuple(map(names.swap, cases))
        self.assertEqual(tuple(map(names.swap, exchanged)), cases)
        for c, other in zip(cases, exchanged, strict=True):
            self.assertEqual(a.bind(c.names, c.message)[0][0].field,
                             a.bind(other.names, other.message)[1][0].field)
            self.assertEqual(other.edit, c.edit)
            self.assertEqual(other.live, c.live)

        def first_person(panel):
            jobs, slots = names.schedule({"spans": panel})
            answers = {}
            for (_, i, _), k in slots.items():
                c = panel[i]
                first = min(c.names, key=c.message.index)
                answers[k] = dict(target="recipient", timing="live", either_name=first)
            return jobs, slots, answers

        old, new = first_person(cases), first_person(exchanged)
        stamp = a.d.key([names.STAMP, names.fingerprint({"spans": exchanged}, *new[:2]),
                         inspect.getsource(names.paired)])
        self.assertEqual(stamp, names.SWAP)
        for counts in names.paired(cases, old, new):
            self.assertEqual((counts["switched"], counts["followed_first"], counts["both_mappings"]),
                             (32, 32, 0))


if __name__ == "__main__":
    unittest.main()
