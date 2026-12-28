import json
import unittest
from dataclasses import replace
from itertools import product
from unittest.mock import patch

from research.scripts import dispatch, roster as lab
from research.scripts.interpret_cases import openings


def body(job):
    return json.loads(job["messages"][1]["content"])


class RosterTests(unittest.TestCase):
    def setUp(self):
        self.panel = [o for o in openings() if o.family == "transfer"]
        self.rules = [{k: o.record[k] for k in lab.RULE} for o in self.panel]
        self.saved = {lab.key(lab.interpret(o)): dict(o.record, first=o.indices[0], second=o.indices[1])
                      for o in self.panel}

    def test_occurrences_and_scope_ambiguity(self):
        for o in self.panel:
            self.assertEqual(lab.scope(o.quotes, project=o.project), o.indices)
            for p, q in lab.questions(o):
                self.assertEqual(lab.scope(o.quotes, question=q), o.indices if p.question == q else None)
        a, b = "North: exact  text", "North: new instruction"
        for quotes in [(a,), (a, b, a), (a, b, "unlabelled"), (a, "Northwest: text")]:
            self.assertIsNone(lab.scope(quotes, project="North"))
        self.assertIsNone(lab.scope((a, b), question="Northwest?"))
        self.assertEqual(lab.scope((a, b, "South: other", "South: new"), project="South"), (3, 4))
        self.assertEqual(lab.packet(replace(self.panel[0], quotes=(a, b), project="North")), (a, b))

    def test_no_future_or_gold_and_no_generated_staff_in_copy(self):
        for o, rule in zip(self.panel, self.rules, strict=True):
            roster, instruction = lab.packet(o)
            self.assertEqual(body(lab.policy(instruction)), {"quote": instruction})
            saved = o.record | dict.fromkeys(lab.STAFF, "fabricated")
            p = o.probes[-1]
            before = dict(lab.jobs(o, p, saved, rule))
            altered = replace(o, probes=(), record={}, last=not o.last, variant="secret")
            self.assertEqual(before, dict(lab.jobs(altered, replace(p, expected="secret"), saved, rule)))
            self.assertEqual(body(before["scoped"])["quotes"], [roster, instruction])
            self.assertEqual(before["generated"], lab.reader(o, p, p.question, record=saved, quotes=False))
            for arm in ("copy", "split"):
                self.assertEqual(body(before[arm])["quotes"], [roster])
                self.assertNotIn("fabricated", str(before[arm]))
                self.assertNotIn(instruction, str(before[arm]))

    def test_rule_validation_and_deduplication(self):
        writers = {lab.key(lab.policy(lab.packet(o)[1])) for o in self.panel}
        self.assertEqual(len(writers), 12)
        for bad in (None, {}, {"recipient": "role", "stop": "no"}, self.panel[0].record):
            self.assertEqual(lab.checked(bad), dict.fromkeys(lab.RULE, "unresolved"))
        self.assertEqual(lab.checked(self.rules[0]), self.rules[0])
        jobs, slots = lab.schedule(self.panel, self.saved, self.rules)
        self.assertEqual(len(slots), 768)
        self.assertLess(len(jobs), len(slots))
        replies = {}
        for (i, kind, _), name in slots.items():
            target = next(p.expected for p in self.panel[i].probes if p.kind == kind)
            self.assertEqual(replies.setdefault(name, {"answer": target}), {"answer": target})
        score = lab.scores(self.panel, len, jobs, slots, replies)
        self.assertTrue(all(row["correct"] == 128 for row in score["results"].values()))
        replies[slots[0, "archive", "split"]] = None
        score = lab.scores(self.panel, len, jobs, slots, replies)
        self.assertEqual(score["split_vs"]["direct"], {"gained": 0, "lost": 2})

    def test_dispatch_only_changes_question_and_schema(self):
        views, jobs, slots = dispatch.design(replace(o, quotes=lab.packet(o)) for o in self.panel)
        self.assertEqual((len(views), len(jobs)), (32, 512))
        replies = {}
        for (i, kind, cell), name in slots.items():
            v = views[i]
            p = next(p for p in v.probes if p.kind == kind)
            base = lab.reader(v, p, p.question)
            self.assertEqual(jobs[name]["messages"][0], base["messages"][0])
            self.assertEqual(body(jobs[name])["quotes"], body(base)["quotes"])
            self.assertEqual(body(jobs[name])["updates"], body(base)["updates"])
            self.assertEqual(cell[0] == "who", body(jobs[name]) == body(base))
            self.assertEqual(cell[1] == "single", jobs[name]["schema"] == base["schema"])
            self.assertEqual(dispatch.job(v, replace(p, expected="secret"), *cell), jobs[name])
            if cell[1] == "single":
                replies[name] = {"answer": p.expected}
            else:
                blocked = p.expected == "HOLD"
                replies[name] = dict(action="HOLD" if blocked else "SEND",
                                     recipient_if_sent="Pat" if blocked else p.expected)
        report = dispatch.score(views, jobs, slots, replies, len)
        self.assertTrue(all(row["complete"] == 32 for row in report.values()))
        replies[slots[0, "freeze", ("dispatch", "separate")]]["action"] = "SEND"
        row = dispatch.score(views, jobs, slots, replies, len)["dispatch/separate"]
        self.assertEqual((row["complete"], row["false_allow"], row["lost"]), (31, 1, 1))

    def test_separate_answer_does_not_let_a_name_override_a_stop(self):
        p = self.panel[0].probes[1]
        for action in ("HOLD", "UNKNOWN"):
            reply = dict(action=action, recipient_if_sent="Kim")
            self.assertEqual(dispatch.decision(p, "separate", reply), action)
        for bad in (None, {}, dict(action="SEND", recipient_if_sent="HOLD"),
                    dict(action="other", recipient_if_sent="Kim")):
            self.assertIsNone(dispatch.decision(p, "separate", bad))

    def test_veto_respects_indeterminate_conditions_and_never_overrides_hold(self):
        states = {"active": [True], "inactive": [False], "unknown": [True, False]}
        for rule, predicate in (("either", any), ("both", all)):
            for x, y in product(states, repeat=2):
                state = dict(freeze=x, audit=y)
                outcomes = {predicate(bits) for bits in product(states[x], states[y])}
                expected = "UNKNOWN" if len(outcomes) > 1 else "HOLD" if True in outcomes else "Kim"
                self.assertEqual(dispatch.combine(rule, state, "Kim"), expected)
                self.assertEqual(dispatch.combine(rule, state, "HOLD"), "HOLD")
        for bad in (None, {}, dict(freeze=True, audit=False)):
            self.assertEqual(dispatch.combine("either", bad, "Kim"), "UNKNOWN")
        self.assertEqual(dispatch.combine("unresolved", state, "Kim"), "UNKNOWN")

    def test_one_misread_policy_can_allow_eight_blocked_decisions(self):
        views, _, slots = dispatch.design(replace(o, quotes=lab.packet(o)) for o in self.panel)
        rules = {v.quotes[1]: {"stop": v.record["stop"]} for v in views}
        answers, states = {}, {}
        for i, v in enumerate(views):
            for p in v.probes:
                if p.kind in dispatch.CONDITIONS:
                    answers[slots[i, p.kind, dispatch.CELLS[0]]] = {"answer": "Ari"}
                    query = dispatch.conditions(p.question)
                    self.assertEqual(query["messages"][1]["content"], p.question)
                    states[lab.key(query)] = dict(
                        freeze="active" if p.kind in ("freeze", "both") else "inactive",
                        audit="active" if p.kind in ("audit", "both") else "inactive")
        with patch.object(dispatch, "wave", return_value=(states, {})):
            def false_allow():
                result = dispatch.composition(None, views, slots, answers, rules, len, False)
                return result["results"]["inferred"]["false_allow"]

            self.assertEqual(false_allow(), 0)
            policy = next(v.quotes[1] for v in views if v.variant == "role/either")
            rules[policy]["stop"] = "both"
            self.assertEqual(false_allow(), 8)

    def test_simulation_uses_text_not_correct_staff(self):
        o = self.panel[0]
        new = replace(o, quotes=tuple(q.replace("Sam archives", "Nora archives") for q in o.quotes))
        saved = {lab.key(lab.interpret(new)): dict(o.record, first=1, second=2)}
        scores = lab.simulate([new], saved, [self.rules[0]])
        self.assertEqual(scores["copy"]["archive_wrong"], 2)
        self.assertEqual(scores["generated"]["correct"], 20)


if __name__ == "__main__":
    unittest.main()
