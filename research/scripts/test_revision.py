"""The revision protocol can be checked without a tokenizer, model or dataset."""
import json
import unittest
from dataclasses import replace

from research.scripts import revision as r, revision_controls as controls
from research.scripts.revision_cases import outcomes


class RevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = tuple(r.histories())
        cls.jobs, cls.slots = r.schedule(cls.panel)

    def test_frozen_requests_and_independent_answers(self):
        self.assertEqual(r.fingerprint(self.panel, self.jobs, self.slots), r.STAMP)
        self.assertEqual((len(self.panel), len(self.jobs), len(self.slots)), (72, 1020, 432))
        changed = tuple(replace(h, expected=(), rule="leak", recipient="leak",
                                project="leak", ending="leak", assignment="leak") for h in self.panel)
        self.assertEqual(r.schedule(changed), (self.jobs, self.slots))

    def test_both_readers_and_all_interpreters_use_current_evidence(self):
        for i, h in enumerate(self.panel):
            for j, q in enumerate(h.questions):
                ids = self.slots[i, j]
                for stage, name in ids.items():
                    body = self.jobs[name]["messages"][1]["content"]
                    if stage == "state":
                        self.assertEqual(body, q)
                        continue
                    data = json.loads(body)
                    self.assertEqual(data["messages"], [s for s in h.messages if s.startswith(h.project)])
                    self.assertEqual(data.get("question"), q if stage in ("joint", "direct") else None)
        for stage in ("binding", "table"):
            self.assertEqual(len({ids[stage] for ids in self.slots.values()}), 72)
        self.assertEqual(len({ids["state"] for ids in self.slots.values()}), 12)

    def test_scope_rejects_ambiguity_and_preserves_occurrences(self):
        turns = ("Maple: a", "Harbor: b", "Maple: a")
        self.assertEqual(r.scope(turns, "Maple?"), ((1, turns[0]), (3, turns[2])))
        for question in ("Maple or Harbor?", "Maplewood?", "This one?"):
            self.assertFalse(r.scope(turns, question))
        self.assertFalse(r.scope(turns + ("Missing header",), "Maple?"))

    def test_unknown_signals_and_asymmetric_rules(self):
        for rule in r.RULES:
            table = r.compile_rule(dict(rule=rule, recipient="Nia"))
            actual = tuple(r.lookup(table, dict(freeze=f, audit=a)) for f, a in r.STATES)
            self.assertEqual(actual, outcomes(rule, "Nia"))
            self.assertEqual(r.lookup(table, dict(freeze="unknown", audit="unknown")), r.UNKNOWN)

    def test_refuse_reuse_if_any_counterfactual_differs(self):
        table = dict(zip(r.COLUMNS, outcomes("either", "Mira")[:4], strict=True))
        replies = dict(joint=None, direct=None, table=table,
                       state=dict(freeze="inactive", audit="inactive"),
                       binding=dict(rule="both", recipient="Mira"))
        values = r.decisions(replies)
        self.assertEqual(values["cached"], values["table"])
        self.assertEqual(values["checked"], r.UNKNOWN)
        self.assertFalse(r.agreed((r.UNKNOWN,)*4, (r.UNKNOWN,)*4))
        self.assertIsNone(r.decisions(replies | {"state": None})["checked"])

    def test_pseudonyms_share_model_inputs_but_preserve_independent_names(self):
        original = self.jobs[self.slots[0, 0]["binding"]]
        renamed = self.jobs[self.slots[12, 0]["binding"]]
        a, left = controls.canonical(original)
        b, right = controls.canonical(renamed)
        self.assertEqual(a, b)
        self.assertEqual(left["P2"], "Mira")
        self.assertEqual(right["P2"], "Owen")
        self.assertIn("Mira", original["messages"][1]["content"])
        self.assertEqual(len(controls.controls(self.jobs, self.slots)[0]), 60)
        with self.assertRaises(ValueError):
            controls.canonical(a)

    def test_only_guard_proposed_sends(self):
        h = self.panel[0]
        jobs, slots = r.schedule((h,))
        extra, mapping = controls.controls(jobs, slots)
        replies = {}
        for (_, j), ids in slots.items():
            state = dict(zip(("freeze", "audit"), r.STATES[j], strict=True))
            binding = dict(recipient=h.recipient, rule=h.rule)
            direct = dict(answer=h.expected[j])
            table = dict(zip(r.COLUMNS, h.expected[:4], strict=True))
            for stage, value in dict(direct=direct, joint=binding | state | direct, state=state,
                                     binding=binding, table=table).items():
                replies[ids[stage]] = value
            replies[mapping[ids["binding"]][0]] = dict(recipient="P1", rule=h.rule)
            replies[mapping[ids["state"]][0]] = dict(pair=next(
                k for k, pair in controls.PAIRS.items() if pair == state))
        rows = controls.compare([h], jobs | extra, slots, replies, len, mapping)
        self.assertEqual(rows["original"]["correct"], 6)
        self.assertEqual(rows["ids_guard"]["correct"], 5)
        self.assertEqual(rows["ids_guard"]["wrong_person"], 0)
        self.assertEqual(rows["ids_guard"]["abstain"], 2)
        self.assertEqual(rows["ids_guard"]["calls"], 8)
        self.assertEqual(rows["table_guard"]["correct"], 6)

    def test_oracle_costs_and_paired_regression(self):
        answers = {}
        for (i, j), ids in self.slots.items():
            h = self.panel[i]
            state = dict(zip(("freeze", "audit"), r.STATES[j], strict=True))
            binding = dict(recipient=h.recipient, rule=h.rule)
            direct = dict(answer=h.expected[j])
            expected = dict(direct=direct, joint=binding | state | direct, state=state, binding=binding,
                            table=dict(zip(r.COLUMNS, h.expected[:4], strict=True)))
            for stage, value in expected.items():
                self.assertEqual(answers.setdefault(ids[stage], value), value)
        name = self.slots[0, 1]["joint"]
        answers[name]["answer"] = "Nia"
        report = r.score(self.panel, self.jobs, self.slots, answers, len)
        rows = report["results"]
        self.assertEqual(rows["joint"]["false_allow"], 1)
        self.assertEqual(rows["applied"]["gain_joint"], 1)
        self.assertEqual(rows["applied"]["tokens"], rows["joint"]["tokens"])
        self.assertEqual(rows["cached"]["calls"], 72 + 432)
        self.assertEqual(rows["checked"]["calls"], 144 + 432)
        for arm in set(r.ARMS) - {"joint"}:
            self.assertEqual(rows[arm]["complete"], 72)
        self.assertEqual(report["checks"]["agree"], 72)
        self.assertEqual(report["checks"]["unknown"], 72)
        answers[self.slots[0, 0]["binding"]]["rule"] = "both"
        audit = r.diagnose(self.panel, self.jobs, self.slots, answers)
        self.assertEqual(audit["restored"]["rule"]["correct"], 432)
        self.assertEqual(audit["restored"]["state"]["false_allow"], 2)
        self.assertEqual(audit["misclassified_questions"], {})
        answers[name]["rule"] = []
        rows = r.score(self.panel, self.jobs, self.slots, answers, len)["results"]
        self.assertEqual(rows["applied"]["invalid"], 1)


if __name__ == "__main__":
    unittest.main()
