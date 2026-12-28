"""Small offline controls for the live second reading experiment."""
import io
import json
import unittest
from collections import Counter
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory

from research.scripts import second_check as check
from research.scripts import second_read as study
from research.scripts import ticket_owner as owner
from research.scripts.futures_local import MODEL, replay
from research.scripts.obligations import Citation


def reply(*items):
    return {"items": [{"id": i, "kind": kind} for i, kind in items]}


class SecondReadTests(unittest.TestCase):
    def setUp(self):
        self.refs = ((26, 0, "17.5"), (26, 0, "17.6"), (26, 0, "19.5"))
        self.batch = study.Batch("Ember", ("Ember requires reviews.", "The hold ended.", "November."), self.refs)
        self.panel = {"26-0": self.batch}
        gaps = {"grounded": Citation.parse("-"), "windowed": Citation.parse("!2/4")}
        self.truth = {self.refs[0]: ("standing", gaps), self.refs[1]: ("end", gaps)}

    def test_repeat_is_identical_and_only_text_is_sent(self):
        jobs = {arm: next(study.jobs(self.panel, arm))[1] for arm in study.ARMS}
        self.assertEqual(jobs["direct"], jobs["repeat"])
        self.assertEqual(jobs["direct"]["messages"][1], jobs["contrast"]["messages"][1])
        self.assertNotEqual(jobs["direct"]["messages"][0], jobs["contrast"]["messages"][0])
        data = json.loads(jobs["direct"]["messages"][1]["content"])
        self.assertEqual(data, {"project": "Ember", "bullets": [[i, t] for i, t in enumerate(self.batch.bullets, 1)]})
        self.assertEqual(self.batch.foreign(), ("Juniper requires reviews.", "The hold ended.", "November."))
        with self.assertRaises(ValueError):
            study.Batch("Ember", ("Already Juniper",), ()).foreign()

    def test_bad_address_invalidates_the_entire_packet(self):
        self.assertEqual(study.decode(reply(), self.refs), {})
        for response in (None, [], {}, {"items": [None]}, reply((1, "end"), (1, "end")),
                         reply((1, "maybe")), reply((True, "limit")), reply((1, "scope"), (4, "end")),
                         reply((0, "end")), reply((-1, "standing"))):
            self.assertIsNone(study.decode(response, self.refs))

    def test_disagreements_do_not_supply_a_free_decision(self):
        values = [reply((2, "scope"), (3, "standing")), reply((2, "end")),
                  reply((1, "standing"), (2, "end")), None, reply((1, "standing"), (2, "end"))]
        outputs = {arm: {arm + "-26-0": obj} for arm, obj in zip(study.ARMS, values, strict=True)}
        result = study.grade(self.panel, self.truth, outputs)
        self.assertEqual(result["direct"]["wrong"], 1)
        self.assertEqual(result["direct"]["extras"], 1)
        self.assertEqual(result["direct+contrast"]["conflict"], 1)
        self.assertEqual(result["direct+contrast"]["recovered"], 1)
        self.assertEqual(result["direct+contrast"]["agree_exact"], 0)
        self.assertEqual(result["foreign_direct"]["invalid"], 1)
        self.assertEqual(result["foreign_direct"]["rejected"], 0)
        self.assertEqual(result["foreign_contrast"]["imported"], 1)
        self.assertEqual(result["foreign_contrast"]["exact"], 1)
        self.assertEqual(result["contrast"]["windowed_stale_gap"], 2)

    def test_serial_replay_issues_a_real_repeat_and_reuses_receipts(self):
        calls = []

        def infer(body):
            calls.append(body)
            return dict(model=MODEL, choices=[dict(finish_reason="stop", message=dict(content='{"items":[]}'))],
                        usage=dict(prompt_tokens=40, completion_tokens=5))

        with TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            out = Path(tmp)
            result = replay(out, self.panel, self.truth, "all", infer=infer, pilot=study)
            self.assertEqual(len(calls), 5)
            self.assertEqual(calls[0], calls[1])
            self.assertEqual(replay(out, self.panel, self.truth, infer=self.fail, pilot=study), result)

    def test_check_requires_an_explicit_action_for_every_nomination(self):
        valid = {"r1": "conduct", "r2": "abolish", "r3": "nothing"}
        self.assertEqual(check.decode(valid, self.refs), dict(zip(self.refs, ("standing", "end", None))))
        for bad in (None, {}, dict(valid, r4="nothing"), dict(valid, r1="end"), dict(valid, r1=[])):
            self.assertIsNone(check.decode(bad, self.refs))

    def test_check_requires_positive_and_foreign_verdicts_for_the_same_address(self):
        valid = {"r1": "conduct", "r2": "abolish", "r3": "nothing"}
        for other, expected in [(None, 0), (valid, 0), (dict(valid, r1="nothing"), 1)]:
            run = check.experiment(self.panel, self.truth)
            _, jobs = next(run)
            self.assertEqual(list(jobs), ["check-26-0"])
            run.send({"check-26-0": valid})
            with self.assertRaises(StopIteration) as done:
                run.send({"swap-26-0": other})
            scores = done.exception.value["scores"]
            self.assertEqual(scores["exact"], 2)
            self.assertEqual(scores["paired"], expected)

    def test_owner_never_gets_the_host_address_or_first_verdict(self):
        rows = list(owner.variants(self.panel))
        self.assertEqual(len(rows), 8)
        foreign = next(r for r in rows if r.other and r.view == "single")
        _, job = next(owner.jobs({"example": {"r0": foreign}}))
        self.assertEqual(json.loads(job["messages"][1]["content"]), {"r0": "Juniper requires reviews."})
        self.assertNotIn("Ember", str(job))
        for row in rows:
            if row.view != "single":
                self.assertIn("Ember", row.text)
                self.assertIn("Juniper", row.text)

    def test_owner_needs_both_names_and_a_correct_action_for_joint_credit(self):
        ref = self.refs[0]
        reads = {(r.ref, r.view, r.other): (r.project, r.project)
                 for r in owner.variants(self.panel) if r.ref == ref}
        scores = owner.grade(reads, self.truth, {ref: "limit"}, Counter())
        self.assertEqual((scores["robust"], scores["robust_with_action"]), (1, 0))
        reads[ref, "after", True] = ("Ember", "Juniper")
        scores = owner.grade(reads, self.truth, {ref: "standing"}, Counter())
        self.assertEqual((scores["single_with_action"], scores["after_false_local"]), (1, 1))
        self.assertEqual(scores["robust"], 0)


if __name__ == "__main__":
    unittest.main()
