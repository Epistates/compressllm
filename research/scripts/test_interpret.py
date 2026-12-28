"""No model, datasets or tokenizer required for the pilot invariants."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path

from research.scripts import interpret as lab, transfer_audit
from research.scripts.futures_local import MODEL, replay
from research.scripts.interpret_cases import openings, questions
from research.scripts.inventory_local import read_job


def data(job):
    return json.loads(job["messages"][1]["content"])


def reference(o):
    first, second = o.indices
    return dict(o.record, first=first, first_words=o.quotes[first-1],
                second=second, second_words=o.quotes[second-1])


def oracle(panel):
    """Conflict-check reference answers, independently of the scheduler's job IDs."""
    results = {}

    def bind(job, expected):
        if results.setdefault(lab.key(job), expected) != expected:
            raise ValueError("incompatible outcomes")

    for o in panel:
        bind(lab.interpret(o), reference(o))
        for p, q in questions(o):
            bind(lab.interpret(o, q), reference(o))
            expected = {"status" if p.kind == "status" else "answer": p.expected}
            bind(lab.reader(o, p, q), expected)
            bind(lab.reader(o, p, q, review=True, previous=p.expected), expected)
            for show in (True, False):
                bind(lab.reader(o, p, q, quotes=show, record=o.record), expected)
    return results


def simulate(panel, *, bad=False):
    expected = oracle(panel)
    run = lab.experiment(panel, len)
    stage, jobs = next(run)
    seen = set()
    while True:
        assert not seen.intersection(jobs)
        seen.update(jobs)
        answers = {name: None if stage == "blind" and bad else expected[name] for name in jobs}
        try:
            stage, jobs = run.send(answers)
        except StopIteration as done:
            return done.value


class InterpretationTests(unittest.TestCase):
    def setUp(self):
        self.panel = tuple(openings())

    def test_freeze_hides_answers_and_updates(self):
        self.assertEqual(lab.fingerprint(self.panel), lab.STAMP)
        self.assertNotEqual(lab.Pilot("alias").STAMP, lab.Pilot("transfer").STAMP)
        for o in self.panel:
            self.assertEqual(set(data(lab.interpret(o))), {"project", "topic", "quotes"})
            altered = replace(o, record={}, variant="private", probes=())
            self.assertEqual(lab.interpret(o), lab.interpret(altered))
            for p, q in questions(o):
                self.assertEqual(set(data(lab.interpret(o, q))),
                                 {"project", "topic", "quotes", "question"})
                self.assertEqual(lab.reader(o, p, q), lab.reader(altered, replace(p, expected="x"), q))
                if p.kind == "status":
                    self.assertEqual(lab.reader(o, p, q), read_job(q, list(o.quotes)))
                self.assertNotIn("quotes", data(lab.reader(o, p, q, record=o.record, quotes=False)))

    def test_citations_are_ordered_and_exact_but_do_not_certify_meaning(self):
        o = self.panel[0]
        good = reference(o)
        self.assertEqual(lab.parse_record(o, good), o.record)
        self.assertEqual(lab.parse_record(o, good | {"effect": "deny"})["effect"], "deny")
        for error in ({"first": True}, {"first_words": "Cove"}, {"second": good["first"]},
                      {"first_words": "invented evidence"}, {"prior": []}, {"extra": 0}):
            self.assertIsNone(lab.parse_record(o, good | error))

    def test_no_confounded_factor_effects(self):
        signals = {r: 20 + 3*(r[0] == "1") + (5 if r[1] == r[2] else -5) for r in lab.ROWS}
        self.assertEqual(lab.effects(signals), {
            "A": 3, "B": 0, "C": 0, "AB": 0, "AC": 0, "BC": 10, "ABC": 0})

    def test_fields_matter_in_combination(self):
        cases = [item for item in lab.trials(self.panel).values() if item[0].family == "transfer"]
        staff = ("lead", "signer", "archive")
        for extra, bound in [((), 896), (("recipient",), 1024), (("stop",), 1024),
                             (("recipient", "stop"), 1280)]:
            self.assertEqual(lab.ceiling(cases, staff + extra)["unanimous"], bound)
        self.assertEqual(lab.ceiling(cases, ())["best"], 960)

    def test_correct_citations_can_hide_a_lost_dependency(self):
        sample = tuple(o for o in self.panel if o.family == "transfer")
        replies = {lab.key(lab.interpret(o)): reference(o) | {"recipient": "personal"} for o in sample}
        summary = lab.blind_screen(sample, replies)
        self.assertEqual(summary["wrong_sources"], 0)
        self.assertEqual(summary["exact"], 32)
        self.assertEqual(summary["best"], 1152)
        self.assertEqual(summary["unanimous"], 1024)
        audit = transfer_audit.audit(sample, replies)
        self.assertEqual(audit["pairs"]["recipient"]["identical"], 32)
        self.assertEqual(audit["simulation"]["strict"]["correct"], 1152)
        self.assertEqual(audit["simulation"]["supplied_rule"]["correct"], 1280)

    def test_invalid_spans_do_not_hide_semantic_errors_or_count_as_delivered(self):
        sample = tuple(o for o in self.panel if o.family == "transfer")
        replies = {lab.key(lab.interpret(o)): reference(o) | {"first_words": "absent"}
                   for o in sample}
        audit = transfer_audit.audit(sample, replies)
        self.assertEqual(audit["diagnostics"]["rejected_correct"], 64)
        self.assertEqual(audit["diagnostics"]["short"], 64)
        self.assertEqual(audit["diagnostics"]["mismatch"], 64)
        self.assertEqual(audit["simulation"]["strict"]["unavailable"], 1280)
        self.assertEqual(audit["simulation"]["fields_only"]["correct"], 1280)

    def test_every_arm_and_shared_charges(self):
        report = simulate(self.panel)
        for f, n in (("alias", 256), ("transfer", 1280)):
            rows = report["results"][f]["arms"]
            for arm in (*lab.CONTROLS, *lab.ROWS):
                self.assertEqual(rows[arm]["correct"], n)
                self.assertEqual(rows[arm]["complete"], 64)
                self.assertEqual(rows[arm]["robust"], n // 4)
            self.assertEqual(rows["direct"]["cold_calls"], n)
            self.assertEqual(rows["reread"]["shared_calls"], 2*n)
            self.assertEqual(rows["000"]["cold_calls"], 2*n)
            self.assertEqual(rows["000"]["shared_calls"], n+64)
            self.assertEqual(rows["100"]["shared_calls"], n + (256 if f == "alias" else 768))
        self.assertGreater(report["results"]["alias"]["arms"]["001"]["reopened"], 0)
        self.assertEqual(rows["000"]["changes"], rows["000"]["switched"])
        self.assertEqual(rows["000"]["stable"], rows["000"]["preserved"])

    def test_invalid_writer_never_gets_a_free_read(self):
        rows = simulate(self.panel, bad=True)["results"]["transfer"]["arms"]
        self.assertEqual(rows["010"]["invalid"], 1280)
        self.assertEqual(rows["010"]["shared_calls"], 64)
        self.assertEqual(rows["011"]["shared_calls"], 1344)
        self.assertEqual(rows["011"]["reopened"], 1280)
        self.assertEqual(rows["011"]["correct"], 1280)

    def test_offline_replay_and_bad_reviewer(self):
        pilot = lab.Pilot("alias")
        sample = tuple(o for o in self.panel if o.variant == "assert" and o.project == "Cove")
        answers = oracle(sample)
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stderr(io.StringIO()))

        def infer(body):
            schema = body["response_format"]["json_schema"]["schema"]
            name = lab.key(dict(messages=body["messages"], schema=schema))
            reply = None if "previous" in data(body) else answers[name]
            return dict(model=MODEL, usage=dict(prompt_tokens=20, completion_tokens=5),
                        choices=[dict(finish_reason="stop", message=dict(content=lab.encode(reply)))])

        self.assertIsNone(replay(out, sample, len, "blind", infer, pilot=pilot))
        self.assertEqual(len(list((out / "raw").glob("*.json"))), len(sample))
        result = replay(out, sample, len, "all", infer, pilot=pilot)
        self.assertEqual(result["results"]["alias"]["arms"]["reread"]["invalid"], 16)
        self.assertEqual(replay(out, sample, len, pilot=pilot), result)
