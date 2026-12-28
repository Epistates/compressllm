"""Dataset-free checks of the two inference boundaries and their receipts."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace

from research.scripts import inventory_local as local
from research.scripts.inventory_replay import Trial, fixture


class InventoryLocalTests(unittest.TestCase):
    def test_only_unique_words_can_anchor_a_phrase(self):
        q = "Skip Green Lane. Check Blue Lane?"
        self.assertEqual(local.locate(q, {"phrase": "BLUE lane."}), (4, 6))
        self.assertEqual(local.locate(q, {"phrase": ""}), ())
        for reply in (None, {}, {"phrase": "lane"}, {"phrase": "green blue"},
                      {"phrase": "."}, {"phrase": 123}, {"phrase": "", "extra": "data"}):
            self.assertIsNone(local.locate(q, reply))
        self.assertEqual(local.select_job(q)["messages"][1], {"role": "user", "content": q})

    def test_denials_have_a_source_and_contrast_preserves_labels(self):
        turns, _, trials = fixture(26, SimpleNamespace(cycles=[]))
        totals = local.Counter()
        for t in trials:
            label = local.expected_status(t)
            totals[label] += 1
            if label == "denied":
                self.assertIn("not a nickname", turns[t.denial][1])
            if label == "unknown":
                self.assertEqual(t.mode, "absent")
            if t.mode == "contrast":
                self.assertEqual(label, last)
            last = label
        self.assertEqual(totals["unknown"], 12)
        self.assertEqual(set(totals), set(local.STATUSES))

    def test_read_only_requested_available_quotes_in_chronological_order(self):
        trial = Trial("partial", "Blue Lane?", (0, 2), frozenset({1, 3}))
        quotes = {1: ("first", 3), 3: ("last", 4), 4: ("unrequested", 5)}
        arms = dict(weighted_wide=[3, 1], supplied=[1, 3], qwen=[2, 3, 4], expanded=[])
        jobs, schedule = local.reader_jobs([("early", trial, arms, quotes)])
        self.assertEqual(len(jobs), 3)
        calls = schedule[0][-1]
        self.assertEqual(calls["weighted_wide"], calls["supplied"])
        for arm, expected in (("supplied", ["first", "last"]), ("qwen", ["last"]), ("expanded", [])):
            data = json.loads(jobs[calls[arm]]["messages"][1]["content"])
            self.assertEqual(data, dict(question=trial.question, quotes=expected))
        answers = {k: {"status": "changed"} for k in jobs}
        answers[calls["expanded"]] = {"status": "unknown", "extra": 1}
        rows = local.score_readers(schedule, answers)
        self.assertEqual(rows["early/all/qwen"]["correct_without_source"], 1)
        self.assertEqual(rows["early/base/qwen"]["unavailable"], 1)
        self.assertEqual(rows["early/base/qwen"]["tokens"], 4)
        self.assertEqual(rows["early/base/expanded"]["invalid"], 1)
        self.assertEqual(rows["early/base/expanded"]["loss"], 1)
        self.assertEqual(rows["early/base/supplied"]["complete"], 1)

    def test_cache_never_resamples_sealed_or_altered_results(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stderr(io.StringIO()))
        jobs = {"one": local.select_job("Find Blue Lane?")}

        def infer(body):
            self.assertEqual(body["model"], local.MODEL)
            return dict(model=local.MODEL, usage=dict(prompt_tokens=20, completion_tokens=6),
                        choices=[dict(finish_reason="stop", message=dict(content='{"phrase":"Blue Lane"}'))])

        def replay(live=False):
            return local.wave(out, "select", jobs, live, infer=lambda _: self.fail("unexpected inference"))

        with self.assertRaisesRegex(ValueError, "missing"):
            replay()
        result = local.wave(out, "select", jobs, True, infer=infer)
        self.assertEqual(replay(), result)
        self.assertEqual(replay(True), result)
        receipt = out / "select/one.json"
        original = receipt.read_text()
        receipt.write_text(original.replace("Blue Lane", "Red Lane"))
        with self.assertRaisesRegex(ValueError, "bad receipt"):
            replay()
        receipt.unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            replay(True)
        jobs["one"] = local.select_job("Changed?")
        with self.assertRaisesRegex(ValueError, "request set changed"):
            replay()
