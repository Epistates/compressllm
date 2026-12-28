"""Exercise interruption, replay and the inference boundary without opening a socket."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from research.scripts import future_control, future_screen, futures
from research.scripts.future_cases import worlds
from research.scripts.futures_local import MODEL, OUTPUT, encode, key, output_dir, parse, replay


def response(text):
    return dict(model=MODEL, choices=[dict(finish_reason="stop", message=dict(content=text))],
                usage=dict(prompt_tokens=23, completion_tokens=7))


class LocalReplayTests(unittest.TestCase):
    def setUp(self):
        self.panel = tuple(worlds())[:2]
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.calls = set()

    def infer(self, body):
        self.assertEqual(body["model"], MODEL)
        self.assertEqual(body["reasoning_effort"], "none")
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        name = key(body)
        self.assertNotIn(name, self.calls)
        self.calls.add(name)
        fields = body["response_format"]["json_schema"]["schema"]["properties"]
        if "memory" in fields:
            result = {"memory": name[:16]}
        elif "index" in fields:
            result = {"index": 0}
        else:
            result = {q: "HOLD" for q in fields}
        return response(encode(result))

    def run_pilot(self, mode=None, infer=None):
        return replay(self.out, self.panel, lambda x: (len(x)+4)//5, mode, infer or self.infer)

    def test_empty_replay_is_read_only(self):
        self.assertIsNone(self.run_pilot())
        self.assertEqual(self.calls, set())
        self.assertFalse(list(self.out.iterdir()))

    def test_resume_then_replay_without_inference(self):
        def interrupt(body):
            if len(self.calls) == 3:
                raise ConnectionError("interrupted")
            return self.infer(body)
        with self.assertRaises(ConnectionError):
            self.run_pilot("all", interrupt)
        self.assertEqual(len(list((self.out/"raw").glob("*.json"))), 3)
        self.assertFalse((self.out/"roots.jsonl").exists())
        self.run_pilot("roots")
        self.assertEqual(len(self.calls), 6)
        self.assertFalse((self.out/"selection.jsonl").exists())
        report = self.run_pilot("all")
        self.assertEqual(report["provider"]["requests"], len(self.calls))
        self.assertEqual(report["provider"]["output"], 7 * len(self.calls))
        self.assertEqual(self.run_pilot(), report)
        self.assertEqual(len(list(self.out.glob("*.jsonl"))), 8)

    def test_screen_resume_and_replay_with_grammar_control(self):
        panel = future_screen.pairs(worlds())

        def simulate(body):
            return response(encode(future_control.respond(body)))

        def check(mode=None):
            return replay(self.out, panel, lambda x: (len(x)+4)//5, mode, simulate,
                          pilot=future_screen)

        self.assertIsNone(check("roots"))
        self.assertEqual(len(list((self.out/"raw").glob("*.json"))), 24)
        with self.assertRaisesRegex(ValueError, "request or earlier wave changed"):
            # Same ordinary opening, different experiment checkpoint.
            replay(self.out, tuple(worlds()), len, infer=self.infer)
        report = check("all")
        self.assertEqual(report["panel"], future_screen.STAMP)
        self.assertEqual(report["provider"]["requests"], 216)
        self.assertEqual(report["trajectories"], {"111": 144})
        for counts in report["reads"].values():
            self.assertEqual(counts["perfect_primary"], 6)
            self.assertEqual(counts["collision_floor"], 0)
            self.assertEqual(counts["renaming"]["changed"]["both_correct"], 46)
        self.assertEqual(check(), report)

    def test_changed_vote_rejected_before_another_request(self):
        self.run_pilot("all")
        path = self.out / "selection.jsonl"
        path.write_text(path.read_text().replace('"index":0', '"index":1'))
        with self.assertRaisesRegex(ValueError, "selection.jsonl"):
            self.run_pilot("all")

    def test_missing_sealed_reply_is_never_resampled(self):
        self.run_pilot("roots")
        name = json.loads((self.out/"roots.jsonl").read_text().splitlines()[0])["id"]
        (self.out/"raw"/f"{name}.json").unlink()
        with self.assertRaisesRegex(ValueError, "missing receipt"):
            self.run_pilot("roots")

    def test_partial_wave_gap_fails_before_inference(self):
        def interrupt(body):
            if len(self.calls) == 3:
                raise ConnectionError("interrupted")
            return self.infer(body)
        with self.assertRaises(ConnectionError):
            self.run_pilot("all", interrupt)
        sorted((self.out / "raw").glob("*.json"))[1].unlink()
        with self.assertRaisesRegex(ValueError, "missing receipt"):
            self.run_pilot("all", self.fail)

    def test_usage_edit_caught_even_when_parsed_answer_is_unchanged(self):
        self.run_pilot("roots")
        receipt = next((self.out / "raw").glob("*.json"))
        row = json.loads(receipt.read_text())
        row["raw"]["usage"]["completion_tokens"] += 1
        receipt.write_text(encode(row))
        with self.assertRaisesRegex(ValueError, "damaged receipt"):
            self.run_pilot("all", self.fail)

    def test_read_only_replay_checks_the_saved_report_and_wave_chain(self):
        report = self.run_pilot("all")
        path = self.out / "report.json"
        path.write_text(encode(report) + "\n")
        self.assertEqual(report, self.run_pilot())
        path.write_text(encode(report | {"model": "other"}) + "\n")
        with self.assertRaisesRegex(ValueError, "report.json"):
            self.run_pilot()
        (self.out / "selection.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "missing checkpoint"):
            self.run_pilot("all", self.fail)

    def test_model_identity_is_bound_to_directory_requests_and_replay(self):
        model = "../independent/model"
        directory = output_dir(futures, model)
        self.assertEqual(directory.parent, OUTPUT / futures.STAMP[:12])
        self.assertNotEqual(directory, output_dir(futures, MODEL))
        self.assertNotEqual(directory, output_dir(future_screen, model))

        def simulate(body):
            self.assertEqual(body["model"], model)
            raw = response("{}") | {"model": model}
            raw["choices"][0]["finish_reason"] = "length"
            return raw
        panel = future_screen.pairs(worlds())
        report = replay(self.out, panel, len, "all", simulate, model=model, pilot=future_screen)
        self.assertEqual(report["model"], model)
        self.assertEqual(report["provider_failures"]["roots"]["truncated"], 24)
        self.assertEqual(report["provider"]["requests"], 72)
        self.assertEqual(report["reads"]["buffered"]["counts"]["all"]["invalid"], 144)
        with self.assertRaisesRegex(ValueError, "request or earlier wave changed"):
            replay(self.out, panel, len, "all", self.fail, pilot=future_screen)

    def test_invalid_content_is_scored_but_wrong_model_is_rejected(self):
        for text in ("not JSON", "null", '{"q":1,"q":2}', '{"q":NaN}', '{"q":1e999}',
                     r'{"memory":"\ud800"}', None):
            self.assertIsNone(parse(response(text)))
        refused = response('{"memory":"apparently valid"}')
        refused["choices"][0]["message"]["refusal"] = "declined"
        self.assertIsNone(parse(refused))
        truncated = response("{}")
        truncated["choices"][0]["finish_reason"] = "length"
        self.assertIsNone(parse(truncated))
        with self.assertRaises(ValueError):
            parse(response("{}") | {"model": "different"})


if __name__ == "__main__":
    unittest.main()
