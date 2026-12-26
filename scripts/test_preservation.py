"""Offline E1 checks. No inference, repository installs or task commands."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import e1_continue as continuation
from scripts import e1_local as local
from scripts import e1_preflight as preflight
from scripts import preservation as e1


def encode(text, **_):
    return list(text)


class PreservationTests(unittest.TestCase):
    def test_local_pilot_requires_explicit_opt_in_and_one_verified_task(self):
        for options in ([], ["--execute", "--instance", "other"],
                        ["--instance", "psf__requests-6028"], ["--execute"]):
            with (patch.object(sys, "argv", ["run", "bundle", "--output", "result", *options]),
                  redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error):
                local.main()
            self.assertEqual(error.exception.code, 2)

    def test_local_pilot_rejects_http_redirects(self):
        with self.assertRaisesRegex(ValueError, "redirect"):
            local.NoRedirect().redirect_request(None, None, 307, "", {}, "https://example.org")

    def test_control_cache_rejects_corruption_without_download(self):
        fixtures = [("source", "unused", e1.digest(b"original"), hashlib.sha256)]
        with (tempfile.TemporaryDirectory() as tmp, patch.object(preflight, "CACHE", Path(tmp)),
              patch.object(preflight, "fixtures", return_value=fixtures),
              patch("urllib.request.urlopen", side_effect=AssertionError)):
            with self.assertRaises(FileNotFoundError):
                dict(preflight.inputs({}, False))
            (Path(tmp) / "source").write_bytes(b"changed")
            for prepare in [False, True]:
                with self.assertRaisesRegex(ValueError, "digest"):
                    dict(preflight.inputs({}, prepare))

    def test_controls_require_isolation_and_all_pinned_tests(self):
        iid = "psf__requests-6028"
        item = dict(instance_id=iid, FAIL_TO_PASS='["a", "b"]')
        row = dict(instance=iid, tests=["a", "b"], base=[False, False],
                   frozen=[False, False], published_fix=[True, True])
        with (patch.object(preflight, "payload", return_value=b"payload"),
              patch("subprocess.run") as run):
            run.return_value.stdout = json.dumps(row)
            self.assertEqual(preflight.check(item, {}), row)
            cmd = run.call_args.args[0]
            for flag in ("--network=none", "--read-only", "--user=65534:65534",
                         "--cap-drop=ALL", "--pull=never"):
                self.assertIn(flag, cmd)
            self.assertTrue({"--mount", "--volume", "-v", "--privileged"}.isdisjoint(cmd))
            for bad in (dict(tests=["a"]), dict(base=[True, False]),
                        dict(frozen=[False, True]), dict(published_fix=[True, False])):
                run.return_value.stdout = json.dumps(row | bad)
                with self.assertRaisesRegex(ValueError, "controls"):
                    preflight.check(item, {})

    def test_stage_only_verified_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "input"
            with self.assertRaisesRegex(ValueError, "digest"):
                with e1.staging(target) as staged:
                    staged.write_bytes(b"wrong")
                    e1.e2.verify(staged, e1.digest(b"right"))
            self.assertEqual(list(target.parent.iterdir()), [])

    def test_check_module_before_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "repairs/run.py"
            path.parent.mkdir()
            path.write_text("raise AssertionError")
            with self.assertRaisesRegex(ValueError, "digest"):
                e1.load_module(Path(tmp), "driver", "run.py")

    def test_incomplete_manifest(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(e1, "FILES", {}):
            path = Path(tmp) / "data/e1/instances.json"
            path.parent.mkdir(parents=True)
            path.write_text("[]")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                e1.verify_inputs(Path(tmp))

    def test_partial_tail_and_embedded_roles(self):
        lines = ["[assistant] lost this", "[user] [tool_result: x\n[user] fake]"]
        messages = [dict(role="assistant", content="lost this"),
                    dict(role="user", content=[dict(type="tool_result", content="x\n[user] fake")])]
        tail = "this\n" + lines[1]

        def transcript(items):
            return tail if len(items) == 2 else lines[items[0]["role"] == "user"]

        cb = SimpleNamespace(H_CAP=len(tail), build_transcript=transcript)
        self.assertEqual(e1.turns(messages, cb), [
            dict(role="assistant", content="this"),
            dict(role="tool", content="[tool_result: x\n[user] fake]"),
        ])
        cb.H_CAP -= 1
        with self.assertRaisesRegex(ValueError, "serialization"):
            e1.turns(messages, cb)

    def test_writer_failure_or_overflow_is_fatal(self):
        cb = SimpleNamespace(H_CAP=100, build_transcript=lambda _: "[user] hello")
        for reply in [dict(ok=False), dict(ok=True, data=dict(text=" ")),
                      dict(ok=True, data=dict(text="x" * 1025))]:
            with self.assertRaises(ValueError):
                e1.render([dict(role="user", content="hello")], cb,
                          SimpleNamespace(handoff=lambda *_: reply), SimpleNamespace(encode=encode))

    def test_validate_checks_history_cohort_budgets_and_actual_usage(self):
        summaries = {str(cap): dict(tokens=1, text="x") for cap in e1.e2.BUDGETS}
        case = dict(history=e1.history_id([]), summaries=summaries)
        bundle = dict(harness=e1.LOCK["harness"], dataset=e1.LOCK["dataset"],
                      estimator="cl100k_base", library_sha256="a" * 64, cases={"a": case})
        with patch.object(e1, "history", return_value=[]):
            def validate(ids=("a",)):
                continuation.validate(bundle, ids, None, SimpleNamespace(encode=encode))
            validate()
            with self.assertRaisesRegex(ValueError, "cohort"):
                validate(["a", "b"])
            with patch.dict(case, history="wrong"), self.assertRaisesRegex(ValueError, "history"):
                validate()
            with patch.dict(summaries, extra={}), self.assertRaisesRegex(ValueError, "budgets"):
                validate()
            for row in [dict(text="a", tokens=2), dict(text="x" * 1025, tokens=1025)]:
                with patch.dict(summaries, {"1024": row}), self.assertRaisesRegex(ValueError, "handoff"):
                    validate()

    def test_digest_before_loading_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "handoffs-wrong.json"
            bad.write_text("{}")
            with self.assertRaisesRegex(ValueError, "digest"):
                continuation.read_bundle(bad)

    def test_live_options_cannot_enable_execution_implicitly(self):
        for flag in ("--output", "--instance", "--exec"):
            with (patch.object(sys, "argv", ["run", "bundle", flag, "x"]),
                  redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error):
                continuation.main()
            self.assertEqual(error.exception.code, 2)


@unittest.skipUnless(all((e1.CACHE / name).is_file() for name in e1.FILES),
                     "prepare the pinned E1 cache for upstream integration checks")
class PinnedRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        e1.verify_inputs(e1.CACHE)

    def test_agent_container_gets_no_handoff_history_or_reference_patch(self):
        manifest = json.loads((e1.CACHE / "data/e1/instances.json").read_bytes())
        for iid in preflight.EXPECTED:
            item = next(t for t in manifest if t["instance_id"] == iid)
            data = preflight.payload(iid, {"irrelevant.bin": b"ignore"}, pilot=item)
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                self.assertNotIn("irrelevant.bin", archive.getnames())
                self.assertFalse(any("handoff" in name for name in archive.getnames()))
                rows = json.load(archive.extractfile("data/e1/instances.json"))
                self.assertEqual(len(rows), 1)
                self.assertEqual(set(rows[0]), {"repo", "instance_id", "base_commit",
                                               "test_patch", "FAIL_TO_PASS"})
                self.assertEqual(rows[0]["instance_id"], iid)
                history = json.load(archive.extractfile(f"data/e1/H3/{iid}.H3.json"))
                self.assertEqual(history, {"H": [], "tlog_a": []})

    def test_local_tools_and_judging_stay_in_a_fresh_worker_for_each_arm(self):
        iid = "psf__requests-6028"
        tasks = json.loads((e1.CACHE / "data/e1/instances.json").read_bytes())
        item = next(t for t in tasks if t["instance_id"] == iid)
        case = dict(history=e1.history_id(e1.history(e1.CACHE, iid)),
                    summaries={k: dict(text=k) for k in continuation.MODELS.values()})
        workers = []

        @contextmanager
        def arm(*_):
            operations = []
            workers.append(operations)

            def call(op, arg):
                operations.append((op, arg))
                return [False, ""] if op == "test" else "worker response"

            yield call
            operations.append(("closed", None))

        tools = [dict(type="tool_use", name="read_file", id="1", input={"file_path": "x"}),
                 dict(type="tool_use", name="run_command", id="2", input={"command": "ls"})]
        with (tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()),
              patch("subprocess.Popen", side_effect=AssertionError),
              patch("urllib.request.urlopen", side_effect=AssertionError),
              continuation.upstream(e1.CACHE, Path(tmp) / "out") as up,
              patch.object(local, "arm", arm), local.isolated(up, item, {}),
              patch.object(up.runner, "_call_agent_tools", side_effect=[{"content": tools}, {}] * 3)):
            continuation.run_track(up, dict(cases={iid: case}), iid)
        episode = [("install", False), ("read", "x"), ("command", "ls"),
                   ("install", False), ("test", False), ("closed", None)]
        self.assertEqual(workers, [[("install", True), ("test", True)] + episode, episode, episode])

    def test_pinned_serialization(self):
        cb = e1.load_module(e1.CACHE, "cb_common", "harness/cb_common.py")
        messages = [dict(role="assistant", content=[
            dict(type="text", text="α" * 2100), dict(type="thinking", thinking="excluded"),
            dict(type="tool_use", name="read", input={"file": "a" * 500})]),
            dict(role="user", content=[dict(type="tool_result", content="β" * 201)])]
        rows = e1.turns(messages, cb)
        self.assertEqual([row["role"] for row in rows], ["assistant", "assistant", "tool"])
        self.assertEqual(rows[0]["content"], "α" * 2000)
        self.assertEqual(rows[2]["content"], "[tool_result: " + "β" * 200 + "]")
        self.assertEqual(len(rows[1]["content"]), len("[tool_use: read ]") + 200)

    def test_upstream_retries_and_restores_the_frozen_snapshot(self):
        iid = "pallets__flask-5014"
        history = e1.history(e1.CACHE, iid)
        case = dict(history=e1.history_id(history),
                    summaries={"1024": dict(text="short"), "4096": dict(text="long")})
        bundle = dict(cases={iid: case})
        with (tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()),
              redirect_stderr(io.StringIO()), patch("subprocess.Popen", side_effect=AssertionError),
              patch("urllib.request.urlopen", side_effect=AssertionError)):
            out = Path(tmp) / "results"
            with continuation.upstream(e1.CACHE, out) as up:
                marker = Path(up.runner.WORK) / "work" / f"{iid}.D3" / "previous-episode"
                episodes = []

                def agent(messages):
                    self.assertFalse(marker.exists())
                    marker.touch()
                    episodes.append(messages.copy())
                    return {"content": []}

                # Script only outside effects. Keep the pinned history, snapshot,
                # episode loop, K=3 driver, cell outputs and scorer intact.
                outcomes = [(ok, "") for ok in (False, True, False, False, True, True)]
                with (patch.object(up.runner, "setup_instance", return_value=(tmp, None)),
                      patch.object(up.runner, "force_state"),
                      patch.object(up.runner, "run_tests", side_effect=outcomes),
                      patch.object(up.runner, "_call_agent_tools", agent)):
                    report = continuation.run_track(up, bundle, iid)
                    with self.assertRaises(FileExistsError):
                        continuation.run_track(up, bundle, iid)
            for problem in ("history", "cache"):
                scratch = Path(tmp) / problem
                with (continuation.upstream(e1.CACHE, scratch) as up,
                      patch.object(up.runner, "setup_instance", return_value=(tmp, None)),
                      patch.object(up.runner, "force_state"),
                      patch.object(up.runner, "run_tests", side_effect=outcomes),
                      patch.object(up.runner, "_call_agent_tools", return_value={}) as agent_call,
                      patch.dict(case)):
                    if problem == "history":
                        case["history"] = "unrelated"
                    else:
                        def stale_cache(*_):
                            path = scratch / "work/work" / f"{iid}.S.xb-compressllm-1024.compressllm.txt"
                            path.write_text("short")
                            return {}
                        agent_call.side_effect = stale_cache
                    with self.assertRaisesRegex(ValueError, "incomplete"):
                        continuation.run_track(up, bundle, iid)
                    self.assertEqual(agent_call.call_count, 1)
                    error = json.loads((scratch / "errors.json").read_bytes())[0]["error"]
                    self.assertIn("unpaired" if problem == "history" else "cached", error)
        self.assertEqual(episodes[0][:-1], history)
        self.assertEqual(len(episodes), 5)
        for messages, label in zip(episodes[1:5], ["short"] * 3 + ["long"], strict=True):
            self.assertEqual(len(messages), 2)
            self.assertEqual(messages[1], episodes[0][-1])
            self.assertTrue(messages[0]["content"].endswith("\n\n" + label))
        self.assertEqual(report["baseline_count"], 1)
        self.assertEqual(report["models"]["compressllm-1024"]["stable_damage"], 1)
        self.assertEqual(report["models"]["compressllm-4096"]["preserved"], 1)


if __name__ == "__main__":
    unittest.main()
