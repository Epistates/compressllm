"""Run one verified E1 pilot via local LM Studio and offline Docker workers."""
import argparse
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from unittest.mock import patch
import urllib.request

from scripts import e1_continue as track, e1_preflight as sandbox, preservation as e1

MODEL = "qwen/qwen4-35b-a3b"
SERVER = "http://127.0.0.1:1234"


@contextmanager
def arm(item, files):
    iid = item["instance_id"]
    data = sandbox.payload(iid, files, pilot=item)
    cmd = sandbox.container() + [
        "sh", "-ec", 'head -c "$1" | tar xf - && exec timeout -k 5 3600 python -B -c '
        "'import sys; from scripts.e1_preflight import serve; serve(sys.argv[1])' \"$2\"",
        "pilot", str(len(data)), iid,
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def receive():
            line = proc.stdout.readline(65536)
            if not line.endswith(b"\n"):
                raise RuntimeError("missing or oversized E1 worker reply")
            return json.loads(line)

        def call(operation, arg):
            proc.stdin.write(json.dumps([operation, arg]).encode() + b"\n")
            proc.stdin.flush()
            return receive()

        proc.stdin.write(data)
        proc.stdin.flush()
        if receive() != json.loads(item["FAIL_TO_PASS"]):
            raise ValueError("unexpected test selection")
        yield call


@contextmanager
def isolated(up, item, files):
    """Keep the upstream driver, episode and scoring on the host, all task code in Docker."""
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        base, work, snapshot = (root / s for s in ("base", "work", "snapshot"))
        # e1_xb copies this directory on POST. The actual checkout is restored
        # by phase_a_state inside a fresh container at every setup_instance.
        snapshot.mkdir()
        workers = stack.enter_context(ExitStack())
        call = None

        def setup(instance):
            nonlocal call
            if instance != item:
                raise ValueError("unexpected task")
            workers.close()
            call = workers.enter_context(arm(item, files))
            return base, None

        def phase(instance, *_):
            return (*up.runner._load_H(instance["instance_id"]), work, snapshot)

        def tests(path, venv, selected):
            if selected != json.loads(item["FAIL_TO_PASS"]):
                raise ValueError("test selection changed")
            passed, error = call("test", path == base)
            if type(passed) is not bool or not isinstance(error, str):
                raise ValueError("invalid test result")
            return passed, error

        stack.enter_context(patch.multiple(
            up.runner, setup_instance=setup, phase_a_state=phase, run_tests=tests,
            force_state=lambda venv, path: call("install", path == base),
            read_file=lambda name, cwd: call("read", name),
            run_cmd=lambda cmd, cwd, venv: call("command", cmd),
        ))
        yield


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("LM Studio redirect refused")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--instance", required=True, choices=sandbox.EXPECTED)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", required=True)
    args = parser.parse_args()
    path = args.bundle.resolve(strict=True)
    if path.parent != e1.CACHE.resolve():
        parser.error("use a verified bundle in the default E1 cache")
    bundle = track.read_bundle(path)
    tasks = json.loads((path.parent / "data/e1/instances.json").read_bytes())
    tasks = {item["instance_id"]: item for item in tasks}
    files = dict(sandbox.inputs(tasks, False))
    out = args.output.resolve()
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with client.open(SERVER + "/api/v1/models", timeout=5) as r:
        models = json.load(r)["models"]
    model = next(m for m in models if m["key"] == MODEL)
    loaded = next((m for m in model["loaded_instances"] if m["id"] == MODEL), None)
    if not loaded:
        parser.error(f"load {MODEL} before starting the pilot")
    calls = []

    def send(req):
        start = time.monotonic()
        if req.full_url != SERVER + "/v1/messages" or json.loads(req.data)["model"] != MODEL:
            raise ValueError("unexpected inference destination or model")
        with client.open(req, timeout=300) as r:
            response = json.load(r)
        if not response.get("content"):
            raise ValueError("empty continuation response")
        info = dict(seconds=round(time.monotonic() - start, 2), usage=response.get("usage"),
                    stop=response.get("stop_reason"), blocks=[b["type"] for b in response["content"]])
        print(f"[agent] {len(calls) + 1} {info}", flush=True)
        calls.append(info)
        return response

    env = dict(CB_MESSAGES_URL=SERVER + "/v1/messages", CB_AGENT_MODEL=MODEL,
               CB_API_KEY="local", CB_API_KEY_QWEN="local")
    with (patch.dict(os.environ, env), track.upstream(path.parent, out) as up,
          isolated(up, tasks[args.instance], files), patch.object(up.common, "post_with_retry", send)):
        report = track.run_track(up, bundle, args.instance)
        run = dict(bundle=path.name, instance=args.instance, agent=MODEL, calls=calls,
                   variant=model.get("selected_variant"), context=loaded["config"]["context_length"],
                   image=sandbox.LOCK["image"], harness=bundle["harness"], dataset=bundle["dataset"],
                   budgets=track.MODELS, adapter_sha256=e1.digest(Path(__file__).read_bytes()))
        up.common.save_json(str(out / "completed.json"), run)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
