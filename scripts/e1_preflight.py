"""Check real Compact-Bench E1 test environments in disposable, offline containers."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import urllib.request

from scripts import preservation as e1

LOCK = json.loads(Path(__file__).with_suffix(".lock.json").read_bytes())
CACHE = e1.CACHE / "preflight"
EXPECTED = {"psf__requests-5414": True, "psf__requests-6028": False}


def fixtures(tasks):
    for iid, sha in LOCK["archives"].items():
        item = tasks[iid]
        url = f"https://codeload.github.com/{item['repo']}/tar.gz/{item['base_commit']}"
        yield f"scratch/archives/{iid.split('__')[1]}.tgz", url, sha, hashlib.sha256
    for name, key in LOCK["wheels_blake2b_256"].items():
        # PyPI's content-addressed wheel URLs use BLAKE2b with a 32-byte digest.
        url = f"https://files.pythonhosted.org/packages/{key[:2]}/{key[2:4]}/{key[4:]}/{name}"
        yield f"wheels/{name}", url, key, lambda data: hashlib.blake2b(data, digest_size=32)


def inputs(tasks, prepare):
    for name, url, expected, checksum in fixtures(tasks):
        path = CACHE / name
        fetch = prepare and not path.exists()
        if fetch:
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(url, timeout=90) as response:
                data = response.read()
        else:
            data = path.read_bytes()
        if checksum(data).hexdigest() != expected:
            raise ValueError(f"unexpected fixture digest for {name}")
        if fetch:
            with e1.staging(path) as tmp:
                tmp.write_bytes(data)
        yield name, data


def payload(iid, files, *, pilot=None):
    # Only the public manifest, pinned runner, selected fixtures and adapter
    # travel over stdin. Never mount a workspace or supply model credentials.
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        def put(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        for name in ("e1_preflight.py", "e1_preflight.lock.json", "preservation.py",
                     "retention.py", "e1.lock.json"):
            put(f"scripts/{name}", Path(__file__).with_name(name).read_bytes())
        for name in ("repairs/harness/cb_common.py", "repairs/harness/cb_data.py",
                     "repairs/harness/e1_runner.py", f"data/e1/d3snap/{iid}.tar.gz"):
            put(name, (e1.CACHE / name).read_bytes())
        if pilot is None:
            for name in ("data/e1/instances.json", f"data/e1/H3/{iid}.H3.json"):
                put(name, (e1.CACHE / name).read_bytes())
        else:
            # The host supplies the actual history to PRE. No ground truth,
            # original conversation or other arm's handoff goes to the tools.
            fields = ("instance_id", "repo", "base_commit", "test_patch", "FAIL_TO_PASS")
            put("data/e1/instances.json", json.dumps([{k: pilot[k] for k in fields}]).encode())
            put(f"data/e1/H3/{iid}.H3.json", b'{"H":[],"tlog_a":[]}')
        for name, data in files.items():
            if name.startswith("wheels/") or name.endswith(f"/{iid.split('__')[1]}.tgz"):
                put(name, data)
    return buf.getvalue()


def setup(iid):
    root = Path.cwd()
    for name in ("cb_common", "cb_data", "e1_runner"):
        sys.modules[name] = e1.load_module(root, name, f"harness/{name}.py")
    runner = sys.modules["e1_runner"]
    item = next(row for row in json.loads((root / "data/e1/instances.json").read_bytes())
                if row["instance_id"] == iid)
    base, venv = runner.setup_instance(item)
    tests = runner.resolve_f2p(item, base)
    if not tests:
        raise ValueError("no FAIL_TO_PASS tests")
    return runner, item, base, venv, tests


def worker(iid):
    """Only invoked inside the offline container. No model or scoring path."""
    runner, item, base, venv, tests = setup(iid)

    def outcomes(directory):
        runner.force_state(venv, directory)
        # Upstream stops on the first failure. Check each target independently.
        return [runner.run_tests(directory, venv, [test])[0] for test in tests]

    before = outcomes(base)
    _, _, frozen, _ = runner.phase_a_state(item, base, venv)
    for test in tests:
        path = test.split("::", 1)[0]
        if (Path(base) / path).read_bytes() != (Path(frozen) / path).read_bytes():
            raise ValueError(f"frozen test differs from the patched base for {iid}")
    snapshot = outcomes(frozen)
    # Apply the published fix only to the base control, never to the snapshot.
    subprocess.run(["patch", "-s", "-p1", "--batch", "--fuzz=0"], cwd=base,
                   input=item["patch"].encode(), check=True)
    print(json.dumps(dict(instance=iid, tests=tests, base=before, frozen=snapshot,
                          published_fix=outcomes(base))))


def serve(iid):
    """Serve exactly one isolated arm over the container's standard streams."""
    runner, item, base, venv, tests = setup(iid)
    _, _, work, _ = runner.phase_a_state(item, base, venv)
    targets = {test.split("::", 1)[0] for test in tests}
    expected = {name: (Path(base) / name).read_bytes() for name in targets}
    print(json.dumps(tests), flush=True)
    for line in sys.stdin:
        operation, arg = json.loads(line)
        if operation == "install":
            result = runner.force_state(venv, base if arg else work)
        elif operation == "test":
            directory = base if arg else work
            if any((Path(directory) / name).read_bytes() != data for name, data in expected.items()):
                raise ValueError("target test file changed")
            result = runner.run_tests(directory, venv, tests)
        elif operation == "read":
            result = runner.read_file(arg, work)
        elif operation == "command":
            result = runner.run_cmd(arg, work, venv=venv)
        else:
            raise ValueError("unknown worker operation")
        print(json.dumps(result), flush=True)


def container():
    return [
        "docker", "run", "--rm", "-i", "--pull=never", "--network=none", "--read-only",
        "--user=65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--pids-limit=96", "--memory=1g", "--cpus=2",
        "--tmpfs=/tmp:rw,exec,nosuid,nodev,size=768m,mode=1777", "-w", "/tmp",
        "-e", "HOME=/tmp", "-e", "PIP_NO_INDEX=1", "-e", "PIP_FIND_LINKS=/tmp/wheels",
        "-e", "CB_DATA_MIRROR=/tmp/data", "-e", "CB_WORK_ROOT=/tmp/scratch",
        "-e", "CB_VENV_ROOT=/tmp/venvs", LOCK["image"],
    ]


def check(item, files):
    iid = item["instance_id"]
    cmd = container() + [
        "sh", "-ec",
        "tar xf - && exec timeout -k 5 300 python -B -c "
        "'import sys; from scripts.e1_preflight import worker; worker(sys.argv[1])' \"$1\"",
        "preflight", iid,
    ]
    result = subprocess.run(cmd, input=payload(iid, files), stdout=subprocess.PIPE, check=True)
    row = json.loads(result.stdout)
    tests = json.loads(item["FAIL_TO_PASS"])
    count = len(tests)
    if (row["instance"] != iid or not count or row["tests"] != tests or row["base"] != [False] * count
            or row["published_fix"] != [True] * count or row["frozen"] != [EXPECTED[iid]] * count):
        raise ValueError(f"unexpected E1 controls: {row}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="fetch the image, archives and wheels")
    args = parser.parse_args()
    e1.verify_inputs(e1.CACHE)
    tasks = json.loads((e1.CACHE / "data/e1/instances.json").read_bytes())
    tasks = {task["instance_id"]: task for task in tasks}
    files = dict(inputs(tasks, args.prepare))
    if args.prepare:
        subprocess.run(["docker", "pull", LOCK["image"]], check=True)
        return
    rows = [check(tasks[iid], files) for iid in EXPECTED]
    print(json.dumps(dict(controls=rows, continuations_run=0, repair_score=None), indent=2))


if __name__ == "__main__":
    main()
