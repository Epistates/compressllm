"""Check an E1 bundle offline. Only --execute runs untrusted code and inference."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from unittest.mock import patch

from scripts import preservation as e1

MODELS = {f"compressllm-{cap}": str(cap) for cap in e1.e2.BUDGETS}
VARIANT = "compressllm"


def validate(bundle, ids, cache, encoder):
    if (bundle["harness"] != e1.LOCK["harness"] or bundle["dataset"] != e1.LOCK["dataset"]
            or bundle["estimator"] != "cl100k_base"
            or not re.fullmatch("[a-f0-9]{64}", bundle["library_sha256"])
            or set(bundle["cases"]) != set(ids)):
        raise ValueError("wrong E1 inputs or cohort")
    for iid, case in bundle["cases"].items():
        if case["history"] != e1.history_id(e1.history(cache, iid)):
            raise ValueError(f"wrong history for {iid}")
        if set(case["summaries"]) != set(MODELS.values()):
            raise ValueError(f"wrong budgets for {iid}")
        for cap, row in case["summaries"].items():
            count = len(encoder.encode(row["text"], disallowed_special=()))
            if not row["text"].strip() or count != row["tokens"] or count > int(cap):
                raise ValueError(f"invalid handoff for {iid} at {cap}")


def read_bundle(path):
    data = path.read_bytes()
    if path.name != f"handoffs-{e1.digest(data)}.json":
        raise ValueError("E1 bundle digest mismatch")
    bundle = json.loads(data)
    ids = e1.verify_inputs(path.parent)
    validate(bundle, ids, path.parent, e1.tokenizer(path.parent))
    return bundle


@contextmanager
def upstream(cache, out):
    # The upstream modules bind paths at import and use short absolute imports.
    env = dict(CB_DATA_MIRROR=str(cache / "data"), CB_REGENERATE_STATE="0", CB_S_ROUND="")
    if out:
        env.update(CB_WORK_ROOT=str(out / "work"), CB_VENV_ROOT=str(out / "venvs"),
                   CB_RESULTS_ROOT=str(out))
    with patch.dict(os.environ, env), patch.dict(sys.modules), patch.object(sys, "path", sys.path[:]):
        for name in ("cb_common", "cb_data", "e1_runner", "e1_xb"):
            sys.modules[name] = e1.load_module(cache, name, f"harness/{name}.py")
        score = e1.load_module(cache, "score_e1", "scripts/score_e1.py")
        sys.modules["score_e1"] = score
        yield SimpleNamespace(out=out, common=sys.modules["cb_common"], data=sys.modules["cb_data"],
                              runner=sys.modules["e1_runner"], cell=sys.modules["e1_xb"],
                              score=score, driver=e1.load_module(cache, "driver", "run.py"))


def run_track(up, bundle, instance):
    """Keep upstream PRE, POST, disagreement retries and scoring in charge."""
    out = up.out
    cases = bundle["cases"]
    selected = [instance] if instance is not None else list(cases)
    eligible = set(selected) - up.score.EXCLUDE
    if not eligible or not set(selected) <= cases.keys():
        raise ValueError("select an eligible E1 instance")

    def launch(module, iid, model, variant, round_number=None):
        if module != "harness.e1_xb" or variant != VARIANT or model not in MODELS:
            raise ValueError("unexpected upstream invocation")
        case = cases[iid]
        text = case["summaries"][MODELS[model]]["text"]

        def summary(messages, backbone, prompt):
            if (backbone, prompt) != (model, variant) or e1.history_id(messages) != case["history"]:
                raise ValueError(f"unpaired POST for {iid}")
            return text

        suffix = f".r{round_number}" if round_number else ""
        # e1_xb skips compress_x entirely if an upstream summary cache exists.
        cached = out / "work/work" / f"{iid}.S.xb-{model}.{variant}{suffix}.txt"
        if cached.exists():
            raise ValueError(f"unexpected cached handoff for {iid}")
        with (patch.object(up.cell, "compress_x", summary),
              patch.object(up.common, "S_ROUND", str(round_number or "")),
              patch.object(up.common, "S_SFX", suffix),
              patch.object(sys, "argv", [module, iid, model, variant])):
            up.cell.main()
        result = out / f"{iid}__xb-{model}.{variant}{suffix}.json"
        row = json.loads(result.read_bytes())
        if (row["S"] != text or row["round"] != (round_number or 1)
                or type(row["post_pass"]) is not bool):
            raise ValueError(f"unexpected POST result for {iid}")

    args = SimpleNamespace(model=list(MODELS), instance=selected, limit=0, prompt=VARIANT, rounds=3)
    out.mkdir(parents=True, exist_ok=False)
    with patch.object(up.driver, "launch", launch):
        success = up.driver.task_track(args, up.common, up.data.ensure_data, out)
    report = json.loads((out / "task_report.json").read_bytes())
    if (not success or report["errors"] or report["requested_instances"] != len(selected)
            or report["baseline_count"] != len(eligible) or report["models"].keys() != MODELS.keys()
            or any(r["pending_verification"] or r["missing_first_round"]
                   for r in report["models"].values())):
        raise ValueError(f"incomplete E1 run, inspect {out}/errors.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--execute", action="store_true", help="run in a disposable Linux worker only")
    parser.add_argument("--output", type=Path, help="new directory for a live run")
    parser.add_argument("--instance", help="single eligible instance for a live pilot")
    args = parser.parse_args()
    if args.execute:
        if sys.platform != "linux" or not args.output:
            parser.error("--execute requires Linux and --output")
        if not all(os.environ.get(k) for k in ("CB_AGENT_MODEL", "CB_MESSAGES_URL", "CB_PYTHON")):
            parser.error("set CB_AGENT_MODEL, CB_MESSAGES_URL and CB_PYTHON explicitly")
    elif args.output or args.instance:
        parser.error("--output and --instance require --execute")

    path = args.bundle.resolve(strict=True)
    bundle = read_bundle(path)
    out = args.output.resolve() if args.output else None
    with upstream(path.parent, out) as up:
        if not args.execute:
            ids = set(bundle["cases"])
            print(json.dumps(dict(tasks=len(ids), eligible=len(ids - up.score.EXCLUDE),
                                  handoffs=len(ids) * len(MODELS), continuations_run=0,
                                  repair_score=None)))
            return
        up.common.key_for_model(up.common.AGENT_MODEL)
        report = run_track(up, bundle, args.instance)
        run = dict(bundle=path.name, agent=up.common.AGENT_MODEL, instance=args.instance,
                   adapter_sha256=e1.digest(Path(__file__).read_bytes()),
                   harness=bundle["harness"], dataset=bundle["dataset"], budgets=MODELS)
        up.common.save_json(str(out / "completed.json"), run)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
