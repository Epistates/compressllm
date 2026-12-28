"""Replay the frozen branching pilot locally. Only --run enables LM Studio calls."""
import argparse
import fcntl
import http.client
import json
import os
import sys
from collections import Counter
from tempfile import NamedTemporaryFile

from . import future_screen, futures
from .change_pilot import key, unique_fields
from .continuity import BASE
from .future_transfer import Transfer
from .futures import encode, parse_writes
from .gap_replay import offline

MODEL = "qwen/qwen4-35b-a3b"
OUTPUT = BASE / "results" / "futures"


def output_dir(pilot, model):
    # Never interpolate a provider-supplied ID into a filesystem path.
    return OUTPUT / pilot.STAMP[:12] / key(model)[:16]


def payload(job, model=MODEL):
    return dict(model=model, messages=job["messages"], temperature=0, max_tokens=256,
                stream=False, reasoning_effort="none",
                response_format=dict(type="json_schema", json_schema=dict(
                    name="answers", strict=True, schema=job["schema"])))


def complete(body):
    conn = http.client.HTTPConnection("127.0.0.1", 1234, timeout=240)
    try:
        conn.request("POST", "/v1/chat/completions", encode(body).encode(),
                     {"Content-Type": "application/json"})
        reply = conn.getresponse()
        if reply.status != 200:
            raise RuntimeError(f"LM Studio returned HTTP {reply.status} for {body['model']}")
        data = reply.read(1_048_577)
        if len(data) > 1_048_576:
            raise ValueError("unexpectedly large provider response")
        return json.loads(data, object_pairs_hook=unique_fields)
    finally:
        conn.close()


def parse(raw, model=MODEL):
    if raw["model"] != model or len(raw["choices"]) != 1:
        raise ValueError("unexpected model or choice count")
    choice, usage = raw["choices"][0], raw["usage"]
    message = choice["message"]
    if (message.get("reasoning_content") or message.get("reasoning")
            or (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")):
        raise ValueError("unexpected reasoning mode")
    if not all(type(usage[k]) is int and usage[k] >= 0 for k in ("prompt_tokens", "completion_tokens")):
        raise ValueError("invalid provider usage")
    if (choice["finish_reason"] != "stop" or message.get("refusal") or message.get("tool_calls")
            or not isinstance(message.get("content"), str)):
        return None
    try:
        obj = json.loads(message["content"], object_pairs_hook=unique_fields)
        # Reject nonfinite values and lone surrogates before they poison a checkpoint.
        json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
        return obj if isinstance(obj, dict) else None
    except (ValueError, TypeError, RecursionError):
        return None


def publish(path, text):
    """Atomically publish once. Never replace a saved response or wave."""
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"replay differs from {path.name}")
        return
    with NamedTemporaryFile(mode="w", dir=path.parent) as tmp:
        tmp.write(text)
        tmp.flush()
        os.link(tmp.name, path)


def replay(out, panel, tokens, mode=None, infer=complete, *, pilot=futures, model=MODEL,
           capture_reads=None):
    if isinstance(pilot, Transfer) and pilot.reader != model:
        raise ValueError("transfer reader differs from requested model")
    run = pilot.experiment(panel, tokens)
    stage, jobs = next(run)
    usage = Counter()
    diagnostics = {}
    # Requests are issued serially in sorted order. A gap followed by saved work
    # indicates a damaged run, never an invitation to sample a replacement.
    remaining = set((out / "raw").glob("*.json"))
    checkpoints = set(out.glob("*.jsonl"))
    report = out / "report.json"
    previous = pilot.STAMP
    while True:
        answers, receipts = {}, []
        wave = out / f"{stage}.jsonl"
        diagnostics[stage] = Counter()
        live = mode == "all" or (mode in ("roots", "blind") and mode == stage)
        if live:
            (out / "raw").mkdir(exist_ok=True)
        for i, name in enumerate(sorted(jobs), 1):
            path = out / "raw" / f"{name}.json"
            body = payload(jobs[name], model)
            identity = key([previous, body])
            saved = path in remaining
            if saved:
                remaining.remove(path)
                receipt = json.loads(path.read_text(), object_pairs_hook=unique_fields)
                if receipt["request"] != identity:
                    raise ValueError(f"request or earlier wave changed at {stage} {name}")
                raw = receipt["raw"]
                if receipt.get("digest") != key([identity, raw]):
                    raise ValueError(f"damaged receipt at {stage} {name}")
            elif remaining or checkpoints or report.exists():
                raise ValueError(f"missing receipt before saved work at {stage} {name}")
            elif live:
                raw = infer(body)
            else:
                print(f"{stage} pending, {len(answers)}/{len(jobs)} replayed", file=sys.stderr)
                return None
            answers[name] = parse(raw, model)
            if answers[name] is None:
                reason = raw["choices"][0]["finish_reason"]
                diagnostics[stage]["truncated" if reason == "length" else "unusable"] += 1
            receipts.append(key(raw))
            if not saved:
                publish(path, encode(dict(request=identity, raw=raw, digest=key([identity, raw]))))
                if i == 1 or i % 25 == 0:
                    print(f"{stage} {i}/{len(jobs)}", file=sys.stderr, flush=True)
            usage.update(requests=1, input=raw["usage"]["prompt_tokens"],
                         output=raw["usage"]["completion_tokens"])
        lines = "".join(encode(dict(id=k, response=v)) + "\n" for k, v in answers.items())
        if wave in checkpoints:
            checkpoints.remove(wave)
            if wave.read_text() != lines:
                raise ValueError(f"replay differs from {wave.name}")
        elif remaining or checkpoints or report.exists():
            raise ValueError(f"missing checkpoint before saved work at {stage}")
        elif live:
            publish(wave, lines)
        elif jobs:
            print(f"{stage} awaiting checkpoint", file=sys.stderr)
            return None
        if capture_reads is not None and stage in future_screen.READS:
            for name, job in jobs.items():
                capture_reads[name] = job, answers[name]
        previous = key([previous, stage, receipts, lines])
        print(f"{stage} complete, {len(jobs)} requests, checkpoint {previous[:12]}",
              file=sys.stderr, flush=True)
        if stage == "blind":
            print(encode(pilot.blind_screen(panel, answers)), file=sys.stderr)
            if mode == "blind":
                return None
        if stage == "roots":
            stats = {}
            parse_writes(answers, tokens, stats)
            print(f"{len(jobs)-stats['invalid']}/{len(jobs)} valid opening memories, "
                  f"{stats['over_budget']} over budget, {stats['malformed']} malformed",
                  file=sys.stderr)
            if mode == "roots":
                return None
        try:
            stage, jobs = run.send(answers)
        except StopIteration as done:
            if remaining or checkpoints:
                raise ValueError("unmatched receipts or checkpoints")
            result = dict(model=model, panel=pilot.STAMP, checkpoint=previous, provider=usage,
                          provider_failures=diagnostics, **done.value)
            if report.exists() and report.read_text() != encode(result) + "\n":
                raise ValueError("replay differs from report.json")
            return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    panels = parser.add_mutually_exclusive_group()
    panels.add_argument("--screen", action="store_true", help="select the smaller one-update screen")
    panels.add_argument("--interpret", choices=("alias", "transfer"), help="select a frozen interpretation pilot")
    parser.add_argument("--model", default=MODEL, help="exact LM Studio model ID for this run")
    parser.add_argument("--writers", nargs="+", metavar="ID",
                        help="compare completed screens using --model as the common reader")
    parser.add_argument("--run", choices=("roots", "blind", "all"), help="allow loopback inference")
    args = parser.parse_args()
    if args.run == "blind" and not args.interpret:
        parser.error("--run blind requires --interpret")
    if any(not name or name != name.strip() for name in [args.model, *(args.writers or [])]):
        parser.error("expected a nonempty model ID without surrounding whitespace")
    if args.writers:
        if not args.screen or args.run == "roots":
            parser.error("--writers requires --screen and has no opening wave")
        if len(set(args.writers)) != len(args.writers):
            parser.error("supply distinct writer IDs")
    if not args.run:
        sys.addaudithook(offline)
    pilot = future_screen if args.screen else futures
    if args.interpret:
        if args.run == "roots":
            parser.error("--interpret has no roots stage")
        from .interpret import Pilot
        pilot = Pilot(args.interpret)
    panel, tokens = pilot.frozen_panel()
    if args.writers:
        sources = {}
        for writer in sorted(args.writers):
            reads = {}
            report = replay(output_dir(pilot, writer), panel, tokens, pilot=pilot,
                            model=writer, capture_reads=reads)
            if report is None:
                parser.error(f"incomplete screen for {writer}")
            sources[writer] = report, reads
        pilot = Transfer(args.model, sources)
        print(f"{len(pilot.pending)} new reads, {len(pilot.cached)} reused", file=sys.stderr)
    out = output_dir(pilot, args.model)
    print(f"{args.model} in {out}", file=sys.stderr)
    if args.run:
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = replay(out, panel, tokens, args.run, pilot=pilot, model=args.model)
            if result:
                publish(out / "report.json", encode(result) + "\n")
    else:
        result = replay(out, panel, tokens, pilot=pilot, model=args.model)
    if result:
        print(encode(result))


if __name__ == "__main__":
    main()
