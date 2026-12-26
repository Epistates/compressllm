"""Check the work_sync example's exact frames with independent per-message compression."""
from collections import defaultdict
import json
import sys
import zlib


def compressed(cost):
    frames = cost["frames"]
    if len(frames) != cost["polls"] or any(len(frame) != 6 for frame in frames):
        raise ValueError("incomplete request/response capture")
    result = {}
    for i, name in enumerate(("replay", "fresh", "grouped")):
        raw = packed = 0
        for frame in frames:
            for message in frame[2*i:2*i+2]:
                body = message.encode("utf-8")
                raw += len(body)
                packed += len(zlib.compress(body, level=6))
        if raw != cost[name]:
            raise ValueError(f"wire length mismatch for {name}")
        result[name] = packed
    return result


def packed_bytes(pair):
    if len(pair) != 2:
        raise ValueError("expected request and reply")
    return sum(len(zlib.compress(msg.encode("utf-8"), level=6)) for msg in pair)


def bounded(records):
    # A FIFO of previous host checkpoints retains a reader's base for K steps.
    # A per-reader cache instead keeps one acknowledged view until the next poll.
    capacities = (1, 2, 4, 8)
    totals = defaultdict(int)
    misses = {k: 0 for k in capacities}
    pending = []
    delays = []
    last = None
    for step, record in enumerate(records):
        if record["step"] != step:
            raise ValueError("missing or reordered checkpoint")
        totals["one_item_each_step"] += packed_bytes(record["item"])
        if step:
            totals["stale_due_steps"] += record["stale"]
            if record["change"] in ("revoke_task", "revoke_check"):
                pending.append(step)
        if "poll" not in record:
            continue
        charges = {key: packed_bytes(pair) for key, pair in record["poll"].items()}
        totals["polls"] += 1
        totals["fresh"] += charges["fresh"]
        if last is None:
            if step:
                raise ValueError("missing opening read")
            for name in ["ack", "purge", "positions", *(f"fifo_{k}" for k in capacities)]:
                totals[name] = charges["fresh"]
        else:
            totals["ack"] += charges["hit"]
            totals["positions"] += charges["positions"]
            totals["purge"] += charges["miss" if pending else "hit"]
            totals["purges"] += bool(pending)
            for k in capacities:
                missed = step - last > k
                totals[f"fifo_{k}"] += charges["miss" if missed else "hit"]
                misses[k] += missed
        delays.extend(step - start for start in pending)
        pending.clear()
        last = step
    if last != 64 or not delays:
        raise ValueError("incomplete bounded trace")
    return dict(totals, misses=misses, revoked=len(delays), delayed=sum(d > 0 for d in delays),
                delay_sum=sum(delays), delay_max=max(delays))


def main():
    if sys.argv[1:] == ["--bounded"]:
        schedules = {"every": [], "irregular": []}
        for line in sys.stdin:
            row = json.loads(line)
            schedules[row["schedule"]].append(row)
        for name, rows in schedules.items():
            print(json.dumps({name: bounded(rows)}, sort_keys=True))
        return
    if sys.argv[1:]:
        raise SystemExit("expected --bounded or no arguments")
    count = 0
    for line in sys.stdin:
        run = json.loads(line)
        result = {k: run[k] for k in ("reminders", "shared", "noisy")}
        for mode in ("every", "batched", "once"):
            result[mode] = compressed(run[mode])
        print(json.dumps(result, sort_keys=True))
        count += 1
    if not count:
        raise SystemExit("pipe the work_sync example with --frames into this script")


if __name__ == "__main__":
    main()
