"""Run verified screen and reader crossovers with local synthetic replies only."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

from research.scripts import future_control, future_screen as screen
from research.scripts.future_cases import HOLD, UNKNOWN, worlds
from research.scripts.future_transfer import Transfer
from research.scripts.futures import READ, encode
from research.scripts.futures_local import key, publish, replay
from research.scripts.test_futures import data, units
from research.scripts.test_futures_local import response


def simulate(body):
    """A preserves every binding but reads poorly. B loses the distinguishing rule."""
    model = body["model"]
    request = data(body)
    if model == "invalid" and "memory" in request:
        reply = {"memory": "x" * 401}
    elif model == "invalid":
        reply = None
    elif model == "B" and request.get("memory") == "":
        state = json.loads(future_control.respond(body)["memory"])
        if "route" in state:
            state["dormant"] = state["other"]
        elif "desk" in state:
            state["follows"] = False
        else:
            state["by_design"] = False
        reply = {"memory": encode(state)}
    elif model == "A" and "context" in request and isinstance(request["context"], str):
        reply = dict.fromkeys(request["questions"], HOLD)
    else:
        reply = future_control.respond(body)
    return response(encode(reply)) | {"model": model}


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.panel = screen.pairs(worlds())

    def source(self, model, infer=simulate):
        out = self.directory / model
        out.mkdir()
        result = replay(out, self.panel, units, "all", infer, pilot=screen, model=model)
        publish(out / "report.json", encode(result) + "\n")
        reads = {}
        report = replay(out, self.panel, units, pilot=screen, model=model, capture_reads=reads)
        return report, reads

    def test_common_reader_reverses_self_scores_without_rewriting(self):
        sources = {m: self.source(m) for m in ("A", "B")}
        pilot = Transfer("C", sources)
        self.assertEqual(len(pilot.pending), 144)
        self.assertFalse(pilot.cached)
        seen = set()

        def read(body):
            self.assertEqual(body["model"], "C")
            self.assertEqual(body["messages"][0]["content"], READ)
            self.assertEqual(set(data(body)), {"context", "questions", "options"})
            self.assertNotIn(key(body), seen)
            seen.add(key(body))
            return simulate(body)

        out = self.directory / "transfer"
        out.mkdir()
        result = replay(out, self.panel, units, "all", read, model="C", pilot=pilot)
        self.assertEqual(result["provider"]["requests"], len(seen))
        self.assertEqual(len(seen), 144)
        self.assertEqual(result["requests"], dict(logical=288, distinct=144, reused=0, new=144))
        self.assertEqual(result, replay(out, self.panel, units, model="C", pilot=pilot))
        for m, initial, transferred in (("A", 36, 144), ("B", 132, 132)):
            own = sources[m][0]["reads"]["after"]
            common = result["writers"][m]["reads"]["after"]
            self.assertEqual(own["counts"]["all"]["correct"], initial)
            self.assertEqual(common["counts"]["all"]["correct"], transferred)
        diff, = result["pairwise"]
        self.assertEqual((diff["baseline"], diff["candidate"]), ("A", "B"))
        for view in ("before", "after", "buffered"):
            self.assertEqual(diff["views"][view]["four_lost"], 12)
            self.assertEqual(diff["views"][view]["losses"], 12)
        self.assertEqual(result["writers"]["A"]["versus_self"]["after"]["gains"], 108)

    def test_verified_self_reads_are_shared_and_only_missing_views_requested(self):
        sources = {m: self.source(m) for m in ("B", "A")}
        pilot = Transfer("B", sources)
        self.assertEqual((len(pilot.cached), len(pilot.pending)), (96, 48))
        self.assertFalse(pilot.cached.keys() & pilot.pending.keys())
        self.assertEqual(pilot.STAMP, Transfer("B", dict(reversed(sources.items()))).STAMP)
        out = self.directory / "cross"
        out.mkdir()
        with self.assertRaisesRegex(ValueError, "transfer reader"):
            replay(out, self.panel, units, "all", self.fail, model="A", pilot=pilot)
        result = replay(out, self.panel, units, "all", simulate, model="B", pilot=pilot)
        self.assertEqual(result["writers"]["B"]["versus_self"]["after"]["losses"], 0)
        self.assertEqual(result["writers"]["A"]["reads"]["after"]["perfect_primary"], 6)
        sources["A"][0]["checkpoint"] = "changed"
        changed = Transfer("B", sources)
        self.assertNotEqual(pilot.STAMP, changed.STAMP)
        with self.assertRaisesRegex(ValueError, "earlier wave changed"):
            replay(out, self.panel, units, "all", self.fail, model="B", pilot=changed)

    def test_full_overlap_needs_no_calls_and_no_output_directory(self):
        pilot = Transfer("A", {m: self.source(m) for m in ("A", "B")})
        self.assertFalse(pilot.pending)
        out = self.directory / "offline"
        report = replay(out, self.panel, units, infer=self.fail, model="A", pilot=pilot)
        self.assertFalse(out.exists())
        self.assertEqual(report["provider"]["requests"], 0)
        self.assertEqual(report["writers"]["B"]["reads"]["after"]["counts"]["all"]["correct"], 36)
        out.mkdir()
        self.assertEqual(report, replay(out, self.panel, units, "all", self.fail, model="A", pilot=pilot))
        publish(out / "report.json", encode(report) + "\n")
        self.assertEqual(report, replay(out, self.panel, units, model="A", pilot=pilot))

    def test_invalid_reads_are_reused_and_missing_memories_still_fail(self):
        pilot = Transfer("invalid", {m: self.source(m) for m in ("invalid", "B")})
        self.assertEqual((len(pilot.cached), len(pilot.pending)), (48, 48))
        self.assertTrue(all(v is None for v in pilot.cached.values()))
        out = self.directory / "cross"
        out.mkdir()
        result = replay(out, self.panel, units, "all", simulate, model="invalid", pilot=pilot)
        for view in result["writers"]["invalid"]["reads"].values():
            self.assertEqual(view["counts"]["all"]["invalid"], 144)
        self.assertEqual(result["writers"]["B"]["reads"]["history"]["counts"]["all"]["invalid"], 144)

    def test_disjoint_handoffs_resume_and_keep_each_writers_buffer_choice(self):
        def opaque(body):
            model, req = body["model"], data(body)
            if "memory" in req:
                # One opening always fits alongside an event. The other fills the cap.
                length = 400 if model == "long" and not req["memory"] else 20
                reply = {"memory": (key(body) * 7)[:length]}
            else:
                label = UNKNOWN if isinstance(req["context"], str) else HOLD
                reply = dict.fromkeys(req["questions"], label)
            return response(encode(reply)) | {"model": model}

        sources = {m: self.source(m, opaque) for m in ("short", "long")}
        self.assertEqual(len(Transfer("long", sources).pending), 96)
        pilot = Transfer("fresh", sources)
        self.assertEqual(len(pilot.pending), 240)
        out = self.directory / "cross"
        out.mkdir()
        seen = set()

        def once(body):
            name = key(body)
            self.assertNotIn(name, seen)
            seen.add(name)
            return opaque(body)

        def interrupt(body):
            if len(seen) == 7:
                raise ConnectionError("interrupted")
            return once(body)

        with self.assertRaises(ConnectionError):
            replay(out, self.panel, units, "all", interrupt, model="fresh", pilot=pilot)
        result = replay(out, self.panel, units, "all", once, model="fresh", pilot=pilot)
        self.assertEqual(len(seen), 240)
        for writer, expected in (("short", 36), ("long", 16)):
            view = result["writers"][writer]["reads"]["buffered"]
            self.assertEqual(view["counts"]["all"]["correct"], expected)


if __name__ == "__main__":
    unittest.main()
