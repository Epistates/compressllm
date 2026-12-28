"""Offline checks for the work handoff byte accounting."""
import unittest
import zlib

from research.scripts.work_sync import bounded, compressed, packed_bytes


class FrameTests(unittest.TestCase):
    def test_charge_request_and_reply_separately_in_utf8(self):
        frames = [["hello", "α", "a", "b", "c", "d"]] * 2
        totals = compressed(dict(frames=frames, polls=2, replay=14, fresh=4, grouped=4))
        self.assertEqual(totals["replay"], 2 * (len(zlib.compress(b"hello")) + len(zlib.compress("α".encode()))))
        self.assertEqual(totals["fresh"], 4 * len(zlib.compress(b"a")))
        self.assertEqual(totals["grouped"], 4 * len(zlib.compress(b"c")))

    def test_reject_missing_messages_and_mismatched_lengths(self):
        cost = dict(frames=[["{}"] * 6], polls=1, replay=4, fresh=4, grouped=4)
        for fault in (dict(polls=2), dict(frames=[["{}"] * 5]), dict(grouped=5)):
            with self.assertRaises(ValueError):
                compressed(cost | fault)

    def test_eviction_is_relative_to_previous_poll_and_revocation_waits_for_next(self):
        pair = ["req", "response"]
        poll = dict(fresh=pair, hit=pair, miss=pair, positions=pair)
        rows = [dict(step=i, change="resolve", stale=0, item=pair) for i in range(65)]
        for i in (0, 1, 4, 64):
            rows[i]["poll"] = poll
        rows[2]["change"] = "revoke_task"
        rows[4]["change"] = "revoke_check"
        result = bounded(rows)
        self.assertEqual(result["misses"], {1: 2, 2: 2, 4: 1, 8: 1})
        self.assertEqual(result["purges"], 1)
        self.assertEqual(result["delayed"], 1)
        self.assertEqual(result["delay_sum"], 2)
        self.assertEqual(result["positions"], 4 * packed_bytes(pair))
        for invalid in (rows[:-1], rows[1:], rows[:1] + rows):
            with self.assertRaises(ValueError):
                bounded(invalid)
