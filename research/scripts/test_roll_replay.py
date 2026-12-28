"""Dataset-free tests for compaction and cold read accounting."""
import unittest

from research.scripts.focus_replay import BUDGETS, Target
from research.scripts.roll_replay import retained, score


class RollTests(unittest.TestCase):
    def test_native_wrappers_do_not_make_clipped_text_complete(self):
        blocks = ["[past Assistant excerpt #1] RULE|A\nRULE|B...", "RULE|C [#3] [#9]",
                  "[past Assistant turn 1 #1] RULE|D", "RULE|E [unverified]"]
        self.assertEqual(retained(blocks), {"RULE|A", "RULE|B...", "RULE|C", "RULE|D",
                                            "RULE|E [unverified]"})

    def test_compaction_loss_and_restoration_have_separate_denominators(self):
        def views(text, read=False):
            return [{"blocks": [text], "guard": 12, "read": read} for _ in BUDGETS]

        source = "RULE|A\nRULE|B"
        full, partial = views(source), views("RULE|A\nRULE|B...")
        stages = [(full, []), (full, []), (partial, views(source, True)), (full, full)]
        for need in (frozenset(), frozenset(source.splitlines())):
            t = Target("rule", "Which?", "", need)
            counts = next(score(source, [t], stages))[-1]
            self.assertEqual(counts["roll_losses"], bool(need))
            self.assertEqual(counts["reopened"], bool(need))
            self.assertEqual(counts["read_bytes"], len(source))
            self.assertEqual(counts["cold_rows_lost"], 0)
        partial[0]["guard"] = BUDGETS[0] + 1
        with self.assertRaisesRegex(ValueError, "budget exceeded"):
            list(score(source, [t], stages))
