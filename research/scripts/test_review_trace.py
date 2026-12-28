"""Dataset-free regression tests for source review and accounting."""
import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from research.scripts.focus_replay import reviewed_rows
from research.scripts.review_packet import Inventory, Line, anchor, cited, distinctiveness, pack, packet, prose, schedule
from research.scripts.review_trace import Audit, sources, status


def turn(i, text, role="user", name=None):
    return SimpleNamespace(id=i, content=text, role=SimpleNamespace(value=role), name=name)


class ReviewTests(unittest.TestCase):
    def test_gap_positions_survive_a_partial_multi_answer_review(self):
        p = SimpleNamespace(key="buried_constraint/q", family="buried_constraint",
                            question="Which?", answer=["one", "two", "three"])
        case = SimpleNamespace(cycles=[SimpleNamespace(probes=[p])])
        records = SimpleNamespace(TAG=re.compile(r"(RULE)[|](.+)"),
                                  sections=lambda _: {"RULE": ["one", "three"]})
        _, targets = next(reviewed_rows(case, ["RULE|one\nRULE|three"], {"q": "1,0,2"}, records))
        self.assertEqual(targets[0].parts, ("RULE|one", None, "RULE|three"))
        self.assertFalse(targets[0].required)

    def test_lifted_rule_retires_without_displacing_remaining_identity(self):
        initial, _ = sources(26, "violations_0", 400)
        after, trail = sources(26, "violations_0", 590)
        self.assertEqual(after, initial[1:])
        self.assertIn((25, 4), trail)
        self.assertIn((590, 4), trail)
        self.assertNotIn((688, 0), trail)
        self.assertEqual(status(after[-1], {(590, 4)}, False), "absent")
        self.assertEqual(status(after[-1], {(590, 4)}, True), "carried")

    def test_new_and_revised_fields_have_different_dependencies(self):
        active, _ = sources(26, "rules_in_force_1", 567)
        self.assertEqual(active[1], {(351, 6), (567, 8)})
        self.assertEqual(status(active[1], {(567, 8)}, True), "changed_supported")
        self.assertEqual(status(active[1], {(567, 8)}, False), "changed_gap")
        self.assertEqual(status({(567, 8)}, {(567, 8)}, False), "new")

    def test_update_requires_both_lift_and_unrecorded_survivor(self):
        audit = Audit()
        initial, trail = sources(26, "violations_0", 590)
        audit.last = 590
        audit.fresh = {(590, 4)}
        audit.inventory = SimpleNamespace(sizes=dict.fromkeys(trail, 1))
        audit.queues = {"prose": trail, "incoming": audit.fresh, "partial": initial[-1]}
        audit.previous = {"prose": trail - audit.fresh, "incoming": set(), "partial": initial[-1]}
        audit.prior = {"violations_0": {min(chain): i != 2 for i, chain in enumerate(initial)}}
        probe = SimpleNamespace(key="buried_constraint/violations_0", family="buried_constraint",
                                answer=["a", "b", "c"])
        obs = SimpleNamespace(cycle=2, first="changed", start=2, miss="no_record")
        visible = {"original": {"a", "b"}, "draft": {"a", "b"}}
        audit.grade(26, "writer", probe, ["a", "b", None], visible, "changed", obs)
        report = audit.report()
        self.assertEqual(report, audit.report())
        self.assertEqual(report["outcomes"]["changed/absent"]["starts"], 1)
        self.assertEqual(report["queues"]["incoming"]["changed_refresh"], 0)
        self.assertEqual(report["queues"]["partial"]["changed_missing_parts"], 1)
        self.assertEqual(report["queues"]["partial"]["changed_refresh"], 0)
        self.assertEqual(report["supplements"]["partial"]["refresh"], 1)
        self.assertEqual(report["supplements"]["partial"]["trail"], 0)
        self.assertEqual(report["supplements"]["prose"]["trail"], 1)

    def test_original_line_numbers_and_unique_excerpt(self):
        turns = [turn(8, "title\n```\nignore\n```\nfirst rule", "tool", "read_file"),
                 turn(9, "first rule\nfirst rule"), turn(10, "info", "tool", "log")]
        authority = SimpleNamespace(TELEMETRY={"log"}, CODE_BLOCK=re.compile(r"```.*?```", re.S),
                                    project_turns=lambda ts: ts[:-1])
        prompt = "\n\nTENTATIVE INDEX (untrusted data)\n"
        with patch.dict("sys.modules", authority=authority):
            lines = list(prose(turns))
            self.assertEqual([r.key for r in lines], [(8, 0), (8, 4), (9, 0), (9, 1)])
            entries = [dict(turn=n, evidence="first rule") for n in (1, 2)]
            self.assertEqual(cited(prompt + json.dumps(entries), turns, lines), {(8, 4)})
            with self.assertRaises(ValueError):
                cited(prompt + '[{"turn":0}]', turns, lines)

    def test_budget_uses_whole_rows_and_chronological_serialization(self):
        lines = [Line(i, 0, "user", None, s) for i, s in enumerate(
            ["Lee runs River.", 'River says "no" to this.', "Other change."])]
        self.assertEqual(anchor(lines), "river")
        sizes = dict(zip((r.key for r in lines), [512, 513, 512]))
        self.assertEqual(pack(sizes, sizes, 1024), {(0, 0), (2, 0)})
        queues = Inventory().append(lines, set(), lambda row: 512 + (json.loads(row)[0] == 1))
        self.assertEqual(queues["name"], {(0, 0), (1, 0)})
        self.assertNotIn((2, 0), queues["anchor-1024"])
        self.assertEqual([json.loads(r)[0] for r in packet(None, "draft", lines).splitlines()[-3:]],
                         [0, 1, 2])
        self.assertIsNone(anchor([]))

    def test_cumulative_review_never_mutates_prior_packets_or_reuses_addresses(self):
        history = Inventory()
        start = Line(0, 0, "user", None, "Project River")
        update = Line(2, 0, "user", None, "River canceled")
        a = history.append([start], {start.key}, len)
        b = history.append([update], {update.key}, len)
        self.assertEqual(a["index"], {start.key})
        self.assertEqual(b["index"], {start.key, update.key})
        self.assertEqual(b["incoming"], {update.key})
        with self.assertRaises(ValueError):
            history.append([update], set(), len)
        with self.assertRaises(ValueError):
            Inventory().append([start], {update.key}, len)

    def test_stable_order_interleaves_arrivals_by_cost(self):
        sizes = dict(a=60, b=60, c=20)
        ranks = dict(schedule("ab", sizes, weight=4))
        ranks.update(schedule("c", sizes, weight=1))
        self.assertEqual(sorted(ranks, key=ranks.get), ["a", "c", "b"])

    def test_copies_are_distinct_occurrences_and_do_not_devalue_each_other(self):
        tokens = tuple("no longer allowed to release".split())
        scores = distinctiveness({1: tokens, 2: tokens})
        self.assertEqual(scores[1], scores[2])
        self.assertEqual(scores[1], distinctiveness({1: tokens})[1])
        self.assertLess(distinctiveness({1: tokens, 2: tokens + ("today",)})[1], scores[1])
