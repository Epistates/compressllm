"""Dataset-free regression tests for the two blinded panels."""
import json
import unittest
from dataclasses import replace

from research.scripts.change_pilot import (
    STRATEGIES, decision, encode, false_endings, faults, key, manifest, oracle,
    replies, review, scenarios, score_rules, score_tables, table_case, valid_rule,
)
from research.scripts.binding import rules
from research.scripts.tickets import Bullet


class ChangeTests(unittest.TestCase):
    def setUp(self):
        self.text = "RULE\nNo deployments\nReview changes\nDECISION"
        self.source = Bullet(13, 3, "* The deploy freeze is over.")
        self.group = (26, "writer", 2, "13.3")
        self.fixtures = {self.group: (self.text, self.source)}
        self.blocks = {n: rules(self.text) for n in ("prior", "draft")}
        self.items = [review(self.group, variant, events, effect, "", self.blocks,
                             {"prior": 2, "draft": 2})
                      for variant, events, effect in scenarios(self.source.text, "end", True)]
        self.answers = oracle(self.items)

    def test_order_pair_has_same_evidence_opposite_effects(self):
        _, _, restored, reapplied, _ = self.items
        def context(item):
            return json.loads(item.calls["joint"]["messages"][1]["content"])
        left, right = context(restored), context(reapplied)
        right["events"][1:] = reversed(right["events"][1:])
        self.assertEqual(left, right)
        self.assertEqual(restored.expected["effect"], "restored")
        self.assertEqual(reapplied.expected["effect"], "end")
        self.assertEqual(set(left), {"prior", "draft", "events"})
        self.assertEqual(len(list(scenarios(self.source.text, "end", False))), 1)

    def test_private_labels_do_not_affect_requests_or_local_ids(self):
        item = self.items[0]
        altered = replace(item, expected=item.expected | {"prior": 0})
        requests, stamp = manifest([item], self.fixtures)
        repeated, second = manifest([altered], self.fixtures)
        self.assertEqual(requests, repeated)
        self.assertNotEqual(stamp, second)
        with self.assertRaises(ValueError):
            oracle([item, altered])
        for role in ("prior", "draft"):
            single = json.loads(item.calls[role]["messages"][1]["content"])
            self.assertEqual(set(single), {role, "events"})
            joint, reverse = [json.loads(item.calls[k]["messages"][1]["content"])[role]
                              for k in ("joint", "reverse")]
            self.assertEqual(single[role], joint)
            self.assertEqual(joint, reverse[::-1])

    def test_perfect_answers_and_ambiguous_rows(self):
        report = score_rules(self.items, self.fixtures, self.answers, len)
        for arm in STRATEGIES:
            self.assertEqual(report[arm]["order_pairs"]["both_exact"], 1)
            self.assertEqual(report[arm]["handoffs"]["exact"], 1)
        item = self.items[0]
        answers = self.answers | {key(item.calls["joint"]): item.expected | {"draft": -1}}
        self.assertEqual(decision(item, answers, "verify_end")[0], "ambiguous")
        summary = score_rules([item], self.fixtures, answers, len)
        self.assertEqual(summary["joint"]["handoffs"]["stale_remaining"], 1)

    def test_independent_and_repeated_wrong_target(self):
        report = faults(self.items, self.fixtures, self.answers, len)
        self.assertEqual(report["joint"]["trials"], 2)  # absent or the unrelated rule
        self.assertEqual(report["split"]["unrelated_removed"], 1)
        self.assertEqual(report["verify_row"]["disagreement"], 1)
        self.assertEqual(report["verify_end"]["disagreement"], 2)
        self.assertEqual(report["verify_end"]["unrelated_removed"], 0)
        self.assertEqual(report["verify_end_same_error"]["unrelated_removed"], 1)

    def test_false_end_without_a_deletion_and_member_validation(self):
        item = review(self.group, "arrival", [["ticket", "Release search"]], "release",
                      "search", self.blocks, {"prior": 2, "draft": 0})
        report = false_endings([item], oracle([item]))
        self.assertEqual(report["verify_row"]["accepted"], 1)
        self.assertEqual(report["verify_end"]["accepted"], 0)
        self.assertEqual(report["verify_end"]["accepted_if_repeated"], 1)
        for change in ({"draft": False}, {"draft": 3}, {"member": ""}, {"member": " "},
                       {"prior": -2}, {"effect": "end"}, {"extra": 0}):
            self.assertFalse(valid_rule(item.calls["joint"], item.expected | change))

    def test_transport_errors_fail_and_bad_model_outputs_are_counted(self):
        item = self.items[0]
        k = key(item.calls["joint"])
        valid = encode({"id": k, "response": None})
        self.assertEqual(decision(item, replies([valid], {k: {}}), "joint")[0], "invalid")
        for lines in ([], [valid, valid], ['{"id":"other","response":null}'],
                      ['{"id":"other","id":"' + k + '","response":null}']):
            with self.assertRaises(ValueError):
                replies(lines, {k: {}})


class TableTests(unittest.TestCase):
    def test_defaults_exceptions_and_unmodified_cells_are_separate(self):
        raw = "PEOPLE\nA|Red\nB|Blue\nC|Red\nWORK\n1|Active"
        folded = "PEOPLE [blank column 2 = Red]\nA|\nB|Blue\nC|\nWORK\n1|Active"
        item, classes = table_case((1,), raw, folded, len)
        answers = oracle([item])
        k = key(item.calls["folded"])
        answers[k] = {"PEOPLE": ["Red", "Red", ""], "WORK": ["Active"]}
        result = score_tables([item], {item.group: classes}, answers)
        self.assertEqual(result["exception"]["lost"], 1)
        self.assertEqual(result["default"]["lost"], 1)
        self.assertEqual(result["unchanged"]["lost"], 0)
        answers[k]["PEOPLE"].pop()
        result = score_tables([item], {item.group: classes}, answers)
        self.assertEqual(result["folded"]["invalid"], 1)
        self.assertEqual(result["default"]["lost"], 2)
        self.assertEqual(result["unchanged"]["lost"], 0)
        with self.assertRaises(ValueError):
            table_case((1,), raw, folded.replace("Blue", "Green"), len)


if __name__ == "__main__":
    unittest.main()
