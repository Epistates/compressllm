"""Exhaustive cross-checks for the offline source grouping experiment."""
import json
import unittest
from itertools import product
from unittest.mock import patch

from research.scripts.record_bounds import Index, alternatives, resolve_span
from research.scripts.record_pilot import documents, observations, panel, partitions
from research.scripts.subject_pilot import Assignment


def byte_costs(command, *, input):
    return json.dumps([len(s.encode()) for s in json.loads(input)]).encode()


class RecordTests(unittest.TestCase):
    def test_paths_equal_independent_enumeration_for_every_fault(self):
        for _, index, _ in documents():
            worlds = list(partitions(index))
            hints = {h for _, cuts, _ in worlds for _, h in observations(cuts)}
            for strict in (True, False):
                edges = index.edges((2, 3) if strict else (1, 2, 3, 4))
                for h, drift, parity in product(hints, (0, 1), (None, 0, 1)):
                    expected = [set() for _ in edges]
                    for regular, cuts, records in worlds:
                        if strict and not regular:
                            continue
                        if parity is not None and sum(cuts) % 2 != parity:
                            continue
                        distance = sum(abs(c - v) for c, v in zip(cuts, h) if v is not None)
                        if distance <= drift:
                            for options, record in zip(expected, records, strict=True):
                                options.add(record)
                    self.assertEqual(alternatives(edges, h, drift=drift, parity=parity), expected)

    def test_codec_roundtrips_even_outside_the_length_model(self):
        for _, index, _ in documents():
            seen = set()
            for cuts in product(*index.gaps()):
                encoded = index.pack(cuts)
                self.assertNotIn(encoded, seen)
                self.assertEqual(index.unpack(encoded), cuts)
                seen.add(encoded)
            self.assertEqual(index.width(), (len(seen) - 1).bit_length())
            for invalid in (b"", b"\xff", b"\x00\x00"):
                with self.assertRaises(ValueError):
                    index.unpack(invalid)
            with self.assertRaises(ValueError):
                index.pack((0, 0, 0))
        single = Index.scan(["one setup"], {"one"}, {"setup"})
        self.assertEqual(single.pack(()), b"")
        self.assertEqual(single.unpack(b""), ())

    def test_minimax_asks_only_for_unknown_endpoints(self):
        options = {(0, 4), (1, 4), (2, 4), (3, 5)}
        calls = []

        def lookup(axis):
            calls.append(axis)
            return (1, 4)[axis]

        self.assertEqual(resolve_span(options), (None, 0))
        self.assertEqual(resolve_span(options, 1, lookup), ((1, 4), 1))
        self.assertEqual(resolve_span({(1, 4)}, 2, lookup), ((1, 4), 0))
        self.assertEqual(resolve_span(set(), 2, lookup), (None, 0))
        self.assertEqual(calls, [0])
        self.assertEqual(resolve_span(options, 1, lambda _: 99), (None, 1))

    def test_no_implicit_first_match_or_unstamped_resolution(self):
        index = Index.scan(["one setup", "one setup", "two setup"], {"one", "two"}, {"setup"})
        turn = object()
        self.assertIsNone(index.resolve("one", "setup", turn))
        self.assertIsNone(index.resolve("it", "setup", turn, Assignment(object(), "two")))
        self.assertIsNone(index.resolve("one", "setup", turn, Assignment(turn, "two")))
        self.assertIsNone(index.resolve("it", "setup", turn, Assignment(turn, "three")))
        self.assertEqual(index.resolve("it", "setup", turn, Assignment(turn, "two")), 2)
        with self.assertRaises(ValueError):
            Index.scan(["one and two setup"], {"one", "two"}, {"setup"})


class PanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("research.scripts.passage_replay.subprocess.check_output", byte_costs):
            report = panel("runner")
        cls.rows = report["scores"]
        cls.bounds = report["ceilings"]
        cls.storage = report["groupings_by_packed_bits"]
        cls.flips = report["packed_bit_flips"]

    def test_outcomes_partition_views(self):
        for key, r in self.rows.items():
            total = sum(r[k] for k in ("exact", "abstain", "wrong_rule", "foreign", "incomplete"))
            self.assertEqual(total, r["views"], key)
            self.assertLessEqual(r["exact"], r["covered"], key)
            self.assertLessEqual(r["covered"], r["exact"] + r["foreign"], key)

    def test_identical_request_bounds_and_signal_faults(self):
        for mode, count in (("direct", 200), ("alias", 200), ("obsolete", 200),
                            ("subject_unknown", 100), ("field_unknown", 100), ("both_unknown", 50)):
            key = "scope/" + mode
            self.assertEqual(self.bounds[key]["forced"], count)
            self.assertEqual(self.rows[key + "/expired"], self.rows[key + "/literal"])
        self.assertEqual(self.rows["scope/direct/literal"]["exact"], 200)
        self.assertEqual(self.rows["scope/alias/wrong"]["wrong_rule"], 200)
        self.assertEqual(self.rows["scope/direct/wrong"]["abstain"], 200)
        self.assertEqual(self.rows["scope/field_unknown/correct"]["abstain"], 200)

    def test_no_oracle_ceiling_and_added_checks(self):
        for policy in ("mixed", "parity"):
            key = "combined/" + policy
            row = self.rows[key]
            self.assertEqual(row["exact"], self.bounds[key]["unanimous"])
            self.assertEqual(row["exact"] + row["abstain"], row["views"])
            one, two = self.rows[key + "+1"], self.rows[key + "+2"]
            self.assertEqual(one["checks"], row["abstain"])
            self.assertEqual(two["checks"], one["checks"] + one["abstain"])
            self.assertEqual(two["exact"], row["views"])
        self.assertEqual(self.rows["combined/packed"]["exact"], 6600)
        self.assertEqual(sum(self.storage.values()), 150)
        self.assertEqual((min(self.storage), max(self.storage)), (3, 5))

    def test_optimistic_schema_and_flipped_metadata_can_be_wrong(self):
        rows = self.rows
        self.assertGreater(rows["regular/missing/strict"]["exact"], rows["regular/missing/local"]["exact"])
        self.assertGreater(rows["exception/missing/strict"]["incomplete"], 0)
        self.assertGreater(rows["regular/shifted/strict"]["foreign"], 0)
        self.assertGreater(rows["combined/flipped"]["foreign"], 0)

    def test_decodable_metadata_can_change_the_source_grouping(self):
        trials = sum(bits * count for bits, count in self.storage.items())
        self.assertEqual(trials, sum(self.flips[k] for k in ("invalid", "length_violation", "silent")))
        self.assertGreater(self.flips["silent"], 0)
        self.assertGreaterEqual(self.flips["changed_records"], 2 * self.flips["silent"])
