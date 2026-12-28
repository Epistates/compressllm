"""Offline regressions for routing, alias eviction and the blind scoring boundary."""
import json
import unittest
from collections import Counter
from itertools import product

from research.scripts import project_blind, project_stress
from research.scripts.alias_memory import AliasMemory, bindings
from research.scripts.alias_replay import background, prepare, replay
from research.scripts.project_resolve import decode, predict, reopen, resolve
from research.scripts.project_route import Address, Read, Request


class RoutingTests(unittest.TestCase):
    def test_score_visible_rows_once(self):
        for items, rows in (
            (project_blind.trials(), {
                "verify": (205, 100, 0, 0, 340),
                "scope": (245, 140, 0, 0, 300),
                "meaning": (305, 200, 0, 0, 240),
                "guard": (265, 160, 0, 0, 280),
            }),
            (project_stress.trials()[0], {
                "verify": (40, 56, 48, 48, 128),
                "meaning": (120, 128, 48, 48, 56),
                "agree": (120, 104, 24, 24, 104),
                "guard": (128, 96, 0, 0, 136),
            }),
        ):
            for name, expected in rows.items():
                lines = (json.dumps(predict(dict(id=k, **payload), name)) for k, (payload, _) in items.items())
                result = project_blind.score(items, lines)
                actual = (result["exact_set"], result["direct"]["correct"], result["direct"]["wrong"],
                          result["excluded"], result["two_checks"]["checks"])
                self.assertEqual(expected, actual, name)

    def test_uncertainty_is_not_an_address(self):
        items, _ = project_stress.trials()
        for payload, _ in items.values():
            request, choices = decode(payload)
            options = resolve(request, choices, "meaning")
            widened = reopen(options, choices)
            self.assertLessEqual(options, widened)
            self.assertEqual(widened, reopen(widened, choices))
            expected = widened if list(bindings(request)) else options
            self.assertEqual(resolve(request, choices[::-1], "guard"), expected)
            self.assertEqual(resolve(Request(request.question), choices, "meaning"), options)

    def test_uncertain_corrections_reopen_even_without_a_saved_alias(self):
        choices = [Address(p, r) for p, r in product(("north", "south"), ("audit", "deploy freeze"))]
        for phrase in ("audit, sorry, the checkpoint", "audit or the checkpoint",
                       "not the pause on shipping", "the ban on solo updates"):
            self.assertEqual(resolve(Request(f"For north, {phrase}?"), choices, "guard"), set(choices[:2]))
        request = Request("For north, audit reported by us, sorry, south?")
        self.assertEqual(resolve(request, choices, "guard"), set(choices[::2]))

    def test_reuse_can_hide_behind_agreement(self):
        items, modes = project_stress.trials()
        for name, errors in (("meaning", (24, 24)), ("agree", (0, 24)), ("guard", (0, 0))):
            lines = (json.dumps(predict(dict(id=k, **p), name)) for k, (p, _) in items.items())
            result = project_stress.report(items, modes, lines)
            self.assertEqual(tuple(result[m]["excluded"] for m in ("conflict", "reuse")), errors)


class AliasMemoryTests(unittest.TestCase):
    def test_round_trip_no_missed_phrases_even_under_pressure(self):
        phrases = ["Straße — CODE", "même équipe", "ＯＫ", "备份"]
        phrases.extend(" ".join(f"key{i}" for i in range(n)) for n in range(1, 13))
        for size, probes in product((2, 33, 129, 8193), (4, 11)):
            memory = AliasMemory.empty(size, probes)
            self.assertFalse(memory.matches("any question?"))
            for alias in phrases + list(background(5, 64)):
                memory.add(alias)
                memory = AliasMemory(bytes(memory.data))
            self.assertEqual(len(memory.data), size)
            self.assertEqual(memory.probes, probes)
            for phrase in phrases:
                request = Request(f"About {phrase.upper().replace('—', '/')}?", (Read(Address("a", "b"), phrase),))
                self.assertEqual(list(bindings(request)), ["b"])
                self.assertTrue(memory.matches(request.question))

    def test_unindexable_and_empty_aliases(self):
        memory = AliasMemory.empty(33, 4)
        memory.add("")
        self.assertFalse(memory.matches("anything"))
        memory.add("?!")
        self.assertTrue(memory.matches("anything"))
        self.assertTrue(memory.matches("?"))
        for size, probes in ((1, 4), (8194, 11), (33, 8)):
            with self.assertRaises(ValueError):
                AliasMemory.empty(size, probes)

    def test_hash_pressure_can_only_add_warnings(self):
        for items in (project_blind.trials(), project_stress.trials()[0]):
            visible = {k: prepare(p) for k, (p, _) in items.items()}
            stats = Counter()
            lines = replay(visible, 33, background(0, 256), stats, 11)
            result = project_blind.score(items, lines)
            self.assertGreater(stats["widened"], 0)
            self.assertEqual(result["excluded"], 0)
            self.assertEqual(result["two_checks"]["correct"], result["direct"]["views"])

    def test_masking_covers_every_single_substitution_after_restore(self):
        for length in range(3, 10):
            words = [f"part{i}" for i in range(length)]
            memory = AliasMemory.empty(129, 11, masked=True)
            memory.add(" ".join(words))
            restored = AliasMemory(bytes(memory.data))
            for i in range(length):
                changed = words[:i] + ["different"] + words[i + 1:]
                self.assertTrue(restored.matches("Check " + " ".join(changed) + "?"))

    def test_masking_preserves_unrelated_controls(self):
        items, modes = project_stress.trials(edits=True)
        visible = {k: prepare(p) for k, (p, _) in items.items()}
        for masked, errors in ((False, 204), (True, 0)):
            lines = replay(visible, 129, (), Counter(), 11, masked=masked)
            rows = project_stress.report(items, modes, lines)
            self.assertEqual(rows["total"]["excluded"], errors)
            self.assertEqual(rows["overlap"]["direct"]["correct"], 24)
            if masked:
                self.assertEqual(rows["total"]["direct"]["abstain"], 340)
