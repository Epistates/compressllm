"""Synthetic protocol checks, independent of any model or benchmark files."""
import re
import unittest
from collections import Counter

from research.scripts import future_control, future_screen as screen
from research.scripts.future_buffer import Buffer
from research.scripts.future_cases import HOLD, UNKNOWN, worlds
from research.scripts.futures import encode, reader, writer
from research.scripts.test_futures import data, follow, units


class ScreenTests(unittest.TestCase):
    def setUp(self):
        self.panel = screen.pairs(worlds())
        self.cases = screen.events(self.panel)

    def test_renaming_is_simultaneous_and_changes_the_right_answers(self):
        for i, original in enumerate(worlds()):
            renamed = self.panel[i, "renamed"]
            mapping = dict(zip(original.options, renamed.options, strict=True))
            self.assertTrue(all(a != b for a, b in mapping.items()))
            self.assertEqual(reader(original, ""), reader(renamed, ""))
            pattern = re.compile(r"\b(?:" + "|".join(original.options) + r")\b")
            def rename(value):
                return pattern.sub(lambda m: mapping[m[0]], encode(value))
            self.assertEqual(rename(original.prefix), encode(renamed.prefix))
            for kind in screen.EVENTS:
                left = self.cases[i, "original", kind]
                right = self.cases[i, "renamed", kind]
                self.assertEqual(rename(left), encode(right))
                self.assertEqual(left[1] == original.initial, kind == "rejected")
        audit = screen.audit(self.panel, units)
        self.assertEqual(audit["stamp"], screen.STAMP)
        self.assertEqual(audit["ceiling"], 216)
        self.assertEqual(audit["changed_label_pairs"], 46)
        self.assertEqual(audit["distinct_targets"], [4, 4, 6, 6, 6, 6])

    def test_one_blind_opening_feeds_both_branches_and_matched_reads(self):
        jobs = {}
        def respond(stage, name, job):
            self.assertNotIn(name, jobs)
            jobs[name] = job
            if stage in ("roots", "update"):
                return {"memory": name[:16]}
            return {"q0": HOLD, "q1": UNKNOWN, "q2": UNKNOWN}
        report = follow(screen.experiment(self.panel, units), respond)
        self.assertEqual(len(jobs), 216)
        self.assertEqual(len(report["trace"]), 48)
        for row in report["trace"]:
            slot, ids = row["case"], row["requests"]
            w = self.panel[slot[:2]]
            turn, expected = self.cases[slot]
            memory = ids["roots"][:16]
            self.assertEqual(row["target"], expected)
            self.assertEqual(jobs[ids["roots"]], writer("", w.prefix))
            self.assertEqual(jobs[ids["update"]], writer(memory, (turn,)))
            self.assertEqual(jobs[ids["history"]], reader(w, dict(prior=w.prefix, event=turn)))
            self.assertEqual(jobs[ids["before"]], reader(w, dict(prior=memory, event=turn)))
            self.assertEqual(jobs[ids["after"]], reader(w, ids["update"][:16]))
        # A label-independent reader can be perfectly consistent and miss every changed pair.
        changed = report["reads"]["after"]["renaming"]["changed"]
        self.assertEqual((changed["consistent"], changed["both_correct"]), (46, 0))

    def test_hindsight_can_score_high_without_the_distinguishing_rule(self):
        bounds = screen.shortcut_ceilings(self.panel)
        self.assertEqual(bounds, {
            "questions_only": dict(correct=92, primary=20),
            "event_only": dict(correct=120, primary=32),
            "opening_only": dict(correct=116, primary=28),
            "event_and_assignment": dict(correct=132, primary=36),
        })
        # Collapse both twins to the first history, keeping the assignment and event.
        lookup = {}
        answers = {}
        for s, (event, target) in self.cases.items():
            i, version, _ = s
            w = self.panel[i, version]
            answers[s] = lookup.setdefault((w.questions, event, version), target)
        report = screen.score(self.panel, self.cases, dict.fromkeys(screen.READS, answers))
        after = report["reads"]["after"]
        self.assertEqual(after["counts"]["all"]["correct"], 132)
        self.assertEqual(after["counts"]["all"]["required_stops"], 36)
        self.assertEqual(after["perfect_primary"], 0)
        self.assertEqual(after["primary_pairs"],
                         dict(pairs=12, applied_both=0, rejected_both=12, all_four=0))

    def test_equal_accuracy_can_hide_new_false_permissions(self):
        answers = {s: target for s, (_, target) in self.cases.items()}
        old, new = answers.copy(), answers.copy()
        first, second = list(answers)[:2]
        old[first] = (UNKNOWN, *answers[first][1:])
        new[second] = (answers[second][0], "Ruby", answers[second][2])
        delta = screen.paired_effect(self.cases, old, new)
        self.assertEqual((delta["gains"], delta["losses"], delta["new_false_allow"]), (1, 1, 1))
        self.assertEqual(delta["primary_gains"], 1)
        self.assertEqual(delta["primary_losses"], 0)

    def test_policy_cannot_switch_read_after_an_invalid_reply(self):
        def respond(stage, name, job):
            if stage == "roots":
                # Force a rewrite on routing. Other openings leave ample room.
                return {"memory": "r"*400 if "freight" in encode(data(job)) else name[:16]}
            if stage == "update":
                return {"memory": name[:16]}
            if stage == "before":
                return None
            return dict.fromkeys(job["schema"]["properties"], HOLD)
        report = follow(screen.experiment(self.panel, units), respond)
        policy = report["buffer"]
        self.assertEqual((policy["kept"], policy["rewritten"]), (32, 16))
        self.assertEqual(policy["paired_valid"]["comparisons"], 16)
        self.assertEqual(policy["paired_tokens"]["eager"], policy["paired_tokens"]["buffered"])
        self.assertGreater(policy["attempted_tokens"]["buffered"], policy["paired_tokens"]["buffered"])
        self.assertGreater(policy["attempted_tokens"]["eager"], policy["attempted_tokens"]["buffered"])
        self.assertEqual(report["reads"]["buffered"]["counts"]["all"]["invalid"], 96)
        delta = report["reads"]["buffered"]["versus_rewrite"]
        self.assertEqual(delta["lost_to_invalid"], delta["losses"])
        self.assertGreater(delta["losses"], 0)

    def test_buffer_charges_escaping_and_flushes_once_in_order(self):
        root = Buffer('quoted "name"')
        event = ("user", "line one\nline two")
        kept = root.append(event)
        self.assertEqual(kept.size(len), len(encode(dict(prior=root.memory, event=event))))
        self.assertTrue(kept.fits(lambda text: 80))
        self.assertFalse(kept.fits(lambda text: 81))
        more = kept.append(("tool", "unchanged")).append(event)
        self.assertEqual(root.events, ())
        self.assertEqual(kept.events, (event,))
        jobs = []
        def rewrite(job):
            jobs.append(job)
            return {"memory": "revised"}
        self.assertEqual(more.flush(rewrite, len), Buffer("revised"))
        self.assertEqual(jobs, [writer(root.memory, (event, ("tool", "unchanged"), event))])
        with self.assertRaises(ValueError):
            more.flush(lambda job: {"memory": "x"*81}, len)
        self.assertEqual(more.events, (event, ("tool", "unchanged"), event))

    def test_five_step_control_always_delivers_a_bounded_handoff(self):
        results = {mode: future_control.rollout(self.panel, units, mode=mode)
                   for mode in ("eager", "buffered", "flush_last")}
        for result in results.values():
            self.assertEqual((result["correct"], result["decisions"]), (1440, 1440))
            self.assertLessEqual(result["peak_tokens"], 80)
            self.assertEqual(result["reads"], 480)
            self.assertEqual(result["total_tokens"], result["read_tokens"] + result["write_tokens"])
        self.assertEqual(results["eager"]["writes"], 480)
        self.assertLess(results["buffered"]["writes"], results["flush_last"]["writes"])
        self.assertLess(results["flush_last"]["writes"], results["eager"]["writes"])

    def test_trajectory_and_group_failures(self):
        answers = {r: {s: y for s, (_, y) in self.cases.items()} for r in screen.READS}
        slots = list(self.cases)
        for stage, i in (("history", 0), ("before", 1), ("before", 2), ("after", 2), ("after", 3)):
            _, second, third = answers[stage][slots[i]]
            answers[stage][slots[i]] = (UNKNOWN, second, third)
        answers["after"][slots[4]] = None
        result = screen.score(self.panel, self.cases, answers)
        self.assertEqual(result["trajectories"],
                         {"011": 1, "101": 1, "100": 1, "110": 1, "11-": 3, "111": 137})
        after = result["reads"]["after"]
        self.assertEqual((after["perfect_primary"], after["groups"]), (5, 6))
        self.assertEqual(after["counts"]["all"]["invalid"], 3)
        self.assertEqual(after["counts"]["primary"]["correct"], 45)

    def test_invalid_openings_and_overlong_rewrites_never_get_a_fallback(self):
        def respond(stage, name, job):
            if stage == "roots":
                return None if "freight" in encode(data(job)) else {"memory": name[:16]}
            if stage == "update":
                return {"memory": "x"*401}
            self.assertIn(stage, ("history", "before"))
            return {"q0": HOLD, "q1": HOLD, "q2": HOLD}
        report = follow(screen.experiment(self.panel, units), respond)
        self.assertEqual(report["cost"]["roots"]["invalid"], 8)
        self.assertEqual(report["cost"]["roots"]["malformed"], 8)
        self.assertEqual(report["cost"]["roots"]["memory_tokens"], [4] * 16)
        self.assertEqual(report["cost"]["update"]["invalid"], 32)
        self.assertEqual(report["cost"]["update"]["over_budget"], 32)
        self.assertEqual(report["cost"]["update"]["memory_tokens"], [81] * 32)
        self.assertEqual(report["cost"]["after"]["unique"], 0)
        for stage, invalid in zip(screen.READS, (0, 48, 144)):
            counts = report["reads"][stage]["counts"]["all"]
            self.assertEqual((counts["total"], counts["invalid"]), (144, invalid))
        self.assertTrue(all(p.endswith("-") for p in report["trajectories"]))
        self.assertEqual(report["buffer"]["unavailable"], 16)
        self.assertEqual(report["reads"]["buffered"]["counts"]["all"]["invalid"], 48)
        self.assertFalse(report["buffer"]["paired_tokens"])
        self.assertGreater(report["buffer"]["attempted_tokens"]["eager"], 0)
        delta = report["reads"]["buffered"]["versus_rewrite"]
        self.assertGreater(delta["gained_from_invalid"], 0)
        self.assertEqual(delta["gained_from_invalid"], delta["gains"])

    def test_collapse_is_counted_even_if_reader_replies_are_invalid(self):
        def respond(stage, name, job):
            return {"memory": "same"} if stage in ("roots", "update") else {}
        report = follow(screen.experiment(self.panel, units), respond)
        self.assertEqual(report["trajectories"], {"---": 144})
        self.assertEqual([report["reads"][r]["collision_floor"] for r in screen.READS], [0, 24, 52])
        self.assertEqual([report["cost"][r]["unique"] for r in screen.READS], [48, 20, 6])

    def test_replaying_original_labels_hits_the_fixed_answer_ceiling(self):
        same = {s: self.cases[s[0], "original", s[2]][1] for s in self.cases}
        report = screen.score(self.panel, self.cases, dict.fromkeys(screen.READS, same))
        self.assertEqual(report["trajectories"], Counter({"111": 98, "000": 46}))
        self.assertEqual(report["reads"]["after"]["perfect_primary"], 0)


if __name__ == "__main__":
    unittest.main()
