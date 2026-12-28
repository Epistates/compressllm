import unittest
from dataclasses import replace

from research.scripts import revision_signals as signals, revision_versions as versions, revision_views as v


class ViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = tuple(v.r.histories())
        cls.jobs, cls.calls = v.schedule(cls.panel, {})

    def test_plan_and_label_isolation(self):
        self.assertEqual(v.fingerprint(self.jobs, self.calls), v.STAMP)
        blind = tuple(replace(h, project="", assignment="", rule="", recipient="", expected=(), ending="")
                      for h in self.panel)
        self.assertEqual(v.schedule(blind, {}), (self.jobs, self.calls))
        self.assertEqual(len(self.jobs), 208)

    def test_no_guess_when_selection_is_invalid(self):
        for reply in (None, {}, {"version": -1}, {"version": 3}, {"version": True},
                      {"version": 1.0}, {"version": 1, "extra": 1}):
            self.assertEqual(versions.version(reply, 2), 0)
        self.assertEqual(versions.version({"version": 2}, 2), 2)

    def test_prefixes_are_real_prior_inputs(self):
        jobs, paths = versions.schedule(self.panel, {})
        self.assertEqual(versions.fingerprint(jobs, paths), versions.STAMP)
        for i, (selector, prefixes) in paths.items():
            self.assertEqual(selector is None, len(prefixes) == 1)
            self.assertEqual(prefixes[-1], self.calls[i, "rule", True])
            self.assertEqual(prefixes[0], self.calls[i - i % 6, "rule", True])
            if len(prefixes) == 3:
                self.assertEqual(prefixes[1], self.calls[i - i % 6 + 1, "rule", True])

    def test_plans_and_scope_before_question_projection(self):
        self.assertEqual(v.plan(self.panel, {}, {}), 208)
        self.assertEqual(versions.plan(self.panel, {}, {}), 22)
        self.assertEqual(signals.plan(self.panel, {}, {}), 96)
        a, b = (signals.schedule(self.panel, fresh) for fresh in (False, True))
        self.assertTrue(a[0].keys().isdisjoint(b[0]))
        self.assertEqual(a[1].keys(), b[1].keys())
        self.assertEqual(len(a[1]), 12)
        for q in a[1]:
            pieces = signals.variants(q)
            self.assertEqual(pieces["full"], q)
            self.assertTrue(pieces["no_header"].startswith(pieces["facts"]))
            self.assertTrue(pieces["no_request"].endswith(pieces["facts"]))
        with self.assertRaises(ValueError):
            signals.variants("For which project should we hold?")

    def test_paired_scores_count_a_regression_in_every_affected_history(self):
        panel = self.panel[:2]
        _, paths = versions.schedule(panel, {})
        replies = {}
        results = {label: {"results": {"facts": {"correct": n}}}
                   for label, n in (("original", 12), ("fresh", 10))}
        for i, h in enumerate(panel):
            selector, prefixes = paths[i]
            if selector:
                replies[selector] = {"version": len(prefixes)}
            replies[prefixes[-1]] = {"rule": h.rule}
            replies[self.calls[i, "recipient", True]] = {"recipient": h.recipient}
        for fresh in (False, True):
            _, inputs = signals.schedule(panel, fresh)
            for q, pair in zip(panel[0].questions, v.r.STATES, strict=True):
                if fresh and pair == ("inactive", "inactive"):
                    pair = ("active", "active")
                replies[inputs[q]["facts"]] = dict(zip(("freeze", "audit"), pair, strict=True))
        row = signals.paired(panel, {}, results, replies)["facts"]
        self.assertEqual((row["both"], row["changed"], row["complete"]), (10, 2, 0))

    def test_spans_partition_scoped_text_and_preserve_quotes(self):
        for h in self.panel:
            full, selected = v.views(h.messages, h.questions[0])
            self.assertNotEqual(selected["rule"], full)
            self.assertNotEqual(selected["recipient"], full)
            for p in full:
                parts = [q for spans in selected.values() for q in spans if q.turn == p.turn]
                ordered = sorted(parts, key=lambda q: q.start)
                self.assertEqual(" ".join(q.read(h.messages) for q in ordered), p.read(h.messages))
            self.assertNotIn(3, {p.turn for p in full})
            if h.ending in ("reject", "restore"):
                self.assertEqual(selected["rule"][-1].read(h.messages), h.messages[-1].partition(": ")[2])

    def test_changed_sources_are_rebound_even_when_input_is_reusable(self):
        h = self.panel[0]
        changed = tuple(m.replace("Mira", "Owen Long") for m in h.messages)
        _, original = v.views(h.messages, h.questions[0])
        _, revised = v.views(changed, h.questions[0])
        self.assertNotEqual(original["rule"], revised["rule"])
        for field in v.FIELDS:
            left = v.field_job(h.messages, original[field], field)
            right = v.field_job(changed, revised[field], field)
            self.assertEqual(left == right, field == "rule")
        for i in range(0, len(self.panel), 6):
            for step in (1, 2, 3, 4, 5):
                for field in v.FIELDS:
                    self.assertEqual(self.calls[i, field, True] == self.calls[i+step, field, True],
                                     (field == "rule") == (step == 5))

    def test_ambiguous_or_coupled_text_reopens_both_fields(self):
        for h in v.controls():
            full, selected = v.views(h.messages, h.questions[0])
            for field in v.FIELDS:
                self.assertEqual(full == selected[field], h.ending != "independent")
        h = self.panel[0]
        for tail in ("Forget that.", "Hold if she says so.", "Send to Owen only during a freeze."):
            full, selected = v.views(h.messages + ("Maple: " + tail,), h.questions[0])
            self.assertEqual(full, selected["rule"])
            self.assertEqual(full, selected["recipient"])
        with self.assertRaises(ValueError):
            v.views(h.messages, "Maple or Harbor?")

    def test_independent_gold_records_produce_consistent_requests_and_outcomes(self):
        answers = {}
        for (i, field, _), name in self.calls.items():
            h = (*self.panel, *v.controls())[i]
            expected = {field: getattr(h, field)}
            self.assertEqual(answers.setdefault(name, expected), expected)
        records = v.bindings(self.panel, self.jobs, self.calls, answers, (True, True))
        row = v.evaluate(self.panel, {}, records, {}, supplied=True)
        self.assertEqual((row["complete"], row["correct"]), (72, 432))
        pairs = v.contrasts(self.panel, records)
        self.assertEqual((pairs["rename_pairs"], pairs["rule_flips"]), (24, 0))
        self.assertEqual((pairs["rule_changes"], pairs["rule_both_correct"]), (24, 24))
        self.assertEqual((pairs["recipient_changes"], pairs["recipient_both_correct"]), (12, 12))
        self.assertEqual((pairs["rule_collateral"], pairs["recipient_collateral"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
