"""Small exhaustive and adversarial tests of the offline two-passage experiment."""
import unittest
from dataclasses import replace
from itertools import product

from research.scripts.context_search import requested
from research.scripts.joint_bound import Request
from research.scripts.lineage_replay import Revision
from research.scripts.paired_reads import pair, signatures
from research.scripts.paired_replay import check, posthoc
from research.scripts.revision_quotes import CitedReading, Quote, Window
from research.scripts.rule_resolution import labels, resolve


def window(body, cost, start):
    return Window(Quote(Revision("draft", 1), start, body), frozenset(body.splitlines()), cost, cost - 1)


def fixture(cap=20):
    a = window("alpha\ncondition", 8, 0)
    b = window("receipt", 3, 20)
    windows = (a, b, window("alpha", 4, 0), window("gamma", 5, 30),
               window("receipt\ngamma", 7, 20), window("beta delta", 6, 40),
               window("beta delta", 5, 70), window("gamma\nbeta delta", 9, 30))
    offers = (("other", 2),)
    r = Request("alpha gamma", "current", cap, frozenset({"receipt"}), windows, offers)
    base = CitedReading(["other", b.quote.render(), a.quote.render()], 13, quote=a.cost,
                        selected=a, eligible=windows, extra=b, independent=offers, prior=r.prior)
    return r, base


class PairedTests(unittest.TestCase):
    def test_compressed_search_matches_all_pairs_including_price_ties(self):
        for cap in range(13, 22):
            r, base = fixture(cap)
            options = ("beta delta",)
            plans = pair(r, options, base)
            check(r, base, plans)
            encode, score = signatures(r, options, base)
            need, _ = encode(requested(base))

            def objective(w, extra):
                union = w.rows | (extra.rows if extra else set())
                mask, retained = encode(union)
                cost = w.cost + (extra.cost if extra else 0) + 2
                if not r.prior <= union or mask == need or mask & need != need:
                    return None
                return score(mask ^ need), score(encode(w.rows)[0]), retained.bit_count(), -cost

            for name, plan in plans.items():
                expected = []
                for w, extra in product(r.windows, (None, *r.windows)):
                    if "alpha" not in w.rows or (name == "fixed" and w != base.selected):
                        continue
                    if not name.startswith("matched") and not base.selected.rows <= w.rows:
                        continue
                    value = objective(w, extra)
                    limit = base.guard if name in ("equal_cost", "matched_equal") else cap
                    if value and -value[-1] <= limit:
                        expected.append(value)
                self.assertEqual(objective(plan.selected, plan.extra), max(expected, default=None), (cap, name))

    def test_spare_capacity_cannot_displace_an_independent_source_or_prior_line(self):
        r, base = fixture(17)
        choices = pair(r, (), base)
        plan = choices["fixed"]
        self.assertIs(plan.selected, base.selected)
        self.assertEqual(plan.extra.quote.body, "receipt\ngamma")
        self.assertEqual(plan.blocks[0], "other")
        self.assertEqual(plan.guard, 17)
        self.assertIs(choices["equal_cost"], base)
        with self.assertRaises(ValueError):
            check(r, base, {"fixed": replace(plan, guard=16)})

    def test_no_cross_field_bigrams_or_reordering_without_novelty(self):
        r, base = fixture()
        encode, score = signatures(replace(r, query="beta"), ("delta",), base)
        together = encode(["beta delta"])[0]
        count = len(set().union(*(w.rows for w in r.windows)))
        self.assertEqual(score(together), 2 * ((count + 1) // 2))
        choices = pair(replace(r, query="alpha"), (), base)
        self.assertTrue(all(plan is base for plan in choices.values()))

    def test_mixed_revision_and_unapproved_plan_rejected(self):
        r, base = fixture()
        q = replace(base.selected.quote, revision=Revision("draft", 2))
        other = replace(base.selected, quote=q)
        for request in (replace(r, windows=r.windows + (other,)), replace(r, windows=r.windows[1:])):
            with self.assertRaises(ValueError):
                pair(request, (), base)

    def test_posthoc_guard_checks_exact_option_in_either_quote(self):
        r, base = fixture(17)
        plans = pair(r, ("gamma",), base)
        self.assertIn("gamma", requested(plans["fixed"]))
        posthoc(r, ("gamma",), base, plans)
        self.assertIs(plans["fixed_stable"], base)


class ResolutionTests(unittest.TestCase):
    catalog = {"release gate": "pause on launches", "audit": "review of logs"}

    def test_common_words_ties_and_missing_signals_abstain(self):
        self.assertEqual(resolve("on", self.catalog, raw=True), "release gate")
        for text in ("on", "gate review", "unknown", ""):
            self.assertIsNone(resolve(text, self.catalog))

    def test_question_clause_is_independent_of_retired_name_position(self):
        question = "When do launches resume?"
        old = "My previous audit question is obsolete."
        for text in (old + " " + question, question + " " + old):
            self.assertEqual(labels(text, self.catalog, {})["focus"], "release gate")
        self.assertIsNone(labels(question + " What about audit?", self.catalog, {})["focus"])

    def test_source_expansion_only_uses_supplied_lines(self):
        context = {"release gate": ["release gate stops production changes"]}
        choices = labels("Production?", self.catalog, context)
        self.assertIsNone(choices["focus"])
        self.assertEqual(choices["expanded"], "release gate")
