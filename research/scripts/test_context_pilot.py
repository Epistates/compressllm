"""Tiny read-time fixtures. No model, native compiler or benchmark installation needed."""
import sys
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from research.scripts.context_pilot import (
    Editions, Visible, literal, pairs_for, pick, prepare, prompts, report, shortlist, visible,
)
from research.scripts.joint_bound import Demand, JointBound, Request
from research.scripts.lineage_replay import Revision
from research.scripts.revision_quotes import Quote, Window


def window(line):
    return Window(Quote(Revision("draft", 1), 0, line), frozenset({line}), 5, 4)


REQUEST = Request("which", "current", 5, frozenset(), (window("red"), window("blue")), ())
RED_PROMPT = "which\n   A. red\n   B. green"
BLUE_PROMPT = "which\n   A. blue\n   B. yellow"
RED = Visible(RED_PROMPT, "project", BLUE_PROMPT, ("red", "green"))
BLUE = Visible(BLUE_PROMPT, "project", RED_PROMPT, ("blue", "yellow"))


class ContextTests(unittest.TestCase):
    def test_swap_uses_same_stem_and_never_reads_answers(self):
        opening = SimpleNamespace(role="user", content="goal")
        case = SimpleNamespace(cycles=[SimpleNamespace(turns=[opening])])
        probe = SimpleNamespace(question="which", options=["red"], format="multi")
        probe.model_copy = lambda update: SimpleNamespace(question=probe.question, **update)
        other = SimpleNamespace(question="other", options=["purple"], format="multi")
        same = SimpleNamespace(question="which", options=["green", "blue"], format="multi")
        cycle = SimpleNamespace(probes=[probe, other, same])
        reader = SimpleNamespace(render_question=lambda qid, p: " ".join([qid, p.question, *p.options]))
        with patch.dict(sys.modules, {"compactbench.runner.reader": reader}):
            ctx = visible(case, cycle, probe)
        self.assertEqual(ctx, Visible("Q which red", "goal", "Q which green blue", ("red",)))

    def test_earlier_edition_gets_earlier_visible_text_and_answers(self):
        editions = Editions()
        old, new = SimpleNamespace(answer=["red"]), SimpleNamespace(answer=["blue"])
        case = SimpleNamespace(cycles=[SimpleNamespace(cycle=i) for i in range(2)])
        target = object()
        with patch("research.scripts.context_pilot.visible", side_effect=[BLUE, RED]) as visible:
            editions.bind(target, case, case.cycles[1], new, old)
            visible.assert_called_with(case, case.cycles[0], old)
        previous = replace(REQUEST, edition="previous")
        editions.record(0, previous, target, True)
        editions.record(0, REQUEST, target, False)
        self.assertEqual(editions.views[0, previous], RED)
        self.assertEqual(editions.answers[0, previous], {"red"})
        self.assertEqual(editions.views[0, REQUEST], BLUE)
        self.assertNotIn("yellow", prompts(previous, RED)["state"])

    def test_only_approved_prior_lines_enter_state(self):
        request = replace(REQUEST, prior=frozenset("dcba"), independent=(("private", 2),))
        modes = prompts(request, RED)
        self.assertEqual(modes["question"], "which")
        self.assertEqual(modes["full"], RED_PROMPT)
        self.assertNotIn("private", str(modes))
        self.assertTrue(modes["state"].endswith("a\nb\nc"))
        self.assertEqual(modes["state"].replace(RED_PROMPT, BLUE_PROMPT), modes["swapped"])
        self.assertEqual(prompts(REQUEST, RED)["state"], modes["objective"])

    def test_identical_question_can_split_only_after_the_choices_are_visible(self):
        audit, editions = JointBound(), Editions()
        joint = shortlist(REQUEST)[0]
        audit.check_outputs(REQUEST, ((), tuple(joint.blocks), ()))
        for g, ctx in enumerate([RED, BLUE]):
            row = ctx.options[0]
            for _ in range(2):
                audit.add(g, "unrelated", REQUEST, Demand(frozenset({row})), False)
            editions.views[g, REQUEST] = ctx
            editions.answers[g, REQUEST] = {row}
        pools, inputs = prepare(audit, editions)
        scores = {pair: float(pair[1] in pair[0]) for mode in prompts(REQUEST, RED)
                  for pair in pairs_for(mode, inputs, pools)}
        result = report(audit, editions, pools, inputs, scores)
        self.assertEqual(result["ambiguous"], 2)
        self.assertEqual(result["limits"]["question"]["shared"], 1)
        self.assertEqual(result["limits"]["full"]["shared"], 2)
        self.assertEqual(result["views"], 4)
        controls = result["lexical_controls"]
        self.assertEqual(controls["format_only"]["intact"], 1)
        self.assertEqual(controls["choices"]["intact"], 2)
        self.assertEqual(controls["reversed_choices"]["intact"], 2)
        for ranker in ("lexical", "ettin"):
            counts = result["counts"]
            self.assertEqual(counts[ranker + "/question"]["intact"], 1)
            self.assertEqual(counts[ranker + "/full"]["literal"], 2)
            self.assertEqual(counts[ranker + "/swapped"]["intact"], 0)
            self.assertEqual(counts[ranker + "/state"]["vs_swapped"]["intact"], [2, 0])
        self.assertTrue(all(row["guard"] == 20 for row in counts.values()))

    def test_no_choice_needs_no_score_and_ties_keep_joint(self):
        plans = shortlist(REQUEST)
        self.assertIs(pick(REQUEST, plans[:1], "absent", {}), plans[0])
        scores = {("which", text): 1 for text in ("red", "blue")}
        self.assertIs(pick(REQUEST, plans, "which", scores), plans[0])

    def test_literal_reader_uses_whole_tokens_and_returns_all_matches(self):
        self.assertEqual(literal(("red", "blue sky", "sun"), "redacted. BLUE-SKY, sun"), {"blue sky", "sun"})
