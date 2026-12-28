"""No model, dataset, benchmark split or tokenizer needed."""
import json
import unittest
from dataclasses import replace

from research.scripts.future_cases import HOLD, UNKNOWN, worlds
from research.scripts.future_credit import (
    collision_origins, compare, crossed, crossed_oracle, delayed_credit, first_update, preference,
)
from research.scripts.futures import (
    ARMS, BUDGET, DEPTH, WRITERS, audit, encode, experiment, parse_memory, score, source_seed,
)


def units(text):
    return (len(text) + 4) // 5


def data(payload):
    return json.loads(payload["messages"][1]["content"])


def follow(run, respond):
    stage, jobs = next(run)
    while True:
        answers = {name: respond(stage, name, job) for name, job in jobs.items()}
        try:
            stage, jobs = run.send(answers)
        except StopIteration as done:
            return done.value


def outcomes(panel):
    gold = {}
    for i, w in enumerate(panel):
        gold[i, -1, 0] = w.initial
        for b, path in enumerate(w.paths):
            for d, (_, expected) in enumerate(path, 1):
                gold[i, b, d] = expected
    answers = {(*s, a): y for s, y in gold.items() for a in ARMS}
    return gold, answers, {s: str(s) for s in answers}


class FutureTests(unittest.TestCase):
    def setUp(self):
        self.panel = tuple(worlds())

    def test_hidden_distinction_and_unaffected_controls(self):
        self.assertEqual(len({w.prefix for w in self.panel}), 12)
        for x, y in zip(self.panel[::2], self.panel[1::2], strict=True):
            self.assertEqual((x.initial, x.questions, x.options), (y.initial, y.questions, y.options))
            for b, (left, right) in enumerate(zip(x.paths, y.paths, strict=True)):
                self.assertEqual(len(left), DEPTH)
                self.assertEqual([turn for turn, _ in left], [turn for turn, _ in right])
                self.assertEqual([i for i, ((_, a), (_, c)) in enumerate(zip(left, right)) if a != c],
                                 [[3, 4], [0, 1, 2, 3, 4], [0, 1], []][b])
                for _, a in left:
                    self.assertEqual(a[2], x.initial[2])
        routing, staff, inspection = self.panel[0::4]
        self.assertEqual(routing.paths[1][0][1], ("Gold", HOLD, "Gold"))
        self.assertEqual(staff.paths[1][0][1], ("Remy", "Alex", "Indra"))
        self.assertEqual(inspection.paths[1][0][1], (HOLD, HOLD, UNKNOWN))
        self.assertEqual(self.panel[9].paths[1][0][1], ("R27", HOLD, UNKNOWN))
        self.assertEqual(audit(self.panel, units)["decisive_pairs"], 54)

    def test_blind_waves_and_lineage(self):
        seen, root_text = set(), set()
        paths = {source_seed(w, units): 0 for w in self.panel}
        def reply(stage, name, job):
            self.assertNotIn(name, seen)
            seen.add(name)
            body = data(job)
            self.assertNotIn("expected", body)
            if stage == "selection":
                self.assertEqual(set(body), {"history", "choices"})
                self.assertEqual(len(body["choices"]), len(WRITERS))
                self.assertTrue(all(text in root_text for _, text in body["choices"]))
                return {"index": 0}
            if stage == "read":
                self.assertEqual(set(body), {"context", "options", "questions"})
                if isinstance(body["context"], str):
                    self.assertIn(body["context"], paths)
                return {q: HOLD for q in body["questions"]}
            self.assertEqual(set(body), {"turns", "memory"})
            if stage == "roots":
                self.assertFalse(body["memory"])
                self.assertIn(body["turns"], [json.loads(encode(w.prefix)) for w in self.panel])
                root_text.add(name)
            if body["memory"]:
                self.assertEqual(len(body["turns"]), 1)
                self.assertEqual(paths[body["memory"]], int(stage[-1])-1)
            paths[name] = 0 if stage == "roots" else int(stage[-1])
            return {"memory": name}

        report = follow(experiment(self.panel, units), reply)
        self.assertEqual(report["cost"]["roots"]["unique"], 36)
        self.assertEqual(report["cost"]["selection"]["unique"], 12)
        self.assertEqual(report["cost"]["update-1"]["logical"], 12 * 4 * 5)
        self.assertEqual(report["cost"]["update-1"]["unique"], 12 * 3 * 5)
        self.assertEqual(report["policies"]["blind"]["future"]["total"], 720)
        self.assertEqual(report["invalid_selections"], 0)

    def test_selection_cannot_see_future_or_labels(self):
        def opening(panel):
            run = experiment(panel, units)
            _, roots = next(run)
            _, votes = run.send({k: {"memory": k} for k in roots})
            return roots, votes
        hidden = [replace(w, initial=(), paths=(), questions=(), options=()) for w in self.panel]
        self.assertEqual(opening(self.panel), opening(hidden))

    def test_duplicate_memories_get_one_vote_and_malformed_votes_do_not_select(self):
        def reply(stage, name, job):
            if stage == "roots":
                style = job["messages"][0]["content"]
                return {"memory": "one" if style.startswith("Track") else "two"}
            if stage == "selection":
                self.assertEqual(sorted(text for _, text in data(job)["choices"]), ["one", "two"])
                return {"index": True}
            return None
        report = follow(experiment(self.panel, units), reply)
        self.assertEqual(report["invalid_selections"], len(self.panel))
        self.assertEqual(report["policies"]["blind"]["twins"]["missing"], 54)

    def test_no_recovery_after_invalid_memory(self):
        self.assertEqual(parse_memory({"memory": "x"*BUDGET}, len), "x"*BUDGET)
        for body in (None, {}, {"memory": False}, {"memory": " "}, {"memory": "x"*(BUDGET+1)},
                     {"memory": "x", "sidecar": "answer"}):
            self.assertIsNone(parse_memory(body, len))
        report = follow(experiment(self.panel, units), lambda *args: None)
        self.assertEqual(report["cost"]["update-5"]["logical"], 48)  # fresh only
        self.assertEqual(report["policies"]["blind"]["future"]["invalid"], 720)
        self.assertEqual(report["policies"]["ordinary"]["future"]["invalid"], 720)
        self.assertEqual(report["invalid_selections"], 12)

    def test_one_memory_must_cover_all_branches(self):
        gold, answers, contexts = outcomes(self.panel)
        selected = dict.fromkeys(range(len(self.panel)), "ordinary")
        for (i, b, d), y in gold.items():
            if d:
                for j, arm in enumerate(WRITERS):
                    if j != b % 2:
                        answers[i, b, d, arm] = (None,)*len(y)
        result = score(self.panel, gold, answers, selected, contexts)
        self.assertEqual(result["policies"]["prefix_oracle"]["future"]["correct"], 360)
        self.assertEqual(result["branch_oracle_correct"], 720)
        self.assertEqual(result["question_oracle_correct"], 720)
        self.assertEqual(result["policies"]["history"]["twins"]["both"], 54)

    def test_wrong_permissions_and_collateral_loss_count_separately(self):
        gold, answers, contexts = outcomes(self.panel)
        answers[8, 1, 1, "relations"] = ("R27", HOLD, UNKNOWN)
        answers[8, 1, 2, "relations"] = (HOLD, HOLD, "R15")
        contexts[8, 1, 1, "relations"] = contexts[9, 1, 1, "relations"]
        report = score(self.panel, gold, answers, dict.fromkeys(range(len(self.panel)), "relations"), contexts)
        row = report["policies"]["blind"]
        self.assertEqual(row["future"]["false_allow"], 1)
        self.assertEqual(row["future"]["wrong_action"], 2)
        self.assertEqual(row["versus_ordinary"]["unrelated_losses"], 1)
        self.assertEqual(row["twins"]["both"], 53)
        self.assertEqual(row["twin_depth"][1]["identical"], 1)
        self.assertEqual(len(report["future_labels"]), len(self.panel))

    def test_copy_is_rescored_against_the_new_requirements(self):
        wanted = ("new", HOLD)
        self.assertEqual(preference(compare(("old", HOLD), wanted, wanted)), "write")
        self.assertEqual(preference(compare(wanted, ("old", HOLD), wanted)), "copy")
        self.assertEqual(preference(compare((None, None), wanted, wanted)), "unavailable")
        # A corrected assignment cannot compensate for a new unauthorized action.
        self.assertEqual(preference(compare(("old", UNKNOWN), ("new", "go"), wanted)), "tradeoff")
        self.assertEqual(preference(compare(("old", "A"), ("new", "B"), wanted)), "tradeoff")
        self.assertEqual(preference(compare(("new", "B"), ("old", "A"), wanted)), "tradeoff")
        self.assertEqual(preference(compare(("old", "A"), ("new", "A"), wanted)), "write")
        self.assertEqual(preference(compare(wanted, wanted, wanted)), "no_accuracy_change")

    def test_a_shared_update_cannot_get_incompatible_training_labels(self):
        # Both routing twins have Ruby initially. The same visible change now
        # needs Gold for one and Blue for the other. Only the first improves.
        panel = self.panel[:2]
        shared = set()

        def reply(stage, name, job):
            body = data(job)
            if stage == "roots":
                return {"memory": "Ruby"}
            if stage == "read":
                answer = "Gold" if body["context"] == "Gold" else "Ruby"
                return {"q0": answer, "q1": HOLD, "q2": "Gold"}
            if body["memory"] == "Ruby" and body["turns"][0][1].startswith("Withdraw"):
                shared.add(name)
                return {"memory": "Gold"}
            return {"memory": body["memory"] or "Ruby"}

        result = follow(experiment(panel, units), reply)
        name, = shared
        self.assertEqual(result["update_labels"][name], "mixed")
        self.assertEqual(result["update_counts"]["mixed"], 1)

    def test_stable_reads_can_conceal_a_delayed_loss(self):
        panel = self.panel[:2]
        _, answers, _ = outcomes(panel)
        choices = {0: "ordinary", 1: "ordinary"}
        answers[0, 0, 4, "ordinary"] = panel[0].initial
        row = delayed_credit(panel, answers, choices)
        self.assertEqual((row["stable_prefix"], row["delayed_only_losses"]), (2, 1))
        answers[0, 0, 2, "ordinary"] = (None,)*3
        row = delayed_credit(panel, answers, choices)
        self.assertEqual((row["stable_prefix"], row["delayed_only_losses"], row["broken"]), (1, 0, 1))

    def test_first_collision_is_counted_even_before_the_change(self):
        panel = self.panel[:2]
        _, _, contexts = outcomes(panel)
        choices = {0: "ordinary", 1: "ordinary"}
        for b, start in enumerate((2, 1, 2)):
            for d in range(start, DEPTH + 1):
                contexts[1, b, d, "ordinary"] = contexts[0, b, d, "ordinary"]
        self.assertEqual(collision_origins(panel, contexts, choices), {
            "before_change": 2, "at_change": 5, "after_change": 1, "distinct": 1})

    def test_frozen_memory_can_distinguish_twins_and_ignore_every_change(self):
        panel = self.panel[:2]
        _, answers, contexts = outcomes(panel)
        choices = {0: "ordinary", 1: "ordinary"}
        for s in contexts:
            contexts[s] = panel[s[0]].prefix
            answers[s] = panel[s[0]].initial
        self.assertEqual(collision_origins(panel, contexts, choices), {"distinct": 9})
        row = crossed(panel, contexts, choices, answers)
        self.assertEqual((row["cases"], row["conflicting"], row["all_correct"]), (9, 9, 0))

    def test_crossed_oracle_must_keep_one_choice_per_prefix(self):
        panel = self.panel[:2]
        _, answers, _ = outcomes(panel)
        for i, b, d, arm in answers:
            if (arm == "ordinary") == (b == 3):
                answers[i, b, d, arm] = (None,)*3
        # Ordinary handles actual changes, other candidates handle rejection.
        self.assertEqual(crossed_oracle(panel, answers, WRITERS), 0)

    def test_gate_cannot_copy_when_the_decision_must_change(self):
        panel = self.panel[:2]
        contexts = {(i, -1, 0, "source_tail"): str(i) for i in range(2)}
        contexts.update({(i, 1, 1, "source_tail"): "same" for i in range(2)})
        self.assertEqual(first_update(panel, contexts)["impossible"], 1)
        contexts[0, 1, 1, "source_tail"] = "different"
        self.assertEqual(first_update(panel, contexts)["assignments"], 1)


if __name__ == "__main__":
    unittest.main()
