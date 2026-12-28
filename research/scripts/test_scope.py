"""Dataset-free checks for the scope audit and blinded comparison."""
import unittest
from dataclasses import replace
from types import SimpleNamespace

from research.scripts.scope import (Answer, Question, classify, clauses, concentration,
                           contrasts, example_in, former_members, schedule)
from research.scripts.scope_pilot import encode, exchange, panels, parse, score, variants


OPTIONS = ("auth", "ledger", "billing", "mail", "proxy", "alerts", "cache", "search")
QUESTION = Question(26, 0, "conditional_scope/scope_freeze", "multi", "new", 0,
                    OPTIONS, frozenset(OPTIONS[:2]))
TEXT = "Deploy freeze on Auth and Ledger\nMandatory pairing on billing\nSam owns Mail"


def evidence(text=TEXT, **updates):
    q = replace(QUESTION, **updates)
    return classify(q, text, list(clauses(text, set(q.options))))


class ScopeTests(unittest.TestCase):
    def test_target_exclusion_and_retired_list_take_precedence_over_mentions(self):
        row = evidence("Deploy freeze on Auth and Ledger (proxy released)\n"
                       "Mandatory pairing on billing and proxy\nSam owns Mail\n"
                       "Canary-only lifted for alerts")
        self.assertEqual(row.state, "exact")
        self.assertEqual(row.roles, ("target", "target", "other", "mention",
                                     "excluded", "retired", "absent", "absent"))
        self.assertEqual(evidence(TEXT + "\nDeploy freeze on mail").state, "multiple")
        self.assertEqual(evidence(TEXT + "\nDeploy freeze lifted").state, "multiple")
        self.assertEqual(evidence(TEXT + "\nLedger removed from deploy freeze").state, "different")
        self.assertEqual(evidence("Deploy freeze on auth").state, "different")
        self.assertEqual(evidence("Mandatory pairing on auth and ledger").state, "missing")

    def test_termination_is_explicit_and_ended_dates_do_not_count(self):
        ended = "Deploy freeze lifted on 1 October 2026"
        self.assertEqual(evidence(ended, fmt="single").state, "withdrawn")
        self.assertEqual(evidence("New owner", fmt="single").state, "silent")
        self.assertEqual(evidence(TEXT, fmt="single").state, "still_listed")
        self.assertEqual(evidence(TEXT + "\n" + ended, fmt="single").state, "conflict")
        day = dict(fmt="value", expected=frozenset(["2026-10-01"]))
        self.assertEqual(evidence(ended, **day).state, "date_missing")
        self.assertEqual(evidence("Deploy freeze until 11 October 2026", **day).state, "date_missing")
        self.assertEqual(evidence("Deploy freeze until 1 October 2026", **day).state, "date_present")

    def test_reordering_is_stable_but_a_gap_or_changed_membership_resets(self):
        def cycle(*answers):
            p = SimpleNamespace(family="conditional_scope", key=QUESTION.key, options=OPTIONS,
                                answer=answers, format="multi")
            return SimpleNamespace(probes=[p] if answers else [])
        case = SimpleNamespace(cycles=[cycle("auth", "mail"), cycle("Mail", "Auth"),
                                       cycle("mail"), cycle(), cycle("mail")])
        self.assertEqual([(q.stage, q.version) for q in schedule(26, case)],
                         [("new", 0), ("stable", 0), ("changed", 2), ("new", 4)])

    def test_one_vote_per_switch_and_no_cross_history_matches(self):
        other = Answer(evidence(), False, QUESTION.expected | {"billing"}, True, "none")
        plain = TEXT.replace("Mandatory pairing on", "Pat owns")
        same = replace(other, evidence=evidence(plain), selected=QUESTION.expected, correct=True)
        changed = replace(same, evidence=evidence(plain.replace(" and ", ", ")))
        second = replace(same, evidence=evidence(plain, history=27))
        self.assertFalse(contrasts([other, second], ("mention",)))
        rows = [other, replace(same, evidence=evidence(TEXT + "\nExtra")), changed]
        self.assertFalse(contrasts(rows, ("mention",), identical_target=True))
        self.assertEqual(contrasts(rows + [same], ("mention",)),
                         [((QUESTION.identity, 2, ()), 0.5, 0)])
        self.assertEqual(concentration(rows)["uniform_expected"], 0.17)

    def test_example_exposure_uses_the_right_slot(self):
        text = 'Prompt\nReply e.g. {"Q1": "B", "Q2": ["A", "D"]}.'
        self.assertEqual(example_in(text, 1), "own")
        self.assertEqual(example_in(text, 7), "another")
        self.assertEqual(example_in(text + "\nExample omitted", 1), "none")

    def test_prior_membership_uses_only_earlier_cycles_in_the_same_history(self):
        now = Answer(evidence(cycle=1), False, QUESTION.expected | {"billing"}, True, "none")
        earlier = replace(now, evidence=evidence(expected=now.selected))
        elsewhere = replace(now, evidence=evidence(history=27, expected=now.selected))
        self.assertEqual(former_members([now, earlier, now]), {(True, True): 2})
        self.assertEqual(former_members([now, elsewhere]), {(False, True): 1})


def render(probe, text, options):
    return {"messages": [{}, {"content": text + "\n" + " ".join(options)}]}


class PilotTests(unittest.TestCase):
    def setUp(self):
        probe = SimpleNamespace(options=OPTIONS)
        self.group, = variants(evidence(), probe, set(OPTIONS), len, render)
        self.trials = {t.key: t for t in self.group}

    def test_additional_names_cannot_give_a_version_extra_primary_votes(self):
        choices = {(0, "mail"): ((1, "b"), 1), (0, "billing"): ((0, "d"), 2),
                   (1, "mail"): ((3, "a"), 3)}
        self.assertEqual(panels(choices), {"primary": {(0, "billing"): 2, (1, "mail"): 3},
                                           "additional": {(0, "mail"): 1}})

    def test_span_exchange_and_budget(self):
        self.assertEqual(exchange("Mail, billing!", "mail", "billing"), "billing, Mail!")
        self.assertIsNone(exchange("email billing", "mail", "billing"))
        self.assertIsNone(exchange(TEXT + " Mail", "mail", "billing"))
        self.assertIsNone(exchange("auth service", "auth", "auth service"))
        self.assertEqual(len(self.trials), 4)
        self.assertEqual([(t.active, t.mention) for t in self.group], [(2, 3), (3, 2), (3, 2), (2, 3)])
        self.assertTrue(all(t.expected == {0, 1} for t in self.group))
        def variable_tokens(text):
            return len(text) + int("pairing on Mail" in text)
        self.assertFalse(list(variants(evidence(), SimpleNamespace(options=OPTIONS),
                                       set(OPTIONS), variable_tokens, render)))

    def test_separate_preference_for_list_name_and_position(self):
        for axis, letters in (("role", "CDDC"), ("name", "CCDD"), ("position", "CCCC")):
            lines = [encode({"id": t.key, "response": {"Q1": ["A", "B", letter]}})
                     for t, letter in zip(self.group, letters)]
            result = score([self.group], parse(reversed(lines), self.trials))
            self.assertEqual(result["correct"], 0)
            self.assertEqual(result["active_picks"], 4 if axis == "role" else 2)
            for effect in ("role", "name", "position"):
                self.assertEqual(result[effect + ("_first" if effect == axis else "_tie")], 1)
        result = score([self.group], {t.key: t.expected for t in self.group})
        self.assertEqual(result["correct"], 4)
        self.assertEqual(result["role_tie"], 1)

    def test_reply_validation_uses_each_requests_own_choice_set(self):
        key = self.group[0].key
        one = {key: self.group[0]}
        def reply(picks):
            return encode({"id": key, "response": {"Q1": picks}})
        for lines in ([], [reply([])] * 2, [reply(["I"])], [reply(["A", "A"])],
                      [reply(["d"])], [reply("D")], [reply([1])], ["{}"]):
            with self.assertRaises(ValueError):
                parse(lines, one)
        self.assertEqual(parse([reply(["J"])], {key: replace(one[key], width=10)}), {key: {9}})


if __name__ == "__main__":
    unittest.main()
