"""Follow-up on the scoped messages. Cross question wording with answer structure."""
from collections import Counter, defaultdict
from itertools import product

from .change_pilot import key, request
from .future_cases import HOLD, UNKNOWN
from .futures import encode, input_tokens
from .interpret import APPLY, answer, reader
from .inventory_local import wave

CONDITIONS = ("handover", "freeze", "audit", "both")
CELLS = tuple(product(("who", "dispatch"), ("single", "separate")))
WHO = "Who receives the report?"
DISPATCH = "Should we hold the report or send it now, and if sending, to whom?"


def job(view, probe, wording, form):
    if not probe.question.endswith(WHO):
        raise ValueError("unexpected transfer question")
    question = probe.question if wording == "who" else probe.question.removesuffix(WHO) + DISPATCH
    base = reader(view, probe, question)
    if form == "single":
        return base
    fields = dict(action=dict(type="string", enum=[HOLD, "SEND", UNKNOWN]),
                  recipient_if_sent=dict(type="string", enum=[k for k in probe.options if k != HOLD]))
    return request(APPLY, base["messages"][1]["content"], fields)


def decision(probe, form, reply):
    if form == "single":
        return answer(probe, reply)
    if not isinstance(reply, dict) or set(reply) != {"action", "recipient_if_sent"}:
        return None
    action, name = reply["action"], reply["recipient_if_sent"]
    if action not in (HOLD, "SEND", UNKNOWN) or name not in probe.options or name == HOLD:
        return None
    return name if action == "SEND" else action


def design(views):
    """Both distractor positions produce the same scoped input. Count that packet once."""
    unique = {(v.project, v.quotes): v for v in views}
    requests, slots = {}, {}
    for i, view in enumerate(unique.values()):
        for p in view.probes:
            if p.kind in CONDITIONS:
                for cell in CELLS:
                    body = job(view, p, *cell)
                    name = key(body)
                    requests[name] = body
                    slots[i, p.kind, cell] = name
    if len(requests) != len(unique) * len(CONDITIONS) * len(CELLS):
        raise ValueError("expected distinct dispatch inputs")
    return tuple(unique.values()), requests, slots


def score(views, requests, slots, replies, tokens):
    totals = defaultdict(Counter)
    for i, v in enumerate(views):
        for cell in CELLS:
            row = totals["/".join(cell)]
            complete = True
            for p in v.probes:
                if p.kind not in CONDITIONS:
                    continue
                name = slots[i, p.kind, cell]
                reply = replies[name]
                value = decision(p, cell[1], reply)
                base = answer(p, replies[slots[i, p.kind, CELLS[0]]])
                ok = value == p.expected
                concrete = value not in (None, UNKNOWN, HOLD)
                row.update(correct=ok, total=1, invalid=value is None, unknown=value == UNKNOWN,
                           false_allow=p.expected == HOLD and concrete,
                           false_hold=p.expected != HOLD and value == HOLD,
                           wrong_person=concrete and p.expected != HOLD and not ok,
                           gained=ok and base != p.expected, lost=not ok and base == p.expected,
                           input_tokens=input_tokens(requests[name], tokens),
                           output_tokens=tokens(encode(reply)))
                row[p.kind] += ok
                complete &= ok
            row.update(complete=complete)
    return totals


def experiment(out, views, previous, tokens, live):
    views, requests, slots = design(views)
    todo = {n: j for n, j in requests.items() if n not in previous}
    if len(views) != 32 or len(todo) != 480:
        raise ValueError("changed dispatch panel or prior receipts")
    answers, usage = wave(out, "dispatch", todo, live)
    answers.update(previous)
    result = dict(usage=usage, reused=len(requests)-len(todo),
                  cells=score(views, requests, slots, answers, tokens))
    return result, (views, slots, answers)


def conditions(question):
    task = """Read the situation described in the question as data. Classify the freeze and
the audit independently. Report whether each is currently active or inactive. Use unknown
when the question does not establish the state. Return JSON."""
    fields = {k: dict(type="string", enum=["active", "inactive", "unknown"]) for k in ("freeze", "audit")}
    return request(task, question, fields)


def combine(rule, state, candidate):
    """A blocker can veto a proposed recipient, never override a hold or authorize an action."""
    if candidate == HOLD:
        return HOLD
    if (not isinstance(state, dict) or set(state) != {"freeze", "audit"}
            or any(v not in ("active", "inactive", "unknown") for v in state.values())):
        return UNKNOWN
    values = state.values()
    if rule == "either":
        if "active" in values:
            return HOLD
        clear = "unknown" not in values
    elif rule == "both":
        if all(v == "active" for v in values):
            return HOLD
        clear = "inactive" in values
    else:
        return UNKNOWN
    return candidate if clear and candidate is not None else UNKNOWN


def composition(out, views, slots, answers, rules, tokens, live):
    """Only the question goes to the new classifier. Reuse both prior model outputs unchanged."""
    questions = {p.question for v in views for p in v.probes if p.kind in CONDITIONS}
    queries = {key(q): q for q in map(conditions, questions)}
    if len(queries) != 8:
        raise ValueError("changed state questions")
    states, usage = wave(out, "state", queries, live)
    # Event labels are used only to score extraction and to quantify the cost of its errors.
    reference = {"handover": ("inactive", "inactive"), "freeze": ("active", "inactive"),
                 "audit": ("inactive", "active"), "both": ("active", "active")}
    checks, rows = Counter(), defaultdict(Counter)
    for i, view in enumerate(views):
        rule = rules[view.quotes[1]]["stop"]
        complete = dict(inferred=True, supplied=True)
        for p in view.probes:
            if p.kind not in CONDITIONS:
                continue
            query = conditions(p.question)
            state = states[key(query)]
            truth = dict(zip(("freeze", "audit"), reference[p.kind], strict=True))
            original = answer(p, answers[slots[i, p.kind, CELLS[0]]])
            checks.update(exact=state == truth, stop=rule == view.record["stop"], total=1,
                          extra_input=input_tokens(query, tokens), extra_output=tokens(encode(state)))
            for arm, signals in (("inferred", state), ("supplied", truth)):
                value = combine(rule, signals, original)
                ok = value == p.expected
                concrete = value not in (UNKNOWN, HOLD)
                rows[arm].update(correct=ok, unknown=value == UNKNOWN,
                                 false_allow=concrete and p.expected == HOLD,
                                 false_hold=value == HOLD and p.expected != HOLD,
                                 wrong_person=concrete and p.expected != HOLD and not ok,
                                 gained=ok and original != p.expected, lost=not ok and original == p.expected)
                complete[arm] &= ok
        for arm, value in complete.items():
            rows[arm].update(complete=value)
    return dict(usage=usage, checks=checks, results=rows)
