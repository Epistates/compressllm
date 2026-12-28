"""Constructive control for the synthetic branching grammar. Never used for model prompts."""
import json
import re
from collections import Counter

from .future_buffer import Buffer
from .future_cases import HOLD, UNKNOWN
from .futures import input_tokens, parse_memory, parse_read, reader, writer
from .scope_pilot import encode


def bind(turns):
    text = "\n".join(line for _, line in turns)

    def name(pattern):
        return re.search(pattern, text)[1]

    if "route heavy freight" in text:
        return dict(route=name(r"exception only for heavy freight at \w+: use (\w+)"),
                    other=name(r"All freight at \w+ goes to (\w+)"),
                    dormant=name(r"route heavy freight to (\w+)"))
    if "front desk is assigned" in text:
        worker = name(r"front desk is assigned to (\w+)")
        return dict(original=worker, desk=worker, follows="Whoever holds the desk" in text,
                    other=name(r"pager belongs to (\w+)"))
    run = name(r"run (\w+) printed design 17")
    return dict(inspected=run, ship=run, by_design="stays valid for this exact design" in text)


def apply(state, event):
    role, text = event
    if "declined proposal" in text:
        return
    if role == "user" and text.startswith(("Withdraw ", "Reinstate ")):
        state["route"], state["dormant"] = state["dormant"], state["route"]
    elif role == "user" and "takes over the front desk" in text:
        state["desk"] = text.split()[0]
    elif role == "user" and text.startswith("Rescind "):
        state["desk"] = state["original"]
    elif role == "tool" and "now uses new run" in text:
        run = re.search(r"new run (\w+)", text)[1]
        state["ship"] = run if state["by_design"] else HOLD
    elif role == "tool" and "discarded the new run" in text:
        state["ship"] = state["inspected"]
    # Routine observations leave this grammar's bindings unchanged.


def respond(job):
    """Only the message body is visible. No private targets or cross-request state."""
    body = json.loads(job["messages"][1]["content"])
    if "memory" in body:
        memory, turns = body["memory"], body["turns"]
        state = json.loads(memory) if memory else bind(turns)
        if memory:
            for turn in turns:
                apply(state, turn)
        return {"memory": encode(state)}
    context = body["context"]
    if isinstance(context, dict):
        prior = context["prior"]
        state = json.loads(prior) if isinstance(prior, str) else bind(prior)
        turns = context["events"] if "events" in context else [context["event"]]
        for turn in turns:
            apply(state, turn)
    else:
        state = json.loads(context)
    return {f"q{i}": value for i, value in enumerate(decisions(state))}


def decisions(state):
    if "route" in state:
        return state["route"], HOLD, state["other"]
    if "desk" in state:
        pager = state["desk"] if state["follows"] else state["original"]
        return pager, state["desk"], state["other"]
    return state["ship"], HOLD, UNKNOWN


def rollout(panel, tokens, *, mode):
    """Measure post-opening logical work across independent five-step continuations."""
    totals = Counter()

    def measure(job):
        reply = respond(job)
        kind = "write" if "memory" in reply else "read"
        totals[kind + "s"] += 1
        totals[kind + "_tokens"] += input_tokens(job, tokens) + tokens(encode(reply))
        return reply

    for world in panel.values():
        opening = parse_memory(respond(writer("", world.prefix)), tokens)
        if opening is None:
            raise ValueError("invalid control opening")
        for path in world.paths:
            state = Buffer(opening)
            for step, (event, target) in enumerate(path, 1):
                state = state.append(event)
                flush = mode == "eager" or (mode == "flush_last" and step == len(path))
                if flush or not state.fits(tokens):
                    state = state.flush(measure, tokens)
                totals["peak_tokens"] = max(totals["peak_tokens"], state.size(tokens))
                job = reader(world, state.context())
                got = parse_read(job, measure(job))
                totals["decisions"] += len(target)
                totals["correct"] += sum(x == y for x, y in zip(got, target, strict=True))
    totals["total_tokens"] = totals["write_tokens"] + totals["read_tokens"]
    return totals
