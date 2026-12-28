"""Offline reference resolution over a catalog and previously confirmed reads."""
import re
from collections import Counter
from dataclasses import dataclass
from enum import IntEnum, auto


@dataclass(frozen=True, order=True)
class Address:
    project: str
    rule: str


@dataclass(frozen=True)
class Read:
    address: Address
    alias: str = ""


@dataclass(frozen=True)
class Request:
    question: str
    history: tuple[Read, ...] = ()


def mentions(text, names, *, corrections=False, adjacent=False):
    """Keep all literal alternatives unless a nearby correction is explicit."""
    found = set()
    previous = 0
    pattern = "|".join(re.escape(n) for n in sorted(names, key=lambda n: (-len(n), n)))
    if not pattern:
        return found
    for hit in re.finditer(r"(?<!\w)(?:" + pattern + r")(?!\w)", text, re.I):
        prefix = text[previous:hit.start()].casefold()
        previous = hit.end()
        if corrections:
            if re.search(r"\b(?:not|rather than)\s+(?:the\s+)?$", prefix):
                continue
            correction = re.search(r"\b(?:sorry|i mean)\W+(?:the\s+)?$", prefix)
            if correction and (not adjacent or not re.search(r"\w", prefix[:correction.start()])):
                found.clear()
        found.add(hit.group().casefold())
    return found


def latest(history, project=None):
    return next((read.address for read in reversed(history)
                 if project is None or read.address.project == project), None)


class Policy(IntEnum):
    """Cumulative routing controls, with an additional link check in policies()."""
    LITERAL = auto()
    RECENT = auto()
    LOCAL = auto()
    CORRECTED = auto()
    SCOPED = auto()
    JOINT = auto()
    CHECKED = auto()
    VERIFY = auto()


def candidates(request, projects, rules, policy):
    """Return plausible addresses. Read permissions and source contents stay outside."""
    text = request.question
    history = request.history if policy >= Policy.RECENT else ()
    corrections = policy >= Policy.CORRECTED
    verify = policy == Policy.VERIFY
    named = mentions(text, projects, corrections=corrections, adjacent=verify)
    recent = latest(history)
    resume = re.search(r"\b(?:back to|resume|revisit)\b", text, re.I)
    carry = re.search(r"\bsame\b", text, re.I)
    known = {read.alias.casefold() for read in history if read.alias} if policy >= Policy.SCOPED else set()
    if policy >= Policy.JOINT:
        words = mentions(text, known | set(rules), corrections=True, adjacent=verify)
        topics, terms = words.intersection(rules), words & known
    else:
        topics = mentions(text, rules, corrections=corrections)
        terms = mentions(text, known, corrections=corrections) if not topics else set()

    matches = [read.address for read in history if read.alias.casefold() in terms]
    possible = set()
    for project in named or projects:
        choices = topics
        if terms:
            local_rules = {a.rule for a in matches if a.project == project}
            if policy == Policy.CHECKED and local_rules:
                local_rules.update(a.rule for a in matches)
            choices = set(rules) if verify else topics | local_rules
        elif not choices and recent:
            if policy == Policy.RECENT or (carry and not resume):
                choices = {recent.rule}
            elif resume and not carry:
                prior = latest(history, project)
                if prior:
                    choices = {prior.rule}
        possible.update(Address(project, rule) for rule in (choices.intersection(rules) or rules))
    return frozenset(possible)


def linked(options, text):
    """Keep explicit rule-project pairs together only if every alternative is paired."""
    edges = {a for a in options
             if re.search(rf"(?<!\w){re.escape(a.rule)} (?:for|on) {re.escape(a.project)}(?!\w)", text, re.I)}
    if ({a.project for a in edges} == {a.project for a in options}
            and {a.rule for a in edges} == {a.rule for a in options}):
        return frozenset(edges)
    return options


def policies(request, projects, rules):
    """Ablate memory, correction parsing and project-specific alias lookup."""
    result = {policy.name.lower(): candidates(request, projects, rules, policy) for policy in Policy}
    result["linked"] = linked(result["checked"], request.question)
    result["verify"] = linked(result["verify"], request.question)
    return result


def clarify(options, lookup, limit):
    """Ask for one coordinate at a time, minimizing worst-case remaining alternatives."""
    used = []
    while len(options) > 1 and len(used) < limit:
        def worst(field):
            return max(Counter(getattr(a, field) for a in options).values())

        field = min(("project", "rule"), key=worst)
        value = lookup(field)
        used.append(field)
        options = {a for a in options if getattr(a, field) == value}
    return (next(iter(options)) if len(options) == 1 else None), tuple(used)


@dataclass(frozen=True)
class Source:
    project: str
    rule: str
    turn: int
    line: int
    text: str
    role: str

    @property
    def key(self):
        return self.project, self.turn, self.line


def retrieval(target, sources, projects):
    """The caller supplies already eligible occurrences, oldest workspace first."""
    rows = [s for s in reversed(sources) if s.rule == target.rule]
    local = [s for s in rows if s.project == target.project]
    result = dict(rule=[s.key for s in rows], workspace=[s.key for s in local],
                  explicit=[], veto=[], first=[], last=[], addressed=[], nonassistant=[])
    for source in local:
        names = [m.group().casefold() for m in re.finditer(r"\b\w+\b", source.text)
                 if m.group().casefold() in projects]
        if target.project in names:
            result["explicit"].append(source.key)
        if not set(names) - {target.project}:
            result["veto"].append(source.key)
        if not names or names[0] == target.project:
            result["first"].append(source.key)
        if not names or names[-1] == target.project:
            result["last"].append(source.key)
        # An experimental, structured address header. Only inspect the header,
        # never a "for" phrase inside the instructions themselves.
        header, sep, _ = source.text.partition(" — ")
        subject = re.search(r"(?:^|, )for (\w+)(?:,|$)", header, re.I) if sep else None
        if subject:
            keep = subject[1].casefold() == target.project
        else:
            keep = not set(names) - {target.project}
        if keep:
            result["addressed"].append(source.key)
            if source.role != "assistant":
                result["nonassistant"].append(source.key)
    return result
