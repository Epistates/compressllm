"""Offline, reversible decision clauses for the closed Practice quote vocabulary."""
import re
from dataclasses import dataclass, replace

from .quote_memory import ListState, resolve
from .quote_review import scan
from .quote_study import POSITIONS

OPS = {"position": "n", "owner": "o", "region": "r", "min": "l", "max": "h", "park": "p"}
PREFIX = {"direct": "", "sync": "- ", "ticket": "* ", "file": ""}
PROJECTS = ("unknown", "local", "foreign")
RULINGS = ("unknown", "approved", "proposed", "rejected")


@dataclass(frozen=True)
class Binding:
    project: str = "unknown"
    ruling: str = "unknown"

    def eligible(self):
        if self.project == "foreign" or self.ruling in ("proposed", "rejected"):
            return False
        if self.project == "local" and self.ruling == "approved":
            return True
        return None


@dataclass(frozen=True)
class Clause:
    source: str
    line: int
    carrier: str
    op: str
    old: int  # zero for an opening
    pick: int  # zero for a deferral
    binding: Binding = Binding()

    @property
    def address(self):
        return self.source, self.line

    @property
    def reported(self):
        return self.carrier != "direct"

    def text(self, row):
        """Reconstruct the entire original line using this immutable list."""
        if self.op == "park":
            if self.pick or self.old:
                raise ValueError("invalid deferral")
            return PREFIX[self.carrier] + f"Let's not pick a {row.topic} vendor yet — park it until next quarter."
        if not 1 <= self.pick <= len(row.quotes) or not 0 <= self.old <= len(row.quotes):
            raise ValueError("invalid position")
        quote = row.quotes[self.pick - 1]
        arg = {"owner": quote.owner, "region": quote.region, "position": self.pick}.get(self.op, "")
        if resolve(row.quotes, self.op, arg) != self.pick:
            raise ValueError("unbacked reference")
        words = {"position": POSITIONS[self.pick - 1] + " quote",
                 "owner": f"one {quote.owner} recommended",
                 "region": f"cheaper of the two {quote.region}-hosted options",
                 "min": "cheapest quote", "max": "most expensive quote"}[self.op]
        if self.old:
            vendor = row.quotes[self.old - 1].vendor
            body = (f"Change on the {row.topic} vendor: drop {vendor} and go with the {words}"
                    " from the original shortlist instead.")
        else:
            body = f"For {row.topic}, let's go with the {words}."
        return PREFIX[self.carrier] + body

    def encode(self):
        # Three decimal digits hold 12 independent binding states x 5 x 5 positions.
        code = PROJECTS.index(self.binding.project) * len(RULINGS) + RULINGS.index(self.binding.ruling)
        return f"{self.source}.{self.line}{self.carrier[0]}{OPS[self.op]}{code*25 + self.old*5 + self.pick:03}"

    @classmethod
    def decode(cls, token):
        match = re.fullmatch(r"([tu]\d+\.\d+)\.(\d+)([dsft])([norlph])([0-2][0-9]{2})", token)
        if not match or (match[1][0] == "u") != (match[3] in "ds"):
            raise ValueError("invalid clause address")
        carrier, = (c for c in PREFIX if c.startswith(match[3]))
        op, = (k for k, v in OPS.items() if v == match[4])
        code, pair = divmod(int(match[5]), 25)
        if carrier == "direct" and code:
            raise ValueError("direct edit cannot carry a report ruling")
        project, ruling = divmod(code, len(RULINGS))
        return cls(match[1], int(match[2]), carrier, op, *divmod(pair, 5),
                   Binding(PROJECTS[project], RULINGS[ruling]))


def carrier(scope, turn, number):
    """Identify a document container only. Its contents can still be disputed."""
    lines = turn.content.splitlines()
    if turn.role == "user":
        if len(lines) == 1:
            return "direct"
        if lines[0] == f"Pasting the notes from this morning's {scope} sync:":
            return "sync"
    if turn.role == "tool":
        if (lines[0] == f"# {scope} engineering notes" and
                next((s for s in reversed(lines[:number]) if s.startswith("#")), "") == "## Working agreements"):
            return "file"
        if (re.fullmatch(r"[A-Z]+-\d+: " + re.escape(scope) + r" — .+ follow-ups", lines[0])
                and "Description:" in lines[:number]):
            return "ticket"
    raise ValueError("unknown container or project")


def capture(scope, row, hit, turn):
    # The predecessor is copied from the source, never guessed from our current pick.
    match = re.search(r" vendor: drop (.+?) and go with ", hit.text)
    old = 0
    if match:
        old, = (i for i, q in enumerate(row.quotes, 1) if q.vendor == match[1])
    step = Clause(hit.source, hit.number, carrier(scope, turn, hit.number), hit.kind,
                  old, hit.position(row))
    if step.pick is None or step.text(row) != hit.text:
        raise ValueError("cannot reproduce clause exactly")
    return step


@dataclass(frozen=True)
class Chain:
    row: ListState
    steps: tuple[Clause, ...]

    def amend(self, address, **changes):
        """Supply one or both report fields, preserving all other evidence."""
        i, = (i for i, s in enumerate(self.steps) if s.reported and s.address == address)
        step = self.steps[i]
        updated = replace(step, binding=replace(step.binding, **changes))
        return replace(self, steps=self.steps[:i] + (updated,) + self.steps[i+1:])

    def outcomes(self, facts, *, guarded):
        """Propagate partial confirmations without multiplying unrelated histories."""
        states = {(0, None)}
        for step in self.steps:
            accepted = facts.get(step.address, step.binding.eligible()) if step.reported else True
            if accepted is False:
                continue
            choice = (step.pick, step.address)
            next_states = set() if accepted is True else states.copy()
            for previous in states:
                if guarded and step.old and previous[0] != step.old:
                    next_states.add(previous)
                else:
                    next_states.add(choice)
            states = next_states
        return {(replace(self.row, decision=address[0], pick=pick).outcome(), address[1])
                if address else None for pick, address in states}

    def render(self, literal=False):
        if literal:
            # Literal comparison at intake, before any report fields are supplied.
            if any(s.binding != Binding() for s in self.steps):
                raise ValueError("literal baseline expects unresolved reports")
            events = " ".join(f"{s.source}.{s.line}{s.carrier[0]} {s.text(self.row)}" for s in self.steps)
        else:
            events = " ".join(s.encode() for s in self.steps)
        return "|".join((self.row.topic, self.row.source, events,
                         *(q.render() for q in self.row.quotes))) + "\n"

    @classmethod
    def parse(cls, line):
        topic, source, tokens, *items = line.removesuffix("\n").split("|")
        row = ListState.parse("|".join((topic, source, "", "set?", *items)))
        if len(row.quotes) != 4:
            raise ValueError("expected original four offers")
        steps = tuple(Clause.decode(t) for t in tokens.split())
        for step in steps:
            step.text(row)
        order = [(*map(int, s.source[1:].split(".")), s.line) for s in steps]
        if order != sorted(set(order)):
            raise ValueError("duplicate or reordered source line")
        return cls(row, steps)


def advance(previous, cycle, turns):
    """The previous serialized frame and new turns are the only inputs."""
    lists, paths = {}, {}
    if previous:
        header, *lines = previous.splitlines()
        scope, unit = header.split("|")
        if unit != "USD/year":
            raise ValueError("wrong units")
        for line in lines:
            chain = Chain.parse(line)
            topic = chain.row.topic
            if topic in lists:
                raise ValueError("duplicate list")
            lists[topic] = scope, chain.row
            paths[topic] = chain.steps
    hits, _ = scan(lists, cycle, turns)
    scope, = {project for project, _ in lists.values()}
    chains = []
    for topic, (_, row) in lists.items():
        steps = list(paths.get(topic, ()))
        for hit in hits[topic]:
            turn = turns[int(hit.source.split(".")[1])]
            steps.append(capture(scope, row, hit, turn))
        chains.append(Chain(row, tuple(steps)))
    return scope, chains


def render(scope, chains, *, literal=False):
    return scope + "|USD/year\n" + "".join(chain.render(literal) for chain in chains)
