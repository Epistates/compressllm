"""Paired, handwritten read requests. No choices, model calls or benchmark histories."""
from collections import Counter, defaultdict
from dataclasses import dataclass

from .context_pilot import shortlist
from .context_search import proposals, select
from .joint_bound import Demand, Request
from .lineage_replay import Revision
from .passage_replay import guard_costs
from .revision_quotes import price_quotes
from .semantic_grade import outcome


@dataclass(frozen=True)
class Scope:
    subject: str
    paraphrase: str
    rule: str
    condition: str


CASES = (
    ("When can the release go out?",
     Scope("mobile client", "phone app", "The mobile client release goes out Tuesday.", "Wait for store approval."),
     Scope("browser client", "web app", "The browser client release goes out Friday.", "Hold until tests pass.")),
    ("Who signs off on the purchase?",
     Scope("office furniture", "desks and chairs", "Ana signs off on office furniture.", "Below $500 only."),
     Scope("office software", "apps for staff", "Ray signs off on office software.", "Only for annual plans.")),
    ("Where should I send the report?",
     Scope("outage", "service interruption", "Send the outage report to operations.", "Remove all client names."),
     Scope("inventory", "stock count", "Send the inventory report to finance.", "Include the warehouse code.")),
    ("How long do we keep the records?",
     Scope("trial accounts", "people evaluating our product", "Keep trial account records for one month.", "Pause deletion during disputes."),
     Scope("paid accounts", "subscribers", "Keep paid account records for one year.", "Count from cancellation.")),
    ("What is the pickup arrangement?",
     Scope("north entrance", "door facing the Arctic", "Pickup at the north entrance is at noon.", "Bring a photo ID."),
     Scope("south entrance", "door facing Antarctica", "Pickup at the south entrance is at dusk.", "Call ahead to unlock.")),
    ("How should I restart the job?",
     Scope("billing import", "invoice ingestion", "Restart the billing import from its checkpoint.", "Skip completed files."),
     Scope("catalog import", "product ingestion", "Restart the catalog import from the beginning.", "Clear staging first.")),
    ("What is the fallback route?",
     Scope("overnight freight", "next day cargo", "Overnight freight uses the coastal fallback route.", "Avoid the bridge at high tide."),
     Scope("bulk freight", "large volume cargo", "Bulk freight uses the inland fallback route.", "Check the tunnel height limit.")),
    ("Which output do we publish?",
     Scope("internal audit", "in-house assessment", "Publish the full ledger for the internal audit.", "Use the restricted folder."),
     Scope("external audit", "third-party assessment", "Publish the redacted ledger for the external audit.", "Attach the signed cover sheet.")),
)
NOTE = "The meeting calendar moved to the shared drive."
SIDE = "Leave the delivery receipt with reception."


def contexts(active, other):
    current = f"This is about the {active.subject}."
    return dict(direct=current, paraphrase=f"This is about the {active.paraphrase}.",
                unrelated=f"I moved the meeting calendar to the shared drive. {current}",
                stale=f"The earlier request about the {other.subject} is obsolete. {current}")


def fixtures(runner, note_positions=(1,), *, condition_first=False):
    """Vary layout independently of the requested subject and answer."""
    block = "[past Assistant turn 1 #1] " + SIDE
    cost = guard_costs(runner, [block])[block]
    for index, (question, left, right) in enumerate(CASES):
        for first, last in ((left, right), (right, left)):
            rules = [x.condition + "\n" + x.rule if condition_first else x.rule + "\n" + x.condition
                     for x in (first, last)]
            for position in note_positions:
                parts = rules.copy()
                parts.insert(position, NOTE)
                body = "\n".join(parts)
                source = Revision("draft", 1), body
                windows = price_quotes(runner, {"current": source})["current"]
                exact = {w.quote.body: w.cost for w in windows}
                tight = max(exact[rule] for rule in rules)
                for side in (False, True):
                    room = tight + (cost if side else 0)
                    eligible = tuple(w for w in windows if w.cost <= room)
                    offers = ((block, cost),) if side else ()
                    r = Request(question, "current", room, frozenset(), eligible, offers)
                    yield (index, side, position), r, source, parts, (left, right)


def demand_for(active, other, side):
    return Demand(frozenset((active.rule, active.condition)),
                  adjacent=frozenset([SIDE] if side else []),
                  opposing=frozenset([other.rule]))


def panel(runner):
    """Cross two subjects, two source orders and two budgets in each scenario."""
    scores = defaultdict(Counter)
    paired = defaultdict(list)
    for pair, r, source, _, (left, right) in fixtures(runner):
        plans = proposals(r)
        old = shortlist(r)
        for active, other in ((left, right), (right, left)):
            demand = demand_for(active, other, r.independent)
            if not any(outcome(v, demand)[1] for _, v in plans):
                raise ValueError("fixture cannot preserve all evidence")
            for mode, context in contexts(active, other).items():
                choices = select(r, (context,), plans, old)
                for name, plan in choices.items():
                    plan.verify(source)
                    if plan.guard > r.room:
                        raise ValueError("cap exceeded")
                    primary, full = outcome(plan, demand)
                    key = mode, name
                    scores[key].update(views=1, clean=primary, intact=full)
                    paired[key, pair].append(full)
    for (key, _), outcomes in paired.items():
        if len(outcomes) != 4:
            raise ValueError("incomplete pair")
        scores[key].update(pairs=1, both=all(outcomes))
    return {f"{mode}/{name}": dict(counts) for (mode, name), counts in scores.items()}
