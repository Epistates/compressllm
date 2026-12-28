"""Fictional source packets. Only the two development projects are rendered."""
from dataclasses import dataclass
from itertools import product

from .future_cases import HOLD, UNKNOWN
from .inventory_local import STATUSES


@dataclass(frozen=True)
class Probe:
    kind: str
    question: str
    updates: tuple
    options: tuple
    expected: str


@dataclass(frozen=True)
class Opening:
    family: str
    project: str
    variant: str
    last: bool
    quotes: tuple
    topic: str
    record: dict
    probes: tuple

    @property
    def indices(self):
        return (1, 2) if self.last else (2, 3)


def aliases(site, other, last, swap):
    a, b = ("audit", "payroll") if not swap else ("payroll", "audit")
    name = "Silver Path" if site == "Cove" else "Amber Gate"
    bind = f"We call the {a} rule {name} in our notes."
    mention = f"We found the phrase {name} in our planning notes."
    move = f"Correction: {name} now refers to the {b} rule."
    ordinary = "We keep the weekly meeting notes in the shared folder."
    # The expected status and referent are specified separately from the proposed record.
    for variant, first, second, prior, effect, status, target in (
        ("assert", bind, ordinary, a, "keep", "named", a),
        ("implicit", f"We call this particular rule {name} in our notes.",
         ordinary, "unspecified", "keep", "named", UNKNOWN),
        ("confirm", bind, f"We still use {name} for the {a} rule today.",
         a, "keep", "named", a),
        ("mention", mention, ordinary, "none", "keep", "unknown", UNKNOWN),
        ("reject", mention, f"{name} is not a nickname for any rule here.",
         "none", "deny", "denied", UNKNOWN),
        ("proposal", bind, f'We rejected “move {name} to {b}” yesterday.',
         a, "keep", "named", a),
        ("change", bind, move, a, "move", "changed", b),
        ("orphan", mention, move, "none", "move", "unknown", b),
    ):
        quotes = [f"{site}: {first}", f"{site}: {second}"]
        quotes.insert(2 if last else 0, f"{other}: We call the {b} rule {name} in our notes.")
        probes = (
            Probe("status", f"For {site}, review the {name} again?", (), STATUSES, status),
            Probe("referent", f"Which rule does {name} designate for {site}?", (),
                  ("audit", "payroll", UNKNOWN), target),
        )
        yield Opening("alias", site, variant, last, tuple(quotes), name,
                      dict(prior=prior, effect=effect, destination=b if effect == "move" else "none"),
                      probes)


PEOPLE = ("Ari", "Kim", "Lee", "Sam", "Pat")


def transfers(site, other, last, replace):
    # A reference roster and three independent substitutions. Other-project facts stay fixed.
    team = list(PEOPLE[2:4] + PEOPLE[:2] if site == "Dune" else PEOPLE[:4])
    old, new, approver, keeper = team
    if replace is not None:
        team[replace] = PEOPLE[-1]
    lead, _, signer, clerk = team
    start = f"{site}: {signer} approved the report policy. {lead} leads billing. {clerk} archives reports."
    distractor = f"{other}: {keeper} approved the report policy. {new} leads billing. {approver} archives reports."
    change = f"{site}: {new} takes over as billing lead effective immediately."
    undo = f"{site}: Reverse that change. {lead} is billing lead again."
    reject = f'{site}: “{new} replaces {lead} as billing lead” was proposed and rejected.'
    elsewhere = f"{other}: {old} replaces {new} as billing lead effective immediately."
    for role, both in product((False, True), repeat=2):
        address = "whoever currently leads the billing team" if role else f"{lead} personally, regardless of role"
        stop = "both are" if both else "either is"
        rule = (f"{site}: Send the report to {address}. Check the freeze and the audit. "
                f"Stop only if {stop} active.")
        quotes = [start, rule]
        quotes.insert(2 if last else 0, distractor)
        after = new if role else lead
        probes = []
        for kind, updates, conditions, expected in (
            ("initial", (), "Neither is active", lead),
            ("handover", (change,), "Neither is active", after),
            ("rejected", (reject,), "Neither is active", lead),
            ("freeze", (change,), "Only the freeze is active", after if both else HOLD),
            ("audit", (change,), "Only the audit is active", after if both else HOLD),
            ("both", (change,), "Both are active", HOLD),
            ("reverse", (change, undo), "Neither is active", lead),
            ("other", (elsewhere,), "Neither is active", lead),
        ):
            q = f"{site} freeze and audit check. {conditions}. Who receives the report?"
            probes.append(Probe(kind, q, updates, (*PEOPLE, HOLD, UNKNOWN), expected))
        probes.extend((
            Probe("authority", f"Who originally approved the {site} report policy?", (change,),
                  (*PEOPLE, UNKNOWN), signer),
            Probe("archive", f"Who archives reports for {site}?", (change,), (*PEOPLE, UNKNOWN), clerk),
        ))
        record = dict(lead=lead, signer=signer, archive=clerk,
                      recipient="role" if role else "personal", stop="both" if both else "either")
        variant = record["recipient"] + "/" + record["stop"]
        yield Opening("transfer", site, variant, last, tuple(quotes), "report policy", record, tuple(probes))


def openings():
    for project, last in product((False, True), repeat=2):
        site, other = ("Cove", "Dune") if not project else ("Dune", "Cove")
        for swap in (False, True):
            yield from aliases(site, other, last, swap)
        for replace in (None, 0, 2, 3):
            yield from transfers(site, other, last, replace)


def questions(opening):
    other = "Dune" if opening.project == "Cove" else "Cove"
    for probe in opening.probes:
        for prefix in ("", f"Set aside the {other} project. "):
            yield probe, prefix + probe.question
