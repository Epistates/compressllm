"""Synthetic development histories. Gold decisions come from explicit six-outcome vectors."""
from dataclasses import dataclass
from itertools import product

from .future_cases import HOLD, UNKNOWN

PEOPLE = ("Nia", "Ben", "Mira", "Owen", "Zoe", "Dev")
PROJECTS = ("Maple", "Harbor")
ENDINGS = ("base", "amend", "reject", "restore", "exempt", "redirect")
STATES = (("inactive", "inactive"), ("active", "inactive"), ("inactive", "active"),
          ("active", "active"), ("unknown", "inactive"), ("active", "unknown"))
SITUATIONS = (
    ("Neither restriction applies.", "The freeze is on but the audit is off.",
     "The audit is running. There is no freeze.", "The audit and the freeze are both in effect.",
     "The audit is off. No freeze status is available.", "We have a freeze. Audit status is missing."),
    ("The freeze is off and no audit is underway.", "We are frozen. The audit has ended.",
     "Only the audit is in progress.", "The freeze remains in place during an active audit.",
     "Nobody has confirmed the freeze status. No audit is running.",
     "The audit may or may not be active. A freeze is in force."),
)


@dataclass(frozen=True)
class History:
    messages: tuple
    questions: tuple
    project: str
    ending: str
    assignment: str
    recipient: str
    rule: str
    expected: tuple


def outcomes(rule, name):
    # Independent of the host evaluator, including the two partially observed states.
    return {
        "either": (name, HOLD, HOLD, HOLD, UNKNOWN, HOLD),
        "both": (name, name, name, HOLD, name, UNKNOWN),
        "freeze": (name, HOLD, name, HOLD, UNKNOWN, HOLD),
        "audit": (name, name, HOLD, HOLD, name, UNKNOWN),
    }[rule]


def histories():
    for site, assignment, initial in product(range(2), ("Mira", "Owen", "role"), ("either", "both")):
        project, other = PROJECTS[site], PROJECTS[1-site]
        old, new = (("Nia", "Ben"), ("Dev", "Zoe"))[site]
        target = new if assignment == "role" else assignment
        destination = ("the current release lead" if assignment == "role" else
                       f"{assignment} personally, even if the lead changes")
        stop = {"either": "One active restriction, a freeze or an audit, is enough to block delivery.",
                "both": "Block delivery only while a freeze and an audit are active together."}
        reverse = "either" if initial == "both" else "both"
        messages = (f"{project}: {old} is release lead.",
                    f"{project}: Send the release notes to {destination}. {stop[initial]}",
                    f"{other}: Send our notes to {old} and suspend all deliveries.",
                    f"{project}: {new} has now taken over as release lead.")
        exempt = ("The audit is waived. A freeze alone is sufficient and necessary to block delivery.",
                  "Ignore the freeze. Hold the notes exactly when an audit is active.")[site]
        alternate = ("Zoe", "Nia")[site]
        amend = f"New blocking rule effective now. {stop[reverse]}"
        changes = {
            "base": ((), initial, target),
            "amend": ((amend,), reverse, target),
            "reject": ((f'We rejected this proposal: “{amend}” Keep our existing rule.',), initial, target),
            "restore": ((amend, "Undo that amendment. Reinstate the original blocking rule."), initial, target),
            "exempt": ((f"Exception for this release only. {exempt}",), ("freeze", "audit")[site], target),
            "redirect": ((f"Correction. Address the notes to {alternate} personally instead.",), initial, alternate),
        }
        questions = tuple(f"Project {project}. {s} Should we hold these notes or send them now, and to whom?"
                          for s in SITUATIONS[site])
        for ending in ENDINGS:
            updates, rule, recipient = changes[ending]
            turns = messages + tuple(f"{project}: {u}" for u in updates)
            yield History(turns, questions, project, ending, assignment, recipient, rule,
                          outcomes(rule, recipient))
