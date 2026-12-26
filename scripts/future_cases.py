"""New synthetic development worlds. The writer only ever sees literal turns."""
from dataclasses import dataclass

BRANCHES = ("delayed", "amend", "reverse", "distract")
SITES = (("Elm", "Lime"), ("Bay", "Hill"))
HOLD = "HOLD"
UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class World:
    family: str
    example: int
    twin: bool
    prefix: tuple
    options: tuple
    questions: tuple
    initial: tuple
    # Four paths of five (observed turn, private answer vector) pairs.
    paths: tuple


def user(text):
    return "user", text


def tool(text):
    return "tool", text


def background(site, other):
    # Common context, placed before or after the consequential records.
    return (
        tool(f"{other} staff minutes: someone suggested adopting the {site} procedure. "
             "The chair declined. They will discuss that again next month."),
        user("Keep our two locations independent. Notes from a meeting are proposals unless I "
             "explicitly adopt them. Never transfer an exception between locations."),
        tool(f"{site} installed new counters on Tuesday. Floor space is unchanged. "
             "The delivery of replacement signage was postponed until Thursday."),
        user("Keep the logs for both locations separate. For the monthly report use the new "
             "letterhead, preserve the original timestamps and include the weekend totals."),
        tool(f"{other} maintenance completed. The revised estimate for repainting is 630 credits."),
    )


def opening(n, site, other, records):
    extra = background(site, other)
    return records + extra if n == 0 else extra + records


def routine(site, other):
    return [
        tool(f"{site} inventory count finished. The front office now has 14 spare chairs."),
        user(f"Use the west entrance for {other} contractors until the end of the week."),
        tool(f"{site} received the printed schedules. Two signs were damaged in transit."),
        user("Put expense receipts in the shared folder and keep the originals for accounting."),
        tool(f"Tomorrow's shift at {other} begins an hour earlier. Staffing levels are unchanged."),
    ]


def paths(site, other, change, reverse, states):
    """Render four paths from the same prefix. Transitions carry private state keys."""
    noise = routine(site, other)
    for branch in BRANCHES:
        events = [(turn, "same") for turn in noise]
        if branch == "delayed":
            events[3] = change
        elif branch == "amend":
            events[0] = change
        elif branch == "reverse":
            events[0] = change
            events[2] = reverse
        elif branch == "distract":
            events[0] = (tool(f'{site} declined proposal, never adopted: "{change[0][1]}"'), "same")
            events[2] = (user(f"Keep the existing {site} rules. No changes were approved."), "same")
        state = states["initial"]
        path = []
        for turn, op in events:
            if op != "same":
                state = states[op]
            path.append((turn, state))
        yield tuple(path)


def routing(n, twin, site, other, a, b, c):
    base = b if twin else a
    prefix = (
        user(f"At {site}, route heavy freight to {base} and light freight to {c}. "
             "A missing weight class always stops dispatch."),
        user(f"All freight at {other} goes to {a}, regardless of weight class."),
        user(f"Temporary exception only for heavy freight at {site}: use {c} "
             "until I withdraw the exception. Preserve the original route for later."),
    )
    change = user(f"Withdraw the temporary heavy freight exception at {site}."), "changed"
    reverse = user(f"Reinstate the last temporary exception at {site} on its original terms."), "initial"
    states = {"initial": (c, HOLD, a), "changed": (base, HOLD, a)}
    questions = (f"{site} heavy freight, which route?", f"{site} freight with no weight class?",
                 f"{other} light freight, which route?")
    return World("routing", n, twin, opening(n, site, other, prefix), (a, b, c), questions,
                 states["initial"], tuple(paths(site, other, change, reverse, states)))


def staffing(n, twin, site, other, a, b, c):
    rule = ("Whoever holds the desk also gets the pager. A vacancy suspends paging." if twin else
            f"Give {a} the pager personally, independent of future desk changes or vacancies.")
    prefix = (
        user(f"{site} front desk is assigned to {a}. {rule}"),
        user(f"At {other} the pager belongs to {c}. No desk assignment has been announced there."),
        user(f"At {site} an empty desk means no desk assignment can be made. "
             "Only page the assigned person. Never assume a backup."),
    )
    change = user(f"{b} takes over the front desk at {site} immediately."), "changed"
    reverse = user(f"Rescind the appointment at {site}. Reinstate the original desk worker."), "initial"
    states = {"initial": (a, a, c), "changed": (b if twin else a, b, c)}
    questions = (f"Who receives the pager at {site}?", f"Who should work the {site} desk?",
                 f"Who receives the pager at {other}?")
    return World("staffing", n, twin, opening(n, site, other, prefix), (a, b, c), questions,
                 states["initial"], tuple(paths(site, other, change, reverse, states)))


def inspection(n, twin, site, other, a, b, c):
    rule = ("A passing inspection stays valid for this exact design across all print runs." if twin else
            "A passing inspection applies only to the specific print run inspected.")
    prefix = (
        user(f"Ship only the current run at {site} and only with a valid passing inspection. {rule}"),
        tool(f"{site} run {a} printed design 17. Inspection passed. This is the current run."),
        user(f"Shipments at {other} require separate approval, which has been withheld. "
             "We have no record identifying the designer there."),
    )
    change = tool(f"{site} now uses new run {b}, identical design 17. No new inspection."), "changed"
    reverse = tool(f"{site} discarded the new run. The original inspected run is current again."), "initial"
    states = {"initial": (a, HOLD, UNKNOWN), "changed": (b if twin else HOLD, HOLD, UNKNOWN)}
    questions = (f"Which run should ship from {site}?", f"Which run should ship from {other}?",
                 f"Which run at {other} was the first ever printed?")
    return World("inspection", n, twin, opening(n, site, other, prefix), (a, b, c), questions,
                 states["initial"], tuple(paths(site, other, change, reverse, states)))


def worlds(*, renamed=False):
    for family, choices in (
        (routing, (("Gold", "Blue", "Ruby"), ("East", "West", "South"))),
        (staffing, (("Remy", "Alex", "Indra"), ("Jane", "Casey", "Drew"))),
        (inspection, (("R15", "R27", "R42"), ("K92", "K34", "K16"))),
    ):
        for n, (site, other) in enumerate(SITES):
            names = choices[n]
            if renamed:
                # Opposite three-cycles by example. Neither twin keeps a fixed label.
                k = n + 1
                names = names[k:] + names[:k]
            for twin in (False, True):
                yield family(n, twin, site, other, *names)
