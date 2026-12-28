"""Restore dropped rows without displacing the existing handoff. Offline only."""
from collections import Counter

from .evidence import projections, restore
from .rewrite import BUDGET


def unpack(text):
    """Decode all table transforms, including the original per-snapshot initials."""
    import choice_links
    import choice_views
    import record_edits
    from compactbench.contracts import CompactionArtifact
    from compactbench.rendering import render_artifact

    expanded = restore(text)
    artifact = CompactionArtifact(summary_text=expanded.removeprefix("SUMMARY:\n"))
    if render_artifact(artifact) != expanded:
        raise ValueError("unexpected summary framing")
    return record_edits.rows(choice_views.restore(choice_links.expand(artifact)))


def render(rows):
    import choice_links
    import choice_views
    import ordered_choices
    from compactbench.rendering import render_artifact
    from compactbench.tokens import count_tokens

    choices, ordinary = [], []
    for row in rows:
        if row.tag == "OPTIONS":
            choices.append(ordered_choices.read_choice(row.body))
        else:
            ordinary.append(row)
    # Inserting a person can invalidate an existing initialism.
    artifact = choice_views.separate(choices, ordinary)
    encoded, _ = choice_links.encode(artifact, choice_links.Format.BOTH)
    for candidate in projections(render_artifact(encoded), count_tokens):
        if count_tokens(candidate.draft) <= BUDGET and unpack(candidate.draft) == rows:
            return candidate.draft
    return None


def insert(rows, row):
    pos = max((i + 1 for i, r in enumerate(rows) if r.tag == row.tag), default=len(rows))
    return rows[:pos] + [row] + rows[pos:]


def refill(visible, full, *, shortest=False):
    from compactbench.tokens import count_tokens

    return select(visible, unpack(visible), unpack(full), render, count_tokens if shortest else None)


def select(visible, old, all_rows, encode, cost=None):
    """Try one complete encoding, then add affordable records in stable order."""
    if Counter(old) - Counter(all_rows):
        raise ValueError("uncapped assembly displaced a visible record")
    extra = list((Counter(all_rows) - Counter(old)).elements())
    if any(r.tag == "OPTIONS" for r in extra):
        raise ValueError("this replay requires intact original lists")
    if not extra:
        return visible
    combined = old
    for row in extra:
        combined = insert(combined, row)
    complete = encode(combined)
    if complete is not None:
        return complete
    result = visible
    if cost is not None:
        extra.sort(key=lambda r: cost(r.body))
    for row in extra:
        trial = insert(old, row)
        candidate = encode(trial)
        if candidate is not None:
            old, result = trial, candidate
    return result
