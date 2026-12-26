"""Blind lexical selection over authorized primary passages and their priced completions."""
from .passage_replay import coverage, features
from .revision_quotes import completions


def requested(plan):
    return plan.selected.rows | (plan.extra.rows if plan.extra else frozenset())


def independent(plan):
    return set(plan.blocks[:-2] if plan.extra else plan.blocks[:-1])


def keeps_prior(plan, r):
    """Protect only what this plan already retained from each prior source."""
    required = requested(plan) & r.prior
    offers = independent(plan)

    def accepts(other):
        return required <= requested(other) and offers <= independent(other)

    return accepts


def proposals(r):
    plans = list(completions(r.windows, r.windows, r.room, r.prior, r.independent))
    if not plans or any(p.guard > r.room for _, p in plans):
        raise ValueError("invalid primary pool for supported request")
    return plans


def select(r, context, plans, shortlist):
    """All inputs are visible at read time. The first shortlisted plan is joint choice."""
    base = shortlist[0]
    rows = set().union(*(w.rows for w in r.windows))
    value = coverage("\n".join((r.query, *context)), rows, set())
    terms = features(r.query)
    matched = {row: features(row) & terms for row in rows}

    def hits(plan):
        return set().union(*(matched[row] for row in plan.selected.rows))

    def score(plan):
        return value(plan.selected.rows)

    prior = keeps_prior(base, r)
    need = hits(base)
    phrases = {t for t in need if isinstance(t, tuple)}
    guarded = max((p for p in shortlist if prior(p) and phrases <= hits(p)), key=score)
    # Lexical score first, then the same retention and cost ties as joint choice.
    ranked = sorted(plans, key=lambda pair: (score(pair[1]), pair[0]), reverse=True)
    candidates = [p for _, p in ranked]
    kept = [p for p in candidates if prior(p)]
    results = dict(joint=base, shortlist=max(shortlist, key=score), guarded=guarded,
                   all=candidates[0], prior=kept[0],
                   stem=next(p for p in kept if need <= hits(p)),
                   phrase=next(p for p in kept if phrases <= hits(p)))

    # Expand from the guarded shortlist only on a strict coverage improvement.
    # A matching phrase may occur on multiple lines. Protect the actual lines.
    context_terms = terms.union(*(features(part) for part in context))
    locked = {row for row in guarded.selected.rows
              if any(isinstance(t, tuple) for t in features(row) & context_terms)}
    preserve = keeps_prior(guarded, r)
    threshold = score(guarded)
    results["expand"] = guarded
    for plan in candidates:
        if score(plan) <= threshold:
            break
        if preserve(plan) and locked <= plan.selected.rows:
            results["expand"] = plan
            break
    return results
