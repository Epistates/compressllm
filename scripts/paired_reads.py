"""Blind two-passage search on an authorized, priced revision."""
from collections import Counter
from dataclasses import replace

from .context_search import requested
from .passage_replay import features


def signatures(r, options, base):
    """Represent matched terms and original line identities with separate bit sets."""
    terms = set().union(*(features(part) for part in (r.query, *options)))
    rows = set().union(*(w.rows for w in r.windows))
    hits = {row: features(row) & terms for row in rows}
    df = Counter(t for matches in hits.values() for t in matches)
    bits = {term: 1 << i for i, term in enumerate(df)}
    weights = {bits[t]: (2 if isinstance(t, tuple) else 1) * (len(rows) + 1) // (n + 1)
               for t, n in df.items()}
    masks = {row: sum(bits[t] for t in matches) for row, matches in hits.items()}
    old = {row: 1 << i for i, row in enumerate(requested(base))}

    def encode(lines):
        match = retained = 0
        for row in lines:
            match |= masks[row]
            retained |= old.get(row, 0)
        return match, retained

    def score(mask):
        total = 0
        while mask:
            bit = mask & -mask
            total += weights[bit]
            mask ^= bit
        return total

    return encode, score


def pair(r, options, base):
    """Keep all selected independent blocks. Change the quotes only for new terms."""
    if base.selected not in r.windows or (base.extra and base.extra not in r.windows):
        raise ValueError("unapproved control passage")
    fixed = base.blocks[:-2] if base.extra else base.blocks[:-1]
    overhead = base.guard - base.selected.cost - (base.extra.cost if base.extra else 0)
    if overhead < 0 or base.guard > r.room:
        raise ValueError("invalid control budget")
    encode, score = signatures(r, options, base)
    need, all_rows = encode(requested(base))
    _, primary = encode(base.selected.rows)
    _, matched = encode(row for row in base.selected.rows if encode((row,))[0])
    _, prior = encode(requested(base) & r.prior)

    # Same features and same protected rows make a quote interchangeable
    # for this objective. Break equal-price ties by source order.
    best = {}
    for w in r.windows:
        if w.quote.revision != base.selected.quote.revision:
            raise ValueError("mixed source revisions")
        key = encode(w.rows)
        if key != (0, 0) and (key not in best or w.cost < best[key].cost):
            best[key] = w
    candidates = [(w, m, k) for (m, k), w in best.items()]
    extras = [(None, 0, 0)] + candidates
    choices = dict.fromkeys(("fixed", "extend", "matched", "equal_cost", "matched_equal"), base)
    ranks = {}

    def consider(w, mask, rows, fixed_primary=False):
        if not fixed_primary and (rows & matched != matched or not rows & primary):
            return
        left = score(mask)
        for extra, other, kept in extras:
            if extra is w:
                continue
            guard = overhead + w.cost + (extra.cost if extra else 0)
            if guard > r.room:
                continue
            union = mask | other
            if union == need or (union & need) != need or (rows | kept) & prior != prior:
                continue
            full = (rows | kept) == all_rows and rows & primary == primary
            if fixed_primary and not full:
                continue
            rank = score(union ^ need), left, (rows | kept).bit_count(), -guard
            policies = ["fixed"] if fixed_primary else ["matched"]
            if not fixed_primary and guard <= base.guard:
                policies.append("matched_equal")
            if full and not fixed_primary:
                policies.append("extend")
                if guard <= base.guard:
                    policies.append("equal_cost")
            for name in policies:
                if name in ranks and rank <= ranks[name]:
                    continue
                ranks[name] = rank
                blocks = fixed + ([extra.quote.render()] if extra else []) + [w.quote.render()]
                choices[name] = replace(base, blocks=blocks, guard=guard, quote=w.cost,
                                        selected=w, extra=extra)

    consider(base.selected, *encode(base.selected.rows), fixed_primary=True)
    for w, mask, rows in candidates:
        consider(w, mask, rows)
    return choices
