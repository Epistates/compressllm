"""Score each unique input once. Only the training folds supply regression targets."""
from .joint_bound import components, maximum
from .passage_replay import coverage
from .roll_replay import retained
from .version_replay import grade


def preserves(v, d):
    requested = v.selected.rows | (v.extra.rows if v.extra else set())
    neighbor = retained(v.blocks[:-2] if v.extra else v.blocks[:-1])
    return d.other <= requested and d.adjacent <= neighbor


def outcome(v, d):
    clean = grade(v, None, d.primary, d.opposing)["clean"]
    return clean, clean and preserves(v, d)


def ceilings(audit, candidates, clean, intact):
    """One plan per visible input, with and without preserving joint successes."""
    shared = preserving = 0
    for component in components(audit.groups, audit.requests):
        choices = []
        for r in {r for g in component for r in audit.groups[g]}:
            groups = audit.requests[r]
            masks = set()
            for v in candidates[r]:
                hits, kept = set(), set()
                for g, ds in groups.items():
                    primary, full = zip(*(outcome(v, d) for d in ds))
                    if all(primary):
                        hits.add(g)
                    if all(full):
                        kept.add(g)
                masks.add((frozenset(hits), frozenset(kept)))
            choices.append((set(groups), masks))

        def accepts(subset, protect=False):
            for groups, masks in choices:
                need = groups & subset
                required = groups & clean if protect else set()
                if not any(need <= kept and required <= hits for hits, kept in masks):
                    return False
            return True

        shared += maximum(component, accepts, set())
        preserving += maximum(component, lambda s: accepts(s, True), component & intact)
    return dict(shared=shared, preserving=preserving)


def features(r, pool, cosine, logits, windows):
    import numpy as np

    value = coverage(r.query, set().union(*(w.rows for w in r.windows)), set())
    result = []
    for i, plan in enumerate(pool):
        w = plan.selected
        rows = sorted(w.rows - {""})
        row_scores = [[scores[r.query, row] for row in rows] for scores in (cosine, logits)]
        result.append([i == 0, value(w.rows), max(value({row}) for row in rows), len(rows),
                       w.cost, len(w.rows & r.prior), plan.guard, windows[r.query, w.quote.body],
                       *(x for scores in row_scores for x in (max(scores), np.mean(scores)))])
    x = np.array(result, float)
    return x - x.mean(axis=0)


def weights(x, y):
    import numpy as np

    sd = x.std(axis=0)
    sd[sd == 0] = 1
    z = x / sd
    return np.linalg.solve(z.T @ z + len(z) * 0.1 * np.eye(z.shape[1]), z.T @ y) / sd


def report(audit, folds, plans, cosine, logits, windows):
    import numpy as np

    design = {}
    for r, (options, pools, pool) in plans.items():
        if tuple(tuple(options[k].blocks) for k in ("joint", "guarded")) != audit.outputs[r][1:]:
            raise ValueError("different control selections")
        if any(v.guard > r.room for vs in [options.values(), *pools.values()] for v in vs):
            raise ValueError("cap exceeded")
        for name, shortlist in pools.items():
            if name in ("gemma_windows", "lex_windows"):
                options[name] = max(shortlist, key=lambda v: windows[r.query, v.selected.quote.body])
        design[r] = features(r, pool, cosine, logits, windows)

    for fold in sorted(set(folds.values())):
        train = []
        for r, (_, _, pool) in plans.items():
            if folds[r.query] == fold or len(pool) < 2:
                continue
            ds = [d for g, demands in audit.requests[r].items()
                  if audit.panels[g] != "unrelated" for d in demands]
            if ds:
                y = np.array([np.mean([d.primary <= v.selected.rows for d in ds]) for v in pool])
                train.append((design[r], y - y.mean()))
        x, y = map(np.concatenate, zip(*train))
        for name, w in (("linear", weights(x[:, :7], y)), ("semantic", weights(x, y))):
            for r, (options, _, pool) in plans.items():
                if folds[r.query] == fold:
                    options[name] = pool[(design[r][:, :len(w)] @ w).argmax()]

    def results(name):
        clean, kept = set(audit.groups), set(audit.groups)
        cost = 0
        for r, groups in audit.requests.items():
            v = plans[r][0][name]
            for g, demands in groups.items():
                for d in demands:
                    cost += v.guard
                    primary, intact = outcome(v, d)
                    if not primary:
                        clean.discard(g)
                    if not intact:
                        kept.discard(g)
        return clean, kept, cost

    baseline, original, _ = results("joint")
    counts = {}
    for name in next(iter(plans.values()))[0]:
        clean, kept, cost = results(name)
        counts[name] = dict(clean=len(clean), intact=len(kept), gains=len(kept - original),
                            losses=len(original - kept), clean_losses=len(baseline - clean), cost=cost,
                            folds=[sum(folds[audit.groups[g][0].query] == f for g in kept)
                                   for f in sorted(set(folds.values()))])
    bounds = {}
    for name in ("lex_windows", "gemma_windows", "lex_eight", "lex_diverse", "union"):
        choices = {r: pool if name == "union" else pools[name] for r, (_, pools, pool) in plans.items()}
        bounds[name] = ceilings(audit, choices, baseline, original)
    return dict(requests=len(plans), groups=len(audit.groups), windows=len(windows),
                counts=counts, ceilings=bounds)
