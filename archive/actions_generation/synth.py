"""Where the House Way loses legs, which simplest action recovers it, and which set of
actions to keep.

All gains here are against a *fixed* player win table F (F_i(x) = P(player leg i <= x)),
i.e. they are screening numbers; the notebook re-validates the chosen actions
against a player who re-adapts.
"""
import numpy as np
import pandas as pd

from tdp.rules import FEATURES, Cond
from tdp.search import _leaf_paths
from tdp.strength import LEVEL_CAT

CAT_SHORT = ["H", "P", "2P", "T", "S", "F", "FH", "Q", "SF", "5K", "RF"]


def value(levels, F):
    """sum_i F_i(level of leg i) per hand; -inf where levels are -1 (action impossible)."""
    ok = levels[:, 0] >= 0
    lv = np.where(ok[:, None], levels, 0)
    return np.where(ok, F[0][lv[:, 0]] + F[1][lv[:, 1]] + F[2][lv[:, 2]], -np.inf)


def cats(levels):
    """'H/P/FH'-style category triple per hand."""
    c = LEVEL_CAT[levels]
    names = np.array(CAT_SHORT)
    return np.char.add(np.char.add(np.char.add(names[c[:, 0]], "/"), np.char.add(names[c[:, 1]], "/")), names[c[:, 2]])


def gain_matrix(pool, actions, F, v_cur, min_gain=1e-4, log=print):
    """Oracle gain per (action, hand): max(0, value(action) - value(current)), i.e. the
    action used exactly where it helps. Actions with identical settings on every hand
    are merged into the simplest one (actions must be sorted simplest first), actions
    whose mean gain is below min_gain are dropped. Returns (kept actions, G float32
    (A, n), table)."""
    kept, rows, G, seen = [], [], [], {}
    for j, a in enumerate(actions):
        lv = pool.action(a.constraint, a.order)
        h = hash(lv.tobytes())
        if h in seen:
            seen[h].append(a.name)
            continue
        seen[h] = [a.name]
        g = np.maximum(value(lv, F) - v_cur, 0).astype(np.float32)
        possible = lv[:, 0] >= 0
        rows.append({"action": a.name, "complexity": a.complexity, "oracle_gain": float(g.mean()),
                     "share_helped": float((g > 1e-9).mean()), "share_possible": float(possible.mean()),
                     "same_as": seen[h]})
        if g.mean() >= min_gain:
            kept.append(a)
            G.append(g)
        if (j + 1) % 200 == 0:
            log(f"  {j + 1}/{len(actions)} actions, {len(kept)} kept")
        pool.clear_cache()
    table = pd.DataFrame(rows)
    table["same_as"] = table["same_as"].map(lambda s: "; ".join(s[1:]))
    table["kept"] = table["action"].isin({a.name for a in kept})
    return kept, np.array(G), table.sort_values("oracle_gain", ascending=False).reset_index(drop=True)


def regret_groups(cur, tgt, regret):
    """Regret per transition 'current categories -> target categories'."""
    key = np.char.add(np.char.add(cats(cur), "  ->  "), cats(tgt))
    df = pd.DataFrame({"transition": key, "regret": regret, "moved": regret > 1e-9})
    df = df[df["moved"]]
    n = len(cur)
    g = df.groupby("transition")["regret"].agg(["count", "sum"]).rename(columns={"count": "hands", "sum": "regret_sum"})
    g["freq"] = g["hands"] / n
    g["regret_per_hand"] = g["regret_sum"] / n
    g["share_of_regret"] = g["regret_sum"] / regret.sum()
    return g.sort_values("regret_sum", ascending=False).drop(columns="regret_sum").reset_index(), key


def synthesize(groups, key, G, actions, regret, top=15, capture_ok=0.8, gap=0.5):
    """Inverse synthesis: for each big regret group, the simplest action that recovers
    at least capture_ok of its regret with a perfect condition, plus the best action
    of any complexity. A group whose best capture stays below `gap` points at a
    primitive the DSL is missing."""
    comp = np.array([a.complexity for a in actions])
    rows = []
    for _, g in groups.head(top).iterrows():
        m = key == g["transition"]
        cap = G[:, m].sum(axis=1) / regret[m].sum()
        exact = (G[:, m] >= regret[m] - 1e-9).mean(axis=1)
        best = int(np.argmax(cap))
        ok = np.flatnonzero(cap >= capture_ok)
        simple = int(ok[np.lexsort((-cap[ok], comp[ok]))[0]]) if len(ok) else None
        rows.append({"transition": g["transition"], "share_of_regret": g["share_of_regret"],
                     "regret_per_hand": g["regret_per_hand"],
                     "simplest_action_>=%d%%" % round(100 * capture_ok): actions[simple].name if simple is not None else "",
                     "its_capture": cap[simple] if simple is not None else np.nan,
                     "its_complexity": comp[simple] if simple is not None else np.nan,
                     "best_action": actions[best].name, "best_capture": cap[best],
                     "best_exact_match": exact[best], "best_complexity": comp[best],
                     "dsl_gap": bool(cap[best] < gap)})
    return pd.DataFrame(rows)


def greedy_select(G, actions, base, free, lam=1e-3, min_delta=2e-3, k_max=8, chunk=64,
                  base_label="existing ACTIONS (perfect conditions)"):
    """Column generation: repeatedly add the action whose marginal oracle gain over the
    actions already held (start: `base`, the per-hand gain of the existing actions),
    minus lam * complexity, is largest. Stops when the marginal gain < min_delta.
    `free` = mean regret to the target (what a perfect, unrestricted rule would add)."""
    comp = np.array([a.complexity for a in actions], dtype=float)
    best = base.astype(np.float32).copy()
    chosen, rows = [], []
    rows.append({"step": 0, "action": base_label, "complexity": 0,
                 "delta": float(best.mean()), "oracle_gain": float(best.mean()),
                 "share_of_regret_covered": float(best.mean() / free)})
    for step in range(1, k_max + 1):
        delta = np.concatenate([np.maximum(G[s:s + chunk], best).mean(axis=1) for s in range(0, len(G), chunk)])
        delta -= best.mean()
        score = delta - lam * comp
        score[chosen] = -np.inf
        j = int(np.argmax(score))
        if delta[j] < min_delta:
            break
        chosen.append(j)
        best = np.maximum(best, G[j])
        rows.append({"step": step, "action": actions[j].name, "complexity": int(comp[j]), "delta": float(delta[j]),
                     "oracle_gain": float(best.mean()), "share_of_regret_covered": float(best.mean() / free)})
    return chosen, pd.DataFrame(rows)


BASE_FEATURES = ("base_l1_cat", "base_l2_cat", "base_l3_cat")


def base_tests(X, gain, ok, mass=0.98, min_cut=0.10):
    """Base condition from where the gain lives: for each greedy-leg category, the
    narrowest range holding `mass` of the gain (trimmed equally on both sides); a test
    is kept only if it removes at least min_cut of the hands where the action applies."""
    tests = []
    w = np.where(ok, gain, 0)
    if w.sum() <= 0:
        return tests
    for f in BASE_FEATURES:
        x = X[:, FEATURES.index(f)]
        vals = np.unique(x[ok])
        mw = np.array([w[x == v].sum() for v in vals]) / w.sum()
        cum = np.cumsum(mw)
        lo = vals[np.searchsorted(cum, (1 - mass) / 2, side="right")]
        hi = vals[min(np.searchsorted(cum, 1 - (1 - mass) / 2), len(vals) - 1)]
        cand = []
        if lo == hi:
            cand = [(f, "==", int(lo))]
        else:
            if lo > vals[0]:
                cand.append((f, ">=", int(lo)))
            if hi < vals[-1]:
                cand.append((f, "<=", int(hi)))
        keep = ok & Cond(*tests, *cand)(X)
        if cand and (ok & Cond(*tests)(X)).sum() - keep.sum() >= min_cut * ok.sum():
            tests += cand
    return tests


def fit_condition(X, gain, ok, base, max_depth=2, min_leaf=300):
    """Base tests plus the best leaf of a shallow tree (same recipe as tdp.search.refine).
    Returns (tests, screening gain per hand of the pool) or (None, 0)."""
    from sklearn.tree import DecisionTreeClassifier

    m = ok & Cond(*base)(X)
    if m.sum() < 2 * min_leaf:
        return None, 0.0
    g, Xm = gain[m], X[m]
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_leaf, random_state=0)
    tree.fit(Xm, g > 0, sample_weight=np.abs(g) + 1e-12)
    leaf = tree.apply(Xm)
    options = [(g.sum(), [])] + [(g[leaf == k].sum(), p) for k, p in _leaf_paths(tree).items()]
    total, path = max(options, key=lambda o: o[0])
    if total <= 0:
        return None, 0.0
    return list(base) + path, total / len(X)
