"""Finding exceptions from data.

regret_by_group: where the House Way still loses against fixed players, i.e.
g(H) = value(best setting of H) - value(House Way setting of H) under the dealer's
value against those players (tdp.goal: legs or P(W >= 2)), summed over groups of hands
the dealer can recognise (leg categories of the rule's setting -> of the best one).
"""
from collections import defaultdict

import numpy as np

from .arrange import choose, objective
from .cards import rank_of, suit_of
from .rules import FEATURES, HouseWay, features
from .sim import apply_rule
from .strength import CAT_NAMES, LEVEL_CAT


def regret_by_group(pool, value, rule=None):
    """Rank groups (rule's leg categories -> best leg categories) by total regret.
    pool: tdp.engine.FrontPool of dealer hands; value: the dealer's value against the
    players (tdp.goal.dealer_value), e.g. the players who best-respond to the rule."""
    rule = rule or HouseWay()
    base = pool.apply(rule.exceptions)[0]
    opt = pool.best_response(value)
    g = value(opt) - value(base)
    groups = defaultdict(lambda: [0.0, 0])
    for b, o, gi in zip(LEVEL_CAT[base], LEVEL_CAT[opt], g):
        if gi > 1e-12:
            key = (tuple(b[::-1]), tuple(o[::-1]))  # (L3, L2, L1)
            groups[key][0] += gi
            groups[key][1] += 1
    n = len(pool)
    rows = [{"rule": "/".join(CAT_NAMES[c] for c in k[0]),
             "optimal": "/".join(CAT_NAMES[c] for c in k[1]),
             "R_per_hand": v[0] / n, "freq": v[1] / n, "mean_g": v[0] / v[1]}
            for k, v in groups.items()]
    rows.sort(key=lambda r: -r["R_per_hand"])
    return {"total_regret": float(g.mean()), "groups": rows}


def exception_gain(hands, F_player_le, exc, rule=None, workers=1):
    """Per-hand gain (expected legs) of applying exception exc where its condition holds."""
    rule = rule or HouseWay()
    ranks, suits = rank_of(hands), suit_of(hands)
    base = apply_rule(rule, hands, workers)
    X = features(ranks, suits, base)
    m = exc.cond(X)
    idx, alt = choose(ranks[m], suits[m], allowed=exc.constraint, order=exc.order)
    ok = idx >= 0
    gain = objective(alt[ok], F_player_le) - objective(base[m][ok], F_player_le)
    return X[m][ok], gain


def threshold_tree(X, gain, max_depth=2, min_samples_leaf=500):
    """Weighted tree: label = exception helps, weight = |gain| (optimises the gain, not accuracy)."""
    from sklearn.tree import DecisionTreeClassifier, export_text
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min(min_samples_leaf, max(1, len(X) // 4)))
    tree.fit(X, gain > 0, sample_weight=np.abs(gain) + 1e-12)
    return tree, export_text(tree, feature_names=FEATURES)
