"""Finding exceptions from data (Step 3).

g(H) = obj(beta*(H)) - obj(beta_0(H)) under the equilibrium player CDFs;
R(G) = sum of g over a group G of situations the dealer can recognise.
"""
from collections import defaultdict

import numpy as np

from .arrange import choose, objective
from .cards import rank_of, suit_of
from .rules import FEATURES, HouseWay, features
from .sim import BestResponse, apply_rule
from .strength import CAT_NAMES, LEVEL_CAT


def regret_by_group(hands, F_player_le, rule=None, workers=1):
    """Rank groups (rule's leg categories -> optimal leg categories) by total regret."""
    rule = rule or HouseWay()
    base = apply_rule(rule, hands, workers)
    opt = apply_rule(BestResponse(F_player_le), hands, workers)
    g = objective(opt, F_player_le) - objective(base, F_player_le)
    groups = defaultdict(lambda: [0.0, 0])
    for b, o, gi in zip(LEVEL_CAT[base], LEVEL_CAT[opt], g):
        if gi > 1e-12:
            key = (tuple(b[::-1]), tuple(o[::-1]))  # (L3, L2, L1)
            groups[key][0] += gi
            groups[key][1] += 1
    n = len(hands)
    rows = [{"rule": "/".join(CAT_NAMES[c] for c in k[0]),
             "optimal": "/".join(CAT_NAMES[c] for c in k[1]),
             "R_per_hand": v[0] / n, "freq": v[1] / n, "mean_g": v[0] / v[1]}
            for k, v in groups.items()]
    rows.sort(key=lambda r: -r["R_per_hand"])
    return {"total_regret": float(g.mean()), "groups": rows}


def exception_gain(hands, F_player_le, exc, rule=None, workers=1):
    """Per-hand gain of applying exception exc where its condition holds."""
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
    """Weighted tree: label = exception helps, weight = |gain| (optimises legs, not accuracy)."""
    from sklearn.tree import DecisionTreeClassifier, export_text
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min(min_samples_leaf, max(1, len(X) // 4)))
    tree.fit(X, gain > 0, sample_weight=np.abs(gain) + 1e-12)
    return tree, export_text(tree, feature_names=FEATURES)
