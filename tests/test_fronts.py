import numpy as np

from tdp.arrange import arrangement_levels, choose, subset_levels
from tdp.cards import deal, rank_of, suit_of
from tdp.fronts import Fronts, best_of, pareto_front
from tdp.strength import N_LEVELS


def brute_front(l1, l2, l3):
    P = np.unique(np.stack([l1, l2, l3], 1)[l1 <= l2], axis=0)
    keep = [not ((P >= p).all(1) & (P > p).any(1)).any() for p in P]
    return {tuple(p) for p in P[keep]}


def test_front_is_exact():
    hands = deal(np.random.default_rng(21), 6)[:, 0]
    r, s = rank_of(hands), suit_of(hands)
    levels, counts = pareto_front(r, s)
    off = np.r_[0, np.cumsum(counts)]
    l1, l2, l3 = arrangement_levels(*subset_levels(r, s))
    for i in range(len(hands)):
        assert {tuple(p) for p in levels[off[i]:off[i + 1]].tolist()} == brute_front(l1[i], l2[i], l3[i])


def test_best_response_matches_full_search():
    rng = np.random.default_rng(22)
    hands = deal(rng, 120)[:, 0]
    r, s = rank_of(hands), suit_of(hands)
    fronts = Fronts.build(hands)
    smooth = rng.random((3, N_LEVELS)).cumsum(1)
    tables = [np.zeros((3, N_LEVELS)),                 # all ties: greedy
              smooth / smooth[:, -1:],
              np.round(smooth / smooth[:, -1:] * 4) / 4]  # many ties
    for F in tables:
        ref = choose(r, s, F=F)[1]
        assert np.array_equal(fronts.best_response(F, chunk=7), ref)
        assert np.array_equal(np.array([best_of(fronts.hand(i), F) for i in range(len(hands))]), ref)
