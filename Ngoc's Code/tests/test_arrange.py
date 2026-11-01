from itertools import combinations

import numpy as np

from tdp.arrange import ARR, C3, C5, choose, legs_of
from tdp.cards import deal, parse, rank_of, suit_of
from tdp.rules import HouseWay, two_full_houses
from tdp.sim import BestResponse, cdf_le, cdf_lt
from tdp.strength import FULL_HOUSE, LEVEL_CAT, PAIR, N_LEVELS, score


def test_arrangement_count_and_partition():
    assert len(C3) == 286 and len(C5) == 1287 and 2 * len(ARR) == 72_072
    for a in ARR[::997]:
        cells = np.concatenate([C3[a[0]], C5[a[1]], C5[a[2]]])
        assert sorted(cells.tolist()) == list(range(13))


def explicit_greedy(hand):
    best3 = max(combinations(hand, 5), key=score)
    rest = [c for c in hand if c not in best3]
    best2 = max(combinations(rest, 5), key=score)
    return score(best3), score(best2)


def test_greedy_is_valid_and_matches_explicit():
    hands = deal(np.random.default_rng(3), 25)[:, 0]
    idx, lv = choose(rank_of(hands), suit_of(hands))
    assert (idx >= 0).all()
    assert (lv[:, 0] <= lv[:, 1]).all() and (lv[:, 1] <= lv[:, 2]).all()
    for h, j in zip(hands, idx):
        l1, l2, l3 = legs_of(h, j)
        assert (score(l3), score(l2)) == explicit_greedy(h.tolist())
        assert score(l1) <= score(l2) <= score(l3)


def test_best_response_beats_greedy_on_its_own_objective():
    rng = np.random.default_rng(4)
    hands = deal(rng, 400)[:, 0]
    r, s = rank_of(hands), suit_of(hands)
    F = cdf_le(choose(r, s)[1])
    _, g = choose(r[:50], s[:50])
    _, b = choose(r[:50], s[:50], F=F)
    obj = lambda lv: F[0][lv[:, 0]] + F[1][lv[:, 1]] + F[2][lv[:, 2]]
    assert (obj(b) >= obj(g) - 1e-12).all()
    assert (b[:, 0] <= b[:, 1]).all() and (b[:, 1] <= b[:, 2]).all()


def test_cdf_tie_convention():
    lv = np.array([[1, 2, 3], [1, 2, 3]])
    assert cdf_le(lv)[0][1] == 1.0 and cdf_lt(lv)[0][1] == 0.0
    assert cdf_le(lv).shape == (3, N_LEVELS)


def test_two_full_houses_exception():
    hand = parse("Ks Kd Kc 9h 9s 8s 8d 8c 4h 4d 7c 5h 2s")
    r, s = rank_of(hand)[None], suit_of(hand)[None]
    base = HouseWay()(r, s)[0]
    alt = HouseWay([two_full_houses(12)])(r, s)[0]
    assert LEVEL_CAT[base[2]] == FULL_HOUSE and LEVEL_CAT[base[1]] == FULL_HOUSE
    assert LEVEL_CAT[alt[0]] == PAIR and LEVEL_CAT[alt[2]] == FULL_HOUSE
    assert alt[0] <= alt[1] <= alt[2]
