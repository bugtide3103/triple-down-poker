import random
from collections import Counter
from itertools import combinations_with_replacement
from math import comb, prod

import numpy as np
import pytest

from tdp.cards import parse, rank_of, suit_of
from tdp.strength import (CAT_NAMES, FIVE_KIND, FLUSH, FULL_HOUSE, HIGH, PAIR, QUADS, ROYAL,
                          STRAIGHT, STRAIGHT_FLUSH, TRIPS, TWO_PAIR, classify, levels_of, score)


def s(text):
    return score(parse(text))


def test_ladder_increasing():
    ladder = [
        "Ks Qd 9c 7h 5s",           # high card
        "As Kd Qc Jh 9s",
        "2s 2d 5c 6h 7s",           # pair
        "As Ad Kc Qh Js",
        "3s 3d 2c 2h 4s",           # two pair
        "As Ad Kc Kh Qs",
        "2s 2d 2c 4h 5s",           # trips
        "As 2d 3c 4h 5s",           # wheel = 5-high straight
        "2s 3d 4c 5h 6s",
        "Ts Jd Qc Kh As",
        "2s 3s 4s 5s 7s",           # flush
        "As 2s 3s 4s 6s",
        "2s 2d 2c 3h 3s",           # full house
        "As Ad Ac Kh Ks",
        "2s 2d 2c 2h 3s",           # quads
        "As 2s 3s 4s 5s",           # straight flush (wheel)
        "9s Ts Js Qs Ks",
        "2s 2d 2c 2h 2s",           # five of a kind
        "As Ad Ac Ah As",
        "Ts Js Qs Ks As",           # royal
    ]
    scores = [s(h) for h in ladder]
    assert all(a < b for a, b in zip(scores, scores[1:]))


def test_categories():
    assert classify([14, 13, 12, 11, 10], True)[0] == ROYAL
    assert classify([5, 4, 3, 2, 14], True)[0] == STRAIGHT_FLUSH
    assert classify([7] * 5)[0] == FIVE_KIND
    assert classify([11, 12, 13, 14, 2])[0] == HIGH  # J-Q-K-A-2 is not a straight


def test_doc_flush_example():
    # A-2-3-4-6 suited beats K-K-Q-J-10 suited (card-by-card)
    assert s("As 2s 3s 4s 6s") > s("Ks Ks Qs Js Ts")


def test_full_house_32_beats_23():
    assert s("9s 9d 9c 2h 2s") > s("8s 8d 8c Ah As")


def test_leg1_has_no_straight_or_flush():
    assert classify([4, 3, 2], True)[0] == HIGH
    assert score(parse("2s 3s 4s")) < score(parse("2s 2d 3c"))


def test_three_vs_five_card():
    # trips 7 in Leg 1 is not stronger than 7-7-7-A-K in Leg 2
    assert s("7s 7d 7c") < s("7s 7d 7c Ah Ks")
    assert s("Ks Kd 9c") < s("Ks Kd 9c 3h 2s")
    assert s("Ks Kd 9c") > s("Qs Qd Ac Kh Js")


def test_ties_and_invariance():
    rng = random.Random(1)
    perm = [2, 0, 3, 1]
    for _ in range(300):
        cards = rng.sample(range(104), 5)
        base = score(cards)
        rng.shuffle(cards)
        assert score(cards) == base
        swapped = [c // 52 * 52 + perm[(c // 13) % 4] * 13 + c % 13 for c in cards]
        assert score(swapped) == base


def test_lookup_matches_reference():
    rng = np.random.default_rng(0)
    for n in (3, 5):
        hands = np.array([rng.choice(104, n, replace=False) for _ in range(3000)])
        lv = levels_of(rank_of(hands), suit_of(hands))
        ref = np.array([score(h) for h in hands])
        # level order must agree exactly with score order
        o = np.argsort(ref, kind="stable")
        assert np.all(np.diff(lv[o]) >= 0)
        assert np.all((np.diff(ref[o]) == 0) == (np.diff(lv[o]) == 0))


def closed_form_counts():
    """Independent combinatorial counts of 5-card hands from the 104-card shoe."""
    sf_all = 10 * 4 * 2**5
    c = {
        FIVE_KIND: 13 * comb(8, 5),
        ROYAL: 4 * 2**5,
        STRAIGHT_FLUSH: 9 * 4 * 2**5,
        QUADS: 13 * comb(8, 4) * 12 * 8,
        FULL_HOUSE: 13 * comb(8, 3) * 12 * comb(8, 2),
        FLUSH: 4 * comb(26, 5) - sf_all,
        STRAIGHT: 10 * 8**5 - sf_all,
        TRIPS: 13 * comb(8, 3) * comb(12, 2) * 8 * 8,
        TWO_PAIR: comb(13, 2) * comb(8, 2) ** 2 * 11 * 8 - 4 * comb(13, 2) * 11 * 2,
        PAIR: 13 * comb(8, 2) * comb(12, 3) * 8**3 - 4 * 13 * comb(12, 3) * 2**3,
        HIGH: (comb(13, 5) - 10) * (8**5 - 4 * 2**5),
    }
    assert sum(c.values()) == comb(104, 5)
    return c


def test_category_counts():
    got = Counter()
    for combo in combinations_with_replacement(range(2, 15), 5):
        mult = Counter(combo).values()
        flush_ways = 4 * prod(comb(2, m) for m in mult)
        got[classify(combo, False)[0]] += prod(comb(8, m) for m in mult) - flush_ways
        if flush_ways:
            got[classify(combo, True)[0]] += flush_ways
    expected = closed_form_counts()
    for cat in expected:
        assert got[cat] == expected[cat], CAT_NAMES[cat]


def test_against_treys():
    treys = pytest.importorskip("treys")
    ev = treys.Evaluator()
    rng = random.Random(2)
    hands = [rng.sample(range(52), 5) for _ in range(2000)]
    to_treys = lambda c: treys.Card.new("23456789TJQKA"[c % 13] + "shdc"[c // 13])
    ours = [score(h) for h in hands]
    theirs = [-ev.evaluate([to_treys(c) for c in h], []) for h in hands]
    for i in range(0, 2000, 2):
        assert np.sign(ours[i] - ours[i + 1]) == np.sign(theirs[i] - theirs[i + 1])
