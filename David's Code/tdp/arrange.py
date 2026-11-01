"""Exhaustive arrangement search (Steps 1-2).

There are 13!/(3!5!5!) = 72,072 ways to split 13 positions into (Leg 1, Leg 2,
Leg 3). Only arrangements with Leg 2 <= Leg 3 are valid, so ARR keeps each
unordered pair of 5-card sets once (36,036 rows, indices into C3 = 286
three-card subsets and C5 = 1,287 five-card subsets) and the stronger set is
put in Leg 3 at run time. Per hand we score the 1,573 subsets once and gather.
"""
from itertools import combinations

import numpy as np

from .strength import N_LEVELS, levels_of, score

C3 = np.array(list(combinations(range(13), 3)), dtype=np.int16)
C5 = np.array(list(combinations(range(13), 5)), dtype=np.int16)


def _build_arrangements():
    c5_index = {tuple(c): i for i, c in enumerate(C5.tolist())}
    rows = []
    for i3, a in enumerate(C3.tolist()):
        rest = [x for x in range(13) if x not in a]
        for b in combinations(rest, 5):
            c = tuple(x for x in rest if x not in b)
            if b < c:
                rows.append((i3, c5_index[b], c5_index[c]))
    return np.array(rows, dtype=np.int32)


ARR = _build_arrangements()
_L = np.int64(N_LEVELS)


def subset_levels(ranks, suits):
    """(n, 13) ranks/suits -> levels of every 3-subset (n, 286) and 5-subset (n, 1287)."""
    lv3 = levels_of(ranks[:, C3], suits[:, C3])
    lv5 = levels_of(ranks[:, C5], suits[:, C5])
    return lv3, lv5


def arrangement_levels(lv3, lv5):
    a, b = lv5[:, ARR[:, 1]], lv5[:, ARR[:, 2]]
    return lv3[:, ARR[:, 0]], np.minimum(a, b), np.maximum(a, b)


def choose(ranks, suits, F=None, allowed=None, order=(3, 2, 1), batch=16):
    """Pick one arrangement per hand.

    Maximises sum_i F[i][level of leg i] over valid arrangements (L1 <= L2 <= L3),
    restricted further by allowed(l1, l2, l3) -> bool mask if given. Ties, and the
    whole choice when F is None, go to the lexicographically largest legs in
    `order`; the default (L3, L2, L1) is exactly the greedy rule (best Leg 3,
    then best Leg 2, rest to Leg 1).

    Returns (idx into ARR, levels (n, 3)); idx = -1 where nothing is allowed.
    """
    n = len(ranks)
    idx = np.full(n, -1, dtype=np.int64)
    levels = np.zeros((n, 3), dtype=np.int32)
    for s in range(0, n, batch):
        lv3, lv5 = subset_levels(ranks[s:s + batch], suits[s:s + batch])
        l1, l2, l3 = arrangement_levels(lv3, lv5)
        ok = l1 <= l2
        if allowed is not None:
            ok &= allowed(l1, l2, l3)
        if F is not None:
            obj = np.where(ok, F[0][l1] + F[1][l2] + F[2][l3], -np.inf)
            ok &= obj >= obj.max(axis=1, keepdims=True) - 1e-12
        a, b, c = ((l1, l2, l3)[o - 1] for o in order)
        key = np.where(ok, (a * _L + b) * _L + c, -1)
        j = key.argmax(axis=1)
        rows = np.arange(len(j))
        found = ok[rows, j]
        idx[s:s + batch] = np.where(found, j, -1)
        levels[s:s + batch] = np.stack([l1[rows, j], l2[rows, j], l3[rows, j]], axis=1)
    return idx, levels


def objective(levels, F):
    """obj(a) = sum_i F[i][s(A_i)] for chosen levels (n, 3)."""
    return F[0][levels[:, 0]] + F[1][levels[:, 1]] + F[2][levels[:, 2]]


def legs_of(hand, idx):
    """Card ids of (Leg 1, Leg 2, Leg 3) for one hand and arrangement index."""
    i3, i5a, i5b = ARR[idx]
    a, b = hand[C5[i5a]], hand[C5[i5b]]
    if score(a) > score(b):
        a, b = b, a
    return hand[C3[i3]], a, b
