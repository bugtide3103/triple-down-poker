"""Leg strength s(.) (Step 1).

score = c * 15^5 + sum_j k_j * 15^(5-j): category first, then up to 5 comparison
ranks (3-card legs padded with 0), so 3-card and 5-card legs share one order.

The score depends only on the rank multiset and on "all one suit", so every
possible leg is pre-scored once and looked up by (product of rank primes, flush).
Scores are then compressed to dense *levels* 0..L-1 (same order) so that CDFs
become plain arrays indexed by level.
"""
from collections import Counter
from itertools import combinations_with_replacement
from math import prod

import numpy as np

(HIGH, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS,
 STRAIGHT_FLUSH, FIVE_KIND, ROYAL) = range(11)
CAT_NAMES = ["high card", "pair", "two pair", "trips", "straight", "flush",
             "full house", "quads", "straight flush", "five of a kind", "royal flush"]

BASE = 15

# Assumption awaiting confirmation from the organisers (see the doc comment):
# "compared card-by-card" applies to flushes (and high card) only; True compares
# a flush K-K-Q-J-T as [K, K, Q, J, T]. False compares it by groups like a pair.
FLUSH_CARD_BY_CARD = True

_PRIMES = np.array([0, 0, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41], dtype=np.int64)


def classify(ranks, flush=False):
    """Return (category, comparison ranks) for a 3- or 5-card leg."""
    ranks = sorted(ranks, reverse=True)
    groups = sorted(Counter(ranks).items(), key=lambda g: (-g[1], -g[0]))
    grouped = [r for r, _ in groups]
    shape = [n for _, n in groups]

    if len(ranks) == 3:  # Leg 1: no straights or flushes
        if shape[0] == 3:
            return TRIPS, grouped
        if shape[0] == 2:
            return PAIR, grouped
        return HIGH, ranks

    straight_high = None
    if len(groups) == 5:
        if ranks[0] - ranks[4] == 4:
            straight_high = ranks[0]
        elif ranks == [14, 5, 4, 3, 2]:  # wheel counts as a 5-high straight
            straight_high = 5

    if shape[0] == 5:
        return FIVE_KIND, grouped
    if flush and straight_high:
        return (ROYAL if straight_high == 14 else STRAIGHT_FLUSH), [straight_high]
    if shape[0] == 4:
        return QUADS, grouped
    if shape[:2] == [3, 2]:
        return FULL_HOUSE, grouped
    if flush:
        return FLUSH, ranks if FLUSH_CARD_BY_CARD else grouped
    if straight_high:
        return STRAIGHT, [straight_high]
    if shape[0] == 3:
        return TRIPS, grouped
    if shape[:2] == [2, 2]:
        return TWO_PAIR, grouped
    if shape[0] == 2:
        return PAIR, grouped
    return HIGH, ranks


def encode(cat, kickers):
    s = cat
    for k in (list(kickers) + [0] * 5)[:5]:
        s = s * BASE + k
    return s


def score_ranks(ranks, flush=False):
    return encode(*classify(ranks, flush))


def score(cards):
    """s(.) of a leg given card ids (reference, slow path)."""
    cards = np.asarray(cards)
    ranks = (cards % 13 + 2).tolist()
    suits = (cards // 13) % 4
    flush = len(cards) == 5 and bool((suits == suits[0]).all())
    return score_ranks(ranks, flush)


def _build_tables():
    keys, scores = [], []
    for n in (3, 5):
        for combo in combinations_with_replacement(range(2, 15), n):
            p = prod(int(_PRIMES[r]) for r in combo)
            keys.append(2 * p)
            scores.append(score_ranks(combo, False))
            # same-suit 5 cards need every rank at most twice (2 copies per suit)
            if n == 5 and max(Counter(combo).values()) <= 2:
                keys.append(2 * p + 1)
                scores.append(score_ranks(combo, True))
    keys = np.array(keys, dtype=np.int64)
    scores = np.array(scores, dtype=np.int64)
    levels = np.unique(scores)
    order = keys.argsort()
    return keys[order], np.searchsorted(levels, scores[order]).astype(np.int32), levels


KEYS, KEY_LEVEL, LEVEL_SCORE = _build_tables()
N_LEVELS = len(LEVEL_SCORE)
LEVEL_CAT = (LEVEL_SCORE // BASE**5).astype(np.int32)
LEVEL_K1 = ((LEVEL_SCORE // BASE**4) % BASE).astype(np.int32)  # top comparison rank


def levels_of(ranks, suits):
    """Vectorised level lookup; ranks/suits have shape (..., 3) or (..., 5)."""
    key = 2 * _PRIMES[ranks].prod(axis=-1)
    if ranks.shape[-1] == 5:
        key += (suits == suits[..., :1]).all(axis=-1)
    return KEY_LEVEL[np.searchsorted(KEYS, key)]


def describe_level(level):
    s = int(LEVEL_SCORE[level])
    digits = [(s // BASE**j) % BASE for j in range(4, -1, -1)]
    names = ["23456789TJQKA"[d - 2] for d in digits if d]
    return f"{CAT_NAMES[s // BASE**5]} [{' '.join(names)}]"
