"""Hand-executable House Way: greedy base rule + a few exceptions (Step 3).

An exception is "IF <conditions on dealer-visible features> THEN rearrange so
that <leg constraint> holds, otherwise still greedy (best Leg 3, then Leg 2)".
Everything is a plain class so rules can be pickled to worker processes.
"""
import operator

import numpy as np

from .arrange import choose
from .cards import RANK_CHARS
from .strength import (CAT_NAMES, FIVE_KIND, FLUSH, FULL_HOUSE, HIGH, LEVEL_CAT, LEVEL_K1, PAIR, QUADS,
                       STRAIGHT, STRAIGHT_FLUSH, TRIPS, TWO_PAIR)

# new features go at the end: a pickled Cond looks features up by name, so old rules keep working
FEATURES = ["n_pairs", "n_trips", "n_quads", "n_five", "top_pair", "top_trips",
            "max_suit", "longest_run", "top_single", "second_single",
            "base_l1_cat", "base_l2_cat", "base_l3_cat", "base_l1_top",
            "second_pair", "low_pair", "n_flush_suits",
            "base_l2_top", "base_l3_top", "n_singles", "second_suit"]


def features(ranks, suits, base_levels):
    """Dealer-visible features (n, len(FEATURES)) as in the doc's feature table."""
    n = len(ranks)
    rank_axis = np.arange(2, 15)
    cnt = (ranks[:, :, None] == rank_axis).sum(axis=1)  # (n, 13) count per rank 2..A

    def top_rank(mask, k=0):
        r = np.where(mask, rank_axis, 0)
        return -np.sort(-r, axis=1)[:, k]

    present = np.concatenate([cnt[:, -1:] > 0, cnt > 0], axis=1)  # ace also low
    run = np.zeros(n, dtype=int)
    longest = np.zeros(n, dtype=int)
    for j in range(present.shape[1]):
        run = np.where(present[:, j], run + 1, 0)
        longest = np.maximum(longest, run)
    suit_cnt = (suits[:, :, None] == np.arange(4)).sum(axis=1)
    low = np.where(cnt >= 2, rank_axis, 99).min(axis=1)   # lowest rank held at least twice: usually the pair a rule moves to Leg 1
    return np.stack([
        (cnt == 2).sum(1), (cnt == 3).sum(1), (cnt == 4).sum(1), (cnt >= 5).sum(1),
        top_rank(cnt >= 2), top_rank(cnt >= 3), suit_cnt.max(1), longest,
        top_rank(cnt == 1), top_rank(cnt == 1, 1),
        LEVEL_CAT[base_levels[:, 0]], LEVEL_CAT[base_levels[:, 1]], LEVEL_CAT[base_levels[:, 2]],
        LEVEL_K1[base_levels[:, 0]],
        top_rank(cnt >= 2, 1), np.where(low == 99, 0, low), (suit_cnt >= 5).sum(1),
        LEVEL_K1[base_levels[:, 1]], LEVEL_K1[base_levels[:, 2]], (cnt == 1).sum(1), np.sort(suit_cnt, axis=1)[:, -2],
    ], axis=1)


_OPS = {"==": operator.eq, "<=": operator.le, ">=": operator.ge, "<": operator.lt, ">": operator.gt}

_FEATURE_TEXT = {
    "n_pairs": "number of pairs", "n_trips": "number of trips", "n_quads": "number of quads",
    "n_five": "number of five-of-a-kinds", "top_pair": "highest pair", "top_trips": "highest trips",
    "max_suit": "cards in the longest suit", "longest_run": "longest run of ranks",
    "top_single": "highest unpaired card", "second_single": "second highest unpaired card",
    "base_l1_cat": "greedy Leg 1", "base_l2_cat": "greedy Leg 2", "base_l3_cat": "greedy Leg 3",
    "base_l1_top": "top card of greedy Leg 1",
    "second_pair": "second highest pair", "low_pair": "lowest pair",
    "n_flush_suits": "number of suits with 5 or more cards",
    "base_l2_top": "top rank of greedy Leg 2", "base_l3_top": "top rank of greedy Leg 3",
    "n_singles": "number of ranks held once", "second_suit": "cards in the second longest suit",
}
_RANK_FEATURES = {"top_pair", "top_trips", "top_single", "second_single", "base_l1_top", "second_pair", "low_pair",
                  "base_l2_top", "base_l3_top"}
_OP_TEXT = {"==": "is", "<=": "is at most", ">=": "is at least", "<": "is below", ">": "is above"}


def _value_text(name, v):
    if name.endswith("_cat"):
        return f"a {CAT_NAMES[v]}"
    if name in _RANK_FEATURES:
        return "23456789TJQKA"[v - 2] if 2 <= v <= 14 else "none"
    return str(v)


class Cond:
    """Conjunction of feature tests: Cond(("base_l1_cat", "==", HIGH), ...)
    or keyword form Cond(base_l1_cat=("==", HIGH))."""

    def __init__(self, *tests, **kw):
        self.tests = list(tests) + [(k, op, v) for k, (op, v) in kw.items()]

    def __call__(self, X):
        m = np.ones(len(X), dtype=bool)
        for name, op, v in self.tests:
            m &= _OPS[op](X[:, FEATURES.index(name)], v)
        return m

    def __str__(self):
        return " and ".join(f"{_FEATURE_TEXT[k]} {_OP_TEXT[op]} {_value_text(k, v)}" for k, op, v in self.tests)


class Constraint:
    """Allowed arrangements: legs at least the given categories (min_cat={leg: cat});
    best_l3_cat keeps Leg 3 at the best category any 5 of the 13 cards can make."""

    def __init__(self, min_cat=None, best_l3_cat=False):
        self.min_cat, self.best_l3_cat = dict(min_cat or {}), best_l3_cat

    def __call__(self, l1, l2, l3):
        legs = (l1, l2, l3)
        ok = np.ones(l1.shape, dtype=bool)
        for leg, cat in self.min_cat.items():
            ok &= LEVEL_CAT[legs[leg - 1]] >= cat
        if self.best_l3_cat:
            c3 = LEVEL_CAT[l3]
            ok &= c3 == c3.max(axis=1, keepdims=True)
        return ok

    def __str__(self):
        parts = [f"Leg {leg} is at least a {CAT_NAMES[c]}" for leg, c in sorted(self.min_cat.items())]
        if self.best_l3_cat:
            parts.insert(0, "Leg 3 is the best type of hand the 13 cards can make")
        return " and ".join(parts)


def MinCat(leg, cat):
    return Constraint(min_cat={leg: cat})


def cat_floor(cat):
    """Lowest level of category `cat` (levels are sorted by category first)."""
    return int(np.flatnonzero(LEVEL_CAT >= cat)[0])


def high_floor(rank):
    """Lowest level that is an r-high or better (any pair or better counts too)."""
    return rank_floor(HIGH, rank)


def rank_floor(cat, rank):
    """Lowest level of category `cat` whose top comparison rank is >= rank, so every
    level from it up is "a <cat> of <rank> or better" (levels sort by category, then
    by that rank): high_floor = rank_floor(HIGH, r), pair of r = rank_floor(PAIR, r)."""
    return int(np.flatnonzero((LEVEL_CAT > cat) | ((LEVEL_CAT == cat) & (LEVEL_K1 >= rank)))[0])


class GenConstraint(Constraint):
    """Constraint plus "Leg 1 holds a <rank> or better" (l1_min_top, A = 14) and
    "Leg 1 is at least a pair of <rank>" (l1_min_pair): the constraint of the earlier
    action generator, kept so saved rules still load and run (new rules use LegFloors).
    Both are level floors, so the set of allowed settings stays upward closed."""

    def __init__(self, min_cat=None, best_l3_cat=False, l1_min_top=None, l1_min_pair=None):
        super().__init__(min_cat, best_l3_cat)
        self.l1_min_top = l1_min_top
        self.l1_min_pair = l1_min_pair

    def __setstate__(self, state):          # pickles from before l1_min_pair existed
        self.__dict__.update({"l1_min_pair": None, **state})

    def __call__(self, l1, l2, l3):
        ok = super().__call__(l1, l2, l3)
        if self.l1_min_top:
            ok &= l1 >= high_floor(self.l1_min_top)
        if self.l1_min_pair:
            ok &= l1 >= rank_floor(PAIR, self.l1_min_pair)
        return ok

    def __str__(self):
        parts = [super().__str__()] if (self.min_cat or self.best_l3_cat) else []
        if self.l1_min_top:
            r = RANK_CHARS[self.l1_min_top - 2]
            parts.append(f"Leg 1 holds {'an' if r in 'A8' else 'a'} {r} or better (or a pair)")
        if self.l1_min_pair:
            parts.append(f"Leg 1 is at least a pair of {RANK_CHARS[self.l1_min_pair - 2]}s")
        return " and ".join(parts)


def floor_level(cat, rank=None):
    """Lowest level of "a <cat> of <rank> or better" (rank None: any <cat>)."""
    return cat_floor(cat) if rank is None else rank_floor(cat, rank)


def floor_text(cat, rank=None):
    """'a pair of 9s', 'an A-high', 'a flush, K-high or better', ..."""
    if rank is None:
        return f"a {CAT_NAMES[cat]}"
    r = RANK_CHARS[rank - 2]
    plural = "Ts" if r == "T" else f"{r}s"
    article = "an" if r in "A8" else "a"
    if cat == HIGH:
        return f"{article} {r}-high"
    if cat == PAIR:
        return f"a pair of {plural}"
    if cat == TWO_PAIR:
        return f"two pair, {plural} up"
    if cat == TRIPS:
        return f"trips of {plural}"
    if cat in (STRAIGHT, FLUSH, STRAIGHT_FLUSH):
        return f"{article} {r}-high {CAT_NAMES[cat]}"
    if cat == FULL_HOUSE:
        return f"a full house, {plural} full"
    if cat == QUADS:
        return f"quad {plural}"
    if cat == FIVE_KIND:
        return f"five {plural}"
    return f"a {CAT_NAMES[cat]}"


class LegFloors(Constraint):
    """The DSL's constraint (tdp/dsl.py): a target per leg, Leg i at least floors[i] =
    (category, rank) = "a <cat> of <rank> or better" (rank None: any <cat>; None: no
    floor), and optionally Leg 3 keeps the best category the 13 cards make. Every part
    is a level floor, so the allowed settings are upward closed."""

    def __init__(self, floors=(None, None, None), best_l3_cat=False):
        super().__init__({}, best_l3_cat)
        self.floors = tuple(None if f is None else (int(f[0]), None if f[1] is None else int(f[1]))
                            for f in floors)

    def levels(self):
        """(3,) minimum level per leg (0 = no floor)."""
        return np.array([0 if f is None else floor_level(*f) for f in self.floors], dtype=np.int64)

    def __call__(self, l1, l2, l3):
        ok = super().__call__(l1, l2, l3)
        for leg, t in zip((l1, l2, l3), self.levels()):
            if t > 0:
                ok &= leg >= t
        return ok

    def __str__(self):
        parts = ["Leg 3 is the best type of hand the 13 cards can make"] if self.best_l3_cat else []
        parts += [f"Leg {i} is at least {floor_text(*f)}" for i, f in enumerate(self.floors, 1) if f is not None]
        return " and ".join(parts)


_ORDER_TEXT = {(3, 2, 1): "make Leg 3 as strong as possible, then Leg 2",
               (2, 1, 3): "use the lowest cards in Leg 3 that keep its type, make Leg 2 as strong as possible, then Leg 1",
               (1, 2, 3): "make Leg 1 as strong as possible, then Leg 2",
               (1, 3, 2): "make Leg 1 as strong as possible, then Leg 3, then Leg 2",
               (3, 1, 2): "make Leg 3 as strong as possible, then Leg 1, then Leg 2",
               (2, 3, 1): "make Leg 2 as strong as possible, then Leg 3, then Leg 1"}


def _order_text(order, constraint):
    # the (2, 1, 3) text above describes "Leg 3 cheap" (Leg 3 keeps its best type); without that, say it plainly
    if order == (2, 1, 3) and not getattr(constraint, "best_l3_cat", False):
        return "make Leg 2 as strong as possible, then Leg 1, then Leg 3"
    return _ORDER_TEXT[order]


class Exception_:
    """IF cond THEN, among arrangements satisfying constraint, choose by leg priority `order`."""

    def __init__(self, name, cond, constraint, order=(3, 2, 1)):
        self.name, self.cond, self.constraint, self.order = name, cond, constraint, tuple(order)

    def __str__(self):
        cond = str(self.cond) or "such a setting exists"      # no tests: whenever the constraint can be met
        constraint = str(self.constraint)
        order = _order_text(self.order, self.constraint)
        then = f"arrange so that {constraint}; within that, {order}" if constraint else order
        return f"{self.name}: IF {cond}, THEN {then}."


class HouseWay:
    """Greedy base rule; the first matching exception (in order) overrides it."""

    def __init__(self, exceptions=()):
        self.exceptions = list(exceptions)

    def arrange(self, ranks, suits):
        """(idx into ARR, levels (n, 3), rule used per hand: 0 = base, k = Exception k)."""
        idx, levels = choose(ranks, suits)
        which = np.zeros(len(ranks), dtype=np.int32)
        if not self.exceptions:
            return idx, levels, which
        X = features(ranks, suits, levels)
        for k, e in enumerate(self.exceptions, 1):
            m = e.cond(X) & (which == 0)
            if m.any():
                alt_idx, alt = choose(ranks[m], suits[m], allowed=e.constraint, order=e.order)
                ok = alt_idx >= 0
                sel = np.flatnonzero(m)[ok]
                idx[sel], levels[sel], which[sel] = alt_idx[ok], alt[ok], k
        return idx, levels, which

    def __call__(self, ranks, suits):
        return self.arrange(ranks, suits)[1]

    def describe(self):
        lines = ["1. Leg 3 = the strongest 5-card hand you can make from all 13 cards.",
                 "2. Leg 2 = the strongest 5-card hand from the remaining 8 cards.",
                 "3. Leg 1 = the last 3 cards.",
                 "   When two choices are equally strong, keep the higher cards for the later leg."]
        lines += [f"Exception {i + 1}. {e}" for i, e in enumerate(self.exceptions)]
        return "\n".join(lines)


def two_full_houses(max_kicker=12):
    """Doc example: two full houses + weak loose cards -> pair of the second
    full house goes to Leg 1, its trips stay in Leg 2. Threshold from Step 3 data."""
    return Exception_(
        "Two full houses",
        Cond(("base_l3_cat", ">=", FULL_HOUSE), ("base_l2_cat", "==", FULL_HOUSE),
             ("base_l1_cat", "==", HIGH), ("base_l1_top", "<=", max_kicker)),
        MinCat(1, PAIR))
