"""The action language (DSL) the search draws exceptions from.

An action is "among the valid settings whose legs reach the target (c1, c2, c3), take
the one with the strongest Leg a, then Leg b, then Leg c" (a lexicographic priority
order), optionally "and Leg 3 keeps the best category the 13 cards make".

Targets (bo dich): one floor per leg, a floor being (category, rank) = "a <cat> of
<rank> or better" (rank None = any <cat>; no floor = anything goes):
  - targets(): the coarse grid, every category triple (c1, c2, c3) with c1 in {-, pair,
    trips}, c2 in {-, pair .. quads}, c3 in {-, two pair .. straight flush}, times the
    best-Leg-3 flag and the 6 orders, without logically redundant floors (Leg 2 >= c1
    is implied by L1 <= L2, Leg 3 >= c2 by L2 <= L3);
  - full_floors(leg) (nguong day du): every distinct (category, rank) floor of a leg,
    e.g. Leg 1 at least a Q-high / a pair of 9s / trips of 5s, Leg 3 at least a K-high
    flush / 8s full. neighbors() moves one leg's floor anywhere on that grid (within
    one category), toggles the Leg 3 flag or changes the order: the search climbs from
    the best coarse targets to the most efficient full thresholds.

Every floor is upward closed (a setting at least as strong on every leg still passes),
so an action's choice always lies on the hand's Pareto front and tdp.engine.FrontPool
evaluates any action exactly on the fronts.

Complexity = number of floors + 1 for the Leg 3 flag + 1 if the order is not the
greedy 3-2-1: the things the dealer must check by hand.
"""
import itertools

import numpy as np

from .cards import RANK_CHARS
from .rules import Exception_, LegFloors, cat_floor, floor_level, high_floor, rank_floor
from .strength import (CAT_NAMES, FIVE_KIND, FLUSH, FULL_HOUSE, HIGH, PAIR, QUADS, STRAIGHT, STRAIGHT_FLUSH,
                       TRIPS, TWO_PAIR)

GREEDY_ORDER = (3, 2, 1)
ORDERS = list(itertools.permutations((3, 2, 1)))

# coarse targets (c1, c2, c3); None = no floor on that leg
TARGET_CATS = {1: (None, PAIR, TRIPS),
               2: (None, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS),
               3: (None, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH)}
# categories a floor may use on each leg in the full grid (Leg 1 has 3 cards)
LEG_CATS = {1: (HIGH, PAIR, TRIPS),
            2: (HIGH, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH, FIVE_KIND),
            3: (HIGH, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH, FIVE_KIND)}

_SHORT = {HIGH: "high", PAIR: "pair", TWO_PAIR: "two pair", TRIPS: "trips", STRAIGHT: "straight", FLUSH: "flush",
          FULL_HOUSE: "full house", QUADS: "quads", STRAIGHT_FLUSH: "straight flush", FIVE_KIND: "five of a kind"}


def floors_of(constraint):
    """(min level per leg (3,), best_l3_cat) of any constraint (LegFloors, or the older
    Constraint / GenConstraint of saved rules)."""
    if isinstance(constraint, LegFloors):
        return constraint.levels(), bool(constraint.best_l3_cat)
    t = np.zeros(3, dtype=np.int64)
    for leg, cat in constraint.min_cat.items():
        t[leg - 1] = max(t[leg - 1], cat_floor(cat))
    top = getattr(constraint, "l1_min_top", None)
    if top:
        t[0] = max(t[0], high_floor(top))
    pair = getattr(constraint, "l1_min_pair", None)
    if pair:
        t[0] = max(t[0], rank_floor(PAIR, pair))
    return t, bool(constraint.best_l3_cat)


def floor_name(leg, f):
    cat, rank = f
    if rank is None:
        return f"L{leg}>={_SHORT[cat]}"
    r = RANK_CHARS[rank - 2]
    return f"L{leg}>={r}-high" if cat == HIGH else f"L{leg}>={_SHORT[cat]} {r}+"     # rank r or better


class Action:
    """One word of the DSL: a LegFloors target and a priority order."""

    def __init__(self, constraint, order=GREEDY_ORDER):
        self.constraint, self.order = constraint, tuple(order)

    @classmethod
    def of(cls, floors=(None, None, None), best3=False, order=GREEDY_ORDER):
        return cls(LegFloors(floors, best3), order)

    @property
    def key(self):
        t, best = floors_of(self.constraint)
        return tuple(t.tolist()), best, self.order

    @property
    def floors(self):
        return getattr(self.constraint, "floors", (None, None, None))

    @property
    def best3(self):
        return bool(self.constraint.best_l3_cat)

    @property
    def complexity(self):
        t, best = floors_of(self.constraint)
        return int((t > 0).sum()) + int(best) + int(self.order != GREEDY_ORDER)

    @property
    def name(self):
        parts = [floor_name(i, f) for i, f in enumerate(self.floors, 1) if f is not None]
        if self.best3:
            parts.append("L3 best type")
        if self.order != GREEDY_ORDER:
            parts.append("order " + "-".join(map(str, self.order)))
        return ", ".join(parts) or "greedy"

    def exception(self, cond, name=None):
        return Exception_(name or self.name, cond, self.constraint, self.order)

    def __repr__(self):
        return f"Action({self.name})"


def _redundant(floors):
    """True when a floor is implied by a lower leg's floor (L1 <= L2 <= L3)."""
    lv = [0 if f is None else floor_level(*f) for f in floors]
    below = 0
    for i, f in enumerate(floors):
        if f is not None and lv[i] <= below:
            return True
        below = max(below, lv[i])
    return False


def targets(max_complexity=None, orders=ORDERS):
    """Every coarse action: target categories (c1, c2, c3) x best-Leg-3 flag x order,
    simplest first, without redundant floors or duplicates."""
    out, seen = [], set()
    for c1, c2, c3 in itertools.product(TARGET_CATS[1], TARGET_CATS[2], TARGET_CATS[3]):
        floors = tuple(None if c is None else (c, None) for c in (c1, c2, c3))
        if _redundant(floors):
            continue
        for best3 in (False, True):
            if best3 and c3 is not None:
                continue                      # "Leg 3 keeps its best type" already fixes Leg 3's category
            for order in orders:
                a = Action.of(floors, best3, order)
                if (max_complexity is None or a.complexity <= max_complexity) and a.key not in seen:
                    seen.add(a.key)
                    out.append(a)
    return sorted(out, key=lambda a: a.complexity)


def full_floors(leg):
    """Every distinct floor of a leg, (cat, None) or (cat, rank), sorted by level; floors
    that equal the plain category floor keep rank None."""
    out, seen = [], set()
    for cat in LEG_CATS[leg]:
        cands = [(cat, None)] + [(cat, r) for r in range(2, 15)]
        for f in cands:
            lv = floor_level(*f)
            if lv == 0 or lv in seen:
                continue
            seen.add(lv)
            out.append(f)
    return sorted(out, key=lambda f: floor_level(*f))


_FULL = {leg: full_floors(leg) for leg in (1, 2, 3)}


def neighbors(action, cat_step=1):
    """Actions one move away on the full grid: one leg's floor moved to any (cat, rank)
    within cat_step categories of its current one (or removed), the Leg 3 flag toggled,
    or another order. Redundant floors are skipped."""
    floors, best3, order = list(action.floors), action.best3, action.order
    out, seen = [], {action.key}

    def add(fl, b, o):
        if b and fl[2] is not None:
            return
        if _redundant(fl):
            return
        a = Action.of(tuple(fl), b, o)
        if a.key not in seen:
            seen.add(a.key)
            out.append(a)

    for i, leg in enumerate((1, 2, 3)):
        cur = floors[i]
        c = cur[0] if cur is not None else HIGH - 1
        for f in [None] + _FULL[leg]:
            if f is not None and abs(f[0] - c) > cat_step and not (cur is None and f[0] <= PAIR):
                continue
            fl = list(floors)
            fl[i] = f
            add(fl, best3, order)
    add(floors, not best3, order)
    for o in ORDERS:
        add(floors, best3, o)
    return out


def describe_grid():
    """Sizes of the DSL (for logs)."""
    return {"targets": len(targets()), **{f"floors_leg{leg}": len(_FULL[leg]) for leg in (1, 2, 3)}}


__all__ = ["Action", "GREEDY_ORDER", "ORDERS", "floors_of", "targets", "full_floors", "neighbors", "describe_grid",
           "CAT_NAMES"]
