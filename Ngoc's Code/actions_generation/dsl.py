"""The action language (DSL).

An action is "among the valid settings that satisfy <thresholds>, take the one with
the strongest Leg a, then Leg b, then Leg c" (a lexicographic priority order).

Thresholds are all *upward closed*: if a setting satisfies them, so does any
setting at least as strong on every leg. Primitives:
  - Leg k is at least a <category>            (min_cat)
  - Leg 1 holds a <rank> or better            (l1_min_top: "at least an r-high")
  - Leg 3 is the best type the 13 cards make  (best_l3_cat)
plus the priority order (any of the 6 permutations of the legs).

Because the thresholds are upward closed, the chosen setting is never beaten on
every leg by another valid setting, so it always lies on the hand's Pareto front
(tdp/fronts.py). That is what lets engine.FrontPool evaluate thousands of actions
exactly and fast. A "Leg 3 at most X" style cap is NOT upward closed and is left
out on purpose.

Complexity = number of primitives used (+1 if the order is not the greedy 3-2-1):
the dealer has to check that many things by hand.
"""
import itertools

import numpy as np

from tdp.rules import Constraint, Exception_
from tdp.strength import (CAT_NAMES, FLUSH, FULL_HOUSE, HIGH, LEVEL_CAT, LEVEL_K1, PAIR, QUADS, STRAIGHT,
                          TRIPS, TWO_PAIR)

RANK_CHARS = "23456789TJQKA"
GREEDY_ORDER = (3, 2, 1)
ORDERS = list(itertools.permutations((3, 2, 1)))


def cat_floor(cat):
    """Lowest level of category `cat` (levels are sorted by category first)."""
    return int(np.flatnonzero(LEVEL_CAT >= cat)[0])


def high_floor(rank):
    """Lowest level that is an r-high or better (any pair or better counts too)."""
    return int(np.flatnonzero((LEVEL_CAT > HIGH) | ((LEVEL_CAT == HIGH) & (LEVEL_K1 >= rank)))[0])


class GenConstraint(Constraint):
    """tdp.rules.Constraint plus "Leg 1 holds a <rank> or better"; usable by choose() and HouseWay."""

    def __init__(self, min_cat=None, best_l3_cat=False, l1_min_top=None):
        super().__init__(min_cat, best_l3_cat)
        self.l1_min_top = l1_min_top

    def __call__(self, l1, l2, l3):
        ok = super().__call__(l1, l2, l3)
        if self.l1_min_top:
            ok &= l1 >= high_floor(self.l1_min_top)
        return ok

    def __str__(self):
        parts = [super().__str__()] if (self.min_cat or self.best_l3_cat) else []
        if self.l1_min_top:
            parts.append(f"Leg 1 holds a {RANK_CHARS[self.l1_min_top - 2]} or better (or a pair)")
        return " and ".join(parts)


def thresholds(constraint):
    """(min level per leg (3,), best_l3_cat) of a Constraint or GenConstraint."""
    t = np.zeros(3, dtype=np.int64)
    for leg, cat in constraint.min_cat.items():
        t[leg - 1] = max(t[leg - 1], cat_floor(cat))
    top = getattr(constraint, "l1_min_top", None)
    if top:
        t[0] = max(t[0], high_floor(top))
    return t, bool(constraint.best_l3_cat)


def order_text(order):
    a, b, c = order
    return f"make Leg {a} as strong as possible, then Leg {b}, then Leg {c}"


class GenException(Exception_):
    """Exception_ that can print any of the 6 priority orders and an empty constraint."""

    def __str__(self):
        c = str(self.constraint)
        then = f"arrange so that {c}; within that, {order_text(self.order)}" if c else order_text(self.order)
        return f"{self.name}: IF {str(self.cond) or 'such a setting exists'}, THEN {then}."


class Action:
    """One word of the DSL: a GenConstraint and a priority order."""

    def __init__(self, constraint, order=GREEDY_ORDER):
        self.constraint, self.order = constraint, tuple(order)

    @property
    def key(self):
        t, best = thresholds(self.constraint)
        return tuple(t.tolist()), best, self.order

    @property
    def complexity(self):
        c = self.constraint
        top = getattr(c, "l1_min_top", None)
        return len(c.min_cat) + int(c.best_l3_cat) + int(bool(top)) + int(self.order != GREEDY_ORDER)

    @property
    def name(self):
        c, parts = self.constraint, []
        for leg, cat in sorted(c.min_cat.items()):
            parts.append(f"L{leg}>={CAT_NAMES[cat]}")
        top = getattr(c, "l1_min_top", None)
        if top:
            parts.append(f"L1>={RANK_CHARS[top - 2]}-high")
        if c.best_l3_cat:
            parts.append("L3 best type")
        if self.order != GREEDY_ORDER:
            parts.append("order " + "-".join(map(str, self.order)))
        return ", ".join(parts) or "greedy (no exception)"

    def text(self):
        c = str(self.constraint)
        return (f"arrange so that {c}; within that, " if c else "") + order_text(self.order)

    def exception(self, cond, name=None):
        return GenException(name or self.name, cond, self.constraint, self.order)

    def search_tuple(self, base_tests):
        """Same shape as tdp.search.ACTIONS entries: (name, base tests, constraint, order)."""
        return (self.name, list(base_tests), self.constraint, self.order)

    def __repr__(self):
        return f"Action({self.name})"


# one option per leg (None = no threshold); options that a lower leg already implies are skipped below
L1_OPTIONS = [None, ("cat", PAIR), ("cat", TRIPS), ("top", 12), ("top", 13), ("top", 14)]
L2_OPTIONS = [None, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE]
L3_OPTIONS = [None, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS]


def enumerate_actions(max_complexity=3):
    """Every action of complexity <= max_complexity, simplest first, without logically
    redundant thresholds (L2 >= L1's floor is implied by L1 <= L2, same for L3 >= L2)."""
    out, seen = [], set()
    for l1, l2, l3, best, order in itertools.product(L1_OPTIONS, L2_OPTIONS, L3_OPTIONS, (False, True), ORDERS):
        cat1 = l1[1] if l1 and l1[0] == "cat" else HIGH
        if l2 is not None and l2 <= cat1:
            continue
        if l3 is not None and (l3 <= max(cat1, l2 or HIGH) or best):
            continue
        min_cat = {k: v for k, v in ((1, cat1 if l1 and l1[0] == "cat" else None), (2, l2), (3, l3)) if v is not None}
        a = Action(GenConstraint(min_cat, best, l1[1] if l1 and l1[0] == "top" else None), order)
        if a.complexity <= max_complexity and a.key not in seen:
            seen.add(a.key)
            out.append(a)
    return sorted(out, key=lambda a: a.complexity)
