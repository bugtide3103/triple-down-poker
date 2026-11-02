"""FrontPool: dealer hands whose Pareto fronts are built once, so that any DSL action,
any House Way (greedy + exceptions) and any best response are evaluated exactly by
a gather and a segment max over ~120 points per hand instead of ~22,700 settings.

Exactness: an action keeps the settings above some per-leg level thresholds (an
upward-closed set) and takes the lexicographic maximum in its priority order. If a
setting q beat the chosen p on every leg, q would also pass the thresholds and rank
higher in every order, so the choice is a front point. Tests check this against
tdp.arrange.choose.
"""
import numpy as np

from tdp.cards import rank_of, suit_of
from tdp.fronts import Fronts
from tdp.rules import features
from tdp.strength import LEVEL_CAT, N_LEVELS

from .dsl import GREEDY_ORDER, thresholds

_L = np.int64(N_LEVELS)


class FrontPool:
    def __init__(self, hands, workers=1, fronts=None):
        self.hands = hands
        self.fronts = fronts if fronts is not None else Fronts.build(hands, workers)
        counts = self.fronts.counts
        self.P = self.fronts.levels.astype(np.int64)
        self.starts = self.fronts.offsets[:-1]
        self.owner = np.repeat(np.arange(len(hands)), counts)
        self.maxcat3 = np.maximum.reduceat(LEVEL_CAT[self.P[:, 2]], self.starts)
        self._cache = {}
        self.greedy = self.lexmax(np.zeros(3, dtype=np.int64), False, GREEDY_ORDER)
        self.X = features(rank_of(hands), suit_of(hands), self.greedy)

    def __len__(self):
        return len(self.hands)

    def lexmax(self, min_levels, best3, order):
        """Levels (n, 3) of the lexicographic max in `order` among front points with
        every leg >= min_levels (and Leg 3 of the best category if best3); -1 rows
        where nothing qualifies."""
        P = self.P
        ok = (P >= np.asarray(min_levels)).all(axis=1)
        if best3:
            ok &= LEVEL_CAT[P[:, 2]] == self.maxcat3[self.owner]
        a, b, c = (P[:, o - 1] for o in order)
        k = np.maximum.reduceat(np.where(ok, (a * _L + b) * _L + c, -1), self.starts)
        out = np.empty((len(k), 3), dtype=np.int32)
        out[:, order[0] - 1] = k // (_L * _L)
        out[:, order[1] - 1] = k // _L % _L
        out[:, order[2] - 1] = k % _L
        out[k < 0] = -1
        return out

    def action(self, constraint, order):
        """Levels under one action (cached per thresholds and order)."""
        t, best = thresholds(constraint)
        key = (tuple(t.tolist()), best, tuple(order))
        if key not in self._cache:
            self._cache[key] = self.lexmax(t, best, order)
        return self._cache[key]

    def apply(self, exceptions):
        """Levels (n, 3) and the rule used (0 = base, k = exception k), with the same
        first-match semantics as tdp.rules.HouseWay.arrange."""
        lv = self.greedy.copy()
        which = np.zeros(len(lv), dtype=np.int32)
        for k, e in enumerate(exceptions, 1):
            alt = self.action(e.constraint, e.order)
            sel = e.cond(self.X) & (which == 0) & (alt[:, 0] >= 0)
            lv[sel], which[sel] = alt[sel], k
        return lv, which

    def best_response(self, F):
        return self.fronts.best_response(F)

    def clear_cache(self):
        self._cache.clear()
