"""FrontPool: hands whose Pareto fronts are built once, so that any DSL action, any
House Way (greedy + exceptions) and any best response are evaluated exactly by a
gather and a segment max over ~120 points per hand instead of ~22,700 settings.

Exactness: an action keeps the settings above some per-leg level floors (an
upward-closed set) and takes the lexicographic maximum in its priority order. If a
setting q beat the chosen p on every leg, q would also pass the floors and rank
higher in every order, so the choice is a front point. Tests check this against
tdp.arrange.choose and HouseWay.arrange.

Memory: front levels stay int16 and the point -> hand index int32. With numba
installed, lexmax is one compiled loop over the hands (same result as numpy).
"""
import numpy as np

from . import fronts as _fronts
from .cards import rank_of, suit_of
from .dsl import GREEDY_ORDER, floors_of
from .fronts import Fronts
from .rules import features
from .strength import LEVEL_CAT, N_LEVELS

_L = np.int64(N_LEVELS)
N_BINS = 16          # feature values are small integers 0..15 (see conditions.feature_bins)

if _fronts.HAVE_NUMBA:
    from numba import njit, prange

    @njit(cache=True, parallel=True)
    def _lexmax_kernel(P, offsets, cat3, maxcat3, t0, t1, t2, best3, o0, o1, o2, out):
        L = N_LEVELS
        for i in prange(len(offsets) - 1):
            bk = -1
            for j in range(offsets[i], offsets[i + 1]):
                if P[j, 0] < t0 or P[j, 1] < t1 or P[j, 2] < t2:
                    continue
                if best3 and cat3[j] != maxcat3[i]:
                    continue
                k = (np.int64(P[j, o0]) * L + P[j, o1]) * L + P[j, o2]
                if k > bk:
                    bk = k
            if bk < 0:
                for c in range(3):
                    out[i, c] = -1
            else:
                out[i, o0] = bk // (L * L)
                out[i, o1] = bk // L % L
                out[i, o2] = bk % L


class FrontPool:
    def __init__(self, hands, workers=1, fronts=None):
        self.hands = hands
        self.fronts = fronts if fronts is not None else Fronts.build(hands, workers)
        counts = self.fronts.counts
        self.P = self.fronts.levels                       # int16
        self.starts = self.fronts.offsets[:-1]
        self.owner = np.repeat(np.arange(len(hands), dtype=np.int32), counts)
        self.cat3 = LEVEL_CAT[self.P[:, 2]].astype(np.int8)
        self.maxcat3 = np.maximum.reduceat(self.cat3, self.starts)
        self._cache = {}
        self.greedy = self.lexmax(np.zeros(3, dtype=np.int64), False, GREEDY_ORDER)
        self.X = features(rank_of(hands), suit_of(hands), self.greedy)
        if self.X.min() < 0 or self.X.max() >= N_BINS:
            raise ValueError("a feature is outside 0..15; widen engine.N_BINS")
        self.Xb = self.X.astype(np.uint8)

    def __len__(self):
        return len(self.hands)

    def lexmax(self, min_levels, best3, order):
        """Levels (n, 3) of the lexicographic max in `order` among front points with
        every leg >= min_levels (and Leg 3 of the best category if best3); -1 rows
        where nothing qualifies."""
        t = np.asarray(min_levels, dtype=np.int64)
        if _fronts.USE_NUMBA and _fronts.HAVE_NUMBA:
            out = np.empty((len(self), 3), dtype=np.int32)
            _lexmax_kernel(self.P, self.fronts.offsets, self.cat3, self.maxcat3, t[0], t[1], t[2], bool(best3),
                           order[0] - 1, order[1] - 1, order[2] - 1, out)
            return out
        P = self.P
        ok = (P >= t).all(axis=1)
        if best3:
            ok &= self.cat3 == self.maxcat3[self.owner]
        a, b, c = (P[:, o - 1].astype(np.int64) for o in order)
        k = np.maximum.reduceat(np.where(ok, (a * _L + b) * _L + c, -1), self.starts)
        out = np.empty((len(k), 3), dtype=np.int32)
        out[:, order[0] - 1] = k // (_L * _L)
        out[:, order[1] - 1] = k // _L % _L
        out[:, order[2] - 1] = k % _L
        out[k < 0] = -1
        return out

    def action(self, constraint, order, cache=True):
        """Levels under one action, -1 rows where it is impossible (cached per floors and order)."""
        t, best = floors_of(constraint)
        key = (tuple(t.tolist()), best, tuple(order))
        if key in self._cache:
            return self._cache[key]
        lv = self.lexmax(t, best, order)
        if cache:
            self._cache[key] = lv
        return lv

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
        """Best setting per hand against a win table or a tdp.goal value object."""
        return self.fronts.best_response(F)

    def clear_cache(self):
        self._cache.clear()
