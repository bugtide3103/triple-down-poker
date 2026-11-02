"""Pareto fronts of leg levels: a cache that makes best responses cheap.

Every per-leg win table F_i is non-decreasing, so sum_i F_i(l_i) is maximised by
an arrangement that no other valid arrangement beats on every leg. A 13-card hand
has ~22,700 valid arrangements but only ~120 such (l1, l2, l3) on average, so each
hand's front is built once (~6 ms) and every later best response, to any F, is a
gather and a segment max over the fronts instead of a full search (~1.5 ms each).

Fronts.best_response(F) returns exactly choose(..., F=F)[1]: the tie-break
(lexicographically largest (L3, L2, L1)) always lands on a front point, since a
point that beats it on every leg would score at least as much and rank higher.
"""
import numpy as np

from .arrange import arrangement_levels, subset_levels
from .parallel import map_chunks
from .strength import N_LEVELS

_L = np.int64(N_LEVELS)


def _slice_keep(h, x, y, z):
    """True where no other point with the same (hand, x) is at least as good on both y and z."""
    o = np.lexsort((z, y, x, h))[::-1]           # hand, x, y, z all descending
    hx = h[o] * _L + x[o]
    g = np.cumsum(np.r_[True, hx[1:] != hx[:-1]])
    v = g * _L + z[o]                            # z must beat every earlier z of its (hand, x)
    keep = np.empty(len(o), dtype=bool)
    keep[o] = v > np.r_[-1, np.maximum.accumulate(v)[:-1]]
    return keep


def _sweep(P, chunk=256):
    """Exact front of distinct points (k, 3) sorted descending by (l3, l2, l1): any
    dominating point comes earlier, so each chunk is checked against the front so
    far and against itself."""
    front = P[:0]
    for s in range(0, len(P), chunk):
        Q = P[s:s + chunk]
        if len(front):
            Q = Q[~(front[None] >= Q[:, None]).all(-1).any(1)]
        if len(Q) > 1:
            Q = Q[~((Q[None] >= Q[:, None]).all(-1) & (Q[None] > Q[:, None]).any(-1)).any(1)]
        front = np.concatenate([front, Q])
    return front


def pareto_front(ranks, suits, batch=16):
    """Per hand, the valid (l1, l2, l3) not beaten on every leg by another valid one.

    Returns (levels (K, 3) int16, counts (n,) int32); hand i owns the next counts[i] rows.
    """
    levels, counts = [], []
    for s in range(0, len(ranks), batch):
        lv3, lv5 = subset_levels(ranks[s:s + batch], suits[s:s + batch])
        l1, l2, l3 = arrangement_levels(lv3, lv5)
        n = len(l1)
        h = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None], l1.shape)
        ok = l1 <= l2
        k = np.unique(((h[ok] * _L + l3[ok]) * _L + l2[ok]) * _L + l1[ok])
        a, b, c, h = k % _L, k // _L % _L, k // _L**2 % _L, k // _L**3
        # cheap superset of the front: drop points beaten inside a slice with one leg fixed
        m = _slice_keep(h, c, b, a) & _slice_keep(h, b, c, a) & _slice_keep(h, a, c, b)
        P, h = np.stack([a[m], b[m], c[m]], axis=1), h[m]
        off = np.r_[0, np.cumsum(np.bincount(h, minlength=n))]
        for i in range(n):
            f = _sweep(P[off[i]:off[i + 1]][::-1])
            levels.append(f)
            counts.append(len(f))
    return np.concatenate(levels).astype(np.int16), np.array(counts, dtype=np.int32)


def best_of(P, F):
    """Best row of one hand's front P (k, 3) against F, ties to the largest (L3, L2, L1)."""
    obj = F[0][P[:, 0]] + F[1][P[:, 1]] + F[2][P[:, 2]]
    key = (P[:, 2].astype(np.int64) * _L + P[:, 1]) * _L + P[:, 0]
    return P[np.where(obj >= obj.max() - 1e-12, key, -1).argmax()]


class Fronts:
    """Pareto fronts of a fixed pool of hands; best_response(F) for any win table F (3, L)."""

    def __init__(self, levels, counts):
        self.levels, self.counts = levels, counts
        self.offsets = np.r_[0, np.cumsum(counts, dtype=np.int64)]

    @classmethod
    def build(cls, hands, workers=1, chunk=2000):
        parts = map_chunks(pareto_front, hands, workers, chunk)
        return cls(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))

    def __len__(self):
        return len(self.counts)

    def hand(self, i):
        return self.levels[self.offsets[i]:self.offsets[i + 1]]

    def best_response(self, F, chunk=20_000):
        """Levels (n, 3) maximising sum_i F[i][leg i]; equal to choose(..., F=F)[1]."""
        F = np.asarray(F, dtype=np.float64)
        out = np.empty((len(self), 3), dtype=np.int32)
        for s in range(0, len(self), chunk):
            e = min(len(self), s + chunk)
            lo = self.offsets[s]
            P = self.levels[lo:self.offsets[e]]
            starts = self.offsets[s:e] - lo
            obj = F[0][P[:, 0]] + F[1][P[:, 1]] + F[2][P[:, 2]]
            best = np.repeat(np.maximum.reduceat(obj, starts), self.counts[s:e])
            key = (P[:, 2].astype(np.int64) * _L + P[:, 1]) * _L + P[:, 0]
            k = np.maximum.reduceat(np.where(obj >= best - 1e-12, key, -1), starts)
            out[s:e] = np.stack([k % _L, k // _L % _L, k // _L**2], axis=1)
        return out
