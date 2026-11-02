"""Pareto fronts of leg levels: a cache that makes best responses cheap.

Every per-leg win table F_i is non-decreasing, so sum_i F_i(l_i) is maximised by
an arrangement that no other valid arrangement beats on every leg. A 13-card hand
has ~22,700 valid arrangements but only ~120 such (l1, l2, l3) on average, so each
hand's front is built once (~6 ms) and every later best response, to any F, is a
gather and a segment max over the fronts instead of a full search (~1.5 ms each).

Fronts.best_response(F) returns exactly choose(..., F=F)[1]: the tie-break
(lexicographically largest (L3, L2, L1)) always lands on a front point, since a
point that beats it on every leg would score at least as much and rank higher.

Speed-ups:
  - disk cache: with CACHE_DIR set (store.enable_fronts_cache()), Fronts.build saves
    each pool's fronts as fronts_<sha1 of the hands>.npz and loads them on the next
    run, so the same seed and size never rebuild (building is most of a run's time);
  - numba (optional): best_response runs one compiled, multi-threaded loop over the
    hands instead of numpy temporaries; same result, and the numpy path stays as the
    fallback when numba is not installed or USE_NUMBA is False.
"""
import hashlib
import os

import numpy as np

from .arrange import arrangement_levels, subset_levels
from .parallel import map_chunks
from .strength import N_LEVELS

_L = np.int64(N_LEVELS)
CACHE_DIR = None        # folder for cached fronts; None = no disk cache (tests, smoke runs)

try:
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:      # pragma: no cover - numba is optional
    HAVE_NUMBA = False
USE_NUMBA = HAVE_NUMBA

if HAVE_NUMBA:
    @njit(cache=True, parallel=True)
    def _br_kernel(P, offsets, F0, F1, F2, out):
        """Per hand: the max of F0[l1] + F1[l2] + F2[l3], ties (within 1e-12) to the
        largest (L3, L2, L1) key; the same arithmetic as the numpy path."""
        L = N_LEVELS
        for i in prange(len(offsets) - 1):
            lo, hi = offsets[i], offsets[i + 1]
            best = -1e300
            for j in range(lo, hi):
                o = F0[P[j, 0]] + F1[P[j, 1]] + F2[P[j, 2]]
                if o > best:
                    best = o
            bk, bj = -1, lo
            for j in range(lo, hi):
                o = F0[P[j, 0]] + F1[P[j, 1]] + F2[P[j, 2]]
                if o >= best - 1e-12:
                    k = (np.int64(P[j, 2]) * L + P[j, 1]) * L + P[j, 0]
                    if k > bk:
                        bk, bj = k, j
            for c in range(3):
                out[i, c] = P[bj, c]

    @njit(cache=True, parallel=True)
    def _seg_best_kernel(P, offsets, obj, out):
        """Per hand: the point with the largest obj, ties (within 1e-12) to the largest (L3, L2, L1)."""
        L = N_LEVELS
        for i in prange(len(offsets) - 1):
            lo, hi = offsets[i], offsets[i + 1]
            best = -1e300
            for j in range(lo, hi):
                if obj[j] > best:
                    best = obj[j]
            bk, bj = -1, lo
            for j in range(lo, hi):
                if obj[j] >= best - 1e-12:
                    k = (np.int64(P[j, 2]) * L + P[j, 1]) * L + P[j, 0]
                    if k > bk:
                        bk, bj = k, j
            for c in range(3):
                out[i, c] = P[bj, c]


def _as_table(F):
    """F as a (3, L) per-leg table when it is one (array or tdp.goal.LegsValue), else None
    (a value object such as tdp.goal.GameValue: value(levels (k, 3)) -> (k,))."""
    if isinstance(F, np.ndarray) or isinstance(F, (list, tuple)):
        return np.asarray(F, dtype=np.float64)
    if hasattr(F, "table"):
        return F.table()
    return None


def hands_key(hands):
    """sha1 of a hand pool (shape and card ids): the name of its cache file."""
    h = np.ascontiguousarray(hands, dtype=np.int64)
    return hashlib.sha1(str(h.shape).encode() + h.tobytes()).hexdigest()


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
    """Best row of one hand's front P (k, 3) against F (a (3, L) table or a value object),
    ties to the largest (L3, L2, L1)."""
    T = _as_table(F)
    obj = T[0][P[:, 0]] + T[1][P[:, 1]] + T[2][P[:, 2]] if T is not None else F(P)
    key = (P[:, 2].astype(np.int64) * _L + P[:, 1]) * _L + P[:, 0]
    return P[np.where(obj >= obj.max() - 1e-12, key, -1).argmax()]


class Fronts:
    """Pareto fronts of a fixed pool of hands; best_response(F) for any win table F (3, L)."""

    def __init__(self, levels, counts):
        self.levels, self.counts = levels, counts
        self.offsets = np.r_[0, np.cumsum(counts, dtype=np.int64)]

    @classmethod
    def build(cls, hands, workers=1, chunk=2000, cache=None):
        """Fronts of hands (n, 13). cache: folder of cached fronts (default CACHE_DIR;
        False = never use the cache). A cached pool is loaded instead of rebuilt."""
        folder = CACHE_DIR if cache is None else (cache or None)
        path = os.path.join(folder, f"fronts_{hands_key(hands)}.npz") if folder else None
        if path and os.path.exists(path):
            with np.load(path) as z:
                return cls(z["levels"], z["counts"])
        parts = map_chunks(pareto_front, hands, workers, chunk)
        out = cls(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
        if path:
            os.makedirs(folder, exist_ok=True)
            tmp = path[:-4] + ".tmp.npz"
            np.savez(tmp, levels=out.levels, counts=out.counts)
            os.replace(tmp, path)            # atomic: an interrupted save never leaves a broken cache file
        return out

    def __len__(self):
        return len(self.counts)

    def hand(self, i):
        return self.levels[self.offsets[i]:self.offsets[i + 1]]

    def best_response(self, F, chunk=20_000):
        """Levels (n, 3) maximising sum_i F[i][leg i]; equal to choose(..., F=F)[1].
        F may also be a value object of tdp.goal (LegsValue, GameValue): any value that
        is non-decreasing in every leg has its maximum on the front."""
        T = _as_table(F)
        if T is None:
            return self._best_by_value(F)
        F = T
        out = np.empty((len(self), 3), dtype=np.int32)
        if USE_NUMBA and HAVE_NUMBA:
            _br_kernel(self.levels, self.offsets, np.ascontiguousarray(F[0]), np.ascontiguousarray(F[1]),
                       np.ascontiguousarray(F[2]), out)
            return out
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

    def _best_by_value(self, value):
        obj = np.ascontiguousarray(value(self.levels), dtype=np.float64)
        out = np.empty((len(self), 3), dtype=np.int32)
        if USE_NUMBA and HAVE_NUMBA:
            _seg_best_kernel(self.levels, self.offsets, obj, out)
            return out
        starts = self.offsets[:-1]
        P = self.levels
        best = np.repeat(np.maximum.reduceat(obj, starts), self.counts)
        key = (P[:, 2].astype(np.int64) * _L + P[:, 1]) * _L + P[:, 0]
        k = np.maximum.reduceat(np.where(obj >= best - 1e-12, key, -1), starts)
        return np.stack([k % _L, k // _L % _L, k // _L**2], axis=1).astype(np.int32)
