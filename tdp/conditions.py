"""The best condition for an action, by exhaustive search over feature tests.

Input: per-hand gains g (value under the action minus value under the current rule;
only hands the action changes are passed) and the group of each hand = the rule that
sets it now (0 = base, k = exception k). Inserting the action at slot pos (0-based)
reaches the hands of group 0 and of groups > pos (the first pos exceptions keep theirs).

For each slot it finds the conjunction of at most max_tests tests maximising
    sum of g over the hands it covers / n  -  test_penalty * (number of tests)
among regions covering at least min_leaf changed hands. Tests are
    f <= a,  f >= a,  f == a           (1 test)
    a <= f <= b                        (2 tests on one feature)
    any two 1-test conditions on two different features (2 tests),
i.e. every leaf a depth-2 decision tree could produce, and more. The features are small
integers (0..15), so all of it is read off 1-D and 2-D histograms of the gains: one
pass over the hands per action, then a few hundred thousand box sums per slot, instead
of a tree fit per (action, slot). max_tests = 3 adds a third test greedily
(extend_condition) to the conditions the search keeps.
"""
import numpy as np

from . import fronts as _fronts
from .rules import FEATURES

NB = 16
OPS = ("<=", ">=", "==")
_NF = len(FEATURES)
PAIR_A, PAIR_B = (np.array(x, dtype=np.int64) for x in zip(*[(a, b) for a in range(_NF) for b in range(a + 1, _NF)]))


def _span(op, a, nb):
    if op == 0:
        return 0, a
    if op == 1:
        return a, nb - 1
    return a, a


def _vacuous(op, a, nb):
    return (op == 0 and a == nb - 1) or (op == 1 and a == 0)


def _best_region(h1g, h1c, h2g, h2c, pa, pb, n_total, penalty, min_leaf, max_tests, out):
    """Best region; out (3, 3) gets (feature, op, value) rows. Returns (score, gain sum, n tests)."""
    nf, nb = h1g.shape[0], h1g.shape[1]
    best, best_g, best_t = -1e300, 0.0, -1
    tot_g, tot_c = 0.0, 0.0
    for v in range(nb):
        tot_g += h1g[0, v]
        tot_c += h1c[0, v]
    if tot_c >= min_leaf and tot_g > 0:
        best, best_g, best_t = tot_g / n_total, tot_g, 0
    if max_tests < 1:
        return best, best_g, best_t
    cg = np.zeros(nb + 1)
    cc = np.zeros(nb + 1)
    for f in range(nf):
        for v in range(nb):
            cg[v + 1] = cg[v] + h1g[f, v]
            cc[v + 1] = cc[v] + h1c[f, v]
        for op in range(3):
            for a in range(nb):
                if _vacuous(op, a, nb):
                    continue
                lo, hi = _span(op, a, nb)
                sg, sc = cg[hi + 1] - cg[lo], cc[hi + 1] - cc[lo]
                if sc >= min_leaf and sg > 0:
                    s = sg / n_total - penalty
                    if s > best + 1e-12:
                        best, best_g, best_t = s, sg, 1
                        out[0, 0], out[0, 1], out[0, 2] = f, op, a
        if max_tests >= 2:
            for a in range(1, nb - 1):
                for b in range(a + 1, nb - 1):
                    sg, sc = cg[b + 1] - cg[a], cc[b + 1] - cc[a]
                    if sc >= min_leaf and sg > 0:
                        s = sg / n_total - 2 * penalty
                        if s > best + 1e-12:
                            best, best_g, best_t = s, sg, 2
                            out[0, 0], out[0, 1], out[0, 2] = f, 1, a
                            out[1, 0], out[1, 1], out[1, 2] = f, 0, b
    if max_tests < 2:
        return best, best_g, best_t
    Pg = np.zeros((nb + 1, nb + 1))
    Pc = np.zeros((nb + 1, nb + 1))
    for p in range(len(pa)):
        for i in range(nb):
            for j in range(nb):
                Pg[i + 1, j + 1] = Pg[i, j + 1] + Pg[i + 1, j] - Pg[i, j] + h2g[p, i, j]
                Pc[i + 1, j + 1] = Pc[i, j + 1] + Pc[i + 1, j] - Pc[i, j] + h2c[p, i, j]
        if Pc[nb, nb] < min_leaf:
            continue
        for op1 in range(3):
            for a in range(nb):
                if _vacuous(op1, a, nb):
                    continue
                lo1, hi1 = _span(op1, a, nb)
                for op2 in range(3):
                    for b in range(nb):
                        if _vacuous(op2, b, nb):
                            continue
                        lo2, hi2 = _span(op2, b, nb)
                        sc = Pc[hi1 + 1, hi2 + 1] - Pc[lo1, hi2 + 1] - Pc[hi1 + 1, lo2] + Pc[lo1, lo2]
                        if sc < min_leaf:
                            continue
                        sg = Pg[hi1 + 1, hi2 + 1] - Pg[lo1, hi2 + 1] - Pg[hi1 + 1, lo2] + Pg[lo1, lo2]
                        if sg <= 0:
                            continue
                        s = sg / n_total - 2 * penalty
                        if s > best + 1e-12:
                            best, best_g, best_t = s, sg, 2
                            out[0, 0], out[0, 1], out[0, 2] = pa[p], op1, a
                            out[1, 0], out[1, 1], out[1, 2] = pb[p], op2, b
    return best, best_g, best_t


if _fronts.HAVE_NUMBA:
    from numba import njit, prange

    _span = njit(cache=True)(_span)
    _vacuous = njit(cache=True)(_vacuous)
    _best_region = njit(cache=True)(_best_region)

    @njit(cache=True, parallel=True)
    def _hist_nb(Xb, g, grp, n_groups, pa, pb, H1g, H1c, H2g, H2c):
        nf = Xb.shape[1]
        for f in prange(nf):
            for n in range(len(g)):
                H1g[grp[n], f, Xb[n, f]] += g[n]
                H1c[grp[n], f, Xb[n, f]] += 1.0
        for p in prange(len(pa)):
            fa, fb = pa[p], pb[p]
            for n in range(len(g)):
                H2g[grp[n], p, Xb[n, fa], Xb[n, fb]] += g[n]
                H2c[grp[n], p, Xb[n, fa], Xb[n, fb]] += 1.0


def _hist_np(Xb, g, grp, n_groups, pa, pb):
    nf = Xb.shape[1]
    H1g = np.zeros((n_groups, nf, NB))
    H1c = np.zeros((n_groups, nf, NB))
    for f in range(nf):
        np.add.at(H1g, (grp, f, Xb[:, f]), g)
        np.add.at(H1c, (grp, f, Xb[:, f]), 1.0)
    H2g = np.zeros((n_groups, len(pa), NB, NB))
    H2c = np.zeros((n_groups, len(pa), NB, NB))
    for p, (fa, fb) in enumerate(zip(pa, pb)):
        np.add.at(H2g, (grp, p, Xb[:, fa], Xb[:, fb]), g)
        np.add.at(H2c, (grp, p, Xb[:, fa], Xb[:, fb]), 1.0)
    return H1g, H1c, H2g, H2c


def histograms(Xb, g, grp, n_groups, with_pairs=True):
    """1-D and 2-D histograms (gain, count) per group of the hands passed."""
    Xb = np.ascontiguousarray(Xb, dtype=np.uint8)
    g = np.ascontiguousarray(g, dtype=np.float64)
    grp = np.ascontiguousarray(grp, dtype=np.int64)
    pa, pb = (PAIR_A, PAIR_B) if with_pairs else (PAIR_A[:0], PAIR_B[:0])
    if _fronts.USE_NUMBA and _fronts.HAVE_NUMBA:
        nf = Xb.shape[1]
        H1g, H1c = np.zeros((n_groups, nf, NB)), np.zeros((n_groups, nf, NB))
        H2g, H2c = np.zeros((n_groups, len(pa), NB, NB)), np.zeros((n_groups, len(pa), NB, NB))
        _hist_nb(Xb, g, grp, n_groups, pa, pb, H1g, H1c, H2g, H2c)
        return H1g, H1c, H2g, H2c
    return _hist_np(Xb, g, grp, n_groups, pa, pb)


def _tests(out, k):
    return [(FEATURES[int(out[i, 0])], OPS[int(out[i, 1])], int(out[i, 2])) for i in range(k)]


def best_conditions(Xb, g, grp, n_groups, slots, n_total, max_tests=2, min_leaf=300, test_penalty=0.0):
    """{pos: (tests, gain per hand, score)} for every slot pos (0-based insertion index)
    whose best region has a positive score (gain per hand - test_penalty * tests).
    Xb (m, nf) uint8 features, g (m,) gains and grp (m,) groups of the m changed hands; n_total = hands in the pool (gains are per pool hand)."""
    res = {}
    if len(g) == 0:
        return res
    H = histograms(Xb, g, grp, n_groups, with_pairs=max_tests >= 2)
    # eligible at slot pos: group 0 plus groups pos+1 .. n_groups-1
    suf = [np.concatenate([np.cumsum(h[:0:-1], axis=0)[::-1], np.zeros_like(h[:1])]) for h in H]
    out = np.zeros((3, 3), dtype=np.int64)
    for pos in slots:
        h1g, h1c, h2g, h2c = (H[i][0] + suf[i][pos] for i in range(4))   # suf[i][pos] = groups pos+1 ..
        out[:] = 0
        s, gsum, k = _best_region(h1g, h1c, h2g, h2c, PAIR_A if max_tests >= 2 else PAIR_A[:0],
                             PAIR_B if max_tests >= 2 else PAIR_B[:0], float(n_total), float(test_penalty),
                             float(min_leaf), int(min(max_tests, 2)), out)
        if k >= 0 and gsum > 0 and s > 0:          # the gain must pay for its tests
            res[pos] = (_tests(out, k), gsum / n_total, s)
    return res


def cond_mask(Xb, tests):
    """Hands (rows of the feature matrix) that pass every test."""
    m = np.ones(len(Xb), dtype=bool)
    for name, op, v in tests:
        x = Xb[:, FEATURES.index(name)]
        m &= (x <= v) if op == "<=" else (x >= v) if op == ">=" else (x == v)
    return m


def extend_condition(Xb, g, tests, n_total, min_leaf=300, test_penalty=0.0):
    """Greedy third test: the best single test added to `tests` (hands of g only, i.e. the
    changed hands eligible at the slot). Returns (tests, gain per hand, score)."""
    inside = cond_mask(Xb, tests)
    base = g[inside].sum()
    best = (list(tests), base / n_total, base / n_total - test_penalty * len(tests))
    if inside.sum() < min_leaf:
        return best
    Xi, gi = Xb[inside], g[inside]
    for f in range(Xb.shape[1]):
        hg = np.bincount(Xi[:, f], weights=gi, minlength=NB)
        hc = np.bincount(Xi[:, f], minlength=NB).astype(float)
        cg, cc = np.r_[0, np.cumsum(hg)], np.r_[0, np.cumsum(hc)]
        for op in range(3):
            for a in range(NB):
                if (op == 0 and a == NB - 1) or (op == 1 and a == 0):
                    continue
                lo, hi = (0, a) if op == 0 else (a, NB - 1) if op == 1 else (a, a)
                sg, sc = cg[hi + 1] - cg[lo], cc[hi + 1] - cc[lo]
                s = sg / n_total - test_penalty * (len(tests) + 1)
                if sc >= min_leaf and sg > 0 and s > best[2] + 1e-12:
                    best = (list(tests) + [(FEATURES[f], OPS[op], a)], sg / n_total, s)
    return best
