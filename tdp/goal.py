"""What each side plays for, and the value of a setting against a fixed opponent sample.

Two goals:
  "legs" - expected legs won (E[W] for the dealer, the brief's metric);
  "game" - P(win at least 2 of the 3 legs): for the dealer P(W >= 2).

A *value* is built from a sample of the opponent's levels and scores any of our
settings: value(levels (n, 3)) -> (n,). ties_win says who wins equal legs: the dealer
(ties_win=True: we win leg i when opp_i <= x_i) or the player (False: opp_i < x_i).
Both values are non-decreasing in every leg, so a best response always lies on the
Pareto front of a hand (tdp/fronts.py) and Fronts.best_response accepts either.

LegsValue is exact: sum_i P(opp_i < x_i) needs only the per-leg CDFs.

GameValue needs the *joint* law of the opponent's three legs:
  P(>= 2 wins) = sum over cells of the opponent's 3-D histogram of
                 mass(cell) * maj(p1, p2, p3),   maj = p1p2 + p1p3 + p2p3 - 2 p1p2p3,
where each leg is cut into `bins` equal-mass bins (bin edges on level boundaries, so
a heavy single level gets a bin of its own). For a query x_i a bin wholly below x_i
has p_i = 1, wholly above p_i = 0, and the one bin holding x_i gets the exact share
of its mass below x_i (from the exact marginal CDF), treating the legs as independent
inside that one cell. Exact whenever every bin holds a single level; with the default
128 bins the error is ~3e-4 on average, ~2e-3 at worst (tests compare it to brute
force). Each query is ~20 box sums of a prefix-sum table (~17 MB): 12M queries ~0.6 s.
"""
import numpy as np

from . import fronts as _fronts
from .strength import N_LEVELS

GOALS = ("legs", "game")
GAME_BINS = 128


def check_goal(goal):
    if goal not in GOALS:
        raise ValueError(f"goal must be one of {GOALS}, got {goal!r}")
    return goal


def outcome(W, goal):
    """Per game (and seat) score of legs won W: W itself ("legs") or 1[W >= 2] ("game")."""
    check_goal(goal)
    W = np.asarray(W)
    return W if goal == "legs" else (W >= 2).astype(np.int8)


def _cdf_lt(levels, weights):
    """(3, N_LEVELS + 1): P(opp leg i < x) for x = 0..N_LEVELS."""
    w_sum = weights.sum()
    out = np.zeros((3, N_LEVELS + 1))
    for i in range(3):
        out[i, 1:] = np.cumsum(np.bincount(levels[:, i], weights=weights, minlength=N_LEVELS)) / w_sum
    return out


def _prep(levels, weights):
    lv = np.asarray(levels).reshape(-1, 3).astype(np.int64)
    w = np.ones(len(lv)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.sum() <= 0:
        raise ValueError("opponent sample has no weight")
    return lv, w


class LegsValue:
    """sum_i P(opp_i < x_i) (or <= with ties_win): expected legs won."""

    goal = "legs"

    def __init__(self, opp_levels, ties_win, weights=None):
        lv, w = _prep(opp_levels, weights)
        self.shift = int(bool(ties_win))
        self.F = _cdf_lt(lv, w)

    def table(self):
        """(3, N_LEVELS) per-leg win probability of each level (the old F tables)."""
        return np.ascontiguousarray(self.F[:, self.shift:self.shift + N_LEVELS])

    def __call__(self, levels):
        F, lv = self.table(), np.asarray(levels)
        return F[0][lv[:, 0]] + F[1][lv[:, 1]] + F[2][lv[:, 2]]


def _maj(p1, p2, p3):
    return p1 * p2 + p1 * p3 + p2 * p3 - 2 * p1 * p2 * p3


def _box(S, a0, a1, b0, b1, c0, c1):
    return (S[a1, b1, c1] - S[a0, b1, c1] - S[a1, b0, c1] - S[a1, b1, c0]
            + S[a0, b0, c1] + S[a0, b1, c0] + S[a1, b0, c0] - S[a0, b0, c0])


_maj_np, _box_np = _maj, _box          # plain versions for the numpy fallback (the names below get jitted)


def _region(r, b, top, k, f):
    """(lo, hi, p) of region r of one leg: 0 = bins below x, 1 = the bin holding x, 2 = bins above."""
    if r == 0:
        return 0, b, 1.0
    if r == 1:
        return b, top, f
    return top, k, 0.0


def _game_one(S, binof, frac, K, x0, x1, x2):
    b0, b1, b2 = binof[0, x0], binof[1, x1], binof[2, x2]
    k0, k1, k2 = K[0], K[1], K[2]
    u0 = b0 + 1 if b0 < k0 else k0
    u1 = b1 + 1 if b1 < k1 else k1
    u2 = b2 + 1 if b2 < k2 else k2
    f0, f1, f2 = frac[0, x0], frac[1, x1], frac[2, x2]
    v = 0.0
    for t0 in range(3):
        lo0, hi0, p0 = _region(t0, b0, u0, k0, f0)
        for t1 in range(3):
            lo1, hi1, p1 = _region(t1, b1, u1, k1, f1)
            for t2 in range(3):
                if (t0 == 2) + (t1 == 2) + (t2 == 2) >= 2:
                    continue                     # two legs surely lost: maj = 0
                lo2, hi2, p2 = _region(t2, b2, u2, k2, f2)
                m = _maj(p0, p1, p2)
                if m != 0.0 and hi0 > lo0 and hi1 > lo1 and hi2 > lo2:
                    v += m * _box(S, lo0, hi0, lo1, hi1, lo2, hi2)
    return v


def _game_values_np(S, binof, frac, K, X):
    """Vectorised fallback without numba (same arithmetic)."""
    b = np.stack([binof[i, X[:, i]] for i in range(3)])
    u = np.minimum(b + 1, K[:, None])
    f = np.stack([frac[i, X[:, i]] for i in range(3)])
    regions = [(np.zeros_like(b), b, np.ones_like(f)), (b, u, f), (u, np.broadcast_to(K[:, None], b.shape), np.zeros_like(f))]
    v = np.zeros(len(X))
    for t0 in range(3):
        for t1 in range(3):
            for t2 in range(3):
                if (t0 == 2) + (t1 == 2) + (t2 == 2) >= 2:
                    continue
                (lo0, hi0, p0), (lo1, hi1, p1), (lo2, hi2, p2) = (
                    (regions[t][0][i], regions[t][1][i], regions[t][2][i]) for i, t in enumerate((t0, t1, t2)))
                v += _maj_np(p0, p1, p2) * _box_np(S, lo0, hi0, lo1, hi1, lo2, hi2)
    return v


if _fronts.HAVE_NUMBA:
    from numba import njit, prange

    _maj = njit(cache=True)(_maj)
    _box = njit(cache=True)(_box)
    _region = njit(cache=True)(_region)
    _game_one = njit(cache=True)(_game_one)

    @njit(cache=True, parallel=True)
    def _game_values_nb(S, binof, frac, K, X, out):
        for n in prange(len(X)):
            out[n] = _game_one(S, binof, frac, K, X[n, 0], X[n, 1], X[n, 2])


class GameValue:
    """P(win at least 2 of the 3 legs) against the opponent sample (see module doc)."""

    goal = "game"

    def __init__(self, opp_levels, ties_win, weights=None, bins=GAME_BINS):
        lv, w = _prep(opp_levels, weights)
        self.shift = int(bool(ties_win))
        cdf = _cdf_lt(lv, w)
        binof = np.empty((3, N_LEVELS + 1), dtype=np.int64)
        frac = np.zeros((3, N_LEVELS + 1))
        K = np.empty(3, dtype=np.int64)
        cell = np.empty((len(lv), 3), dtype=np.int64)
        for i in range(3):
            c = cdf[i]
            cuts = np.searchsorted(c, np.arange(1, bins) / bins, side="left")
            edges = np.unique(np.r_[0, cuts[(cuts > 0) & (cuts < N_LEVELS)], N_LEVELS])
            k = len(edges) - 1
            b = np.searchsorted(edges, np.arange(N_LEVELS + 1), side="right") - 1   # bin holding level x
            b = np.minimum(b, k)                                                   # x = N_LEVELS -> k (beyond)
            mass = np.where(b < k, c[edges[np.minimum(b + 1, k)]] - c[edges[np.minimum(b, k - 1)]], 0)
            below = c - c[edges[np.minimum(b, k - 1)]]
            frac[i] = np.where((b < k) & (mass > 0), below / np.where(mass > 0, mass, 1), 0)
            binof[i], K[i] = b, k
            cell[:, i] = b[lv[:, i]]
        H = np.zeros(tuple(K))
        np.add.at(H, (cell[:, 0], cell[:, 1], cell[:, 2]), w / w.sum())
        S = np.zeros(tuple(K + 1))
        S[1:, 1:, 1:] = H.cumsum(0).cumsum(1).cumsum(2)
        self.S, self.binof, self.frac, self.K = S, binof, np.clip(frac, 0, 1), K

    def __call__(self, levels):
        X = np.ascontiguousarray(np.asarray(levels).reshape(-1, 3), dtype=np.int64) + self.shift
        out = np.empty(len(X))
        if _fronts.USE_NUMBA and _fronts.HAVE_NUMBA:
            _game_values_nb(self.S, self.binof, self.frac, self.K, X, out)
        else:
            out[:] = _game_values_np(self.S, self.binof, self.frac, self.K, X)
        return out


def make_value(opp_levels, goal, ties_win, weights=None, bins=GAME_BINS):
    """Value of our settings against the opponent sample opp_levels ((n, 3) or (n, k, 3))."""
    if check_goal(goal) == "legs":
        return LegsValue(opp_levels, ties_win, weights)
    return GameValue(opp_levels, ties_win, weights, bins)


def player_value(dealer_levels, goal="legs", bins=GAME_BINS, weights=None):
    """The player's win table against a dealer sample (ties go to the dealer)."""
    return make_value(dealer_levels, goal, ties_win=False, weights=weights, bins=bins)


def dealer_value(player_levels, goal="game", bins=GAME_BINS, weights=None):
    """The dealer's win table against a player sample (ties go to the dealer)."""
    return make_value(player_levels, goal, ties_win=True, weights=weights, bins=bins)


def brute_game(opp_levels, levels, ties_win):
    """Exact P(>= 2 legs won) by brute force (tests / small samples)."""
    opp = np.asarray(opp_levels).reshape(-1, 3)
    lv = np.asarray(levels).reshape(-1, 3)
    won = (opp[None] <= lv[:, None]) if ties_win else (opp[None] < lv[:, None])
    return (won.sum(axis=2) >= 2).mean(axis=1)
