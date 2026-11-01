"""Double oracle on the separable game (replaces fictitious play for the benchmark).

Under the separable proposition the payoff of dealer rule a against player rule b is
    A[a, b] = sum_i sum_x pD_a[i, x] * P(player leg i <= x | b)
which is bilinear in the two rules' per-leg level pmfs. So a restricted game over the
pure rules found so far is a small matrix game, solved exactly by LP; each side then
adds its best response (BestResponse = linear oracle) to the other side's LP mixture.
    lower = x* . A[:, br_player]  <=  V  <=  A[br_dealer, :] . y* = upper
and the gap shrinks much faster than fictitious play's 1/sqrt(t).

A mixture is still a fixed House Way: MixedDealer picks the component rule with a
hash of the 13 cards (ranks and suits only), so the same cards always get the same
setting, while a player who cannot see those cards faces the mixed per-leg CDFs.
"""
import numpy as np
from scipy.optimize import linprog

from .cards import rank_of, suit_of
from .sim import BestResponse, apply_rule
from .strength import N_LEVELS


def pmf(levels):
    """(n, 3) levels -> (3, L) per-leg level pmf."""
    return np.stack([np.bincount(levels[:, i], minlength=N_LEVELS) for i in range(3)]) / len(levels)


def le(p):
    """pmf -> P(leg <= x): the dealer's win table against this player."""
    return np.cumsum(p, axis=-1)


def lt(p):
    """pmf -> P(leg < x): the player's win table against this dealer."""
    return np.cumsum(p, axis=-1) - p


def payoff(pD, pP):
    """A[a, b] = dealer legs, rows = dealer pmfs (a, 3, L), cols = player pmfs (b, 3, L)."""
    return np.einsum("aix,bix->ab", pD, le(pP))


def solve_matrix_game(A):
    """Value and optimal mixtures (x for the row maximiser, y for the column minimiser)."""
    m, n = A.shape
    # row player: max v  s.t.  A^T x >= v, sum x = 1, x >= 0  (variables [x, v])
    r = linprog(np.r_[np.zeros(m), -1], A_ub=np.c_[-A.T, np.ones(n)], b_ub=np.zeros(n),
                A_eq=np.r_[np.ones(m), 0][None], b_eq=[1], bounds=[(0, None)] * m + [(None, None)])
    # column player: min w  s.t.  A y <= w, sum y = 1, y >= 0
    c = linprog(np.r_[np.zeros(n), 1], A_ub=np.c_[A, -np.ones(m)], b_ub=np.zeros(m),
                A_eq=np.r_[np.ones(n), 0][None], b_eq=[1], bounds=[(0, None)] * n + [(None, None)])
    if not (r.success and c.success):
        raise RuntimeError(f"LP failed: {r.message} / {c.message}")
    x, y = np.clip(r.x[:m], 0, None), np.clip(c.x[:n], 0, None)
    return -r.fun, x / x.sum(), y / y.sum()


def double_oracle(dealer_hands, player_hands, start_rule, max_iters=40, tol=2e-3, workers=1, log=print):
    """Returns the dealer's pure rules (as F tables for BestResponse) with LP weights.

    Pure dealer rule k is BestResponse(F_dealer[k]); index 0 is start_rule (F = None).
    pmfs are measured on fixed hand pools (common random numbers), so the LP is exact
    for the empirical game; validate on fresh games afterwards.
    """
    F_dealer, F_player = [None], [None]
    pD = [pmf(apply_rule(start_rule, dealer_hands, workers))]
    pP = [pmf(apply_rule(start_rule, player_hands, workers))]
    hist = []
    for k in range(max_iters):
        A = payoff(np.array(pD), np.array(pP))
        v, x, y = solve_matrix_game(A)
        mixD, mixP = np.tensordot(x, np.array(pD), 1), np.tensordot(y, np.array(pP), 1)
        Fd, Fp = le(mixP), lt(mixD)      # each side's win table against the other's mixture
        pD_new = pmf(apply_rule(BestResponse(Fd), dealer_hands, workers))
        pP_new = pmf(apply_rule(BestResponse(Fp), player_hands, workers))
        upper = float(payoff(pD_new[None], mixP[None])[0, 0])
        lower = float(payoff(mixD[None], pP_new[None])[0, 0])
        hist.append((v, lower, upper))
        log(f"iter {k + 1}: restricted V={v:.4f}  V in [{lower:.4f}, {upper:.4f}]  gap {upper - lower:.4f}  "
            f"support dealer {int((x > 1e-6).sum())}/{len(x)} player {int((y > 1e-6).sum())}/{len(y)}")
        if upper - lower < tol:
            break
        pD.append(pD_new), F_dealer.append(Fd)
        pP.append(pP_new), F_player.append(Fp)
    keep = x > 1e-6
    return {"F_dealer": [F for F, k in zip(F_dealer, keep) if k], "weights": x[keep] / x[keep].sum(),
            "hist": np.array(hist), "F_player": F_player, "y": y}


# 64-bit mixing of the (rank, suit) multiset: physical copies of a card are identical
_SALT = np.random.default_rng(12345).integers(1, 2**62, size=(15, 4), dtype=np.uint64)


def card_hash(ranks, suits):
    """Uniform-looking u in [0, 1) per hand, a function of the 13 visible cards only."""
    h = _SALT[ranks, suits].sum(axis=1, dtype=np.uint64)          # order-free
    h ^= h >> np.uint64(33)
    h *= np.uint64(0xFF51AFD7ED558CCD)
    h ^= h >> np.uint64(33)
    return (h >> np.uint64(11)).astype(np.float64) / 2.0**53


class MixedDealer:
    """Deterministic rule: hand -> component k by card_hash, then BestResponse(F[k])
    (component with F = None is the greedy rule)."""

    def __init__(self, F_list, weights):
        self.F_list, self.cum = list(F_list), np.cumsum(weights)

    def component(self, ranks, suits):
        return np.minimum(np.searchsorted(self.cum, card_hash(ranks, suits) * self.cum[-1], side="right"),
                          len(self.F_list) - 1)

    def __call__(self, ranks, suits):
        from .sim import greedy
        k = self.component(ranks, suits)
        out = np.zeros((len(ranks), 3), dtype=np.int32)
        for j, F in enumerate(self.F_list):
            m = k == j
            if m.any():
                out[m] = (greedy if F is None else BestResponse(F))(ranks[m], suits[m])
        return out
