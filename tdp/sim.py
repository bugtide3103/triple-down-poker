"""Per-leg CDFs, best response and fictitious play (Step 1: benchmark).

A *rule* is any picklable callable rule(ranks, suits) -> levels (n, 3).
"""
import numpy as np

from .arrange import choose
from .cards import deal
from .fronts import Fronts
from .parallel import apply_rule  # noqa: F401  (re-exported: rules are applied via sim.apply_rule)
from .strength import N_LEVELS


def greedy(ranks, suits):
    """Base rule: best Leg 3 from 13 cards, best Leg 2 from 8, rest Leg 1."""
    return choose(ranks, suits)[1]


class BestResponse:
    """Arrangement maximising expected legs won against fixed per-leg CDFs F (3, L).
    Searches every arrangement; for a fixed pool of hands, Fronts.best_response is
    the same answer much faster."""

    def __init__(self, F):
        self.F = np.asarray(F)

    def __call__(self, ranks, suits):
        return choose(ranks, suits, F=self.F)[1]


def cdf_le(levels):
    """F_i(x) = P(leg i <= x) per leg: the dealer's win table (ties go to the dealer).
    levels: (n, 3), or (n, k, 3) for k seats (all seats pooled)."""
    levels = np.asarray(levels).reshape(-1, 3)
    n = len(levels)
    return np.stack([np.cumsum(np.bincount(levels[:, i], minlength=N_LEVELS)) / n for i in range(3)])


def cdf_lt(levels):
    """F_i(x^-) = P(leg i < x) per leg: the player's win table (must beat strictly).
    levels: (n, 3), or (n, k, 3) for k seats (all seats pooled)."""
    levels = np.asarray(levels).reshape(-1, 3)
    n = len(levels)
    out = []
    for i in range(3):
        c = np.bincount(levels[:, i], minlength=N_LEVELS)
        out.append((np.cumsum(c) - c) / n)
    return np.stack(out)


def separable_value(levels, F):
    """E_H[ sum_i F_i(s(beta_i(H))) ] (separable proposition): with the opponent's
    cdf_le this is the dealer's E[W]; with the opponent's cdf_lt, the player's legs."""
    return float(np.mean(F[0][levels[:, 0]] + F[1][levels[:, 1]] + F[2][levels[:, 2]]))


def fictitious_play(n_hands=100_000, max_rounds=300, tol=2e-3, seed=0, workers=1, log=print, log_every=10):
    """Simultaneous fictitious play: each side best-responds to the running average
    of the other side's per-leg CDFs. A CDF is linear in the mixing weights, so the
    average CDF is the CDF of the average (mixed) strategy. Both sides start from
    the greedy rule (the best response to F = 0).

    Each side plays a fixed pool of n_hands hands whose Pareto fronts are built
    once, so a round costs seconds and many rounds are affordable.

    Each round brackets the game value V:
      upper = E[W] of the dealer's best response to the average player   (>= V)
      lower = E[W] of the average dealer vs the player's best response   (<= V)
    and stops once the exploitability gap upper - lower < tol. The returned CDFs
    are the averages that gap was measured on."""
    rng = np.random.default_rng(seed)
    log(f"building Pareto fronts for 2 x {n_hands:,} hands ...")
    dealer = Fronts.build(deal(rng, n_hands)[:, 0], workers)
    player = Fronts.build(deal(rng, n_hands)[:, 0], workers)
    log(f"front size: dealer {dealer.counts.mean():.1f}, player {player.counts.mean():.1f} per hand")
    zero = np.zeros((3, N_LEVELS))
    sum_pl, sum_dl, t = cdf_le(player.best_response(zero)), cdf_lt(dealer.best_response(zero)), 1
    upper, lower = [], []
    for k in range(max_rounds):
        F_pl_bar, F_dl_bar = sum_pl / t, sum_dl / t
        dl, pl = dealer.best_response(F_pl_bar), player.best_response(F_dl_bar)
        upper.append(separable_value(dl, F_pl_bar))
        lower.append(3 - separable_value(pl, F_dl_bar))
        gap = upper[-1] - lower[-1]
        if (k + 1) % log_every == 0 or k == 0 or gap < tol:
            log(f"round {k + 1}: E[W] in [{lower[-1]:.4f}, {upper[-1]:.4f}]  gap {gap:.4f}")
        if gap < tol:
            break
        sum_pl += cdf_le(pl)
        sum_dl += cdf_lt(dl)
        t += 1
    else:
        log(f"stopped after {max_rounds} rounds with gap {gap:.4f} >= tol {tol}")
    return {"F_player_le": F_pl_bar, "F_dealer_lt_avg": F_dl_bar,
            "upper": np.array(upper), "lower": np.array(lower)}
