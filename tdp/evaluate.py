"""Final evaluation and statistics (Step 4).

The opponent that counts is a player who knows the House Way and best-responds
to it. The equilibrium player of Step 1 is reported alongside as a secondary,
weaker opponent, and the dealer's best response to that equilibrium player
("optimal") as the benchmark the simple rule is measured against.
"""
import numpy as np

from .cards import deal
from .fronts import Fronts
from .sim import BestResponse, apply_rule, cdf_le, cdf_lt, separable_value


def rule_cdf(rule, n_hands, rng, workers=1):
    """P(dealer leg < x) per leg under a rule: the win table of a player who knows it."""
    return cdf_lt(apply_rule(rule, deal(rng, n_hands)[:, 0], workers))


def summarize(W, n_boot=1000, rng=None):
    rng = rng or np.random.default_rng(0)
    n = len(W)
    mu, s = W.mean(), W.std(ddof=1)
    p = np.bincount(W, minlength=4)[:4] / n
    # W only takes values 0..3, so resampling W is exactly a multinomial draw on p
    boot = rng.multinomial(n, p, size=n_boot) / n
    ci = (mu - 1.96 * s / np.sqrt(n), mu + 1.96 * s / np.sqrt(n))
    return {"E[W]": mu, "ci95": ci,
            "win_rate": mu / 3, "win_rate_ci95": (ci[0] / 3, ci[1] / 3),  # share of legs the dealer wins
            "P(W=k)": p, "P_ci95": np.percentile(boot, [2.5, 97.5], axis=0).T,
            "house_edge_per_leg": (2 * mu - 3) / 3, "n": n}


def paired(X, Y):
    """Paired difference X - Y on common games: mean, 95% CI and t statistic."""
    D = X - Y
    se = D.std(ddof=1) / np.sqrt(len(D))
    return {"mean": D.mean(), "ci95": (D.mean() - 1.96 * se, D.mean() + 1.96 * se),
            "t": D.mean() / se if se > 0 else np.inf, "sd": D.std(ddof=1)}


def sample_size(sigma_D, h):
    """Games needed for a 95% CI of half-width h on a paired difference with sd sigma_D."""
    return int(np.ceil((1.96 * sigma_D / h) ** 2))


class _WithRuleUsed:
    """Picklable worker: House Way levels (n, 3) plus the rule that set each hand
    (0 = base rule, k = Exception k) as a 4th column."""

    def __init__(self, house_way):
        self.house_way = house_way

    def __call__(self, ranks, suits):
        _, levels, which = self.house_way.arrange(ranks, suits)
        return np.column_stack([levels, which])


def _legal(levels):
    return (levels[:, 0] <= levels[:, 1]) & (levels[:, 1] <= levels[:, 2])


def score(house_way, n_games=500_000, n_cdf=1_000_000, seed=7, workers=1, F_bench=None, F_dealer_eq=None,
          log=print):
    """Final performance run: the House Way against a skilled player who knows it.

    The player best-responds to the House Way's per-leg CDFs, learned on n_cdf
    separate hands, so no game is used both to fit the player and to score. Each
    game deals dealer and player 13 cards each from one shuffled 104-card shoe;
    a leg is the dealer's when it is at least as strong (ties go to the dealer).

    Optional: F_dealer_eq adds the equilibrium player (secondary opponent) and
    F_bench the benchmark dealer BestResponse(F_bench) against its own best response.
    """
    rng = np.random.default_rng(seed)
    log(f"House Way CDFs from {n_cdf:,} hands ...")
    F = rule_cdf(house_way, n_cdf, rng, workers)
    games = deal(rng, n_games, 2)
    log(f"dealing {n_games:,} games; House Way on the dealer hands ...")
    out = apply_rule(_WithRuleUsed(house_way), games[:, 0], workers)
    dl, which = out[:, :3], out[:, 3]
    log("Pareto fronts of the player hands ...")
    front = Fronts.build(games[:, 1], workers)
    pl = front.best_response(F)
    won = dl >= pl                                   # (n, 3): dealer wins leg i
    W = won.sum(axis=1)
    p_leg = won.mean(axis=0)
    half = 1.96 * np.sqrt(p_leg * (1 - p_leg) / n_games)
    res = {"summary": summarize(W), "W": W,
           "leg_win_rate": p_leg, "leg_ci95": np.stack([p_leg - half, p_leg + half], axis=1),
           "legal_dealer": _legal(dl).mean(), "legal_player": _legal(pl).mean(),
           "rule_share": np.bincount(which, minlength=len(house_way.exceptions) + 1) / n_games,
           # E[W] if the two hands were independent; the gap to E[W] is the card-removal effect
           "separable_prediction": separable_value(dl, cdf_le(pl))}
    if F_dealer_eq is not None:
        res["equilibrium"] = summarize((dl >= front.best_response(F_dealer_eq)).sum(axis=1))
    if F_bench is not None:
        log("benchmark: optimal dealer vs its own best response ...")
        opt = BestResponse(F_bench)
        F_opt = rule_cdf(opt, n_cdf, rng, workers)
        W_opt = (apply_rule(opt, games[:, 0], workers) >= front.best_response(F_opt)).sum(axis=1)
        res["optimal"] = summarize(W_opt)
        res["regret"] = paired(W_opt, W)
    return res
