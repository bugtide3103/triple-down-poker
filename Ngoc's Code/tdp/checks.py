"""How close the best-response player is to a true best response (Step 3).

Legs are scored separately and the player cannot see the dealer's cards, so by
linearity of expectation his best response needs only the per-leg CDFs of the
dealer's legs: maximising sum_i P(dealer leg i < x_i) is exact, up to
  1. noise in those CDFs, estimated from n_cdf simulated dealer hands;
  2. card removal: both hands come from one shoe, so a player who knows his own
     13 cards faces slightly different dealer CDFs than the unconditional ones.
Both make the simulated player weaker than a true best response, i.e. the
reported dealer E[W] slightly optimistic; these checks measure by how much.
"""
import numpy as np

from .cards import deal
from .evaluate import paired
from .fronts import Fronts, best_of
from .sim import apply_rule, cdf_lt
from .strength import N_LEVELS


def cdf_noise(house_way, n_games=200_000, sizes=(25_000, 100_000, 400_000, 1_000_000), seed=11, workers=1,
              log=print):
    """E[W] when the player's CDFs come from n hands, for each n in sizes, on the same
    games; dE[W] > 0 vs the largest n means the smaller sample makes a weaker player."""
    rng = np.random.default_rng(seed)
    log(f"House Way on {max(sizes):,} CDF hands ...")
    cdf_levels = apply_rule(house_way, deal(rng, max(sizes))[:, 0], workers)
    games = deal(rng, n_games, 2)
    log(f"House Way and player fronts on {n_games:,} games ...")
    dl = apply_rule(house_way, games[:, 0], workers)
    front = Fronts.build(games[:, 1], workers)
    W = {n: (dl >= front.best_response(cdf_lt(cdf_levels[:n]))).sum(axis=1) for n in sizes}
    ref = W[max(sizes)]
    rows = []
    for n in sizes:
        d = paired(W[n], ref)
        rows.append({"n_cdf": n, "E[W]": W[n].mean(), "dE[W]_vs_largest": d["mean"],
                     "ci_lo": d["ci95"][0], "ci_hi": d["ci95"][1]})
        log(f"n_cdf={n:>9,}: E[W]={W[n].mean():.4f}  vs largest {d['mean']:+.4f} "
            f"({d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f})")
    return rows


def type_counts(hands):
    """(n, 52) copies held of each card type (the shoe has two of each)."""
    out = np.zeros((len(hands), 52), dtype=np.int8)
    np.add.at(out, (np.arange(len(hands))[:, None], hands % 52), 1)
    return out


def removal_weights(D, k):
    """Weight of each dealer hand (type counts D (m, 52)) once the player holds k (52,):
    P(hand from the 91 cards left) / P(hand from the full shoe), up to a constant,
    = prod_t C(2 - k_t, d_t) / C(2, d_t): 0 if the dealer holds a copy the player
    cannot have left, 1/2 per card type both hold one copy of."""
    one, two = np.flatnonzero(k == 1), np.flatnonzero(k == 2)
    d1 = D[:, one]
    w = 0.5 ** (d1 == 1).sum(axis=1)
    w[(d1 == 2).any(axis=1) | (D[:, two] > 0).any(axis=1)] = 0
    return w


def _weighted_lt(levels, w):
    c = np.stack([np.bincount(levels[:, i], weights=w, minlength=N_LEVELS) for i in range(3)]) / w.sum()
    return np.cumsum(c, axis=1) - c


def _value(F, lv):
    return F[0][lv[0]] + F[1][lv[1]] + F[2][lv[2]]


def card_removal(house_way, n_player=5_000, n_dealer=200_000, seed=12, workers=1, log=print):
    """Legs per hand a player gains by also conditioning the dealer's CDFs on his own cards.

    Dealer hands from the full shoe are reweighted to the 91 cards left (removal_weights).
    Two estimates bracket the gain of the exact card-aware best response:
      in_sample  : choose and score on the same reweighted pool (inflated by noise, upper side);
      cross_fit  : choose on one half, score on the other (noise only hurts, lower side).
    """
    rng = np.random.default_rng(seed)
    log(f"House Way on {n_dealer:,} dealer hands ...")
    dh = deal(rng, n_dealer)[:, 0]
    dlv = apply_rule(house_way, dh, workers)
    D = type_counts(dh)
    A = np.arange(n_dealer) % 2 == 0
    ph = deal(rng, n_player)[:, 0]
    front = Fronts.build(ph, workers)
    marg = front.best_response(cdf_lt(dlv))
    K = type_counts(ph)
    log(f"conditioning on each of {n_player:,} player hands ...")
    g_in, g_cf, changed, ess = [], [], 0, []
    for i in range(n_player):
        w = removal_weights(D, K[i])
        P = front.hand(i)
        F_all = _weighted_lt(dlv, w)
        pick = best_of(P, F_all)
        g_in.append(_value(F_all, pick) - _value(F_all, marg[i]))
        changed += not np.array_equal(pick, marg[i])
        F_a, F_b = _weighted_lt(dlv[A], w[A]), _weighted_lt(dlv[~A], w[~A])
        g_cf.append(_value(F_b, best_of(P, F_a)) - _value(F_b, marg[i]))
        ess.append(w.sum() ** 2 / (w ** 2).sum())
    out = {"n_player": n_player, "n_dealer": n_dealer, "share_changed": changed / n_player,
           "mean_effective_dealer_hands": float(np.mean(ess))}
    for name, g in (("in_sample", g_in), ("cross_fit", g_cf)):
        g = np.array(g)
        se = g.std(ddof=1) / np.sqrt(len(g))
        out[name] = {"gain_legs_per_hand": g.mean(), "ci95": (g.mean() - 1.96 * se, g.mean() + 1.96 * se)}
        log(f"{name:>9}: player gains {g.mean():+.4f} legs/hand  CI ({g.mean() - 1.96 * se:+.4f}, "
            f"{g.mean() + 1.96 * se:+.4f})")
    log(f"card-aware choice differs on {out['share_changed']:.1%} of hands")
    return out
