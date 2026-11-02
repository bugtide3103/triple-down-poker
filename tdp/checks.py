"""How close the best-response player is to a true best response (Step 3).

The player cannot see the dealer's cards, so his best response needs only the law of
the dealer's legs under the House Way: the per-leg CDFs when he plays for legs
(sum_i P(dealer leg i < x_i), by linearity of expectation), their joint law when he
plays for the game (P(>= 2 legs), tdp.goal.GameValue). It is exact, up to
  1. noise in those CDFs, estimated from n_cdf simulated dealer hands;
  2. card removal: both hands come from one shoe, so a player who knows his own
     13 cards faces slightly different dealer CDFs than the unconditional ones.
Both make the simulated player weaker than a true best response, i.e. the
reported dealer E[W] / P(W >= 2) slightly optimistic; these checks measure by how much.
Differences are reported on the dealer's goal (`goal`), E[W] and P(W >= 2) alongside.
"""
import numpy as np

from .cards import deal, deal_table
from .evaluate import legs_won, paired, player_fronts, seat_response, summarize
from .fronts import Fronts, best_of
from .goal import GAME_BINS, outcome, player_value
from .sim import apply_rule


def cdf_noise(house_way, n_games=100_000, sizes=(25_000, 100_000, 400_000, 1_000_000), seed=11, workers=1,
              log=print, n_players=1, goal="game", player_goal="legs", game_bins=GAME_BINS):
    """The dealer's result when the player learns the House Way from n hands, for each n
    in sizes, on the same games; d > 0 vs the largest n means the smaller sample makes a
    weaker player. n_players (1..5) players sit at each game; results are per player."""
    rng = np.random.default_rng(seed)
    log(f"House Way on {max(sizes):,} CDF hands ...")
    cdf_levels = apply_rule(house_way, deal(rng, max(sizes))[:, 0], workers)
    dealer_hands, player_hands = deal_table(rng, n_games, n_players)
    log(f"House Way and player fronts on {n_games:,} games, {n_players} player(s) each ...")
    dl = apply_rule(house_way, dealer_hands, workers)
    front = player_fronts(player_hands, workers)
    W = {n: legs_won(dl, seat_response(front, player_value(cdf_levels[:n], player_goal, game_bins), n_players))
         for n in sizes}
    ref = W[max(sizes)]
    rows = []
    for n in sizes:
        d = paired(outcome(W[n], goal), outcome(ref, goal))
        rows.append({"n_cdf": n, "E[W]": W[n].mean(), "P(W>=2)": (W[n] >= 2).mean(), "d_vs_largest": d["mean"],
                     "ci_lo": d["ci95"][0], "ci_hi": d["ci95"][1]})
        log(f"n_cdf={n:>9,}: E[W]={W[n].mean():.4f} P(W>=2)={(W[n] >= 2).mean():.4f}  {goal} vs largest "
            f"{d['mean']:+.4f} ({d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f})")
    return rows


def seat_effect(house_way, n_games=100_000, n_cdf=100_000, seed=13, workers=1, n_players=5, log=print,
                goal="game", player_goal="legs", game_bins=GAME_BINS):
    """Does the number of players change the House Way's result per player?

    Seat j's pair (dealer hand, seat j hand) is two hands from one shuffled shoe, the
    same distribution as a one-player game, and no seat sees another's cards, so in
    theory E[W] is the same for every seat and every table size; only the correlation
    between seats (they share the dealer's hand) changes. Measured here on one set of
    games: E[W] / P(W >= 2) of each seat, and seat j - seat 1 on the dealer's goal paired
    per game (should be ~0).
    Returns rows per seat plus a "table" row (seats pooled, CI clustered by game)."""
    rng = np.random.default_rng(seed)
    log(f"House Way CDFs from {n_cdf:,} hands; {n_games:,} games with {n_players} players ...")
    V = player_value(apply_rule(house_way, deal(rng, n_cdf)[:, 0], workers), player_goal, game_bins)
    dealer_hands, player_hands = deal_table(rng, n_games, n_players)
    dl = apply_rule(house_way, dealer_hands, workers)
    W = legs_won(dl, seat_response(player_fronts(player_hands, workers), V, n_players))   # (n, k)
    G = outcome(W, goal)
    rows = []
    for j in range(n_players):
        s, d = summarize(W[:, j]), paired(G[:, j], G[:, 0])
        rows.append({"seat": j + 1, "E[W]": s["E[W]"], "P(W>=2)": s["P(W>=2)"], "ci_lo": s["ci95"][0],
                     "ci_hi": s["ci95"][1], "minus_seat_1": d["mean"], "diff_ci_lo": d["ci95"][0],
                     "diff_ci_hi": d["ci95"][1]})
        log(f"seat {j + 1}: E[W]={s['E[W]']:.4f} P(W>=2)={s['P(W>=2)']:.4f}  {goal} minus seat 1 "
            f"{d['mean']:+.4f} ({d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f})")
    s = summarize(W)
    rows.append({"seat": "table", "E[W]": s["E[W]"], "P(W>=2)": s["P(W>=2)"], "ci_lo": s["ci95"][0],
                 "ci_hi": s["ci95"][1], "minus_seat_1": np.nan, "diff_ci_lo": np.nan, "diff_ci_hi": np.nan})
    corr = float(np.corrcoef(W[:, 0], W[:, 1])[0, 1]) if n_players > 1 else np.nan
    log(f"all seats: E[W]={s['E[W]']:.4f} ({s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}); "
        f"correlation of two seats' W in a game {corr:.3f}")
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


def _value(V, lv):
    return float(V(np.asarray(lv)[None])[0])


def card_removal(house_way, n_player=5_000, n_dealer=200_000, seed=12, workers=1, log=print, player_goal="legs",
                 game_bins=GAME_BINS):
    """What a player gains (in his own goal: legs or P(game) per hand) by also
    conditioning the dealer's law on his own cards.
    The same at a table of 1..5 players: a player sees only his own cards, and the
    other seats' unseen hands leave the dealer's distribution given his cards unchanged.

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
    marg = front.best_response(player_value(dlv, player_goal, game_bins))
    K = type_counts(ph)
    log(f"conditioning on each of {n_player:,} player hands ...")
    g_in, g_cf, changed, ess = [], [], 0, []
    for i in range(n_player):
        w = removal_weights(D, K[i])
        P = front.hand(i)
        V_all = player_value(dlv, player_goal, game_bins, weights=w)
        pick = best_of(P, V_all)
        g_in.append(_value(V_all, pick) - _value(V_all, marg[i]))
        changed += not np.array_equal(pick, marg[i])
        V_a = player_value(dlv[A], player_goal, game_bins, weights=w[A])
        V_b = player_value(dlv[~A], player_goal, game_bins, weights=w[~A])
        g_cf.append(_value(V_b, best_of(P, V_a)) - _value(V_b, marg[i]))
        ess.append(w.sum() ** 2 / (w ** 2).sum())
    out = {"n_player": n_player, "n_dealer": n_dealer, "player_goal": player_goal, "share_changed": changed / n_player,
           "mean_effective_dealer_hands": float(np.mean(ess))}
    for name, g in (("in_sample", g_in), ("cross_fit", g_cf)):
        g = np.array(g)
        se = g.std(ddof=1) / np.sqrt(len(g))
        out[name] = {"gain_per_hand": g.mean(), "ci95": (g.mean() - 1.96 * se, g.mean() + 1.96 * se)}
        log(f"{name:>9}: player gains {g.mean():+.4f} ({player_goal})/hand  CI ({g.mean() - 1.96 * se:+.4f}, "
            f"{g.mean() + 1.96 * se:+.4f})")
    log(f"card-aware choice differs on {out['share_changed']:.1%} of hands")
    return out
