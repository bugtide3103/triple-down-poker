"""Final evaluation and statistics (Step 4).

The dealer's goal is P(W >= 2) (win at least 2 of the 3 legs, tdp.goal), with E[W]
reported alongside. The opponent that counts is a player who knows the House Way and
best-responds to it (for legs, as in the brief, or for the game: player_goal). The equilibrium player of Step 1 is reported alongside as a secondary,
weaker opponent, and the dealer's best response to that equilibrium player
("optimal") as the benchmark the simple rule is measured against.

A table has 1..5 players (tdp.cards.deal_table). W is then (n_games, n_players):
legs the dealer wins against each seat. Every statistic is per dealer-vs-player
matchup; the seats of one game share the dealer's hand and the shoe, so CIs and
paired tests treat the game, not the seat, as the independent unit.
"""
import numpy as np

from .cards import deal, deal_table
from .fronts import Fronts
from .goal import GAME_BINS, check_goal, dealer_value, outcome, player_value
from .sim import BestResponse, apply_rule, cdf_le, cdf_lt, separable_value


def rule_cdf(rule, n_hands, rng, workers=1):
    """P(dealer leg < x) per leg under a rule: the win table of a player who knows it."""
    return cdf_lt(apply_rule(rule, deal(rng, n_hands)[:, 0], workers))


class SeatFronts:
    """Pareto fronts per seat: seats[j] holds seat j's hands of every game. Seat j gets
    the same cards for any n_players >= j + 1 (deal_table takes them from the same
    shuffle), so with the fronts cache on, a 5-player run reuses the fronts of a
    1..4-player run and only builds the new seats."""

    def __init__(self, seats):
        self.seats = list(seats)

    def __len__(self):
        return len(self.seats[0])

    @property
    def n_players(self):
        return len(self.seats)

    @property
    def counts(self):
        return np.concatenate([f.counts for f in self.seats])

    def best_response(self, F):
        """Every seat's best response to F: levels (n, n_players, 3)."""
        return np.stack([f.best_response(F) for f in self.seats], axis=1)


def player_fronts(player_hands, workers=1):
    """SeatFronts of the player hands (n, k, 13) from deal_table."""
    return SeatFronts(Fronts.build(np.ascontiguousarray(player_hands[:, j]), workers)
                      for j in range(player_hands.shape[1]))


def seat_response(front, F, n_players=None):
    """Every seat's best response to the dealer win table F: levels (n, n_players, 3).
    front is player_fronts(...) of the same games (a plain Fronts of n * k hands in
    game-major order also works). The seats cannot see each other's cards, so each
    plays the same best response to the dealer's per-leg CDFs."""
    if isinstance(front, SeatFronts):
        if n_players is not None and n_players != front.n_players:
            raise ValueError(f"fronts have {front.n_players} seats, not {n_players}")
        return front.best_response(F)
    return front.best_response(F).reshape(-1, n_players, 3)


def legs_won(dl, pl):
    """Legs the dealer wins per game and seat (ties go to the dealer):
    dl (n, 3) dealer levels, pl (n, k, 3) or (n, 3) player levels -> W (n, k) or (n,)."""
    return (dl[:, None, :] >= pl).sum(axis=-1) if pl.ndim == 3 else (dl >= pl).sum(axis=1)


def _per_game(W):
    """(n,) or (n, k) per-seat values -> (n,) per-game mean over the seats."""
    W = np.asarray(W)
    return W.mean(axis=1) if W.ndim == 2 else W


def summarize(W, n_boot=1000, rng=None):
    """Statistics of the legs the dealer wins against one player: W (n,) for one
    player per game or (n, k) for k seats. E[W], P(W=k) and P(W>=2) are per seat;
    "E[W]_table" is the legs the dealer wins per game summed over the seats."""
    rng = rng or np.random.default_rng(0)
    W = np.asarray(W)
    if W.ndim == 2 and W.shape[1] == 1:
        W = W[:, 0]
    n = len(W)
    if W.ndim == 1:
        k = 1
        mu, s = W.mean(), W.std(ddof=1)
        p = np.bincount(W, minlength=4)[:4] / n
        # W only takes values 0..3, so resampling W is exactly a multinomial draw on p
        boot = rng.multinomial(n, p, size=n_boot) / n
        P_ci = np.percentile(boot, [2.5, 97.5], axis=0).T
        p2_ci = tuple(np.percentile(boot[:, 2:].sum(axis=1), [2.5, 97.5]))
    else:
        # seats of a game are correlated: CLT on per-game means (cluster = game)
        k = W.shape[1]
        g = W.mean(axis=1)
        mu, s = g.mean(), g.std(ddof=1)
        shares = (W[:, :, None] == np.arange(4)).mean(axis=1)          # (n, 4) share of seats with W = 0..3
        p, se_p = shares.mean(axis=0), shares.std(axis=0, ddof=1) / np.sqrt(n)
        P_ci = np.stack([p - 1.96 * se_p, p + 1.96 * se_p], axis=1)
        g2 = (W >= 2).mean(axis=1)
        se2 = g2.std(ddof=1) / np.sqrt(n)
        p2_ci = (g2.mean() - 1.96 * se2, g2.mean() + 1.96 * se2)
    ci = (mu - 1.96 * s / np.sqrt(n), mu + 1.96 * s / np.sqrt(n))
    return {"E[W]": mu, "ci95": ci,
            "win_rate": mu / 3, "win_rate_ci95": (ci[0] / 3, ci[1] / 3),  # share of legs the dealer wins
            "P(W=k)": p, "P_ci95": P_ci,
            "P(W>=2)": float(p[2] + p[3]), "P(W>=2)_ci95": p2_ci,       # the dealer wins the game
            "house_edge_per_leg": (2 * mu - 3) / 3, "n": n,
            "n_players": k, "E[W]_table": mu * k}


def paired(X, Y):
    """Paired difference X - Y on common games: mean, 95% CI and t statistic.
    (n, k) inputs (one column per seat) are averaged over the seats of each game first."""
    D = _per_game(X) - _per_game(Y)
    se = D.std(ddof=1) / np.sqrt(len(D))
    return {"mean": D.mean(), "ci95": (D.mean() - 1.96 * se, D.mean() + 1.96 * se),
            "t": D.mean() / se if se > 0 else np.inf, "sd": D.std(ddof=1)}


def pair_terms(dl, pl, goal="legs", bins=GAME_BINS):
    """All-pairs (U-statistic) estimate of E[W] and its per-game influence terms.

    Instead of scoring each dealer hand only against the players of its own game,
    every dealer hand of the sample is scored against every player hand:
        U = mean_{g, h} sum_i 1[dl_g,i >= pl_h,i] = mean_g S_g = mean_h T_h,
    S_g = sum_i P(player leg i <= dl_g,i), T_h = sum_i P(dealer leg i >= pl_h,i).
    That averages out most of the luck of the pairing, so differences between rules
    need far fewer games. It ignores card removal (the pairs do not share a shoe),
    a bias of ~0.0003 legs that is almost the same for similar rules and cancels in
    a paired difference; final scores still use the real games.
    Returns (U, phi (n,)): phi_g = (S_g - U) + mean over game g's seats of (T_h - U),
    so var(U) ~ var(phi) / n (Hoeffding projection, clustered by game).
    goal="game" scores 1[W >= 2] instead of W: S_g = P(dealer hand g wins the game vs a
    random player hand), T_h = 1 - P(player hand h wins it vs a random dealer hand), both
    from tdp.goal.GameValue (binned joint law, `bins` per leg)."""
    pl = np.asarray(pl)
    seats = pl if pl.ndim == 3 else pl[:, None, :]
    P = seats.reshape(-1, 3)
    if check_goal(goal) == "game":
        S = dealer_value(P, "game", bins)(dl)
        T = (1 - player_value(dl, "game", bins)(P)).reshape(len(dl), -1).mean(axis=1)
        U = S.mean()
        return U, (S - U) + (T - U)
    F_pl = cdf_le(P)                                  # P(player leg <= x)
    S = F_pl[0][dl[:, 0]] + F_pl[1][dl[:, 1]] + F_pl[2][dl[:, 2]]
    G_dl = 1 - cdf_lt(dl)                             # P(dealer leg >= x)
    T = (G_dl[0][P[:, 0]] + G_dl[1][P[:, 1]] + G_dl[2][P[:, 2]]).reshape(len(dl), -1).mean(axis=1)
    U = S.mean()
    return U, (S - U) + (T - U)


def paired_pairs(dl_a, pl_a, dl_b, pl_b, goal="legs", bins=GAME_BINS):
    """Paired difference of the all-pairs estimates (pair_terms) of two rules on the
    same games: same keys as paired()."""
    Ua, pa = pair_terms(dl_a, pl_a, goal, bins)
    Ub, pb = pair_terms(dl_b, pl_b, goal, bins)
    d, sd = Ua - Ub, (pa - pb).std(ddof=1)
    se = sd / np.sqrt(len(pa))
    return {"mean": d, "ci95": (d - 1.96 * se, d + 1.96 * se), "t": d / se if se > 0 else np.inf, "sd": sd}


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


def score(house_way, n_games=100_000, n_cdf=1_000_000, seed=7, workers=1, F_bench=None, F_dealer_eq=None,
          log=print, n_players=1, goal="game", player_goal="legs", game_bins=GAME_BINS):
    """Final performance run: the House Way against skilled players who know it.

    Each player best-responds (for player_goal, tdp.goal) to the House Way's levels on
    n_cdf separate hands, so no game is used both to fit the player and to score. Each
    game deals the dealer and n_players players (1..5) 13 cards each from one shuffled
    104-card shoe; every player plays the dealer separately, and a leg is the dealer's
    when it is at least as strong (ties go to the dealer).
    W is (n_games, n_players); the summary is per player (see summarize), with the
    dealer's goal P(W >= 2) and E[W]; regret is measured on `goal`.

    Optional: F_dealer_eq adds the equilibrium player (secondary opponent) and
    F_bench the benchmark dealer BestResponse(F_bench) against its own best response.
    """
    check_goal(goal)
    rng = np.random.default_rng(seed)
    log(f"House Way levels on {n_cdf:,} hands (what the players respond to) ...")
    V = player_value(apply_rule(house_way, deal(rng, n_cdf)[:, 0], workers), player_goal, game_bins)
    dealer_hands, player_hands = deal_table(rng, n_games, n_players)
    log(f"dealing {n_games:,} games, {n_players} player(s) each; House Way on the dealer hands ...")
    out = apply_rule(_WithRuleUsed(house_way), dealer_hands, workers)
    dl, which = out[:, :3], out[:, 3]
    log(f"Pareto fronts of the {n_games * n_players:,} player hands; best response for {player_goal} ...")
    front = player_fronts(player_hands, workers)
    pl = seat_response(front, V, n_players)                  # (n, k, 3)
    won = dl[:, None, :] >= pl                               # (n, k, 3): dealer wins leg i against seat j
    W = won.sum(axis=2)
    leg_game = won.mean(axis=1)                              # (n, 3) share of seats the dealer beats, per leg
    p_leg = leg_game.mean(axis=0)
    # per-game CLT; with one seat this is exactly the binomial sqrt(p(1 - p) / n)
    half = 1.96 * leg_game.std(axis=0) / np.sqrt(n_games)
    pl_flat = pl.reshape(-1, 3)
    res = {"summary": summarize(W), "W": W, "n_players": n_players, "goal": goal, "player_goal": player_goal,
           "leg_win_rate": p_leg, "leg_ci95": np.stack([p_leg - half, p_leg + half], axis=1),
           "legal_dealer": _legal(dl).mean(), "legal_player": _legal(pl_flat).mean(),
           "rule_share": np.bincount(which, minlength=len(house_way.exceptions) + 1) / n_games,
           # E[W] and P(W >= 2) if the hands were independent; the gap is the card-removal effect
           "separable_prediction": separable_value(dl, cdf_le(pl_flat)),
           "game_prediction": float(dealer_value(pl_flat, "game", game_bins)(dl).mean())}
    if F_dealer_eq is not None:
        res["equilibrium"] = summarize(legs_won(dl, seat_response(front, F_dealer_eq, n_players)))
    if F_bench is not None:
        log("benchmark: optimal dealer vs its own best response ...")
        opt = BestResponse(F_bench)
        V_opt = player_value(apply_rule(opt, deal(rng, n_cdf)[:, 0], workers), player_goal, game_bins)
        W_opt = legs_won(apply_rule(opt, dealer_hands, workers), seat_response(front, V_opt, n_players))
        res["optimal"] = summarize(W_opt)
        res["regret"] = paired(outcome(W_opt, goal), outcome(W, goal))
    return res
