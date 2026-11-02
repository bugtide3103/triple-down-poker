"""Stepwise search for the House Way (Step 2): greedy + exceptions drawn from the whole
DSL (tdp/dsl.py), against players who best-respond to the House Way.

Goals (tdp/goal.py): the dealer plays for `goal` ("game" = P(W >= 2), the default, or
"legs" = E[W]); every player best-responds for `player_goal` ("legs", as in the brief,
or "game" = P(the player wins >= 2 legs)).

Each round:
  1. the players best-respond to the current rule (the rule's levels on a fixed pool of
     dealer hands, then a cached Pareto-front best response);
  2. screening against *those* players, on a pool of dealer hands with cached fronts:
       conditions on all actions - for every coarse target of the DSL (targets(): leg
                categories (c1, c2, c3) x Leg 3 flag x order) and every slot of the
                exception list (first match wins), the best condition with at most
                max_tests feature tests, found exactly by tdp.conditions;
       most efficient actions - the refine_top best (score = screening gain - test and
                complexity penalties) climb the full threshold grid (dsl.neighbors:
                any (category, rank) floor per leg, Leg 3 flag, order), re-searching the
                condition at every step, until no neighbour scores higher;
       refit  - an existing exception's condition searched again (backfitting);
       drop   - an existing exception removed;
  3. the top_k distinct candidates are played head-to-head against players who have
     re-computed their best response to the new rule (screening alone can be badly
     optimistic); the best one is kept only if the paired t-test on the dealer's goal
     beats a Bonferroni-corrected threshold.

The optional benchmark is the dealer's best response to the equilibrium player of
Step 1 (F_bench, a legs table), played against its own best response.

Progress is checkpointed (the benchmark and every kept change), so an interrupted run
resumes after the last completed step; the fronts come back from the fronts cache.
"""
import hashlib
import os
import pickle
import time
from statistics import NormalDist

import numpy as np

from . import dsl
from .cards import deal, deal_table
from .conditions import best_conditions, extend_condition
from .engine import FrontPool
from .evaluate import legs_won, paired, paired_pairs, player_fronts, seat_response, summarize
from .goal import GAME_BINS, check_goal, dealer_value, outcome, player_value
from .rules import FEATURES, Cond, HouseWay

POSITIONS = ("all", "ends", "last")   # slots an exception may be added at


def _slots(n, positions):
    """Indices an exception may be inserted at in a list of n exceptions."""
    if positions == "last":
        return [n]
    if positions == "ends":
        return sorted({0, n})
    return list(range(n + 1))


def _load_checkpoint(path, key, log):
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        state = pickle.load(f)
    if state.get("key") != key:
        log(f"checkpoint {path} is from different inputs (benchmark, sizes, goals or DSL); starting fresh")
        return None
    return state


def _save_checkpoint(path, state):
    if path:
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)  # atomic: a crash mid-write keeps the previous checkpoint


class Screen:
    """The current rule on the screening pool against a fixed dealer value (the players'
    responses): levels, rule used per hand and value per hand."""

    def __init__(self, pool, value, exceptions):
        self.pool, self.value, self.exceptions = pool, value, list(exceptions)
        self.cur, self.which = pool.apply(self.exceptions)
        self.v = value(self.cur)

    def gains(self, action):
        """(hands the action changes, their gain) against the current rule."""
        alt = self.pool.action(action.constraint, action.order, cache=False)
        idx = np.flatnonzero((alt[:, 0] >= 0) & (alt != self.cur).any(axis=1))
        return idx, self.value(alt[idx]) - self.v[idx]

    def delta(self, exceptions):
        """Exact screening gain per hand of another exception list."""
        return float((self.value(self.pool.apply(exceptions)[0]) - self.v).sum() / len(self.pool))


def condition_search(screen, action, slots, max_tests=2, min_leaf=300, test_penalty=0.0):
    """{pos: (tests, screening gain per hand, score)}: the best condition of `action` at
    every slot (see tdp.conditions); a third test is added greedily if max_tests >= 3."""
    idx, g = screen.gains(action)
    n = len(screen.pool)
    grp = screen.which[idx]
    Xb = screen.pool.Xb[idx]
    res = best_conditions(Xb, g, grp, len(screen.exceptions) + 1, slots, n, min(max_tests, 2), min_leaf,
                          test_penalty)
    if max_tests >= 3:
        for pos, (tests, gain, s) in list(res.items()):
            e = (grp == 0) | (grp > pos)
            res[pos] = extend_condition(Xb[e], g[e], tests, n, min_leaf, test_penalty)
    return res


def _add(current, action, pos, tests):
    exc = action.exception(Cond(*tests))
    return current[:pos] + [exc] + current[pos:], exc


def climb(screen, action, pos, score, max_tests=2, min_leaf=300, test_penalty=0.0, complexity_penalty=0.0,
          max_rounds=4, cat_step=1, min_improve=1e-4):
    """Steepest ascent on the full threshold grid from (action, pos): every neighbour of
    the action (dsl.neighbors) gets its best condition at slot pos; move while some
    neighbour scores at least min_improve higher (a rank floor costs no complexity, so
    without it the climb would chase noise). Returns (action, tests, gain, score, evaluations)."""
    best, best_tests, best_gain, best_score, evals = action, None, None, score, 0
    for _ in range(max_rounds):
        step = None
        for nb in dsl.neighbors(best, cat_step):
            evals += 1
            r = condition_search(screen, nb, [pos], max_tests, min_leaf, test_penalty).get(pos)
            if r is None:
                continue
            s = r[2] - complexity_penalty * nb.complexity
            if s > best_score + min_improve and (step is None or s > step[3]):
                step = (nb, r[0], r[1], s)
        if step is None:
            break
        best, best_tests, best_gain, best_score = step
    return best, best_tests, best_gain, best_score, evals


def _candidates(screen, actions, max_exceptions, positions, backfit, max_tests, min_leaf, test_penalty,
                complexity_penalty, min_gain, refine_top, top_k, log):
    """[(new exception list, change, exact screening gain per hand)], best first, distinct."""
    current = screen.exceptions
    kw = dict(max_tests=max_tests, min_leaf=min_leaf, test_penalty=test_penalty)
    adds = []
    slots = _slots(len(current), positions) if len(current) < max_exceptions else []
    if slots:
        t0 = time.time()
        for a in actions:
            for pos, (tests, gain, s) in condition_search(screen, a, slots, **kw).items():
                if gain >= min_gain:
                    adds.append([s - complexity_penalty * a.complexity, a, pos, tests, gain, ""])
        adds.sort(key=lambda c: -c[0])
        log(f"  conditions on {len(actions)} actions x {len(slots)} slots: {len(adds)} with a gain "
            f"({time.time() - t0:.0f}s)")
        t0, seen, climbed = time.time(), set(), []
        for c in adds:
            if len(climbed) >= refine_top:
                break
            if (c[1].key, c[2]) in seen or not hasattr(c[1].constraint, "floors"):
                continue
            seen.add((c[1].key, c[2]))
            a, tests, gain, s, evals = climb(screen, c[1], c[2], c[0], complexity_penalty=complexity_penalty, **kw)
            if tests is not None:
                climbed.append([s, a, c[2], tests, gain, f" (climbed from {c[1].name})"])
                log(f"  climb #{c[2] + 1} {c[1].name} -> {a.name}: score {c[0]:+.4f} -> {s:+.4f} ({evals} tried)")
        if climbed:
            log(f"  full-threshold climbs: {len(climbed)} improved ({time.time() - t0:.0f}s)")
        adds = sorted(adds + climbed, key=lambda c: -c[0])
    out = []
    for s, a, pos, tests, gain, note in adds:
        new, exc = _add(current, a, pos, tests)
        out.append((new, f"add {a.name} at #{pos + 1}{note}", s))
    if backfit:
        for j, old in enumerate(current):
            rest = current[:j] + current[j + 1:]
            out.append((rest, f"drop #{j + 1} {old.name}", np.inf))
            sub = Screen(screen.pool, screen.value, rest)
            r = condition_search(sub, dsl.Action(old.constraint, old.order), [j], **kw).get(j)
            if r is not None:
                exc = dsl.Action(old.constraint, old.order).exception(Cond(*r[0]), old.name)
                if str(exc) != str(old):
                    out.append((rest[:j] + [exc] + rest[j:], f"refit #{j + 1} {old.name}", np.inf))
    # exact screening gain, distinct resulting rules (on the screening pool), best first
    scored, seen = [], set()
    adds_taken = 0
    for new, change, s in out:
        is_add = change.startswith("add")
        if is_add and top_k is not None and adds_taken >= top_k:
            continue
        lv = screen.pool.apply(new)[0]
        h = hashlib.sha1(lv.tobytes()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        d = float((screen.value(lv) - screen.v).sum() / len(screen.pool))
        if d > 0:
            scored.append((new, change, d))
            adds_taken += is_add
    screen.pool.clear_cache()
    return scored


def default_actions(max_complexity=None):
    """The coarse DSL: every target (c1, c2, c3) x Leg 3 flag x order."""
    return dsl.targets(max_complexity)


def search(n_games=100_000, n_cdf=100_000, n_disc=100_000, max_exceptions=10, top_k=10,
           alpha=0.05, seed=2, workers=1, log=print, checkpoint=None, resume=True, on_keep=None,
           F_bench=None, max_tests=2, min_leaf=300, positions="all", backfit=True, max_steps=None,
           n_players=1, actions=None, estimator="games", min_gain=0.0, test_penalty=0.0,
           complexity_penalty=0.0, refine_top=5, goal="game", player_goal="legs", game_bins=GAME_BINS):
    """on_keep(exceptions) is called every time a change is kept (e.g. to save the rule).
    goal / player_goal: what the dealer / the players play for ("legs" or "game", see tdp.goal).
    n_players: players at the dealer's table (1..5), all dealt from the game's shoe. Every
    one best-responds to the rule; W per game is (n_players,) legs won against each seat,
    and head-to-head tests are paired per game.
    actions: list of dsl.Action searched every round (default: every coarse target).
    max_tests: feature tests per condition (1, 2 exhaustive; 3 = 2 + one greedy).
    refine_top: how many of the best (action, slot) pairs climb the full threshold grid.
    estimator: how a candidate is tested against the current rule on the games:
      "games" - the goal actually reached in each game (exact, noisier);
      "pairs" - every dealer hand vs every player hand (evaluate.paired_pairs): much
                less noise, ignores card removal (cancels in the difference).
    min_gain: drop (action, slot) pairs whose screening gain is below it.
    test_penalty / complexity_penalty: goal units per hand charged per condition test /
    per action primitive, so a longer rule must pay for itself.
    F_bench (Step 1's F_player_le) adds the benchmark; without it there is no regret curve.
    top_k: head-to-head only the top_k additions by score (None = all of them), plus
    every refit/drop.
    positions: slots an exception may be added at ("all", "ends" = first or last, "last").
    backfit: also try re-fitting or dropping each kept exception every round.
    max_steps: cap on kept changes (default 3 * max_exceptions)."""
    if positions not in POSITIONS:
        raise ValueError(f"positions must be one of {POSITIONS}")
    if estimator not in ("games", "pairs"):
        raise ValueError('estimator must be "games" or "pairs"')
    check_goal(goal)
    check_goal(player_goal)
    actions = list(default_actions() if actions is None else actions)
    max_steps = 3 * max_exceptions if max_steps is None else max_steps
    bench_key = None if F_bench is None else hashlib.sha1(np.ascontiguousarray(F_bench).tobytes()).hexdigest()
    dsl_key = hashlib.sha1("|".join(f"{a.key}" for a in actions).encode()).hexdigest()
    key = ("dsl-search-v1", bench_key, n_games, n_cdf, n_disc, seed, max_tests, min_leaf, positions, backfit,
           dsl_key, tuple(FEATURES), n_players, estimator, min_gain, test_penalty, complexity_penalty, refine_top,
           goal, player_goal, game_bins)
    state = _load_checkpoint(checkpoint, key, log) if resume else None

    rng = np.random.default_rng(seed)
    log("building hand pools (Pareto fronts) ..." if not state else
        "resuming from checkpoint; rebuilding hand pools (fronts cache) ...")
    t0 = time.time()
    disc = FrontPool(deal(rng, n_disc)[:, 0], workers)          # screening
    cdfp = FrontPool(deal(rng, n_cdf)[:, 0], workers)           # the rule's levels the players respond to
    dealer_hands, player_hands = deal_table(rng, n_games, n_players)
    dealer = FrontPool(dealer_hands, workers)
    log(f"  dealer pools done in {time.time() - t0:.0f}s; fronts of {n_games * n_players:,} player hands "
        f"({n_players} per game) ...")
    t0 = time.time()
    front = player_fronts(player_hands, workers)
    log(f"  done in {time.time() - t0:.0f}s, {front.counts.mean():.1f} points per hand; "
        f"{len(actions)} actions in the DSL; goal={goal}, player_goal={player_goal}")

    def respond(dl_cdf):
        return seat_response(front, player_value(dl_cdf, player_goal, game_bins), n_players)

    def play(exceptions):
        """W (n_games, n_players): dealer uses greedy + exceptions, every player best-responds to that rule."""
        pl = respond(cdfp.apply(exceptions)[0])
        return legs_won(dealer.apply(exceptions)[0], pl), pl

    def metric(W):
        return outcome(W, goal)

    if state:
        W_opt, dl_opt, pl_opt = state["bench"]
        history = state["history"]
        if state["done"] and (state.get("max_exceptions") != max_exceptions or state.get("max_steps") != max_steps):
            state["done"] = False                              # a higher cap: carry on from the last kept rule
        log(f"resumed at step {history[-1]['step']}, m={history[-1]['m']}: E[W]={history[-1]['W'].mean():.4f} "
            f"P(W>=2)={(history[-1]['W'] >= 2).mean():.4f}")
    else:
        W_opt = dl_opt = pl_opt = None
        if F_bench is not None:
            log("benchmark: optimal rule vs its own best response ...")
            dl_opt = dealer.best_response(F_bench)
            pl_opt = respond(cdfp.best_response(F_bench))
            W_opt = legs_won(dl_opt, pl_opt)
            log(f"optimal: E[W]={W_opt.mean():.4f} P(W>=2)={(W_opt >= 2).mean():.4f}")
        W0, pl0 = play([])
        history = [{"step": 0, "m": 0, "exceptions": [], "W": W0, "pl": pl0, "test": None, "change": "greedy"}]
        log(f"step 0 greedy: E[W]={W0.mean():.4f} P(W>=2)={(W0 >= 2).mean():.4f}")
        state = {"key": key, "bench": (W_opt, dl_opt, pl_opt), "history": history, "done": False}
    state["max_exceptions"], state["max_steps"] = max_exceptions, max_steps
    _save_checkpoint(checkpoint, state)

    current, W_cur = list(history[-1]["exceptions"]), history[-1]["W"]
    while not state["done"] and len(history) - 1 < max_steps:
        t_step = time.time()
        screen = Screen(disc, dealer_value(history[-1]["pl"], goal, game_bins), current)
        cands = _candidates(screen, actions, max_exceptions, positions, backfit, max_tests, min_leaf, test_penalty,
                            complexity_penalty, min_gain, refine_top, top_k, log)
        if not cands:
            log("no candidate with positive gain; stop")
            break
        z_crit = NormalDist().inv_cdf(1 - alpha / (2 * len(cands)))
        log(f"step {len(history)}: {len(cands)} candidates vs the adapted players (Bonferroni z > {z_crit:.2f})")
        trials = []
        dl_cur = dealer.apply(current)[0]
        for new, change, screen_gain in cands:
            W, pl = play(new)
            if estimator == "pairs":
                test = paired_pairs(dealer.apply(new)[0], pl, dl_cur, history[-1]["pl"], goal=goal, bins=game_bins)
            else:
                test = paired(metric(W), metric(W_cur))
            log(f"  {change}: screen {screen_gain:+.4f}, vs adapted players d{goal}={test['mean']:+.4f} "
                f"t={test['t']:.1f}")
            trials.append((new, change, W, pl, test))
        for p in (cdfp, dealer):
            p.clear_cache()
        new, change, W, pl, test = max(trials, key=lambda tr: tr[4]["mean"])
        if test["t"] <= z_crit:
            log(f"best candidate not significant (t={test['t']:.2f} <= {z_crit:.2f}); stop")
            break
        current, W_cur = list(new), W
        history.append({"step": len(history), "m": len(current), "exceptions": list(current), "W": W, "pl": pl,
                        "test": test, "change": change})
        log(f"step {history[-1]['step']} keep: {change}  E[W]={W.mean():.4f} P(W>=2)={(W >= 2).mean():.4f} "
            f"({time.time() - t_step:.0f}s)\n" + "\n".join(f"      {i + 1}. {e}" for i, e in enumerate(current)))
        _save_checkpoint(checkpoint, state)
        if on_keep:
            on_keep(current)
    state["done"] = True
    _save_checkpoint(checkpoint, state)
    return {"history": history, "W_opt": W_opt, "dl_opt": dl_opt, "pl_opt": pl_opt,
            "dealer": dealer, "front": front, "n_players": n_players, "goal": goal, "player_goal": player_goal}


def report(res, F_dealer_eq=None, log=print):
    """Regret curve and head-to-head tables; returns {"rule", "curve", "head_to_head"}."""
    hist, W_opt = res["history"], res["W_opt"]
    dealer, front = res["dealer"], res["front"]
    goal = res.get("goal", "legs")

    log(f"\n== Regret curve (each rule vs players who best-respond to it; goal = {goal})")
    log(f"{'step':>4} {'m':>2} {'E[W]':>7} {'P(W>=2)':>8} {'95% CI of P(W>=2)':>17} {'regret':>7} {'d':>8} {'t':>6}  change")
    curve = []
    for h in hist:
        s = summarize(h["W"])
        r = paired(outcome(W_opt, goal), outcome(h["W"], goal))["mean"] if W_opt is not None else np.nan
        dv, t = (h["test"]["mean"], h["test"]["t"]) if h["test"] else (np.nan, np.nan)
        change = h.get("change", "greedy")
        curve.append({"step": h["step"], "m": h["m"], "E[W]": s["E[W]"], "ci_lo": s["ci95"][0], "ci_hi": s["ci95"][1],
                      "P(W>=2)": s["P(W>=2)"], "p2_ci_lo": s["P(W>=2)_ci95"][0], "p2_ci_hi": s["P(W>=2)_ci95"][1],
                      "regret_vs_optimal": r, "d_goal": dv, "t": t, "change": change})
        log(f"{h['step']:>4} {h['m']:>2} {s['E[W]']:7.4f} {s['P(W>=2)']:8.4f} "
            f"({s['P(W>=2)_ci95'][0]:.4f},{s['P(W>=2)_ci95'][1]:.4f}) {r:7.4f} {dv:+8.4f} {t:6.1f}  {change}")

    final = hist[-1]
    rows = {"greedy (m=0)": (dealer.apply([])[0], hist[0]["pl"]),
            f"submitted (m={final['m']})": (dealer.apply(final["exceptions"])[0], final["pl"])}
    if W_opt is not None:
        rows["optimal"] = (res["dl_opt"], res["pl_opt"])
    k = res.get("n_players", 1)
    eq_pl = seat_response(front, F_dealer_eq, k) if F_dealer_eq is not None else None
    log(f"\n== Head-to-head, {len(hist[0]['W']):,} games from the 104-card shoe, {k} player(s) each (per player)")
    h2h = []
    for name, (dl, own_pl) in rows.items():
        for opp, pl in [("best response", own_pl), ("equilibrium", eq_pl)]:
            if pl is None:
                continue
            s = summarize(legs_won(dl, pl))
            h2h.append({"dealer": name, "player": opp, "P(W>=2)": s["P(W>=2)"], "p2_ci_lo": s["P(W>=2)_ci95"][0],
                        "p2_ci_hi": s["P(W>=2)_ci95"][1], "E[W]": s["E[W]"], "ci_lo": s["ci95"][0],
                        "ci_hi": s["ci95"][1], **{f"P(W={j})": s["P(W=k)"][j] for j in range(4)},
                        "edge_per_leg": s["house_edge_per_leg"]})
            log(f"{name:>15} vs {opp:<13} P(W>=2)={s['P(W>=2)']:.4f} E[W]={s['E[W]']:.4f} "
                f"P(W=0..3)={np.round(s['P(W=k)'], 4)}")

    rule = HouseWay(final["exceptions"])
    log("\n== Submitted House Way")
    log(rule.describe())
    return {"rule": rule, "curve": curve, "head_to_head": h2h}
