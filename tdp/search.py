"""Stepwise search for exceptions (Step 2), all against a player who
best-responds to the House Way.

Each round:
  1. the player best-responds to the current rule (per-leg CDFs of the rule on a
     fixed pool of dealer hands, then a cached Pareto-front best response);
  2. candidate changes are screened against *that* player:
       add    - every action at every slot of the exception list (first match
                wins, so an exception put first can override the ones below it);
                a shallow weighted decision tree picks the sub-group where it helps;
       refit  - an existing exception's condition re-fitted by the tree (backfitting);
       drop   - an existing exception removed;
       swap   - an existing exception replaced by another action at any slot (exchange
                move: lets a full list trade a weak exception for a better one);
  3. the candidates are played head-to-head against a player who has re-computed
     his best response to the new rule (screening alone can be badly optimistic),
     and the best one is kept only if the paired t-test beats a
     Bonferroni-corrected threshold.
The screening player is therefore re-fitted after every kept change.

The optional benchmark is the dealer's best response to the equilibrium player of
Step 1 (F_bench), played against its own best response.

Progress is checkpointed (cached greedy levels, the benchmark and every kept
exception), so an interrupted run resumes after the last completed step. The
player's Pareto fronts are rebuilt on resume (they are too large to pickle).
"""
import hashlib
import os
import pickle
import time
from statistics import NormalDist

import numpy as np

from .arrange import choose, objective
from .cards import deal, rank_of, suit_of
from .evaluate import paired, summarize
from .fronts import Fronts
from .rules import FEATURES, Cond, Constraint, Exception_, HouseWay, features
from .sim import BestResponse, apply_rule, cdf_le, cdf_lt, greedy
from .strength import FLUSH, HIGH, PAIR, STRAIGHT, TWO_PAIR

# (name, base condition, constraint, leg priority order)
ACTIONS = [
    ("Pair to Leg 1", [("base_l1_cat", "==", HIGH)], Constraint(min_cat={1: PAIR}), (3, 2, 1)),
    ("Leg 3 cheap, Leg 2 strong", [("base_l3_cat", ">=", STRAIGHT)], Constraint(best_l3_cat=True), (2, 1, 3)),
    ("Leg 3 cheap, pair to Leg 1", [("base_l1_cat", "==", HIGH)],
     Constraint(min_cat={1: PAIR}, best_l3_cat=True), (2, 1, 3)),
    ("Two pair to Leg 2, pair to Leg 1", [("base_l1_cat", "==", HIGH), ("base_l2_cat", "<=", PAIR)],
     Constraint(min_cat={1: PAIR, 2: TWO_PAIR}), (3, 2, 1)),
    # measured in 02d_action_ceiling (placed first): +0.032 and +0.018 legs/hand vs the adapted player
    ("Leg 3 cheap, straight or better to Leg 2", [("base_l3_cat", ">=", STRAIGHT)],
     Constraint(min_cat={2: STRAIGHT}, best_l3_cat=True), (2, 1, 3)),
    ("Leg 3 cheap, keep two pair in Leg 2", [("base_l1_cat", "==", HIGH), ("base_l2_cat", ">=", TWO_PAIR)],
     Constraint(min_cat={2: TWO_PAIR}, best_l3_cat=True), (2, 1, 3)),
    # generated and validated in archive/actions_generation (step 2e): the 4 new exceptions of its candidate rule.
    # No base condition: the base-condition step found no category range worth cutting; the tree sets it.
    ("Two pair+ in Leg 2, flush+ in Leg 3, Leg 1 strong", [],
     Constraint(min_cat={2: TWO_PAIR, 3: FLUSH}), (1, 2, 3)),
    ("Straight+ in Leg 2, Leg 1 strong", [], Constraint(min_cat={2: STRAIGHT}), (1, 3, 2)),
    ("Leg 3 keeps its type, Leg 1 strong", [], Constraint(best_l3_cat=True), (1, 2, 3)),
    ("Leg 1 strong, then Leg 3", [], Constraint(), (1, 3, 2)),
]
POSITIONS = ("all", "ends", "last")   # slots an exception may be added at


class Alt:
    """Picklable worker: arrangement under one exception's action (-1 rows if impossible)."""

    def __init__(self, exc):
        self.exc = exc

    def __call__(self, ranks, suits):
        idx, lv = choose(ranks, suits, allowed=self.exc.constraint, order=self.exc.order)
        lv[idx < 0] = -1
        return lv


class HandPool:
    """Fixed hands with cached greedy levels, features and per-exception alternatives,
    so a rule = greedy + exceptions is re-applied without re-solving every hand."""

    def __init__(self, hands, workers=1, greedy_levels=None):
        self.hands, self.workers = hands, workers
        self.greedy = apply_rule(greedy, hands, workers) if greedy_levels is None else greedy_levels
        self.X = features(rank_of(hands), suit_of(hands), self.greedy)
        self._alt = {}

    def alt(self, exc):
        """Levels under exc's action where exc's condition holds, -1 elsewhere or where
        the action is impossible. Cached per action (constraint, order), not per
        condition: the many conditions the trees try only arrange the hands not seen yet."""
        key = (str(exc.constraint), exc.order)
        lv = self._alt.get(key)
        if lv is None:
            lv = self._alt[key] = np.full_like(self.greedy, -2)   # -2 = not computed yet
        m = exc.cond(self.X)
        todo = m & (lv[:, 0] == -2)
        if todo.any():
            lv[todo] = apply_rule(Alt(exc), self.hands[todo], self.workers)
        out = np.full_like(self.greedy, -1)
        out[m] = lv[m]
        return out

    def apply(self, exceptions):
        """Levels under HouseWay(exceptions) (same first-match semantics) and the matched mask."""
        lv = self.greedy.copy()
        done = np.zeros(len(lv), dtype=bool)
        for e in exceptions:
            alt = self.alt(e)
            m = e.cond(self.X) & ~done & (alt[:, 0] >= 0)
            lv[m] = alt[m]
            done |= m
        return lv, done


def _leaf_paths(tree):
    """{leaf id: [(feature name, op, value), ...]} with integer thresholds."""
    t = tree.tree_
    paths, stack = {}, [(0, [])]
    while stack:
        node, path = stack.pop()
        if t.children_left[node] == -1:
            paths[node] = path
            continue
        f, thr = FEATURES[t.feature[node]], int(np.floor(t.threshold[node]))
        stack.append((t.children_left[node], path + [(f, "<=", thr)]))
        stack.append((t.children_right[node], path + [(f, ">=", thr + 1)]))
    return paths


def refine(pool, F_screen, current, name, base_tests, constraint, order, max_depth=2, min_leaf=300, pos=None):
    """Best sub-group for one action inserted at index pos of the exception list
    (None = last), against the screening player's win table F_screen = P(player leg <= x).
    It reaches the hands no earlier exception claims, including hands of the later ones.
    Returns (exception, gain per hand) or None."""
    from sklearn.tree import DecisionTreeClassifier

    pos = len(current) if pos is None else pos
    probe = Exception_(name, Cond(*base_tests), constraint, order)
    cur = pool.apply(current)[0]
    claimed = pool.apply(current[:pos])[1]
    alt = pool.alt(probe)
    m = probe.cond(pool.X) & ~claimed & (alt[:, 0] >= 0)
    if m.sum() < 2 * min_leaf:
        return None
    gain = objective(alt[m], F_screen) - objective(cur[m], F_screen)
    X = pool.X[m]
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_leaf)
    tree.fit(X, gain > 0, sample_weight=np.abs(gain) + 1e-12)
    leaf = tree.apply(X)
    paths = _leaf_paths(tree)
    options = [(gain.sum(), [])] + [(gain[leaf == k].sum(), p) for k, p in paths.items()]
    total, path = max(options, key=lambda o: o[0])
    if total <= 0:
        return None
    return Exception_(name, Cond(*base_tests, *path), constraint, order), total / len(pool.hands)


def _load_checkpoint(path, key, log):
    if not path or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        state = pickle.load(f)
    if state.get("key") != key:
        log(f"checkpoint {path} is from different inputs (benchmark or sizes/seed); starting fresh")
        return None
    return state


def _save_checkpoint(path, state):
    if path:
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)  # atomic: a crash mid-write keeps the previous checkpoint


def _slots(n, positions):
    """Indices an exception may be inserted at in a list of n exceptions."""
    if positions == "last":
        return [n]
    if positions == "ends":
        return sorted({0, n})
    return list(range(n + 1))


def _candidates(disc, F_screen, current, max_exceptions, positions, backfit, max_depth, min_leaf, swap=False):
    """[(new exception list, change, screening gain per hand)] with a positive screening gain.
    swap: also try replacing each kept exception by any action at any slot (an exchange move,
    so a full list can still trade a weak exception for a better one; the tree sets the condition)."""
    actions = {a[0]: a for a in ACTIONS}
    out = []
    if len(current) < max_exceptions:
        for a in ACTIONS:
            for pos in _slots(len(current), positions):
                r = refine(disc, F_screen, current, *a, max_depth=max_depth, min_leaf=min_leaf, pos=pos)
                if r:
                    out.append((current[:pos] + [r[0]] + current[pos:], f"add {a[0]} at #{pos + 1}"))
    if backfit:
        for j, old in enumerate(current):
            rest = current[:j] + current[j + 1:]
            out.append((rest, f"drop #{j + 1} {old.name}"))
            if old.name in actions:
                r = refine(disc, F_screen, rest, *actions[old.name], max_depth=max_depth, min_leaf=min_leaf, pos=j)
                if r and str(r[0]) != str(old):
                    out.append((rest[:j] + [r[0]] + rest[j:], f"refit #{j + 1} {old.name}"))
    if swap:
        for j, old in enumerate(current):
            rest = current[:j] + current[j + 1:]
            for a in ACTIONS:
                for pos in _slots(len(rest), positions):
                    if a[0] == old.name and pos == j:
                        continue                       # same action, same slot: that is a refit
                    r = refine(disc, F_screen, rest, *a, max_depth=max_depth, min_leaf=min_leaf, pos=pos)
                    if r:
                        out.append((rest[:pos] + [r[0]] + rest[pos:],
                                    f"swap #{j + 1} {old.name} -> {a[0]} at #{pos + 1}"))
    seen, unique = {str(current)}, []
    for new, change in out:                            # different moves can build the same list
        if str(new) not in seen:
            seen.add(str(new))
            unique.append((new, change))
    base = objective(disc.apply(current)[0], F_screen).sum()
    scored = [(new, change, (objective(disc.apply(new)[0], F_screen).sum() - base) / len(disc.hands))
              for new, change in unique]
    return [c for c in scored if c[2] > 0]


def search(n_games=500_000, n_cdf=100_000, n_disc=200_000, max_exceptions=5, top_k=None,
           alpha=0.05, seed=2, workers=1, log=print, checkpoint=None, resume=True, on_keep=None,
           F_bench=None, max_depth=2, min_leaf=300, positions="all", backfit=True, swap=True, max_steps=None):
    """on_keep(exceptions) is called every time a change is kept (e.g. to save the rule).
    F_bench (Step 1's F_player_le) adds the benchmark; without it there is no regret curve.
    top_k: head-to-head only the top_k candidates by screening gain (None = all of them).
    positions: slots an exception may be added at ("all", "ends" = first or last, "last").
    backfit: also try re-fitting or dropping each kept exception every round.
    swap: also try replacing each kept exception by another action (exchange search for the best set).
    max_steps: cap on kept changes (default 3 * max_exceptions)."""
    if positions not in POSITIONS:
        raise ValueError(f"positions must be one of {POSITIONS}")
    max_steps = 3 * max_exceptions if max_steps is None else max_steps
    bench_key = None if F_bench is None else hashlib.sha1(np.ascontiguousarray(F_bench).tobytes()).hexdigest()
    key = ("br-screen-v3", bench_key, n_games, n_cdf, n_disc, seed, max_depth, min_leaf, positions, backfit, swap,
           tuple(a[0] for a in ACTIONS), tuple(FEATURES))
    state = _load_checkpoint(checkpoint, key, log) if resume else None
    cached = state["greedy"] if state else {}

    rng = np.random.default_rng(seed)
    log("building hand pools ..." if not state else "resuming from checkpoint; rebuilding hand pools from cache ...")
    disc = HandPool(deal(rng, n_disc)[:, 0], workers, cached.get("disc"))       # screening
    cdfp = HandPool(deal(rng, n_cdf)[:, 0], workers, cached.get("cdfp"))        # rule CDFs for the adapted player
    games = deal(rng, n_games, 2)
    dealer = HandPool(games[:, 0], workers, cached.get("dealer"))
    player_hands = games[:, 1]
    t0 = time.time()
    log(f"building Pareto fronts of {n_games:,} player hands ...")
    front = Fronts.build(player_hands, workers)
    log(f"  done in {time.time() - t0:.0f}s, {front.counts.mean():.1f} points per hand")

    def play(exceptions):
        """W per game: dealer uses greedy + exceptions, player best-responds to that rule."""
        F = cdf_lt(cdfp.apply(exceptions)[0])
        pl = front.best_response(F)
        return (dealer.apply(exceptions)[0] >= pl).sum(axis=1), pl

    if state:
        W_opt, dl_opt, pl_opt = state["bench"]
        history = state["history"]
        log(f"resumed at m={history[-1]['m']}: E[W]={history[-1]['W'].mean():.4f}")
    else:
        W_opt = dl_opt = pl_opt = None
        if F_bench is not None:
            log("benchmark: optimal rule vs its own best response ...")
            opt = BestResponse(F_bench)
            F_opt = cdf_lt(apply_rule(opt, cdfp.hands, workers))
            dl_opt = apply_rule(opt, dealer.hands, workers)
            pl_opt = front.best_response(F_opt)
            W_opt = (dl_opt >= pl_opt).sum(axis=1)
            log(f"optimal: E[W]={W_opt.mean():.4f}")
        W0, pl0 = play([])
        history = [{"step": 0, "m": 0, "exceptions": [], "W": W0, "pl": pl0, "test": None, "change": "greedy"}]
        log(f"step 0 greedy: E[W]={W0.mean():.4f}")
        state = {"key": key, "greedy": {"disc": disc.greedy, "cdfp": cdfp.greedy, "dealer": dealer.greedy},
                 "bench": (W_opt, dl_opt, pl_opt), "history": history, "done": False}
        _save_checkpoint(checkpoint, state)

    current, W_cur = list(history[-1]["exceptions"]), history[-1]["W"]
    while not state["done"] and len(history) - 1 < max_steps:
        F_screen = cdf_le(history[-1]["pl"])  # the player who best-responds to the current rule
        cands = _candidates(disc, F_screen, current, max_exceptions, positions, backfit, max_depth, min_leaf, swap)
        cands = sorted(cands, key=lambda c: -c[2])[:top_k]
        if not cands:
            log("no candidate with positive gain; stop")
            break
        z_crit = NormalDist().inv_cdf(1 - alpha / (2 * len(cands)))
        log(f"step {len(history)}: {len(cands)} candidates vs the adapted player (Bonferroni z > {z_crit:.2f})")
        trials = []
        for new, change, screen in cands:
            W, pl = play(new)
            test = paired(W, W_cur)
            log(f"  {change}: screen {screen:+.4f}, vs adapted player dV={test['mean']:+.4f} t={test['t']:.1f}")
            trials.append((new, change, W, pl, test))
        new, change, W, pl, test = max(trials, key=lambda tr: tr[4]["mean"])
        if test["t"] <= z_crit:
            log(f"best candidate not significant (t={test['t']:.2f} <= {z_crit:.2f}); stop")
            break
        current, W_cur = list(new), W
        history.append({"step": len(history), "m": len(current), "exceptions": list(current), "W": W, "pl": pl,
                        "test": test, "change": change})
        log(f"step {history[-1]['step']} keep: {change}  E[W]={W.mean():.4f}\n"
            + "\n".join(f"      {i + 1}. {e}" for i, e in enumerate(current)))
        _save_checkpoint(checkpoint, state)
        if on_keep:
            on_keep(current)
    state["done"] = True
    _save_checkpoint(checkpoint, state)
    return {"history": history, "W_opt": W_opt, "dl_opt": dl_opt, "pl_opt": pl_opt,
            "dealer": dealer, "front": front}


def report(res, F_dealer_eq=None, log=print):
    """Regret curve and head-to-head tables; returns {"rule", "curve", "head_to_head"}."""
    hist, W_opt = res["history"], res["W_opt"]
    dealer, front = res["dealer"], res["front"]

    log("\n== Regret curve (each rule vs a player who best-responds to it)")
    log(f"{'step':>4} {'m':>2} {'E[W]':>7} {'95% CI':>17} {'r_m':>7} {'dV':>8} {'t':>6}  change")
    curve = []
    for h in hist:
        s = summarize(h["W"])
        r = paired(W_opt, h["W"])["mean"] if W_opt is not None else np.nan
        dv, t = (h["test"]["mean"], h["test"]["t"]) if h["test"] else (np.nan, np.nan)
        change = h.get("change", h["exceptions"][-1].name if h["exceptions"] else "greedy")
        step = h.get("step", h["m"])
        curve.append({"step": step, "m": h["m"], "E[W]": s["E[W]"], "ci_lo": s["ci95"][0], "ci_hi": s["ci95"][1],
                      "regret_vs_optimal": r, "dV": dv, "t": t, "change": change})
        log(f"{step:>4} {h['m']:>2} {s['E[W]']:7.4f} ({s['ci95'][0]:.4f},{s['ci95'][1]:.4f}) {r:7.4f} {dv:+8.4f} "
            f"{t:6.1f}  {change}")

    final = hist[-1]
    rows = {"greedy (m=0)": (dealer.apply([])[0], hist[0]["pl"]),
            f"submitted (m={final['m']})": (dealer.apply(final["exceptions"])[0], final["pl"])}
    if W_opt is not None:
        rows["optimal"] = (res["dl_opt"], res["pl_opt"])
    eq_pl = front.best_response(F_dealer_eq) if F_dealer_eq is not None else None
    log(f"\n== Head-to-head, {len(hist[0]['W']):,} games from the 104-card shoe")
    h2h = []
    for name, (dl, own_pl) in rows.items():
        for opp, pl in [("best response", own_pl), ("equilibrium", eq_pl)]:
            if pl is None:
                continue
            s = summarize((dl >= pl).sum(axis=1))
            h2h.append({"dealer": name, "player": opp, "E[W]": s["E[W]"], "ci_lo": s["ci95"][0],
                        "ci_hi": s["ci95"][1], **{f"P(W={k})": s["P(W=k)"][k] for k in range(4)},
                        "edge_per_leg": s["house_edge_per_leg"]})
            log(f"{name:>15} vs {opp:<13} E[W]={s['E[W]']:.4f} CI=({s['ci95'][0]:.4f},{s['ci95'][1]:.4f}) "
                f"P(W=0..3)={np.round(s['P(W=k)'], 4)} edge/leg={s['house_edge_per_leg']:+.4f}")

    rule = HouseWay(final["exceptions"])
    log("\n== Submitted House Way")
    log(rule.describe())
    return {"rule": rule, "curve": curve, "head_to_head": h2h}
