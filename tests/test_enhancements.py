import pickle

import numpy as np
import pytest

from tdp import fronts as fronts_mod
from tdp.cards import deal, deal_table, rank_of, suit_of
from tdp.checks import seat_effect
from tdp.evaluate import pair_terms, paired_pairs, player_fronts, seat_response
from tdp.fronts import Fronts
from tdp.rules import FEATURES, Cond, Exception_, GenConstraint, HouseWay, features, two_full_houses
from tdp.sim import greedy
from tdp.strength import LEVEL_CAT, LEVEL_K1, N_LEVELS, PAIR


def _F(seed=0):
    """A random non-decreasing win table (3, L)."""
    return np.sort(np.random.default_rng(seed).random((3, N_LEVELS)), axis=1)


def test_fronts_disk_cache_round_trip(tmp_path):
    hands = deal(np.random.default_rng(41), 30)[:, 0]
    a = Fronts.build(hands, cache=str(tmp_path))
    assert len(list(tmp_path.glob("fronts_*.npz"))) == 1
    b = Fronts.build(hands, cache=str(tmp_path))                   # loaded, not rebuilt
    assert np.array_equal(a.levels, b.levels) and np.array_equal(a.counts, b.counts)
    other = Fronts.build(deal(np.random.default_rng(42), 30)[:, 0], cache=str(tmp_path))
    assert len(list(tmp_path.glob("fronts_*.npz"))) == 2 and len(other) == 30


@pytest.mark.skipif(not fronts_mod.HAVE_NUMBA, reason="numba not installed")
def test_numba_best_response_matches_numpy(monkeypatch):
    f = Fronts.build(deal(np.random.default_rng(43), 200)[:, 0])
    for seed in range(3):
        F = _F(seed)
        monkeypatch.setattr(fronts_mod, "USE_NUMBA", True)
        fast = f.best_response(F)
        monkeypatch.setattr(fronts_mod, "USE_NUMBA", False)
        assert np.array_equal(fast, f.best_response(F))
    F = np.zeros((3, N_LEVELS))                                     # all ties: the tie-break decides
    monkeypatch.setattr(fronts_mod, "USE_NUMBA", True)
    fast = f.best_response(F)
    monkeypatch.setattr(fronts_mod, "USE_NUMBA", False)
    assert np.array_equal(fast, f.best_response(F))


def test_seat_hands_do_not_depend_on_table_size():
    _, p2 = deal_table(np.random.default_rng(44), 40, 2)
    _, p5 = deal_table(np.random.default_rng(44), 40, 5)
    assert np.array_equal(p2, p5[:, :2])          # so cached seat fronts are shared across N_PLAYERS


def test_seat_fronts_match_flat_fronts():
    _, ph = deal_table(np.random.default_rng(45), 50, 3)
    F = _F(1)
    by_seat = seat_response(player_fronts(ph), F, 3)
    flat = Fronts.build(ph.reshape(-1, 13)).best_response(F).reshape(50, 3, 3)
    assert by_seat.shape == (50, 3, 3) and np.array_equal(by_seat, flat)
    with pytest.raises(ValueError):
        seat_response(player_fronts(ph), F, 2)


def test_pair_terms_is_the_all_pairs_mean():
    rng = np.random.default_rng(46)
    dl = np.sort(rng.integers(0, N_LEVELS, (40, 3)), axis=1)
    pl = np.sort(rng.integers(0, N_LEVELS, (40, 2, 3)), axis=2)
    U, phi = pair_terms(dl, pl)
    P = pl.reshape(-1, 3)
    brute = (dl[:, None, :] >= P[None, :, :]).sum(axis=2).mean()
    assert np.isclose(U, brute) and phi.shape == (40,) and np.isclose(phi.mean(), 0)
    dl2 = np.minimum(dl + 50, N_LEVELS - 1)
    d = paired_pairs(dl2, pl, dl, pl)
    assert np.isclose(d["mean"], pair_terms(dl2, pl)[0] - U) and d["mean"] > 0


def test_pair_primitive_and_old_pickles():
    c = GenConstraint(l1_min_pair=9)
    hands = deal(np.random.default_rng(49), 200)[:, 0]
    rule = HouseWay([Exception_("p9", Cond(), c, (1, 2, 3))])
    lv = rule(rank_of(hands), suit_of(hands))
    got = (LEVEL_CAT[lv[:, 0]] > PAIR) | ((LEVEL_CAT[lv[:, 0]] == PAIR) & (LEVEL_K1[lv[:, 0]] >= 9))
    used = rule.arrange(rank_of(hands), suit_of(hands))[2] == 1
    assert used.any() and got[used].all()
    old = GenConstraint(l1_min_top=13)
    del old.__dict__["l1_min_pair"]                      # what a pickle from before the field looks like
    back = pickle.loads(pickle.dumps(old))
    assert back.l1_min_pair is None and "pair of" not in str(back)


def test_new_features_have_names_and_values():
    hands = deal(np.random.default_rng(50), 20)[:, 0]
    r, s = rank_of(hands), suit_of(hands)
    X = features(r, s, greedy(r, s))
    assert X.shape == (20, len(FEATURES))
    singles = X[:, FEATURES.index("n_singles")]
    pairs, trips = X[:, FEATURES.index("n_pairs")], X[:, FEATURES.index("n_trips")]
    assert (singles + 2 * pairs + 3 * trips <= 13).all()
    assert (X[:, FEATURES.index("second_suit")] <= X[:, FEATURES.index("max_suit")]).all()


def test_seat_effect_runs():
    rows = seat_effect(HouseWay([two_full_houses(12)]), n_games=60, n_cdf=100, seed=1, n_players=3,
                       log=lambda *a: None)
    assert all(0 <= r["P(W>=2)"] <= 1 for r in rows)
    assert [r["seat"] for r in rows] == [1, 2, 3, "table"] and rows[0]["minus_seat_1"] == 0


@pytest.mark.parametrize("goal,player_goal", [("game", "legs"), ("game", "game"), ("legs", "legs")])
def test_search_with_pairs_estimator_and_penalties(goal, player_goal):
    from tdp import dsl
    from tdp.search import report, search
    acts = [a for a in dsl.targets() if a.complexity <= 2][::6]
    res = search(n_games=150, n_cdf=200, n_disc=1000, max_exceptions=1, top_k=2, seed=0, log=lambda *a: None,
                 n_players=2, actions=acts, estimator="pairs", min_gain=1e-4, test_penalty=1e-4,
                 complexity_penalty=1e-4, max_tests=3, min_leaf=30, refine_top=1, goal=goal, player_goal=player_goal)
    assert res["history"][0]["W"].shape == (150, 2) and res["goal"] == goal
    for h in res["history"][1:]:
        assert np.isfinite(h["test"]["t"])
    out = report(res, log=lambda *a: None)
    assert "P(W>=2)" in out["curve"][0]
    with pytest.raises(ValueError):
        search(n_games=10, estimator="nope", log=lambda *a: None)
    with pytest.raises(ValueError):
        search(n_games=10, goal="nope", log=lambda *a: None)
