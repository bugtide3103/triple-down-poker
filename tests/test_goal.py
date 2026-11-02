import numpy as np
import pytest

from tdp import fronts as fronts_mod
from tdp.arrange import arrangement_levels, subset_levels
from tdp.cards import deal, rank_of, suit_of
from tdp.evaluate import pair_terms, summarize
from tdp.fronts import Fronts
from tdp.goal import GameValue, LegsValue, brute_game, dealer_value, outcome, player_value
from tdp.sim import cdf_le, cdf_lt, greedy
from tdp.strength import N_LEVELS


def _levels(seed, n):
    h = deal(np.random.default_rng(seed), n)[:, 0]
    return greedy(rank_of(h), suit_of(h))


def test_legs_value_is_the_old_cdf_tables():
    opp = _levels(60, 500)
    assert np.allclose(LegsValue(opp, ties_win=True).table(), cdf_le(opp))
    assert np.allclose(LegsValue(opp, ties_win=False).table(), cdf_lt(opp))


@pytest.mark.parametrize("ties_win", [False, True])
def test_game_value_exact_with_one_level_per_bin(ties_win):
    opp, q = _levels(61, 800), _levels(62, 200)
    q = np.vstack([q, np.sort(np.random.default_rng(0).integers(0, N_LEVELS, (200, 3)), axis=1)])
    exact = brute_game(opp, q, ties_win)
    assert np.allclose(GameValue(opp, ties_win, bins=10**6)(q), exact, atol=1e-12)
    approx = GameValue(opp, ties_win, bins=128)(q)
    assert np.abs(approx - exact).max() < 0.01 and np.abs(approx - exact).mean() < 2e-3


def test_game_value_weights_and_numpy_fallback(monkeypatch):
    opp, q = _levels(63, 600), _levels(64, 100)
    w = np.random.default_rng(1).integers(0, 3, len(opp)).astype(float)
    rep = np.repeat(opp, w.astype(int), axis=0)
    assert np.allclose(GameValue(opp, False, weights=w, bins=10**6)(q), brute_game(rep, q, False), atol=1e-12)
    gv = GameValue(opp, True, bins=32)
    fast = gv(q)
    monkeypatch.setattr(fronts_mod, "USE_NUMBA", False)
    assert np.allclose(gv(q), fast, atol=1e-12)


def test_game_best_response_is_the_best_setting():
    hands = deal(np.random.default_rng(65), 25)[:, 0]
    opp = _levels(66, 400)
    V = player_value(opp, "game", bins=10**6)
    br = Fronts.build(hands).best_response(V)
    lv3, lv5 = subset_levels(rank_of(hands), suit_of(hands))
    l1, l2, l3 = arrangement_levels(lv3, lv5)
    for i in range(len(hands)):
        ok = l1[i] <= l2[i]
        allv = V(np.stack([l1[i][ok], l2[i][ok], l3[i][ok]], axis=1))
        assert np.isclose(V(br[i:i + 1])[0], allv.max())


@pytest.mark.skipif(not fronts_mod.HAVE_NUMBA, reason="numba not installed")
def test_numba_game_best_response_matches_numpy(monkeypatch):
    f = Fronts.build(deal(np.random.default_rng(67), 150)[:, 0])
    V = player_value(_levels(68, 500), "game")
    monkeypatch.setattr(fronts_mod, "USE_NUMBA", True)
    fast = f.best_response(V)
    monkeypatch.setattr(fronts_mod, "USE_NUMBA", False)
    assert np.array_equal(fast, f.best_response(V))


def test_game_pair_terms_is_the_all_pairs_mean():
    rng = np.random.default_rng(69)
    dl = np.sort(rng.integers(0, N_LEVELS, (40, 3)), axis=1)
    pl = np.sort(rng.integers(0, N_LEVELS, (40, 2, 3)), axis=2)
    U, phi = pair_terms(dl, pl, goal="game", bins=10**6)
    P = pl.reshape(-1, 3)
    brute = ((dl[:, None, :] >= P[None, :, :]).sum(axis=2) >= 2).mean()
    assert np.isclose(U, brute) and phi.shape == (40,) and np.isclose(phi.mean(), 0)


def test_outcome_and_summary():
    W = np.random.default_rng(70).integers(0, 4, (2000, 2))
    assert np.array_equal(outcome(W, "game"), W >= 2) and outcome(W, "legs") is not None
    s = summarize(W)
    assert np.isclose(s["P(W>=2)"], (W >= 2).mean()) and s["P(W>=2)_ci95"][0] < s["P(W>=2)"] < s["P(W>=2)_ci95"][1]
    s1 = summarize(W[:, 0], n_boot=200)
    assert np.isclose(s1["P(W>=2)"], (W[:, 0] >= 2).mean())
    with pytest.raises(ValueError):
        outcome(W, "nope")
    v = dealer_value(_levels(71, 50), "game")(_levels(72, 5))
    assert ((v >= 0) & (v <= 1 + 1e-12)).all()
