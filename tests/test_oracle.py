import numpy as np

from tdp.oracle import card_hash, payoff, pmf, solve_matrix_game
from tdp.sim import cdf_le


def test_matrix_game_rock_paper_scissors():
    A = np.array([[1, 0, 2], [2, 1, 0], [0, 2, 1]], dtype=float)
    v, x, y = solve_matrix_game(A)
    assert np.isclose(v, 1) and np.allclose(x, 1 / 3, atol=1e-6) and np.allclose(y, 1 / 3, atol=1e-6)


def test_payoff_matches_separable_value():
    rng = np.random.default_rng(0)
    dl, pl = rng.integers(0, 50, (2000, 3)), rng.integers(0, 50, (3000, 3))
    F = cdf_le(pl)
    direct = np.mean(F[0][dl[:, 0]] + F[1][dl[:, 1]] + F[2][dl[:, 2]])
    assert np.isclose(payoff(pmf(dl)[None], pmf(pl)[None])[0, 0], direct)


def test_hash_ignores_order_and_copy():
    r, s = np.array([[14, 13, 2] + [5] * 10]), np.array([[0, 1, 2] + [3] * 10])
    assert card_hash(r, s) == card_hash(r[:, ::-1], s[:, ::-1])
    u = card_hash(np.random.default_rng(1).integers(2, 15, (20000, 13)), np.random.default_rng(2).integers(0, 4, (20000, 13)))
    assert abs(u.mean() - 0.5) < 0.01 and u.min() >= 0 and u.max() < 1
