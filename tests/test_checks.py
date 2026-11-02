import numpy as np
import pytest

from tdp.cards import parse
from tdp.checks import card_removal, cdf_noise, removal_weights, type_counts
from tdp.rules import HouseWay


def test_removal_weights():
    player = type_counts(parse("As As Kd 2c 3c 4c 5c 6c 7c 8c 9c Tc Jc")[None])[0]
    dealer = type_counts(np.stack([
        parse("Kd Kd 2h 3h 4h 5h 6h 7h 8h 9h Th Jh Qh"),   # both Kd: player holds one -> impossible
        parse("As 2h 3h 4h 5h 6h 7h 8h 9h Th Jh Qh Kh"),   # As: player holds both -> impossible
        parse("Kd 2c 2h 3h 4h 5h 6h 7h 8h 9h Th Jh Qh"),   # two shared single copies -> 1/4
        parse("2h 3h 4h 5h 6h 7h 8h 9h Th Jh Qh Kh Ah"),   # nothing shared -> 1
    ]))
    assert np.allclose(removal_weights(dealer, player), [0, 0, 0.25, 1])


@pytest.mark.parametrize("player_goal", ["legs", "game"])
def test_checks_run(player_goal):
    rule = HouseWay()
    rows = cdf_noise(rule, n_games=150, sizes=(100, 300), seed=1, log=lambda *a: None, player_goal=player_goal)
    assert [r["n_cdf"] for r in rows] == [100, 300] and rows[-1]["d_vs_largest"] == 0
    assert 0 <= rows[0]["P(W>=2)"] <= 1
    out = card_removal(rule, n_player=5, n_dealer=400, seed=1, log=lambda *a: None, player_goal=player_goal)
    assert out["in_sample"]["gain_per_hand"] >= -1e-12 and 0 <= out["share_changed"] <= 1
