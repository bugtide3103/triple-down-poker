import numpy as np
import pytest

from tdp.arrange import ARR, choose
from tdp.cards import DECK_SIZE, deal, parse, rank_of, suit_of
from tdp.evaluate import summarize
from tdp.rules import HouseWay, two_full_houses
from tdp.search import ACTIONS, report, search
from tdp.sim import cdf_le, cdf_lt, fictitious_play, greedy


def test_parse_rejects_third_copy_and_bad_tokens():
    assert parse("As As").tolist() == [12, 64]
    with pytest.raises(ValueError):
        parse("As As As")
    with pytest.raises(ValueError):
        parse("10s")


def test_chunked_deal_matches_one_shot_shuffle():
    n, k = 1234, 26
    ref = np.random.default_rng(7).random((n, DECK_SIZE)).argsort(axis=1)[:, :k].reshape(n, 2, 13)
    got = deal(np.random.default_rng(7), n, 2, chunk=500)
    assert np.array_equal(got, ref)


def test_house_way_arrange_matches_call_and_reports_exception():
    hand = parse("Ks Kd Kc 9h 9s 8s 8d 8c 4h 4d 7c 5h 2s")
    r, s = rank_of(hand)[None], suit_of(hand)[None]
    rule = HouseWay([two_full_houses(12)])
    idx, levels, which = rule.arrange(r, s)
    assert which[0] == 1 and 0 <= idx[0] < len(ARR)
    assert np.array_equal(levels, rule(r, s))
    hands = deal(np.random.default_rng(5), 30)[:, 0]
    idx, levels, which = HouseWay().arrange(rank_of(hands), suit_of(hands))
    assert (which == 0).all() and np.array_equal(idx, choose(rank_of(hands), suit_of(hands))[0])


def test_multinomial_bootstrap_summary():
    W = np.random.default_rng(0).integers(0, 4, 5000)
    s = summarize(W, n_boot=200)
    assert np.isclose(s["P(W=k)"].sum(), 1)
    assert np.isclose(s["win_rate"], W.mean() / 3)
    assert s["win_rate_ci95"][0] < s["win_rate"] < s["win_rate_ci95"][1]
    assert (s["P_ci95"][:, 0] <= s["P(W=k)"]).all() and (s["P(W=k)"] <= s["P_ci95"][:, 1]).all()


def test_fictitious_play_brackets_value():
    res = fictitious_play(n_hands=200, max_rounds=3, tol=0, seed=1, log=lambda *a: None)
    assert res["F_player_le"].shape == res["F_dealer_lt_avg"].shape
    assert np.allclose(res["F_player_le"][:, -1], 1)
    assert len(res["upper"]) == len(res["lower"]) == 3
    assert (res["upper"] >= res["lower"] - 0.05).all()  # small-sample noise only


def test_search_checkpoint_resume(tmp_path, monkeypatch):
    monkeypatch.setattr("tdp.search.ACTIONS", ACTIONS[:1])
    hands = deal(np.random.default_rng(3), 300)[:, 0]
    F = cdf_le(greedy(rank_of(hands), suit_of(hands)))
    ck = str(tmp_path / "ck.pkl")
    kw = dict(n_games=300, n_cdf=200, n_disc=1500, max_exceptions=1, top_k=1, seed=0,
              checkpoint=ck, log=lambda *a: None, F_bench=F)
    kept = []
    first = search(on_keep=kept.append, **kw)
    lines = []
    second = search(**{**kw, "log": lines.append})
    assert any("resum" in str(l) for l in lines)
    assert len(second["history"]) == len(first["history"])
    assert np.array_equal(second["W_opt"], first["W_opt"])
    if len(first["history"]) > 1:
        assert len(kept) == 1
    out = report(second, F_dealer_eq=F * 0.5, log=lambda *a: None)
    assert {r["player"] for r in out["head_to_head"]} == {"best response", "equilibrium"}
    assert len(out["curve"]) == len(second["history"])


def test_search_without_benchmark(monkeypatch):
    monkeypatch.setattr("tdp.search.ACTIONS", ACTIONS[:1])
    res = search(n_games=200, n_cdf=200, n_disc=1500, max_exceptions=1, top_k=1, seed=1, log=lambda *a: None)
    assert res["W_opt"] is None
    out = report(res, log=lambda *a: None)
    assert np.isnan(out["curve"][0]["regret_vs_optimal"])


def test_final_score_run():
    from tdp.evaluate import score
    rule = HouseWay([two_full_houses(12)])
    hands = deal(np.random.default_rng(4), 300)[:, 0]
    lv = greedy(rank_of(hands), suit_of(hands))
    r = score(rule, n_games=300, n_cdf=200, seed=1, F_bench=cdf_le(lv), F_dealer_eq=cdf_lt(lv), log=lambda *a: None)
    s = r["summary"]
    assert {"optimal", "regret", "equilibrium", "separable_prediction"} <= set(r)
    assert r["legal_dealer"] == 1.0 and r["legal_player"] == 1.0
    assert np.isclose(s["win_rate"], r["leg_win_rate"].mean())   # E[W]/3 = mean of the per-leg rates
    assert np.isclose(r["rule_share"].sum(), 1) and len(r["rule_share"]) == 2
    assert (r["leg_ci95"][:, 0] <= r["leg_win_rate"]).all()
