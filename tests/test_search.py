import numpy as np

from tdp import dsl
from tdp.cards import deal, rank_of, suit_of
from tdp.engine import FrontPool
from tdp.goal import dealer_value
from tdp.rules import Cond, HouseWay
from tdp.search import Screen, _slots, climb, condition_search
from tdp.strength import PAIR


def _pool(seed, n):
    return FrontPool(deal(np.random.default_rng(seed), n)[:, 0])


def _screen(pool, exceptions=(), goal="game"):
    return Screen(pool, dealer_value(pool.greedy, goal), list(exceptions))


def test_condition_gain_is_the_exact_gain_at_every_slot():
    pool = _pool(32, 1500)
    acts = dsl.targets()
    current = []
    for a in (acts[6], acts[30]):                       # build a 2-exception rule
        r = condition_search(_screen(pool, current), a, [len(current)], min_leaf=30)
        if len(current) in r:
            current.append(a.exception(Cond(*r[len(current)][0])))
    assert current, "need at least one exception to test insertion"
    checked = False
    for goal in ("game", "legs"):
        screen = _screen(pool, current, goal)
        for a in acts[::40]:
            res = condition_search(screen, a, _slots(len(current), "all"), min_leaf=30)
            for pos, (tests, gain, s) in res.items():
                new = current[:pos] + [a.exception(Cond(*tests))] + current[pos:]
                if not checked:                         # the engine is the House Way (exhaustive search: slow)
                    lv = pool.apply(new)[0]
                    assert np.array_equal(lv, HouseWay(new)(rank_of(pool.hands), suit_of(pool.hands)))
                    checked = True
                assert np.isclose(screen.delta(new), gain), (a.name, pos)
                assert len(tests) <= 2
    assert checked


def test_test_penalty_prefers_fewer_tests():
    pool = _pool(48, 800)
    screen = _screen(pool)
    for a in dsl.targets()[:30]:
        for pos, (tests, gain, s) in condition_search(screen, a, [0], min_leaf=30, test_penalty=10.0).items():
            assert tests == []                          # no test can pay 10 per hand


def test_third_test_only_when_it_pays():
    pool = _pool(49, 800)
    screen = _screen(pool)
    for a in dsl.targets()[:20]:
        two = condition_search(screen, a, [0], max_tests=2, min_leaf=30)
        three = condition_search(screen, a, [0], max_tests=3, min_leaf=30)
        assert set(two) == set(three)
        for pos in two:
            assert len(three[pos][0]) <= 3 and three[pos][1] >= two[pos][1] - 1e-12


def test_climb_never_lowers_the_score():
    pool = _pool(50, 800)
    screen = _screen(pool)
    a = dsl.Action.of(((PAIR, None), None, None), False, (1, 2, 3))
    r = condition_search(screen, a, [0], min_leaf=30)
    if 0 in r:
        b, tests, gain, s, evals = climb(screen, a, 0, r[0][2], min_leaf=30, max_rounds=2)
        assert s >= r[0][2] and evals > 0
        if tests is not None:
            assert np.isclose(screen.delta([b.exception(Cond(*tests))]), gain)


def test_slots():
    assert _slots(2, "all") == [0, 1, 2] and _slots(2, "ends") == [0, 2] and _slots(0, "ends") == [0]
    assert _slots(3, "last") == [3]
