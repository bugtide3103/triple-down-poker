import numpy as np

from tdp import dsl
from tdp import fronts
from tdp.arrange import choose
from tdp.cards import deal, rank_of, suit_of
from tdp.engine import FrontPool
from tdp.rules import Cond, Exception_, GenConstraint, HouseWay, LegFloors, floor_level
from tdp.strength import FLUSH, FULL_HOUSE, HIGH, LEVEL_CAT, LEVEL_K1, PAIR, TRIPS, TWO_PAIR


def _pool(seed, n):
    hands = deal(np.random.default_rng(seed), n)[:, 0]
    return rank_of(hands), suit_of(hands), FrontPool(hands)


def test_targets_are_clean():
    acts = dsl.targets()
    assert len({a.key for a in acts}) == len(acts) == len({a.name for a in acts})
    assert [a.complexity for a in acts] == sorted(a.complexity for a in acts)
    names = {a.name for a in acts}
    assert {"greedy", "L3 best type, order 1-2-3", "L1>=pair, L2>=two pair, L3>=flush, order 1-3-2"} <= names
    for a in acts:                                   # bo dich: categories only, no redundant floor
        assert all(f is None or f[1] is None for f in a.floors)
        assert not (a.best3 and a.floors[2] is not None)
    assert len(dsl.targets(max_complexity=1)) == sum(a.complexity <= 1 for a in acts)


def test_full_floors_cover_every_rank():
    f1 = dsl.full_floors(1)
    assert (HIGH, 14) in f1 and (PAIR, 9) in f1 and (TRIPS, 5) in f1 and (PAIR, None) in f1
    lv = [floor_level(*f) for f in f1]
    assert lv == sorted(lv) and len(set(lv)) == len(lv)
    f3 = dsl.full_floors(3)
    assert (FLUSH, 13) in f3 and (FULL_HOUSE, 8) in f3


def test_neighbors_move_one_thing():
    a = dsl.Action.of(((PAIR, None), None, (FLUSH, None)), False, (1, 3, 2))
    nbs = dsl.neighbors(a)
    assert len({n.key for n in nbs}) == len(nbs) and a.key not in {n.key for n in nbs}
    names = {n.name for n in nbs}
    assert "L1>=pair 9+, L3>=flush, order 1-3-2" in names        # full threshold on Leg 1
    assert "L1>=pair, L3>=flush K+, order 1-3-2" in names       # full threshold on Leg 3
    assert "L1>=pair, L3>=flush" in names                       # another order
    for n in nbs:
        changed = sum(x != y for x, y in zip(n.floors, a.floors)) + (n.order != a.order) + (n.best3 != a.best3)
        assert changed == 1


def test_leg_floors_match_choose_and_text():
    r, s, pool = _pool(32, 60)
    rng = np.random.default_rng(0)
    acts = dsl.targets()
    sample = [acts[i] for i in rng.choice(len(acts), 25, replace=False)]
    sample += [dsl.Action.of(((HIGH, 14), None, None), False, (2, 1, 3)),
               dsl.Action.of(((PAIR, 9), (TWO_PAIR, None), None), True, (1, 3, 2)),
               dsl.Action.of((None, (PAIR, 12), (FLUSH, 13)), False, (3, 1, 2))]
    for a in sample:
        idx, ref = choose(r, s, allowed=a.constraint, order=a.order)
        ref[idx < 0] = -1
        assert np.array_equal(pool.action(a.constraint, a.order), ref), a.name
    c = LegFloors(((PAIR, 9), None, (FLUSH, 13)), True)
    assert str(c) == ("Leg 3 is the best type of hand the 13 cards can make and Leg 1 is at least a pair of 9s "
                      "and Leg 3 is at least a K-high flush")
    lv = HouseWay([Exception_("p9", Cond(), LegFloors(((PAIR, 9), None, None)), (1, 2, 3))])(r, s)
    used = HouseWay([Exception_("p9", Cond(), LegFloors(((PAIR, 9), None, None)), (1, 2, 3))]).arrange(r, s)[2] == 1
    got = (LEVEL_CAT[lv[:, 0]] > PAIR) | ((LEVEL_CAT[lv[:, 0]] == PAIR) & (LEVEL_K1[lv[:, 0]] >= 9))
    assert got[used].all()


def test_old_constraints_still_run_on_the_engine():
    r, s, pool = _pool(33, 80)
    excs = [Exception_("a", Cond(("base_l1_cat", "==", HIGH)), GenConstraint(l1_min_top=14), (2, 1, 3)),
            Exception_("b", Cond(), GenConstraint(best_l3_cat=True), (1, 2, 3))]
    _, lv, which = HouseWay(excs).arrange(r, s)
    lv2, which2 = pool.apply(excs)
    assert np.array_equal(lv, lv2) and np.array_equal(which, which2)


def test_house_way_matches_engine():
    r, s, pool = _pool(34, 120)
    acts = dsl.targets()
    excs = [acts[40].exception(Cond(("base_l1_cat", "==", HIGH))), acts[7].exception(Cond(("n_pairs", ">=", 2))),
            dsl.Action.of(((HIGH, 13), None, None), False, (1, 2, 3)).exception(Cond())]
    rule = HouseWay(excs)
    _, lv, which = rule.arrange(r, s)
    lv2, which2 = pool.apply(excs)
    assert np.array_equal(lv, lv2) and np.array_equal(which, which2)
    assert np.array_equal(pool.greedy, choose(r, s)[1])
    assert "K-high" in rule.describe()


def test_numba_lexmax_matches_numpy(monkeypatch):
    if not fronts.HAVE_NUMBA:
        return
    _, _, pool = _pool(35, 80)
    for a in dsl.targets()[::25] + [dsl.Action.of(((HIGH, 12), (PAIR, 7), None), True, (2, 3, 1))]:
        t, best = dsl.floors_of(a.constraint)
        monkeypatch.setattr(fronts, "USE_NUMBA", True)
        fast = pool.lexmax(t, best, a.order)
        monkeypatch.setattr(fronts, "USE_NUMBA", False)
        assert np.array_equal(fast, pool.lexmax(t, best, a.order)), a.name
