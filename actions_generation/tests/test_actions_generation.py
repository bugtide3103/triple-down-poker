"""Run from the project root:  python -m pytest actions_generation"""
import numpy as np

from actions_generation.dsl import Action, GenConstraint, enumerate_actions
from actions_generation.engine import FrontPool
from tdp.arrange import choose
from tdp.cards import deal, rank_of, suit_of
from tdp.rules import Cond, HouseWay
from tdp.search import ACTIONS
from tdp.strength import FULL_HOUSE, HIGH, PAIR, TWO_PAIR


def _pool(seed, n):
    hands = deal(np.random.default_rng(seed), n)[:, 0]
    return hands, rank_of(hands), suit_of(hands), FrontPool(hands)


def test_enumeration_is_clean():
    acts = enumerate_actions(3)
    assert len({a.key for a in acts}) == len(acts)
    assert len({a.name for a in acts}) == len(acts)
    assert all(a.complexity <= 3 for a in acts)
    assert [a.complexity for a in acts] == sorted(a.complexity for a in acts)


def test_greedy_matches_choose():
    _, r, s, pool = _pool(31, 80)
    assert np.array_equal(pool.greedy, choose(r, s)[1])


def test_every_kind_of_action_matches_choose():
    _, r, s, pool = _pool(32, 60)
    acts = enumerate_actions(3)
    rng = np.random.default_rng(0)
    sample = [acts[i] for i in rng.choice(len(acts), 30, replace=False)]
    sample += [Action(GenConstraint({1: PAIR}, True), (2, 1, 3)),
               Action(GenConstraint({2: TWO_PAIR}, False, 13), (1, 2, 3)),
               Action(GenConstraint({3: FULL_HOUSE}), (3, 1, 2))]
    for a in sample:
        idx, ref = choose(r, s, allowed=a.constraint, order=a.order)
        ref[idx < 0] = -1
        assert np.array_equal(pool.action(a.constraint, a.order), ref), a.name


def test_house_way_matches_choose():
    _, r, s, pool = _pool(33, 120)
    excs = [Action(GenConstraint({1: PAIR}, False, None), (2, 3, 1)).exception(Cond(("base_l1_cat", "==", HIGH)))]
    excs += [Action(c, o).exception(Cond(*b), n) for n, b, c, o in ACTIONS[:3]]
    rule = HouseWay(excs)
    _, lv, which = rule.arrange(r, s)
    lv2, which2 = pool.apply(excs)
    assert np.array_equal(lv, lv2) and np.array_equal(which, which2)
    assert "Leg 2" in rule.describe()
