import numpy as np

from tdp.arrange import choose, objective
from tdp.cards import deal, rank_of, suit_of
from tdp.rules import Cond, Exception_, HouseWay
from tdp.search import ACTIONS, HandPool, _candidates, _slots, refine
from tdp.sim import cdf_le


def _pool(seed, n):
    return HandPool(deal(np.random.default_rng(seed), n)[:, 0])


def test_alt_cache_matches_direct_choose_for_any_condition():
    pool = _pool(31, 400)
    name, base, constraint, order = ACTIONS[0]
    wide = Exception_(name, Cond(*base), constraint, order)
    narrow = Exception_(name, Cond(*base, ("n_pairs", ">=", 2)), constraint, order)
    r, s = rank_of(pool.hands), suit_of(pool.hands)
    for exc in (narrow, wide):            # narrow first: the wide call must fill in only the rest
        m = exc.cond(pool.X)
        idx, lv = choose(r[m], s[m], allowed=constraint, order=order)
        lv[idx < 0] = -1
        got = pool.alt(exc)
        assert np.array_equal(got[m], lv) and (got[~m] == -1).all()


def test_insertion_matches_house_way_and_reports_its_gain():
    pool = _pool(32, 1500)
    F = cdf_le(pool.greedy)
    current = []
    for a in ACTIONS[:2]:
        r = refine(pool, F, current, *a, min_leaf=50)
        if r:
            current.append(r[0])
    assert current, "need at least one exception to test insertion"
    for pos in _slots(len(current), "all"):
        r = refine(pool, F, current, *ACTIONS[2], min_leaf=50, pos=pos)
        if r is None:
            continue
        exc, gain = r
        new = current[:pos] + [exc] + current[pos:]
        lv = pool.apply(new)[0]
        assert np.array_equal(lv, HouseWay(new)(rank_of(pool.hands), suit_of(pool.hands)))
        delta = (objective(lv, F) - objective(pool.apply(current)[0], F)).sum() / len(pool.hands)
        assert np.isclose(delta, gain)


def test_slots():
    assert _slots(2, "all") == [0, 1, 2] and _slots(2, "ends") == [0, 2] and _slots(0, "ends") == [0]
    assert _slots(3, "last") == [3]


def test_swap_keeps_the_list_size_and_reports_its_gain():
    pool = _pool(33, 1500)
    F = cdf_le(pool.greedy)
    first = next(r for a in ACTIONS if (r := refine(pool, F, [], *a, min_leaf=50)))
    current = [first[0]]
    cands = _candidates(pool, F, current, max_exceptions=1, positions="all", backfit=False,
                        max_depth=2, min_leaf=50, swap=True)
    assert cands, "expected at least one swap that helps"
    base = objective(pool.apply(current)[0], F).sum()
    for new, change, gain in cands:
        assert change.startswith("swap") and len(new) == 1 and str(new) != str(current)
        assert gain > 0
        assert np.isclose(gain, (objective(pool.apply(new)[0], F).sum() - base) / len(pool.hands))
    assert len({str(c[0]) for c in cands}) == len(cands)          # no duplicate lists
    none = _candidates(pool, F, current, 1, "all", False, 2, 50, swap=False)
    assert none == []                                              # full list, no backfit, no swap: nothing to try
