import itertools

import numpy as np

from tdp import fronts as fronts_mod
from tdp.conditions import NB, OPS, best_conditions, cond_mask, extend_condition
from tdp.rules import FEATURES

VARY = (2, 5, 9, 13)        # the only features that vary in the test data; the rest are constant 0


def _data(seed, n=400):
    rng = np.random.default_rng(seed)
    Xb = np.zeros((n, len(FEATURES)), dtype=np.uint8)
    for f in VARY:
        Xb[:, f] = rng.integers(0, 6, n)
    g = rng.normal(0, 1, n) + 1.5 * ((Xb[:, 5] >= 3) & (Xb[:, 9] <= 2))
    grp = rng.integers(0, 3, n)
    return Xb, g, grp


def _brute(Xb, g, elig, n_total, penalty, min_leaf):
    """Best score over 0, 1 and 2 tests on the varying features."""
    singles = [(FEATURES[f], op, a) for f in VARY for op in OPS for a in range(NB)
               if not ((op == "<=" and a == NB - 1) or (op == ">=" and a == 0))]
    best = -np.inf

    def score(tests):
        m = cond_mask(Xb, tests) & elig
        if m.sum() >= min_leaf and g[m].sum() > 0:
            return g[m].sum() / n_total - penalty * len(tests)
        return -np.inf

    best = max(best, score([]))
    for t in singles:
        best = max(best, score([t]))
    for t1, t2 in itertools.combinations(singles, 2):
        if t1[0] != t2[0] or (t1[1], t2[1]) in ((">=", "<="), ("<=", ">=")):
            best = max(best, score([t1, t2]))
    return best


def test_best_conditions_is_exhaustive():
    Xb, g, grp = _data(0)
    res = best_conditions(Xb, g, grp, 3, [0, 1, 2], n_total=1000, max_tests=2, min_leaf=15, test_penalty=1e-4)
    assert set(res) == {0, 1, 2}
    for pos, (tests, gain, s) in res.items():
        elig = (grp == 0) | (grp > pos)
        m = cond_mask(Xb, tests) & elig
        assert np.isclose(g[m].sum() / 1000, gain) and m.sum() >= 15
        assert np.isclose(s, _brute(Xb, g, elig, 1000, 1e-4, 15)), pos


def test_one_test_and_no_test_limits():
    Xb, g, grp = _data(1)
    one = best_conditions(Xb, g, grp, 3, [0], n_total=1000, max_tests=1, min_leaf=15)
    zero = best_conditions(Xb, g, grp, 3, [0], n_total=1000, max_tests=0, min_leaf=15)
    assert len(one[0][0]) <= 1
    if 0 in zero:
        assert zero[0][0] == [] and one[0][1] >= zero[0][1] - 1e-12


def test_numpy_fallback_matches(monkeypatch):
    Xb, g, grp = _data(2, 200)
    fast = best_conditions(Xb, g, grp, 3, [0, 2], n_total=500, min_leaf=10)
    monkeypatch.setattr(fronts_mod, "USE_NUMBA", False)
    slow = best_conditions(Xb, g, grp, 3, [0, 2], n_total=500, min_leaf=10)
    assert fast.keys() == slow.keys()
    for k in fast:
        assert np.isclose(fast[k][2], slow[k][2])


def test_extend_condition_adds_only_paying_tests():
    Xb, g, _ = _data(3)
    tests, gain, s = extend_condition(Xb, g, [("n_quads", "<=", 3)], n_total=1000, min_leaf=10)
    assert len(tests) in (1, 2) and np.isclose(g[cond_mask(Xb, tests)].sum() / 1000, gain)
    t2, _, _ = extend_condition(Xb, g, [("n_quads", "<=", 3)], n_total=1000, min_leaf=10, test_penalty=100)
    assert t2 == [("n_quads", "<=", 3)]
