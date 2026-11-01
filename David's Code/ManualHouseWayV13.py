"""Experimental hybrid selector, trained on independent opponent score triples.

Training opponents are best responses to the *teammate baseline*, NOT to V13.
This is a proxy; score V13 against its own adaptive best response to validate.
"""
from functools import lru_cache
import numpy as np
from ManualHouseWayV12 import teammate_arrangement, levels
from ManualHouseWayV11 import manual_house_way_v11

class MatchAwareSelector:
    def __init__(self, player_levels, min_gain=0.0):
        p = np.asarray(player_levels, dtype=np.int32)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) == 0:
            raise ValueError('Expected nonempty (n,3) opponent score array')
        self.player_levels = p
        self.min_gain = float(min_gain)
        self._cache = {}

    def estimated_win(self, lv):
        key = tuple(int(x) for x in lv)
        if key not in self._cache:
            # Dealer wins ties; >=2 legs wins the match.
            self._cache[key] = float(np.mean(np.sum(np.asarray(key) >= self.player_levels, axis=1) >= 2))
        return self._cache[key]

    def arrange(self, cards, return_info=False):
        teammate = teammate_arrangement(cards)
        ours = manual_house_way_v11(cards)
        a, b = levels(teammate), levels(ours)
        pa, pb = self.estimated_win(a), self.estimated_win(b)
        # Strict improvement: ties always retain teammate baseline.
        switch = pb > pa + self.min_gain + 1e-12
        result = ours if switch else teammate
        info = {'switched': switch, 'teammate_estimate': pa, 'v11_estimate': pb,
                'teammate_levels': a.tolist(), 'v11_levels': b.tolist()}
        return (result, info) if return_info else result
