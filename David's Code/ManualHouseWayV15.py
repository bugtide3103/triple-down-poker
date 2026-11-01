"""V15: bounded two-step beam search over legal 3/5/5 arrangements.

Uses V13 as fallback; ranks candidates on two disjoint halves of a fixed
training proxy, requiring robust improvement. No actual opponent cards used.
"""
from collections import Counter
import numpy as np
from Arrangements import is_valid
from ManualHouseWayV12 import teammate_arrangement, levels
from ManualHouseWayV11 import manual_house_way_v11
from ManualHouseWayV13 import MatchAwareSelector

class BeamSearchSelector(MatchAwareSelector):
    def __init__(self, player_levels, min_gain=0.01, search_gain=0.02,
                 beam_width=4, max_neighbors=40, depth=2):
        super().__init__(player_levels, min_gain=min_gain)
        self.search_gain=float(search_gain)
        self.beam_width=int(beam_width)
        self.max_neighbors=int(max_neighbors)
        self.depth=int(depth)
        if self.beam_width<1 or self.max_neighbors<1 or self.depth<1:
            raise ValueError('beam_width, max_neighbors, depth must be positive')
        self._half_a=self.player_levels[::2]
        self._half_b=self.player_levels[1::2]
        if len(self._half_b)==0:
            self._half_b=self._half_a

    @staticmethod
    def _key(arr):
        return tuple(tuple(sorted(leg)) for leg in arr)

    def _score(self, arr):
        lv=levels(arr)
        hits=np.asarray(lv)[None,:]>=self.player_levels
        return float(np.mean(np.sum(hits,axis=1)>=2))

    def _robust(self, arr):
        lv=levels(arr)
        a=float(np.mean(np.sum(lv>=self._half_a,axis=1)>=2))
        b=float(np.mean(np.sum(lv>=self._half_b,axis=1)>=2))
        return min(a,b), (a+b)/2

    def _neighbors(self, arr):
        # deterministic traversal and capped *valid* unique neighbors
        yielded=0
        for i,j in ((0,1),(1,2),(0,2)):
            for a in range(len(arr[i])):
                for b in range(len(arr[j])):
                    nxt=[list(x) for x in arr]
                    nxt[i][a],nxt[j][b]=nxt[j][b],nxt[i][a]
                    if is_valid(*nxt):
                        yield nxt
                        yielded+=1
                        if yielded>=self.max_neighbors:
                            return

    def arrange(self,cards,return_info=False):
        base=teammate_arrangement(cards)
        ours=manual_house_way_v11(cards)
        base_score=self.estimated_win(levels(base))
        ours_score=self.estimated_win(levels(ours))
        use_ours=ours_score>base_score+self.min_gain+1e-12
        fallback=ours if use_ours else base
        fallback=[list(x) for x in fallback]
        fallback_robust,_=self._robust(fallback)
        seen={self._key(base),self._key(ours)}
        # The beam contains high-scoring candidates, including both initial policies.
        frontier=[(self._robust(x)[0],self._robust(x)[1],self._key(x),[list(y) for y in x]) for x in (base,ours)]
        frontier.sort(key=lambda x:(-x[0],-x[1],x[2]))
        frontier=frontier[:self.beam_width]
        best=(fallback_robust,self._robust(fallback)[1],self._key(fallback),fallback)
        examined=0
        for _ in range(self.depth):
            next_frontier=[]
            for _,_,_,seed in frontier:
                for cand in self._neighbors(seed):
                    key=self._key(cand)
                    if key in seen: continue
                    seen.add(key)
                    examined+=1
                    robust,mean=self._robust(cand)
                    item=(robust,mean,key,cand)
                    next_frontier.append(item)
                    if (robust,mean)>(best[0],best[1]): best=item
            if not next_frontier: break
            next_frontier.sort(key=lambda x:(-x[0],-x[1],x[2]))
            frontier=next_frontier[:self.beam_width]
        # Must improve the weaker training half, not just the pooled estimate.
        improved=best[0]>fallback_robust+self.search_gain+1e-12
        result=best[3] if improved else fallback
        if Counter(cards)!=Counter(c for leg in result for c in leg):
            raise AssertionError('Card multiset changed')
        if not is_valid(*result): raise AssertionError('Illegal arrangement')
        info={'choice':'beam' if improved else ('v11' if use_ours else 'teammate'),
              'changed':improved,'evaluated':examined,'v13_robust':fallback_robust,
              'best_robust':best[0], 'estimated_win':self.estimated_win(levels(result))}
        return (result,info) if return_info else result
