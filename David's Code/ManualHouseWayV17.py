"""V17: conservative dual-objective search, with V13 fallback.

The fixed training proxy uses independent player hands. It is NOT a best
response to V17; evaluate V17 with the provided adaptive benchmark.
"""
from collections import Counter
import numpy as np
from Arrangements import is_valid
from ManualHouseWayV12 import levels, teammate_arrangement
from ManualHouseWayV11 import manual_house_way_v11
from ManualHouseWayV15 import BeamSearchSelector

class DualObjectiveSelector(BeamSearchSelector):
    def __init__(self, player_levels, min_gain=.01, alpha=.8,
                 match_gain=.01, leg_gain=.005, combined_gain=.01,
                 beam_width=4, max_neighbors=40, depth=2, candidate_limit=16):
        super().__init__(player_levels, min_gain=min_gain, search_gain=0.,
                         beam_width=beam_width, max_neighbors=max_neighbors, depth=depth)
        if not (0 <= alpha <= 1): raise ValueError('alpha must be between 0 and 1')
        if min(match_gain,leg_gain,combined_gain)<0: raise ValueError('gains must be nonnegative')
        self.alpha=float(alpha); self.match_gain=float(match_gain)
        self.leg_gain=float(leg_gain); self.combined_gain=float(combined_gain)
        self.candidate_limit=int(candidate_limit)
        if self.candidate_limit<1: raise ValueError('candidate_limit must be positive')
        self.folds=(self.player_levels[::2],self.player_levels[1::2])
        if not len(self.folds[1]): self.folds=(self.player_levels,self.player_levels)

    def _metrics(self, arrangement, opponent_levels):
        wins=np.asarray(levels(arrangement))[None,:]>=opponent_levels
        n=wins.sum(axis=1)
        match=float(np.mean(n>=2))
        legs=float(np.mean(n)/3.)
        return match,legs,self.alpha*match+(1-self.alpha)*legs

    def _ranking(self, arrangement):
        vals=[self._metrics(arrangement,fold) for fold in self.folds]
        # A pessimistic score for proposing candidates, not independent validation.
        return (min(x[2] for x in vals),sum(x[2] for x in vals)/len(vals))

    def arrange(self,cards,return_info=False):
        teammate=teammate_arrangement(cards)
        ours=manual_house_way_v11(cards)
        base_score=self.estimated_win(levels(teammate))
        ours_score=self.estimated_win(levels(ours))
        use_ours=ours_score>base_score+self.min_gain+1e-12
        fallback=[list(leg) for leg in (ours if use_ours else teammate)]
        fallback_key=self._key(fallback)
        seen=set(); pool=[]
        def offer(a):
            key=self._key(a)
            if key in seen:return
            seen.add(key)
            if not is_valid(*a):return
            r=self._ranking(a)
            pool.append((r[0],r[1],key,[list(x) for x in a]))
        offer(teammate);offer(ours)
        frontier=sorted(pool,key=lambda x:(-x[0],-x[1],x[2]))[:self.beam_width]
        for _ in range(self.depth):
            new=[]
            for _,_,_,arr in frontier:
                start=len(pool)
                for neighbor in self._neighbors(arr): offer(neighbor)
                new.extend(pool[start:])
            if not new:break
            frontier=sorted(new,key=lambda x:(-x[0],-x[1],x[2]))[:self.beam_width]
        # Search ranks on training proxy; folds here are robustness checks,
        # NOT independent held-out validation due to candidate selection.
        ranked=sorted(pool,key=lambda x:(-x[0],-x[1],x[2]))[:self.candidate_limit]
        base=[self._metrics(fallback,fold) for fold in self.folds]
        best=None;best_score=-float('inf');best_gains=None
        for _,_,key,arr in ranked:
            if key==fallback_key:continue
            gains=[tuple(c-b for c,b in zip(self._metrics(arr,fold),base[i]))
                   for i,fold in enumerate(self.folds)]
            worst=[min(g[j] for g in gains) for j in range(3)]
            if worst[0] <= self.match_gain+1e-12:continue
            if worst[1] <= self.leg_gain+1e-12:continue
            if worst[2] <= self.combined_gain+1e-12:continue
            if worst[2]>best_score:
                best=arr;best_score=worst[2];best_gains=worst
        changed=best is not None
        result=best if changed else fallback
        if Counter(cards)!=Counter(c for leg in result for c in leg) or not is_valid(*result):
            raise AssertionError('V17 returned invalid arrangement')
        info={'choice':'v17' if changed else ('v11' if use_ours else 'teammate'),
              'changed':changed,'candidates':len(pool),
              'worst_fold_gains':best_gains,'alpha':self.alpha}
        return (result,info) if return_info else result
