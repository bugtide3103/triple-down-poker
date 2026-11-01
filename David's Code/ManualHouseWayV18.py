"""V18: multi-policy adaptive opponent pool with robust dual-objective selection.

The pool contains *unconditional* best responses to several distinct dealer
policies. These are training proxies, not conditional best responses to V18.
V13 is the per-hand fallback. No test data are used to train the selector.
"""
from collections import Counter
import numpy as np
from Arrangements import is_valid
from ManualHouseWayV12 import teammate_arrangement, levels
from ManualHouseWayV11 import manual_house_way_v11
from ManualHouseWayV15 import BeamSearchSelector

class RobustPoolSelector(BeamSearchSelector):
    def __init__(self, opponent_pool, min_gain=.01, alpha=.8, worst_weight=.25,
                 match_gain=.0, leg_gain=.0, combined_gain=.005,
                 beam_width=4, max_neighbors=40, depth=2, candidate_limit=16):
        if not opponent_pool: raise ValueError('Empty opponent pool')
        self.pool={k:np.asarray(v,dtype=np.int32) for k,v in opponent_pool.items()}
        for k,v in self.pool.items():
            if v.ndim!=2 or v.shape[1]!=3 or len(v)==0: raise ValueError('Invalid pool '+k)
        if not 0<=alpha<=1 or not 0<=worst_weight<=1: raise ValueError('Invalid weights')
        if min(match_gain,leg_gain,combined_gain)<0: raise ValueError('Negative threshold')
        super().__init__(np.concatenate(list(self.pool.values())),min_gain=min_gain,
                         search_gain=0.,beam_width=beam_width,max_neighbors=max_neighbors,depth=depth)
        self.alpha=float(alpha);self.worst_weight=float(worst_weight)
        self.match_gain=float(match_gain);self.leg_gain=float(leg_gain)
        self.combined_gain=float(combined_gain);self.candidate_limit=int(candidate_limit)
        if candidate_limit<1: raise ValueError('candidate_limit must be positive')
        self.metric_cache={}

    def _metrics(self,arr):
        key=self._key(arr)
        if key not in self.metric_cache:
            lv=np.asarray(levels(arr))[None,:]
            scores=[]
            for p in self.pool.values():
                n=np.sum(lv>=p,axis=1)
                m=float(np.mean(n>=2));l=float(np.mean(n)/3.)
                scores.append((m,l,self.alpha*m+(1-self.alpha)*l))
            s=np.asarray(scores)
            avg=s.mean(axis=0); worst=s.min(axis=0)
            combined=(1-self.worst_weight)*avg[2]+self.worst_weight*worst[2]
            self.metric_cache[key]=(float(avg[0]),float(avg[1]),float(combined),float(worst[0]),float(worst[1]))
        return self.metric_cache[key]

    def arrange(self,cards,return_info=False):
        teammate=teammate_arrangement(cards); ours=manual_house_way_v11(cards)
        # Keep V13's pooled match-win decision as the fallback.
        use_ours=self.estimated_win(levels(ours))>self.estimated_win(levels(teammate))+self.min_gain+1e-12
        fallback=[list(x) for x in (ours if use_ours else teammate)]
        fallback_key=self._key(fallback)
        seen=set(); pool=[]
        def offer(arr):
            key=self._key(arr)
            if key in seen:return
            seen.add(key)
            if not is_valid(*arr):return
            metrics=self._metrics(arr)
            pool.append((metrics[2],key,[list(x) for x in arr]))
        offer(teammate);offer(ours)
        frontier=sorted(pool,key=lambda x:(-x[0],x[1]))[:self.beam_width]
        for _ in range(self.depth):
            new=[]
            for _,_,arr in frontier:
                start=len(pool)
                for candidate in self._neighbors(arr):offer(candidate)
                new.extend(pool[start:])
            if not new:break
            frontier=sorted(new,key=lambda x:(-x[0],x[1]))[:self.beam_width]
        base=self._metrics(fallback)
        best=None;best_gain=-float('inf')
        for _,key,arr in sorted(pool,key=lambda x:(-x[0],x[1]))[:self.candidate_limit]:
            if key==fallback_key:continue
            m=self._metrics(arr)
            dm=m[0]-base[0];dl=m[1]-base[1];dj=m[2]-base[2]
            # Both aggregate metrics must improve, with a robust objective gain.
            if dm>self.match_gain+1e-12 and dl>self.leg_gain+1e-12 and dj>self.combined_gain+1e-12:
                if dj>best_gain:best=arr;best_gain=dj
        result=best if best is not None else fallback
        if Counter(cards)!=Counter(c for leg in result for c in leg) or not is_valid(*result):
            raise AssertionError('V18 returned illegal arrangement')
        info={'choice':'v18' if best is not None else ('v11' if use_ours else 'teammate'),
              'changed':best is not None,'candidates':len(pool),'gain':best_gain if best is not None else 0.,
              'pool_members':list(self.pool)}
        return (result,info) if return_info else result
