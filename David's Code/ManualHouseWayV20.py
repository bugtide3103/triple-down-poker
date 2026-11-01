"""V20: exploration with held-out opponent-pool validation.

Candidates are proposed against train halves of multiple policy-response pools;
acceptance is checked on disjoint validation halves. Validation is used to
select among proposed candidates, so it is not an unbiased final test.
"""
from collections import Counter
import numpy as np
from Arrangements import is_valid
from ManualHouseWayV12 import teammate_arrangement, levels
from ManualHouseWayV11 import manual_house_way_v11
from ManualHouseWayV13 import MatchAwareSelector
from ManualHouseWayV18 import RobustPoolSelector
from ConditionalCandidate import ConditionalCandidate

class CrossValidatedSelector(RobustPoolSelector):
    def __init__(self, opponent_pool, baseline_levels, min_gain=.01, alpha=.8,
                 worst_weight=.25, match_gain=0., leg_gain=0., combined_gain=.003,
                 beam_width=6, max_neighbors=80, depth=3, candidate_limit=24,
                 validation_fraction=.35):
        if not 0 < validation_fraction < 1: raise ValueError('validation_fraction must be in (0,1)')
        self.baseline=MatchAwareSelector(baseline_levels,min_gain)
        train={};valid={}
        for name,data in opponent_pool.items():
            arr=np.asarray(data,dtype=np.int32)
            if len(arr)<6: raise ValueError('Need at least six opponent samples per pool member')
            # Disjoint deterministic split; no information from evaluation hands.
            idx=np.random.default_rng(8317+sum(map(ord,name))).permutation(len(arr))
            n=max(2,min(len(arr)-2,int(len(arr)*validation_fraction)))
            valid[name]=arr[idx[:n]]
            train[name]=arr[idx[n:]]
        super().__init__(train,min_gain,alpha,worst_weight,match_gain,leg_gain,
                         combined_gain,beam_width,max_neighbors,depth,candidate_limit)
        self.valid_pool=valid
        self.validation_fraction=validation_fraction
        self.conditional_candidate=ConditionalCandidate()

    def _evaluate(self,arr,pool):
        lv=np.asarray(levels(arr),dtype=np.int32)[None,:]
        rows=[]
        for opp in pool.values():
            n=np.sum(lv>=opp,axis=1)
            m=float(np.mean(n>=2));l=float(np.mean(n))/3.
            rows.append((m,l,self.alpha*m+(1-self.alpha)*l))
        x=np.asarray(rows)
        score=(1-self.worst_weight)*x[:,2].mean()+self.worst_weight*x[:,2].min()
        return float(x[:,0].mean()),float(x[:,1].mean()),float(score)

    def _neighbors(self,arr):
        # Explore all three leg-pair swap families, rather than stopping after
        # the first max_neighbors legal swaps. Add two-card swaps for escape.
        from itertools import combinations
        emitted=0;seen=set()
        for i,j in ((0,1),(1,2),(0,2)):
            for a in range(len(arr[i])):
                for b in range(len(arr[j])):
                    nxt=[list(x) for x in arr]
                    nxt[i][a],nxt[j][b]=nxt[j][b],nxt[i][a]
                    key=self._key(nxt)
                    if key not in seen and is_valid(*nxt):
                        seen.add(key);yield nxt;emitted+=1
                        if emitted>=self.max_neighbors:return
        for i,j in ((0,1),(1,2),(0,2)):
            for ai in combinations(range(len(arr[i])),2):
                for bj in combinations(range(len(arr[j])),2):
                    nxt=[list(x) for x in arr]
                    for a,b in zip(ai,bj):nxt[i][a],nxt[j][b]=nxt[j][b],nxt[i][a]
                    key=self._key(nxt)
                    if key not in seen and is_valid(*nxt):
                        seen.add(key);yield nxt;emitted+=1
                        if emitted>=self.max_neighbors:return

    def arrange(self,cards,return_info=False):
        fallback,base_info=self.baseline.arrange(cards,return_info=True)
        fallback=[list(x) for x in fallback]
        fallback_key=self._key(fallback)
        teammate=teammate_arrangement(cards);ours=manual_house_way_v11(cards)
        seen=set();proposals=[]
        def offer(arr):
            key=self._key(arr)
            if key in seen:return
            seen.add(key)
            if not is_valid(*arr):return
            item=(self._evaluate(arr,self.pool)[2],key,[list(x) for x in arr])
            proposals.append(item)
        for x in (fallback,teammate,ours,self.conditional_candidate.arrange(cards)):offer(x)
        frontier=sorted(proposals,key=lambda x:(-x[0],x[1]))[:self.beam_width]
        for _ in range(self.depth):
            new=[]
            for _,_,arr in frontier:
                before=len(proposals)
                for cand in self._neighbors(arr):offer(cand)
                new.extend(proposals[before:])
            if not new:break
            frontier=sorted(new,key=lambda x:(-x[0],x[1]))[:self.beam_width]
        base_train=self._evaluate(fallback,self.pool)
        base_valid=self._evaluate(fallback,self.valid_pool)
        best=None;best_gain=0.;checked=0
        # Training selects a shortlist; validation checks both target metrics.
        for _,key,arr in sorted(proposals,key=lambda x:(-x[0],x[1]))[:self.candidate_limit]:
            if key==fallback_key:continue
            train=self._evaluate(arr,self.pool)
            if train[0] <= base_train[0]+self.match_gain or train[1] <= base_train[1]+self.leg_gain:continue
            val=self._evaluate(arr,self.valid_pool);checked+=1
            dm=val[0]-base_valid[0];dl=val[1]-base_valid[1];dj=val[2]-base_valid[2]
            if dm>self.match_gain and dl>self.leg_gain and dj>self.combined_gain and dj>best_gain:
                best=arr;best_gain=dj
        result=best if best is not None else fallback
        if Counter(cards)!=Counter(c for leg in result for c in leg) or not is_valid(*result):
            raise AssertionError('V20 returned illegal arrangement')
        info={'choice':'v20' if best is not None else 'v13', 'changed':best is not None,
              'candidates':len(proposals),'validated':checked,'validation_gain':best_gain}
        return (result,info) if return_info else result
