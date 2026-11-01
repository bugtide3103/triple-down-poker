"""Use a pretrained conditional card-removal-aware CDF policy as a proposal.

This adapter does not claim that the original pretrained multi-player evaluation is
comparable to our one-player adaptive benchmark. Candidate selection remains
with V20's independent train/validation pool.
"""
from pathlib import Path
import numpy as np
from collections import Counter
import ConditionalSolver as b
from Arrangements import is_valid
from Cards import RANKS

class ConditionalCandidate:
    def __init__(self):
        self.tables=b.build_all_lookup_tables()
        path=Path(__file__).with_name('conditional_checkpoint.npz')
        with np.load(path) as state:
            self.pmfs=tuple(state['p_br_pmf'+str(i)].copy() for i in (1,2,3))
            self.cdfs=tuple(state['p_br_cdf'+str(i)].copy() for i in (1,2,3))
        if any(len(x)!=len(self.tables['unique_scores']) for x in self.cdfs):
            raise ValueError('Pretrained checkpoint incompatible with solver lookup')

    def arrange(self,cards):
        if len(cards)!=13:raise ValueError('Expected 13 cards')
        pairs=[(RANKS.index(r), 'SHDC'.index(s.upper())) for r,s in cards]
        canonical=b.canonical_sort_13cards(pairs)
        r=np.asarray([x[0] for x in canonical],dtype=np.int32)
        s=np.asarray([x[1] for x in canonical],dtype=np.int32)
        bits=1<<s
        s3,s5=b.evaluate_subsets_compact(r,bits,self.tables)
        # The pretrained frozen player best-response PMF is used for dealer card removal.
        _,_,_,cdf1,cdf2,cdf3=b.compute_card_removal_adjusted_cdfs(
            r,s,*self.pmfs,True,self.tables)
        _,_,_,_,i1,i2,i3,_=b.solve_hand_deterministic_complete(
            r,bits,s,s3,s5,*self.pmfs,cdf1,cdf2,cdf3,True,False,0,None,self.tables)
        ids=(self.tables['comb3'][i1],self.tables['comb5'][i2],self.tables['comb5'][i3])
        out=[[(RANKS[canonical[int(k)][0]],'SHDC'[canonical[int(k)][1]]) for k in idx] for idx in ids]
        if Counter(cards)!=Counter(c for leg in out for c in leg) or not is_valid(*out):
            raise AssertionError('Conditional proposal illegal under our game evaluator')
        return out
