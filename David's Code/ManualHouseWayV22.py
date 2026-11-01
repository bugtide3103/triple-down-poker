"""V22: match-outcome reranking with held-out proxy validation.

Explicitly estimates the four joint outcomes (0,1,2,3 legs won), using
whole opponent arrangements (never independent marginal leg sampling).
Adds a 1->2 conversion preference and a 3-leg bonus to V20's robust score.
The final test opponent must still be trained independently against V22.
"""
import numpy as np
from ManualHouseWayV12 import levels
from ManualHouseWayV20 import CrossValidatedSelector

class MatchOutcomeSelector(CrossValidatedSelector):
    def __init__(self,*args,conversion_weight=.08,sweep_weight=.02,**kwargs):
        super().__init__(*args,**kwargs)
        self.conversion_weight=float(conversion_weight)
        self.sweep_weight=float(sweep_weight)

    def outcome_distribution(self,arr,pool):
        lv=np.asarray(levels(arr),dtype=np.int32)[None,:]
        return {name:np.bincount(np.sum(lv>=opponents,axis=1),minlength=4).astype(float)/len(opponents)
                for name,opponents in pool.items()}

    def _evaluate(self,arr,pool):
        outcomes=self.outcome_distribution(arr,pool)
        metrics=[]
        for probabilities in outcomes.values():
            p0,p1,p2,p3=probabilities
            match=p2+p3
            legs=(p1+2*p2+3*p3)/3.
            # Joint-outcome scoring: reward converting a one-leg result into a
            # two-leg result, and a smaller reward for a full sweep.
            objective=(self.alpha*match+(1-self.alpha)*legs
                       +self.conversion_weight*(p2-p1)
                       +self.sweep_weight*p3)
            metrics.append((match,legs,objective))
        data=np.asarray(metrics)
        score=(1-self.worst_weight)*data[:,2].mean()+self.worst_weight*data[:,2].min()
        return float(data[:,0].mean()),float(data[:,1].mean()),float(score)

    def arrange(self,cards,return_info=False):
        arrangement,info=super().arrange(cards,return_info=True)
        info['choice']='v22' if info.get('changed') else info.get('choice','v13')
        return (arrangement,info) if return_info else arrangement
