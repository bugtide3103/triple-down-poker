"""Build a V18 opponent pool from best responses to distinct House Ways."""
import numpy as np
from tdp.cards import deal, RANK_CHARS, SUIT_CHARS
from tdp.evaluate import rule_cdf
from tdp.fronts import Fronts
from tdp.strength import LEVEL_SCORE, score as leg_score
from ManualHouseWayV12 import RULE, cards_to_ids
from ManualHouseWayV13 import MatchAwareSelector
from ManualHouseWayV15 import BeamSearchSelector
from ManualHouseWayV17 import DualObjectiveSelector
from ManualHouseWayV20 import CrossValidatedSelector

class RuleAdapter:
    exceptions=()
    def __init__(self,selector):self.selector=selector
    def arrange(self,ranks,suits):
        out=np.empty((len(ranks),3),dtype=np.int32)
        which=np.zeros(len(ranks),dtype=np.int32)
        for i,(rs,ss) in enumerate(zip(ranks,suits)):
            cards=[(RANK_CHARS[int(r)-2],SUIT_CHARS[int(s)].upper()) for r,s in zip(rs,ss)]
            arr,info=self.selector.arrange(cards,return_info=True)
            out[i]=[int(np.searchsorted(LEVEL_SCORE,leg_score(cards_to_ids(leg)))) for leg in arr]
            if not(out[i,0]<=out[i,1]<=out[i,2]):raise ValueError('Illegal order')
            which[i]=int(info.get('changed',info.get('switched',False)))
        return None,out,which
    def __call__(self,ranks,suits):return self.arrange(ranks,suits)[1]

def build(args):
    rng=np.random.default_rng(args.seed+100000)
    print('Training baseline proxy...',flush=True)
    baseline_cdf=rule_cdf(RULE,args.train_cdf,rng,args.workers)
    base_hands=deal(rng,args.train_player)[:,0]
    base_levels=Fronts.build(base_hands,args.workers).best_response(baseline_cdf)
    v13=MatchAwareSelector(base_levels,args.min_gain)
    v15=BeamSearchSelector(base_levels,args.min_gain,beam_width=args.beam_width,max_neighbors=args.max_neighbors,depth=args.depth)
    v17=DualObjectiveSelector(base_levels,args.min_gain,beam_width=args.beam_width,max_neighbors=args.max_neighbors,depth=args.depth,candidate_limit=args.candidate_limit)
    rules={'teammate':RULE,'v13':RuleAdapter(v13),'v15':RuleAdapter(v15),'v17':RuleAdapter(v17)}
    pool={'teammate':base_levels}
    for name in ('v13','v15','v17'):
        print('Training adaptive response to '+name+'...',flush=True)
        cdf=rule_cdf(rules[name],args.train_cdf,rng,args.workers)
        hands=deal(rng,args.train_player)[:,0]
        pool[name]=Fronts.build(hands,args.workers).best_response(cdf)
    selector=CrossValidatedSelector(pool,base_levels,args.min_gain,args.alpha,args.worst_weight,
                                args.match_gain,args.leg_gain,args.combined_gain,
                                args.beam_width,args.max_neighbors,args.depth,args.candidate_limit,args.validation_fraction)
    # Self-play-like rounds: refit an opponent to V18 and add it to the pool.
    for round_idx in range(args.refine_rounds):
        print(f'Training V18 response round {round_idx+1}/{args.refine_rounds}...',flush=True)
        cdf=rule_cdf(RuleAdapter(selector),args.train_cdf,rng,args.workers)
        hands=deal(rng,args.train_player)[:,0]
        pool[f'v18-round-{round_idx+1}']=Fronts.build(hands,args.workers).best_response(cdf)
        selector=CrossValidatedSelector(pool,base_levels,args.min_gain,args.alpha,args.worst_weight,
                                    args.match_gain,args.leg_gain,args.combined_gain,
                                    args.beam_width,args.max_neighbors,args.depth,args.candidate_limit,args.validation_fraction)
    return selector,base_levels
