"""Train same adaptive opponent pool as V20; build V22 selector."""
import numpy as np
from TrainV20 import build as build_v20,RuleAdapter
from ManualHouseWayV22 import MatchOutcomeSelector

def build(args):
    old,base=build_v20(args)
    pool={name:np.concatenate((data,old.valid_pool[name])) for name,data in old.pool.items()}
    new=MatchOutcomeSelector(pool,base,args.min_gain,args.alpha,args.worst_weight,
        args.match_gain,args.leg_gain,args.combined_gain,args.beam_width,
        args.max_neighbors,args.depth,args.candidate_limit,args.validation_fraction,
        conversion_weight=args.conversion_weight,sweep_weight=args.sweep_weight)
    return new,base
