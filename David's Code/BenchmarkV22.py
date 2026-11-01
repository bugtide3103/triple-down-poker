"""Teammate evaluation: opponent independently adapts to each named policy."""
import argparse
from tdp.evaluate import score
from ManualHouseWayV12 import RULE
from ManualHouseWayV13 import MatchAwareSelector
from ManualHouseWayV17 import DualObjectiveSelector
from TrainV22 import build,RuleAdapter

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--games',type=int,default=1000);p.add_argument('--cdf',type=int,default=5000)
    p.add_argument('--train-cdf',type=int,default=2000);p.add_argument('--train-player',type=int,default=500)
    p.add_argument('--seed',type=int,default=7);p.add_argument('--workers',type=int,default=1)
    p.add_argument('--refine-rounds',type=int,default=1);p.add_argument('--min-gain',type=float,default=.01)
    p.add_argument('--alpha',type=float,default=.8);p.add_argument('--worst-weight',type=float,default=.25)
    p.add_argument('--match-gain',type=float,default=0.);p.add_argument('--leg-gain',type=float,default=0.)
    p.add_argument('--combined-gain',type=float,default=.005);p.add_argument('--beam-width',type=int,default=4)
    p.add_argument('--max-neighbors',type=int,default=40);p.add_argument('--depth',type=int,default=2)
    p.add_argument('--candidate-limit',type=int,default=24)
    p.add_argument('--diversity',type=int,default=3)
    p.add_argument('--validation-fraction',type=float,default=.35)
    p.add_argument('--conversion-weight',type=float,default=.08)
    p.add_argument('--sweep-weight',type=float,default=.02)
    a=p.parse_args()
    selector,base=build(a)
    rules=[('v22',RuleAdapter(selector))]
    for name,rule in rules:
        print('\n=== '+name+' ===',flush=True)
        result=score(rule,n_games=a.games,n_cdf=a.cdf,seed=a.seed,workers=a.workers,log=lambda x:print(x,flush=True))
        s=result['summary']
        print('Match:',float(s['P(W=k)'][2]+s['P(W=k)'][3]),'E[W]:',float(s['E[W]']),
              'Legs:',result['leg_win_rate'],'Selection share:',result['rule_share'],flush=True)
    print('Only V22 is evaluated; the evaluation player adapts to V22.',flush=True)
if __name__=='__main__':main()
