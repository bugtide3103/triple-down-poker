"""Conditional adaptive player benchmark for V13, V17 and V18."""
import argparse,csv,random,time
from collections import Counter
import numpy as np
from TrainV20 import build
from ManualHouseWayV13 import MatchAwareSelector
from ManualHouseWayV17 import DualObjectiveSelector
from AdaptiveSkilledPlayerV2 import adaptive_best_response
from Cards import create_deck
from Arrangements import is_valid
from Evaluator import evaluate_3card,evaluate_5card

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--games',type=int,default=20);p.add_argument('--samples',type=int,default=50)
    p.add_argument('--train-cdf',type=int,default=2000);p.add_argument('--train-player',type=int,default=500)
    p.add_argument('--seed',type=int,default=7);p.add_argument('--workers',type=int,default=1)
    p.add_argument('--refine-rounds',type=int,default=1);p.add_argument('--min-gain',type=float,default=.01)
    p.add_argument('--alpha',type=float,default=.8);p.add_argument('--worst-weight',type=float,default=.25)
    p.add_argument('--match-gain',type=float,default=0.);p.add_argument('--leg-gain',type=float,default=0.)
    p.add_argument('--combined-gain',type=float,default=.005);p.add_argument('--beam-width',type=int,default=4)
    p.add_argument('--max-neighbors',type=int,default=40);p.add_argument('--depth',type=int,default=2)
    p.add_argument('--candidate-limit',type=int,default=24)
    p.add_argument('--validation-fraction',type=float,default=.35)
    p.add_argument('--output',default='our_benchmark_v20.csv')
    a=p.parse_args();v18,base=build(a)
    policies={'v13':MatchAwareSelector(base,a.min_gain).arrange,
              'v17':DualObjectiveSelector(base,a.min_gain,beam_width=a.beam_width,max_neighbors=a.max_neighbors,depth=a.depth,candidate_limit=a.candidate_limit).arrange,
              'v20':v18.arrange}
    rng=random.Random(a.seed);rows=[]
    with open(a.output,'w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=['game','policy','dealer_legs','match_win','leg1','leg2','leg3','seconds'])
        writer.writeheader()
        for game in range(1,a.games+1):
            deck=create_deck();rng.shuffle(deck);dc,pc=deck[:13],deck[13:26]
            for name,policy in policies.items():
                start=time.perf_counter();dealer=policy(dc)
                assert Counter(dc)==Counter(c for leg in dealer for c in leg) and is_valid(*dealer)
                player,_=adaptive_best_response(pc,policy,num_samples=a.samples,seed=a.seed+1000003+game)
                assert is_valid(*player)
                d=[evaluate_3card(dealer[0]),evaluate_5card(dealer[1]),evaluate_5card(dealer[2])]
                q=[evaluate_3card(player[0]),evaluate_5card(player[1]),evaluate_5card(player[2])]
                legs=[int(x>=y) for x,y in zip(d,q)]
                row=dict(game=game,policy=name,dealer_legs=sum(legs),match_win=int(sum(legs)>=2),
                         leg1=legs[0],leg2=legs[1],leg3=legs[2],seconds=round(time.perf_counter()-start,3))
                writer.writerow(row);f.flush();rows.append(row)
            print(f'Completed game {game}/{a.games}',flush=True)
    for name in policies:
        s=[r for r in rows if r['policy']==name]
        print(name,'match',np.mean([r['match_win'] for r in s]),'E[W]',np.mean([r['dealer_legs'] for r in s]),
              'legs',[np.mean([r[k] for r in s]) for k in ('leg1','leg2','leg3')],flush=True)
    print('Saved',a.output)
if __name__=='__main__':main()
