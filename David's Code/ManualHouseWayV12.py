"""V12: compare README teammate rule and V11 on the same 13 cards.
Default dominance switch only if V11 is no worse on ALL three leg scores.
No performance improvement is claimed until an adaptive-player benchmark confirms it.
"""
from collections import Counter
import numpy as np
from tdp.cards import RANK_CHARS, SUIT_CHARS
from tdp.strength import LEVEL_SCORE, score
from tdp.arrange import legs_of
from Arrangements import is_valid
from ManualHouseWayV11 import manual_house_way_v11
from TeammateRule import teammate_readme_rule

RULE=teammate_readme_rule()

def cards_to_ids(cards):
    counts={};out=[]
    for r,s in cards:
        c=SUIT_CHARS.index(s.lower())*13+RANK_CHARS.index(r.upper())
        k=counts.get(c,0)
        if k>=2:raise ValueError('More than two copies of a card')
        out.append(c+52*k);counts[c]=k+1
    return np.asarray(out,dtype=np.int64)

def levels(arrangement):
    return np.asarray([np.searchsorted(LEVEL_SCORE,score(cards_to_ids(leg))) for leg in arrangement],dtype=np.int32)

def teammate_arrangement(cards):
    hand=cards_to_ids(cards)
    ranks=(hand%13+2)[None,:]
    suits=((hand//13)%4)[None,:]
    idx,_,_=RULE.arrange(ranks,suits)
    if idx[0]<0:raise ValueError('Teammate rule did not find an arrangement')
    legs=legs_of(hand,int(idx[0]))
    return [[(RANK_CHARS[int(c%13)],SUIT_CHARS[int((c//13)%4)].upper()) for c in leg] for leg in legs]

def manual_house_way_v12(cards, mode='dominance', return_info=False):
    base=teammate_arrangement(cards)
    ours=manual_house_way_v11(cards)
    for candidate in (base,ours):
        if not is_valid(*candidate) or Counter(cards)!=Counter(c for leg in candidate for c in leg):
            raise ValueError('Illegal arrangement')
    b,o=levels(base),levels(ours)
    if mode=='dominance':switch=bool(np.all(o>=b) and np.any(o>b))
    elif mode=='teammate':switch=False
    elif mode=='v11':switch=True
    else:raise ValueError('mode must be dominance, teammate or v11')
    result=ours if switch else base
    return (result,{'switched':switch,'teammate_levels':b.tolist(),'v11_levels':o.tolist()}) if return_info else result
