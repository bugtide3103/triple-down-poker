"""Show how one hand is set: greedy, the submitted House Way, and the optimal setting.

  python main.py "Ks Kd Kc 9h 9s 8s 8d 8c 4h 4d 7c 5h 2s"

The pipeline itself runs in the notebooks search.ipynb -> score.ipynb (optional: archive/01_benchmark, archive/03_br_checks).
"""
import sys

from tdp import store
from tdp.arrange import choose, legs_of
from tdp.cards import fmt, parse, rank_of, suit_of
from tdp.strength import describe_level, levels_of


def demo(text):
    hand = parse(text)
    assert len(hand) == 13, "need 13 cards"
    r, s = rank_of(hand)[None], suit_of(hand)[None]
    plans = {"greedy (base rule)": choose(r, s)[0][0]}
    rule, src = store.load_rule()
    idx, _, which = rule.arrange(r, s)
    used = f"Exception {which[0]}: {rule.exceptions[which[0] - 1].name}" if which[0] else "base rule"
    plans[f"House Way ({src}) - {used}"] = idx[0]
    eq = store.load_eq()
    if eq is not None:
        plans["optimal vs equilibrium player"] = choose(r, s, F=eq[0])[0][0]
    for name, i in plans.items():
        print(f"== {name}")
        for k, leg in enumerate(legs_of(hand, i), 1):
            lv = levels_of(rank_of(leg)[None], suit_of(leg)[None])[0]
            print(f"  Leg {k}: {fmt(leg):<16} {describe_level(lv)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    demo(sys.argv[1])
