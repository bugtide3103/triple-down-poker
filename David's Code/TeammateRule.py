"""Explicit reconstruction of teammate README's four ordered exceptions.
This is NOT their saved rule.pkl. Check against original artifact when available.
"""
from tdp.rules import Cond, Constraint, Exception_, HouseWay
from tdp.strength import HIGH, FLUSH, STRAIGHT, TWO_PAIR

def teammate_readme_rule():
    return HouseWay([
        Exception_("Straight+ Leg2, Leg1 strong", Cond(("base_l2_cat", "<=", FLUSH), ("base_l1_cat", "==", HIGH)), Constraint(min_cat={2:STRAIGHT}), order=(1,3,2)),
        Exception_("Two pair+ Leg2, flush+ Leg3, Leg1 strong", Cond(("second_single", ">=", 10), ("base_l2_cat", "<=", STRAIGHT)), Constraint(min_cat={2:TWO_PAIR,3:FLUSH}), order=(1,2,3)),
        Exception_("Leg1 strong, then Leg3", Cond(("base_l3_cat", "<=", FLUSH), ("base_l1_cat", "==", HIGH)), Constraint(), order=(1,3,2)),
        Exception_("Leg3 keeps type, Leg1 strong", Cond(), Constraint(best_l3_cat=True), order=(1,2,3)),
    ])
