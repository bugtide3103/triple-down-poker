
from itertools import combinations
from collections import Counter

from Evaluator import evaluate_3card, evaluate_5card
from Arrangements import is_valid
from ManualHouseWayV7_3 import manual_house_way_v7_3


def scores(arrangement):
    return (
        evaluate_3card(arrangement[0]),
        evaluate_5card(arrangement[1]),
        evaluate_5card(arrangement[2]),
    )


def manual_house_way_v11(cards):
    baseline = manual_house_way_v7_3(cards)
    baseline_scores = scores(baseline)

    # Pair / Trips / Flush
    if tuple(s[0] for s in baseline_scores) != (1, 3, 5):
        return baseline

    indices = set(range(13))
    best = None
    best_key = None

    # Find a Full House for Leg 3.
    for leg3_idx in combinations(range(13), 5):
        leg3 = [cards[i] for i in leg3_idx]
        score3 = evaluate_5card(leg3)

        if score3[0] != 6:
            continue

        remaining = sorted(indices - set(leg3_idx))

        # Find a Flush for Leg 2.
        for leg2_idx in combinations(remaining, 5):
            leg2 = [cards[i] for i in leg2_idx]
            score2 = evaluate_5card(leg2)

            if score2[0] != 5:
                continue

            leg1_idx = sorted(
                set(remaining) - set(leg2_idx)
            )
            leg1 = [cards[i] for i in leg1_idx]
            score1 = evaluate_3card(leg1)

            if score1[0] != 0:
                continue

            if not is_valid(leg1, leg2, leg3):
                continue

            candidate = (leg1, leg2, leg3)

            # Heuristic: prioritize stronger Leg 3,
            # then Leg 2, then Leg 1.
            key = (score3, score2, score1)

            if best_key is None or key > best_key:
                best = candidate
                best_key = key

    if best is None:
        return baseline

    assert Counter(cards) == Counter(
        card for leg in best for card in leg
    )

    return best
