
from itertools import combinations
from Evaluator import evaluate_3card, evaluate_5card


def is_valid(leg1, leg2, leg3):
    score1 = evaluate_3card(leg1)
    score2 = evaluate_5card(leg2)
    score3 = evaluate_5card(leg3)

    # Compare Leg 1 and Leg 2:
    # Category first, then meaningful hand ranks.
    # Missing kickers are padded with zeros.
    n = max(len(score1), len(score2))

    padded1 = score1 + (0,) * (n - len(score1))
    padded2 = score2 + (0,) * (n - len(score2))

    return padded1 <= padded2 and score2 <= score3


def generate_arrangements(cards):
    if len(cards) != 13:
        raise ValueError("Exactly 13 cards are required")

    arrangements = []
    indices = set(range(13))

    for leg1_idx in combinations(range(13), 3):
        remaining = sorted(indices - set(leg1_idx))

        for leg2_idx in combinations(remaining, 5):
            leg3_idx = sorted(set(remaining) - set(leg2_idx))

            leg1 = [cards[i] for i in leg1_idx]
            leg2 = [cards[i] for i in leg2_idx]
            leg3 = [cards[i] for i in leg3_idx]

            if is_valid(leg1, leg2, leg3):
                arrangements.append((leg1, leg2, leg3))

    return arrangements
