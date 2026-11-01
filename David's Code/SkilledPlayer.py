
from bisect import bisect_left

from Arrangements import generate_arrangements
from Evaluator import evaluate_3card, evaluate_5card


def player_win_probability(score, distribution):
    # Player must strictly beat dealer.
    return bisect_left(distribution, score) / len(distribution)


def optimize_player(cards, dealer_distributions):
    arrangements = generate_arrangements(cards)

    best_score = -1
    best_arrangement = None

    for leg1, leg2, leg3 in arrangements:
        scores = [
            evaluate_3card(leg1),
            evaluate_5card(leg2),
            evaluate_5card(leg3)
        ]

        expected_wins = sum(
            player_win_probability(
                scores[i],
                dealer_distributions[i]
            )
            for i in range(3)
        )

        if expected_wins > best_score:
            best_score = expected_wins
            best_arrangement = (leg1, leg2, leg3)

    return best_arrangement, best_score
