
from itertools import combinations
from collections import Counter

from ManualHouseWayV3 import manual_house_way_v3
from Evaluator import evaluate_3card, evaluate_5card
from Arrangements import is_valid


def manual_house_way_v7_3(cards):
    """
    Experimental High-card Rescue V7.3.

    Preserve Leg 3.
    Preserve Leg 2 category.
    Try up to two swaps between Leg 1 and Leg 2.

    Only transfer high cards (J, Q, K, A)
    from Leg 2 into Leg 1.

    This is a deterministic heuristic.
    """

    if len(cards) != 13:
        raise ValueError("Exactly 13 cards required")

    baseline = manual_house_way_v3(cards)

    leg1 = list(baseline[0])
    leg2 = list(baseline[1])
    leg3 = list(baseline[2])

    score1 = evaluate_3card(leg1)
    score2 = evaluate_5card(leg2)

    if score1[0] != 0:
        return baseline

    best = baseline
    best_score1 = score1
    best_score2 = score2
    best_swaps = 0

    high_ranks = {"J", "Q", "K", "A"}

    for swap_size in (1, 2):
        for idx1 in combinations(range(3), swap_size):
            for idx2 in combinations(range(5), swap_size):

                incoming = [leg2[j] for j in idx2]

                # Only rescue using high cards.
                if not all(
                    card[0] in high_ranks
                    for card in incoming
                ):
                    continue

                new_leg1 = leg1.copy()
                new_leg2 = leg2.copy()

                outgoing = [leg1[i] for i in idx1]

                for i, card in zip(idx1, incoming):
                    new_leg1[i] = card

                for j, card in zip(idx2, outgoing):
                    new_leg2[j] = card

                new_score1 = evaluate_3card(new_leg1)
                new_score2 = evaluate_5card(new_leg2)

                if new_score1[0] != 0:
                    continue

                if new_score1 <= score1:
                    continue

                # Protect Leg 2 category.
                if new_score2[0] != score2[0]:
                    continue

                # Preserve Leg 2 primary rank for
                # pair, two pair, trips, full house,
                # quads and five of a kind.
                if score2[0] in (1, 2, 3, 6, 7, 9):
                    if new_score2[1] != score2[1]:
                        continue

                candidate = (
                    new_leg1,
                    new_leg2,
                    leg3.copy()
                )

                if not is_valid(*candidate):
                    continue

                flattened = [
                    card
                    for leg in candidate
                    for card in leg
                ]

                if Counter(flattened) != Counter(cards):
                    continue

                # Heuristic selection:
                # Stronger Leg 1 first.
                # If tied, protect Leg 2.
                # If still tied, fewer swaps.
                key = (
                    new_score1,
                    new_score2,
                    -swap_size
                )

                best_key = (
                    best_score1,
                    best_score2,
                    -best_swaps
                )

                if key > best_key:
                    best = candidate
                    best_score1 = new_score1
                    best_score2 = new_score2
                    best_swaps = swap_size

    return best
